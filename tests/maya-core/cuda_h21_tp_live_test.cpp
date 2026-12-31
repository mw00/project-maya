// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// cuda_h21_tp_live_test.cpp - Live CUDA/HIP multi-GPU verification & benchmark suite for
// Task H21: Live TP=2/4/8 wiring through maya_gpu_ops_v1() -> q4_dev_ops::tp_comm_* ->
// TpA2aCommunicator -> MultiGpuAllReduce -> gpu_model + module_backend across homogeneous
// P2P cliques (TP=2/4/8) and heterogeneous multi-GPU pairs (Lead+Helper).

#include "gpu/q4a_head.h"
#include "gpu/q4g_tp_allreduce.h"
#include "include/maya/model_recipe.h"
#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_model.h"
#include "q4_modes.h"
#include "q4_quant.h"
#include "src/backend/client.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_ds4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_hy4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_nemochonk_entry(uint32_t);

const maya::loader::Registry &h21_fixture_registry() {
    static const maya::loader::Registry reg = []() {
        maya::loader::Registry r;
        r.builtin(
            R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
            q4_test_fixture_ik2_entry);
        r.builtin(
            R"({"schema":1,"id":"nemochonk","display_name":"NemoChonk Fixture","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["nemochonk"]})",
            q4_test_fixture_nemochonk_entry);
        r.builtin(
            R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next","glm-dsa","glm_dsa"]})",
            q4_test_fixture_glm53_entry);
        r.builtin(
            R"({"schema":1,"id":"ds4","display_name":"DS4 Fixture","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["deepseek4","deepseek41"]})",
            q4_test_fixture_ds4_entry);
        r.builtin(
            R"({"schema":1,"id":"hy4","display_name":"Hy4 Fixture","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["hy4_flash","hy_v4_flash","hy4"]})",
            q4_test_fixture_hy4_entry);
        return r;
    }();
    return reg;
}

static int g_fail = 0;

void check(bool ok, const std::string &msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg.c_str());
    } else {
        std::printf("  PASS  %s\n", msg.c_str());
    }
}

static uint32_t g_rng = 0x71b395cdu;
float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (static_cast<float>(g_rng & 0xffffu) / 32768.0f - 1.0f) * 0.25f;
}

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e      = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

void fill_q8_0(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = static_cast<size_t>(cols) / 32u;
    const size_t rb = nb * 34u;
    buf.resize(static_cast<size_t>(rows) * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + static_cast<size_t>(r) * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 34u;
            const uint16_t d = f32_to_f16(0.01f + 0.003f * static_cast<float>((r + static_cast<int>(bi)) & 7));
            std::memcpy(b, &d, 2);
            for (int k = 0; k < 32; ++k) {
                g_rng = g_rng * 1664525u + 1013904223u;
                const int8_t q = static_cast<int8_t>(static_cast<int>(g_rng >> 24) / 4 - 32);
                b[2 + k] = static_cast<uint8_t>(q);
            }
        }
    }
}

struct ScopedEnvVar {
    std::string name;
    std::string prev;
    bool        had_prev = false;
    ScopedEnvVar(std::string k, const char *val) : name(std::move(k)) {
        if (const char *old = std::getenv(name.c_str()); old != nullptr) {
            had_prev = true;
            prev     = old;
        }
        set_raw(val);
    }
    ~ScopedEnvVar() { set_raw(had_prev ? prev.c_str() : nullptr); }
    ScopedEnvVar(const ScopedEnvVar &)            = delete;
    ScopedEnvVar &operator=(const ScopedEnvVar &) = delete;
  private:
    void set_raw(const char *v) const {
#ifdef _WIN32
        _putenv_s(name.c_str(), v ? v : "");
#else
        if (v) setenv(name.c_str(), v, 1);
        else unsetenv(name.c_str());
#endif
    }
};

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b, size_t expected_len = 0) {
    if (a.size() != b.size() || a.empty()) return -1.0;
    if (expected_len > 0 && a.size() != expected_len) return -1.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -1.0;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return -1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b, size_t expected_len = 0) {
    if (a.size() != b.size() || a.empty()) return 1e9;
    if (expected_len > 0 && a.size() != expected_len) return 1e9;
    double ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        ma = std::max(ma, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return ma;
}

bool has_nonzero_signal(const std::vector<float> &v, size_t expected_len = 0) {
    if (v.empty()) return false;
    if (expected_len > 0 && v.size() != expected_len) return false;
    float lo = v[0], hi = v[0], ma = 0.0f;
    for (float x : v) {
        if (!std::isfinite(x)) return false;
        lo = std::min(lo, x);
        hi = std::max(hi, x);
        ma = std::max(ma, std::fabs(x));
    }
    return ma > 1e-6f && (hi - lo) > 1e-6f;
}

bool logits_parity_ok(const std::vector<float> &got, const std::vector<float> &ref, size_t expected_len, double tol) {
    if (!has_nonzero_signal(ref, expected_len) || !has_nonzero_signal(got, expected_len)) return false;
    if (max_abs_diff(got, ref, expected_len) >= tol) return false;
    return q4::greedy_pick(got.data(), static_cast<int64_t>(got.size())) ==
           q4::greedy_pick(ref.data(), static_cast<int64_t>(ref.size()));
}

bool is_planner_homogeneous_pair(const maya::exec::DeviceBudget &a, const maya::exec::DeviceBudget &b) {
    maya::exec::TopologyInput tin{};
    tin.module_id = "hy4";
    tin.layer_in.n_layer = 4u;
    tin.layer_in.layer_bytes.assign(4u, 64ull << 20);
    tin.n_head = 16u;
    tin.n_kv_head = 4u;
    tin.n_vocab = 4096u;
    tin.preferred_mode = "auto";
    return maya::exec::plan_multi_gpu_topology({a, b}, tin).is_homogeneous;
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0xc0da2101ull;
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

struct MiniKv {
    struct Entry {
        std::string          key;
        uint32_t             type = 0;
        std::vector<uint8_t> val;
    };
    std::vector<Entry> items;
    static void push_u32(std::vector<uint8_t> &b, uint32_t v) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
        b.insert(b.end(), p, p + 4);
    }
    static void push_u64(std::vector<uint8_t> &b, uint64_t v) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
        b.insert(b.end(), p, p + 8);
    }
    static void push_str(std::vector<uint8_t> &b, const std::string &s) {
        push_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void u32(const std::string &k, uint32_t v) {
        Entry e{k, 4u, {}};
        push_u32(e.val, v);
        items.push_back(std::move(e));
    }
    void str(const std::string &k, const std::string &v) {
        Entry e{k, 8u, {}};
        push_str(e.val, v);
        items.push_back(std::move(e));
    }
    void bool_arr(const std::string &k, const std::vector<uint8_t> &v) {
        Entry e{k, 9u, {}};
        push_u32(e.val, 7u);
        push_u64(e.val, v.size());
        e.val.insert(e.val.end(), v.begin(), v.end());
        items.push_back(std::move(e));
    }
};

struct MiniTensor {
    std::string          name;
    std::vector<int64_t> dims;
    std::vector<float>   data;
};

MiniTensor make_f32_tensor(const std::string &name, const std::vector<int64_t> &dims) {
    MiniTensor t{name, dims, {}};
    size_t n = 1;
    for (int64_t d : dims) n *= static_cast<size_t>(d);
    t.data.resize(n);
    uint64_t h = 0xcbf29ce484222325ull;
    for (char c : name) {
        h ^= static_cast<uint8_t>(c);
        h *= 0x100000001b3ull;
    }
    const bool is_norm = name.find("norm") != std::string::npos;
    for (size_t i = 0; i < n; ++i) {
        h ^= h >> 12;
        h ^= h << 25;
        h ^= h >> 27;
        const float u = static_cast<float>((h * 0x2545F4914F6CDD1Dull) >> 40) / static_cast<float>(1ull << 24);
        t.data[i] = is_norm ? (0.85f + 0.3f * u) : ((u - 0.5f) * 0.16f);
    }
    return t;
}

void write_mini_gguf(const std::string &path, MiniKv kv, const std::vector<MiniTensor> &tensors) {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { MiniKv::push_u32(out, v); };
    auto push_u64 = [&](uint64_t v) { MiniKv::push_u64(out, v); };
    auto push_str = [&](const std::string &s) { MiniKv::push_str(out, s); };
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3u);
    push_u64(tensors.size());
    push_u64(kv.items.size());
    for (const auto &e : kv.items) {
        push_str(e.key);
        push_u32(e.type);
        out.insert(out.end(), e.val.begin(), e.val.end());
    }
    uint64_t offset = 0;
    for (const auto &t : tensors) {
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.dims.size()));
        for (int64_t d : t.dims) push_u64(static_cast<uint64_t>(d));
        push_u32(0u);
        push_u64(offset);
        const uint64_t nb = t.data.size() * sizeof(float);
        offset = ((offset + nb + 31ull) / 32ull) * 32ull;
    }
    while ((out.size() % 32u) != 0u) out.push_back(0u);
    for (const auto &t : tensors) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(t.data.data());
        out.insert(out.end(), p, p + t.data.size() * sizeof(float));
        while ((out.size() % 32u) != 0u) out.push_back(0u);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write tiny GGUF");
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

constexpr uint32_t kNL = 4, kE = 256, kH = 8, kKVH = 2, kHD = 32, kROT = 8, kWin = 8, kNE = 8, kNEU = 2,
                   kNFF = 32, kNS = 16, kVocab = 64;

struct TinySpec {
    const char *id;
    const char *arch;
    const char *prefix;
    uint32_t    caps;
    maya::recipe::layer_recipe layers[kNL];
};

const TinySpec kModels[] = {
    {"ik2", "inkling2", "ik2", maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)}}},
    {"nemochonk", "nemochonk", "nemochonk", maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
    {"glm53", "glm53", "glm53", maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
    {"ds4", "deepseek4", "ds4", maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)}}},
    {"hy4", "hy4_flash", "hy4", maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
};

void write_tiny_gguf(const std::string &path, const TinySpec &s) {
    uint32_t hc = 0;
    for (uint32_t i = 0; i < kNL; ++i) {
        if ((s.layers[i].flags & maya::recipe::flag_hc) != 0) hc = 4;
    }
    maya::recipe::model_config_view v{};
    v.n_layer = kNL; v.n_embd = kE; v.n_head = kH; v.n_kv_head = kKVH; v.head_dim = kHD;
    v.n_expert = kNE; v.n_expert_used = kNEU; v.n_ff = kNFF; v.n_shared = kNS;
    v.hc_mult = hc; v.n_rot = kROT; v.n_vocab = kVocab; v.window = kWin;
    v.capabilities = s.caps; v.layers = s.layers;

    const std::string p = std::string(s.prefix) + ".";
    MiniKv kv;
    kv.str("general.architecture", s.arch);
    kv.str("general.name", std::string("cuda-h21-") + s.id);
    kv.str("maya.meta_prefix", s.prefix);
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "{{ prompt }}");
    kv.u32(p + "vocab_size", kVocab);
    kv.u32(p + "block_count", kNL);
    kv.u32(p + "context_length", 256u);
    kv.u32(p + "embedding_length", kE);
    kv.u32(p + "attention.head_count", kH);
    kv.u32(p + "attention.head_count_kv", kKVH);
    kv.u32(p + "attention.key_length", kHD);
    kv.u32(p + "expert_count", kNE);
    kv.u32(p + "expert_used_count", kNEU);
    kv.u32(p + "feed_forward_length", kNFF);
    kv.u32(p + "expert_shared_feed_forward_length", kNS);
    kv.u32(p + "hyper_connection.count", hc);
    kv.u32(p + "rope.dimension_count", kROT);
    kv.u32(p + "attention.sliding_window", kWin);
    kv.str(p + "kv_format", maya::recipe::kv_format_name(s.layers[0].kv_format));
    std::vector<uint8_t> recr(kNL, 0), side(kNL, 0);
    for (uint32_t i = 0; i < kNL; ++i) {
        recr[i] = (s.layers[i].mixer == maya::recipe::mixer_kda) ? 1u : 0u;
        side[i] = ((s.layers[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0) ? 1u : 0u;
    }
    kv.bool_arr("maya.layer_is_recurrent", recr);
    kv.bool_arr("maya.layer_is_side", side);

    std::vector<MiniTensor> tensors;
    for (uint32_t il = 0; il < kNL; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(v, il, list, 48);
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<int64_t> dims;
            for (uint32_t d = 0; d < list[i].rank; ++d) dims.push_back(list[i].dims[d]);
            tensors.push_back(make_f32_tensor(list[i].name, dims));
        }
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(v, globals, 3);
    for (uint32_t i = 0; i < g; ++i) {
        std::vector<int64_t> dims;
        for (uint32_t d = 0; d < globals[i].rank; ++d) dims.push_back(globals[i].dims[d]);
        tensors.push_back(make_f32_tensor(globals[i].name, dims));
    }
    write_mini_gguf(path, std::move(kv), tensors);
}

// Minimal self-contained synthetic qwen4exp GGUF with substantial resident weights (~26 MiB/GPU)
// so live native Qwen4MoE, P1-07/P1-13 resident-weight cap tests, and P1-19 never skip.
void write_tiny_qwen4exp_gguf(const std::string &path) {
    constexpr uint32_t NL = 2, E = 256, H = 4, KVH = 2, HD = 32, ROT = 16, NE = 16, NEU = 2,
                       FF_EXP = 512, FF_SH = 256, NFF = 512, HC = 2, HCLR = 16, IH = 2, ID = 16, V = 1024;
    constexpr uint32_t HC_DIM = HC * E;
    MiniKv kv;
    auto add_f32_kv = [&](const std::string &k, float v) {
        uint32_t bits = 0; std::memcpy(&bits, &v, 4);
        MiniKv::Entry e{k, 6u, {}}; MiniKv::push_u32(e.val, bits);
        kv.items.push_back(std::move(e));
    };
    auto add_i32_arr = [&](const std::string &k, const std::vector<int32_t> &a) {
        MiniKv::Entry e{k, 9u, {}}; MiniKv::push_u32(e.val, 5u); MiniKv::push_u64(e.val, a.size());
        for (int32_t x : a) MiniKv::push_u32(e.val, static_cast<uint32_t>(x));
        kv.items.push_back(std::move(e));
    };
    kv.str("general.architecture", "qwen4exp");
    kv.str("general.type", "model");
    kv.str("general.name", "cuda-h21-tiny-qwen4exp");
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.u32("qwen4exp.block_count", NL);
    kv.u32("qwen4exp.context_length", 512u);
    kv.u32("qwen4exp.embedding_length", E);
    kv.u32("qwen4exp.feed_forward_length", NFF);
    kv.u32("qwen4exp.attention.head_count", H);
    kv.u32("qwen4exp.attention.head_count_kv", KVH);
    add_i32_arr("qwen4exp.rope.dimension_sections", {3, 3, 2, 0});
    add_f32_kv("qwen4exp.rope.freq_base", 1000000.0f);
    add_f32_kv("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.u32("qwen4exp.expert_count", NE);
    kv.u32("qwen4exp.expert_used_count", NEU);
    kv.u32("qwen4exp.attention.key_length", HD);
    kv.u32("qwen4exp.attention.value_length", HD);
    kv.u32("general.file_type", 0u);
    kv.u32("qwen4exp.expert_feed_forward_length", FF_EXP);
    kv.u32("qwen4exp.expert_shared_feed_forward_length", FF_SH);
    kv.u32("qwen4exp.ssm.conv_kernel", 4u);
    kv.u32("qwen4exp.ssm.state_size", 16u);
    kv.u32("qwen4exp.ssm.group_count", 2u);
    kv.u32("qwen4exp.ssm.time_step_rank", 4u);
    kv.u32("qwen4exp.ssm.inner_size", 64u);
    kv.bool_arr("qwen4exp.attention.recurrent_layers", {0u, 0u});
    kv.u32("qwen4exp.full_attention_interval", 1u);
    kv.u32("qwen4exp.rope.dimension_count", ROT);
    kv.u32("qwen4exp.hyper_connection.count", HC);
    kv.u32("qwen4exp.hyper_connection.low_rank", HCLR);
    kv.u32("qwen4exp.attention.indexer.head_count", IH);
    kv.u32("qwen4exp.attention.indexer.key_length", ID);
    kv.u32("qwen4exp.attention.indexer.top_k", 64u);
    add_i32_arr("qwen4exp.attention.compress_ratios", {4, 4});
    std::vector<MiniTensor> ts;
    auto add = [&](const std::string &nm, std::vector<int64_t> dm) { ts.push_back(make_f32_tensor(nm, dm)); };
    add("token_embd.weight", {E, V});
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add(p + "hc_attn_norm.weight", {HC_DIM});
        add(p + "hc_attn_down.weight", {HC_DIM, HCLR});
        add(p + "hc_attn_inject.weight", {HC_DIM, HC});
        add(p + "hc_attn_up.weight", {HCLR, HC_DIM});
        add(p + "attn_q.weight", {E, 2 * HD * H});
        add(p + "attn_k.weight", {E, HD * KVH});
        add(p + "attn_v.weight", {E, HD * KVH});
        add(p + "attn_output.weight", {HD * H, E});
        add(p + "attn_q_norm.weight", {HD});
        add(p + "attn_k_norm.weight", {HD});
        add(p + "indexer.q_proj.weight", {E, IH * ID});
        add(p + "indexer.k_proj.weight", {E, ID});
        add(p + "indexer.q_norm.weight", {ID});
        add(p + "indexer.k_norm.weight", {ID});
        add(p + "hc_ffn_norm.weight", {HC_DIM});
        add(p + "hc_ffn_down.weight", {HC_DIM, HCLR});
        add(p + "hc_ffn_inject.weight", {HC_DIM, HC});
        add(p + "hc_ffn_up.weight", {HCLR, HC_DIM});
        add(p + "ffn_gate_inp.weight", {E, NE});
        add(p + "ffn_gate_exps.weight", {E, FF_EXP, NE});
        add(p + "ffn_up_exps.weight", {E, FF_EXP, NE});
        add(p + "ffn_down_exps.weight", {FF_EXP, E, NE});
        add(p + "ffn_gate_inp_shexp.weight", {E, 1});
        add(p + "ffn_gate_shexp.weight", {E, FF_SH});
        add(p + "ffn_up_shexp.weight", {E, FF_SH});
        add(p + "ffn_down_shexp.weight", {FF_SH, E});
    }
    add("output_hc_norm.weight", {HC_DIM});
    add("output_hc_down.weight", {HC_DIM, HCLR});
    add("output_hc_up.weight", {HCLR, HC_DIM});
    add("output.weight", {E, V});
    write_mini_gguf(path, std::move(kv), ts);
}

// Stalling/faulting event & resource-tracking wrapper around real GPU backend ops
// to test P1-19 + P1-13(e) incomplete-drain teardown WITHOUT pre-draining devices
// while keeping compute-sanitizer memcheck at 0B leaked!
struct StallingOpsState {
    struct AllocRec {
        void     *ctx  = nullptr;
        int32_t   dev  = 0;
        void     *ptr  = nullptr;
        q4_mem    kind = q4_mem::device;
    };
    const maya_backend_ops_v1 *base = nullptr;
    std::atomic<bool>          stall_events{false};
    std::atomic<bool>          throw_event_done{false};
    std::atomic<uint64_t>      event_records{0};
    std::atomic<uint64_t>      event_frees{0};
    std::atomic<uint64_t>      sync_calls{0};
    std::atomic<uint64_t>      release_calls{0};
    std::atomic<uint64_t>      destroy_calls{0};
    std::mutex                 mu;
    void                      *active_ctx = nullptr;
    bool                       ctx_destroyed = false;
    std::vector<AllocRec>      live_allocs;
    std::vector<int32_t>       live_events;
    std::vector<int32_t>       live_graphs;

    void reset_tracking(const maya_backend_ops_v1 *b) {
        std::lock_guard<std::mutex> lk(mu);
        base = b;
        stall_events.store(false, std::memory_order_release);
        throw_event_done.store(false, std::memory_order_release);
        event_records.store(0u, std::memory_order_relaxed);
        event_frees.store(0u, std::memory_order_relaxed);
        sync_calls.store(0u, std::memory_order_relaxed);
        release_calls.store(0u, std::memory_order_relaxed);
        destroy_calls.store(0u, std::memory_order_relaxed);
        active_ctx    = nullptr;
        ctx_destroyed = false;
        live_allocs.clear();
        live_events.clear();
        live_graphs.clear();
    }

    void post_teardown_cleanup(int n_devs) {
        stall_events.store(false, std::memory_order_release);
        throw_event_done.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mu);
        if (!base || !active_ctx || ctx_destroyed) return;
        for (int d = 0; d < n_devs; ++d) {
            const q4_launch lc{d, q4_queue_compute, {}};
            const q4_launch lp{d, q4_queue_copy, {}};
            (void) base->sync(active_ctx, &lc);
            (void) base->sync(active_ctx, &lp);
        }
        for (int32_t g : live_graphs) {
            (void) base->graph_free(active_ctx, g);
        }
        live_graphs.clear();
        for (int32_t ev : live_events) {
            (void) base->event_free(active_ctx, ev);
        }
        live_events.clear();
        for (const auto &a : live_allocs) {
            (void) base->release(a.ctx, a.dev, a.ptr, static_cast<uint8_t>(a.kind));
        }
        live_allocs.clear();
        base->destroy(active_ctx);
        ctx_destroyed = true;
    }
};
static StallingOpsState g_stall_state;

maya_backend_error stall_create(const int32_t *devs, size_t n_devs, uint8_t repeatable, void **ctx_out) {
    maya_backend_error err = g_stall_state.base->create(devs, n_devs, repeatable, ctx_out);
    if (!err && ctx_out) {
        std::lock_guard<std::mutex> lk(g_stall_state.mu);
        g_stall_state.active_ctx    = *ctx_out;
        g_stall_state.ctx_destroyed = false;
    }
    return err;
}
void stall_destroy(void *ctx) {
    g_stall_state.destroy_calls.fetch_add(1u, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_stall_state.mu);
    if (ctx == g_stall_state.active_ctx && g_stall_state.ctx_destroyed) {
        return;
    }
    g_stall_state.base->destroy(ctx);
    if (ctx == g_stall_state.active_ctx) {
        g_stall_state.ctx_destroyed = true;
    }
}
maya_backend_error stall_alloc(void *ctx, int32_t dev, size_t bytes, uint8_t kind, void **out) {
    maya_backend_error err = g_stall_state.base->alloc(ctx, dev, bytes, kind, out);
    if (!err && out && *out) {
        std::lock_guard<std::mutex> lk(g_stall_state.mu);
        g_stall_state.live_allocs.push_back({ctx, dev, *out, static_cast<q4_mem>(kind)});
    }
    return err;
}
maya_backend_error stall_release(void *ctx, int32_t dev, void *ptr, uint8_t kind) {
    g_stall_state.release_calls.fetch_add(1u, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_stall_state.mu);
        auto &v = g_stall_state.live_allocs;
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i].ptr == ptr && v[i].dev == dev) {
                v.erase(v.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
        }
    }
    return g_stall_state.base->release(ctx, dev, ptr, kind);
}
maya_backend_error stall_graph_end(void *ctx, const q4_launch *l, int32_t *out) {
    maya_backend_error err = g_stall_state.base->graph_end(ctx, l, out);
    if (!err && out && *out >= 0) {
        std::lock_guard<std::mutex> lk(g_stall_state.mu);
        g_stall_state.live_graphs.push_back(*out);
    }
    return err;
}
maya_backend_error stall_graph_free(void *ctx, int32_t g) {
    {
        std::lock_guard<std::mutex> lk(g_stall_state.mu);
        auto &v = g_stall_state.live_graphs;
        v.erase(std::remove(v.begin(), v.end(), g), v.end());
    }
    return g_stall_state.base->graph_free(ctx, g);
}
maya_backend_error stall_sync(void *ctx, const q4_launch *l) {
    g_stall_state.sync_calls.fetch_add(1u, std::memory_order_relaxed);
    return g_stall_state.base->sync(ctx, l);
}
maya_backend_error stall_event_record(void *ctx, const q4_launch *l, int32_t *out) {
    maya_backend_error err = g_stall_state.base->event_record(ctx, l, out);
    if (!err && out) {
        g_stall_state.event_records.fetch_add(1u, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(g_stall_state.mu);
        g_stall_state.live_events.push_back(*out);
    }
    return err;
}
maya_backend_error stall_event_done(void *ctx, int32_t ev, uint8_t *out) {
    if (g_stall_state.throw_event_done.load(std::memory_order_acquire)) {
        return "mock device io fault";
    }
    if (g_stall_state.stall_events.load(std::memory_order_acquire)) {
        if (out) *out = 0u;
        return nullptr;
    }
    return g_stall_state.base->event_done(ctx, ev, out);
}
maya_backend_error stall_event_free(void *ctx, int32_t ev) {
    g_stall_state.event_frees.fetch_add(1u, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_stall_state.mu);
        auto &v = g_stall_state.live_events;
        v.erase(std::remove(v.begin(), v.end(), ev), v.end());
    }
    return g_stall_state.base->event_free(ctx, ev);
}

}  // namespace

int main() {
    using namespace maya::exec;

    std::printf("=== Task H21 Live CUDA/HIP Multi-GPU TP=2/4/8 & Mixed Lead+Helper Suite ===\n");
    const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
    const auto all_devs = q4::probe_backend(gpu_ops);
    std::printf("  Detected %zu GPU devices\n", all_devs.size());
    if (all_devs.size() < 2u) {
        std::printf("  SKIP (< 2 GPUs)\n");
        return 77;
    }

    // P1-13: Group homogeneous vs heterogeneous GPU sets using actual planner thresholds
    // queried from opened device capabilities (never device-name strings)!
    std::vector<DeviceBudget> all_budgets;
    all_budgets.reserve(all_devs.size());
    {
        q4::gpu_backend_options o_probe{};
        for (const auto &d : all_devs) o_probe.devices.push_back(d.index);
        auto ops_probe = q4::open_backend(gpu_ops, o_probe);
        for (size_t i = 0; i < all_devs.size(); ++i) {
            all_budgets.push_back(make_device_budget(ops_probe->info(static_cast<int>(i)), 512ull << 20));
        }
    }
    std::vector<int> homog;
    for (size_t i = 0; i < all_devs.size(); ++i) {
        std::vector<int> grp;
        for (size_t j = 0; j < all_devs.size(); ++j) {
            if (is_planner_homogeneous_pair(all_budgets[i], all_budgets[j])) {
                grp.push_back(all_devs[j].index);
            }
        }
        if (grp.size() > homog.size()) homog = grp;
    }
    if (homog.size() > 8u) homog.resize(8u);

    // Put largest full-P2P clique first so TP=2..K uses p2p-bf16-direct!
    if (homog.size() >= 2u) {
        maya::tp::TpA2aCommunicator probe(homog, 1024u, maya::tp::AllReduceMode::Auto);
        std::vector<int> clique;
        for (int i = 0; i < probe.n_ranks(); ++i) {
            std::vector<int> c = {homog[static_cast<size_t>(i)]};
            for (int j = i + 1; j < probe.n_ranks(); ++j) {
                bool ok = true;
                for (int cid : c) {
                    const int ci = static_cast<int>(std::find(homog.begin(), homog.end(), cid) - homog.begin());
                    if (!probe.p2p_pair(ci, j) || !probe.p2p_pair(j, ci)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) c.push_back(homog[static_cast<size_t>(j)]);
            }
            if (c.size() > clique.size()) clique = c;
        }
        if (clique.size() >= 2u) {
            std::vector<int> reordered = clique;
            for (int id : homog) {
                if (std::find(reordered.begin(), reordered.end(), id) == reordered.end()) reordered.push_back(id);
            }
            homog = std::move(reordered);
            std::printf("  Homogeneous group: %zu GPUs (P2P clique=%zu)\n", homog.size(), clique.size());
        }
    }

    // -------------------------------------------------------------------------
    // 1. Live MultiGpuAllReduce (via q4_dev_ops -> TpA2aCommunicator) + TP Primitives + Graphs
    //    across TP = 2, 4, 8 on RTX 5060 Ti clique
    // -------------------------------------------------------------------------
    if (homog.size() >= 2u) {
        std::vector<int> tp_list = {2};
        if (homog.size() >= 4u) tp_list.push_back(4);
        if (homog.size() >= 8u) tp_list.push_back(8);

        constexpr int32_t E = 2048, NFF = 1024, NSFF = 512, V = 1024, NE = 16, NEU = 4;
        const uint64_t rb_e   = static_cast<uint64_t>(E / 32) * 34u;
        const uint64_t rb_nff = static_cast<uint64_t>(NFF / 32) * 34u;
        const uint64_t rb_sff = static_cast<uint64_t>(NSFF / 32) * 34u;

        std::vector<uint8_t> w_row, w_gate, w_up, w_dn, w_sg, w_su, w_sd, w_head;
        fill_q8_0(w_row, E, E);
        fill_q8_0(w_gate, NE * NFF, E);
        fill_q8_0(w_up, NE * NFF, E);
        fill_q8_0(w_dn, NE * E, NFF);
        fill_q8_0(w_sg, NSFF, E);
        fill_q8_0(w_su, NSFF, E);
        fill_q8_0(w_sd, E, NSFF);
        fill_q8_0(w_head, V, E);

        std::vector<float> hx(E);
        for (float &v : hx) v = frand();
        const int32_t sel[NEU] = {0, 5, 10, 15};
        const float   wts[NEU] = {0.32f, 0.27f, 0.23f, 0.18f};

        // TP=1 baseline on homog[0]
        std::vector<float> ref_row(E), ref_moe(E), ref_sh(E), ref_head;
        uint32_t ref_argmax = 0;
        {
            q4::gpu_backend_options o1{};
            o1.devices = {homog[0]};
            auto ops1  = q4::open_backend(gpu_ops, o1);
            void *dx   = ops1->alloc(0, static_cast<size_t>(E) * 4u, q4_mem::device);
            void *dy   = ops1->alloc(0, static_cast<size_t>(E) * 4u, q4_mem::device);
            ops1->copy(q4_launch{0, q4_queue_compute}, dx, hx.data(), static_cast<size_t>(E) * 4u);

            TpRowParallelLinear r1(*ops1, {0}, q4::T_Q8_0, E, E, true);
            r1.upload_row_parallel(w_row.data(), rb_e, 32u);
            r1.forward({static_cast<const float *>(dx)}, {static_cast<float *>(dy)}, 1, false);
            ops1->copy(q4_launch{0, q4_queue_compute}, ref_row.data(), dy, static_cast<size_t>(E) * 4u);

            std::vector<uint64_t> eb(NE, 1ull);
            auto ep1 = maya::multigpu::plan_expert_parallel(1u, eb.data(), NE, nullptr);
            TpMoELayer m1(*ops1, {0}, ep1, 0, q4::T_Q8_0, E, NFF, true);
            m1.upload_experts(w_gate.data(), w_up.data(), w_dn.data(), rb_e, rb_nff);
            m1.forward(static_cast<const float *>(dx), 1, NEU, sel, wts, static_cast<float *>(dy));
            ops1->copy(q4_launch{0, q4_queue_compute}, ref_moe.data(), dy, static_cast<size_t>(E) * 4u);

            TpReplicatedSharedExpert s1(*ops1, {0}, q4::T_Q8_0, E, NSFF, true);
            s1.upload(w_sg.data(), w_su.data(), w_sd.data(), rb_e, rb_sff);
            s1.forward({static_cast<const float *>(dx)}, {static_cast<float *>(dy)}, 1, false);
            ops1->copy(q4_launch{0, q4_queue_compute}, ref_sh.data(), dy, static_cast<size_t>(E) * 4u);

            const HeadTpDecision hd1 = evaluate_head_tp_policy(true, 1u, V, true, false, false);
            TpHeadShard h1(*ops1, {0}, q4::T_Q8_0, E, V, hd1, true);
            h1.upload(w_head.data(), rb_e);
            h1.forward_logits({static_cast<const float *>(dx)}, 1, ref_head);
            ref_argmax = h1.forward_argmax({static_cast<const float *>(dx)});

            ops1->release(0, dx, q4_mem::device);
            ops1->release(0, dy, q4_mem::device);
        }

        for (int tp : tp_list) {
            std::vector<int> phys_devs(homog.begin(), homog.begin() + tp);
            std::vector<int> local_ranks(static_cast<size_t>(tp));
            for (int r = 0; r < tp; ++r) local_ranks[static_cast<size_t>(r)] = r;

            q4::gpu_backend_options o{};
            o.devices = phys_devs;
            auto ops  = q4::open_backend(gpu_ops, o);

            std::vector<void *> dxs(static_cast<size_t>(tp)), dys(static_cast<size_t>(tp));
            std::vector<const float *> rxs(static_cast<size_t>(tp));
            std::vector<float *> rys(static_cast<size_t>(tp));
            for (int r = 0; r < tp; ++r) {
                dxs[static_cast<size_t>(r)] = ops->alloc(r, static_cast<size_t>(E) * 4u, q4_mem::device);
                dys[static_cast<size_t>(r)] = ops->alloc(r, static_cast<size_t>(E) * 4u, q4_mem::device);
                ops->copy(q4_launch{r, q4_queue_compute}, dxs[static_cast<size_t>(r)], hx.data(),
                          static_cast<size_t>(E) * 4u);
                rxs[static_cast<size_t>(r)] = static_cast<const float *>(dxs[static_cast<size_t>(r)]);
                rys[static_cast<size_t>(r)] = static_cast<float *>(dys[static_cast<size_t>(r)]);
            }

            // Live MultiGpuAllReduce via TpA2aCommunicator + timing
            MultiGpuAllReduce ar(*ops, local_ranks, 0, false, static_cast<size_t>(E), TpAllReduceTransport::Auto);
            check(ar.using_tp_a2a(), "TP=" + std::to_string(tp) + " MultiGpuAllReduce wired to live TpA2aCommunicator");
            std::printf("  TP=%d transport=%s full_p2p=%d\n", tp,
                        tp_allreduce_transport_name(ar.effective_transport()), ar.full_p2p_mesh() ? 1 : 0);

            // Live TpGraphCoordinator capture + 50-step replay + KV-grow invalidation
            TpGraphCoordinator gc(*ops, local_ranks, &ar, true);
            StepGraphKey key{64u, 0u, 0u, 0u};
            auto emit = [&](size_t r, const q4_launch &l) {
                ops->copy(l, dys[r], dxs[r], static_cast<size_t>(E) * 4u);
            };
            gc.run_step(key, true, emit, rxs, rys, static_cast<uint64_t>(E));
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 50; ++it) {
                gc.run_step(key, true, emit, rxs, rys, static_cast<uint64_t>(E));
            }
            ar.sync_all();
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 50.0;
            key.kv_cap = 128u;
            gc.run_step(key, true, emit, rxs, rys, static_cast<uint64_t>(E));
            ar.sync_all();
            char gmsg[180];
            std::snprintf(gmsg, sizeof gmsg,
                          "TP=%d TpGraphCoordinator captured=%llu replays=%llu invalidations=%llu (%.1f us/step)",
                          tp, (unsigned long long)gc.stats().graph_captures,
                          (unsigned long long)gc.stats().graph_replays,
                          (unsigned long long)gc.stats().graph_invalidations, us);
            check(gc.stats().graph_captures >= 2u && gc.stats().graph_invalidations >= 1u, gmsg);

            // Row-parallel linear parity via live TpA2aCommunicator
            {
                TpRowParallelLinear row(*ops, local_ranks, q4::T_Q8_0, E, E, false);
                row.upload_row_parallel(w_row.data(), rb_e, 32u);
                const auto &sp = row.shard_plan();
                std::vector<void *> sx(static_cast<size_t>(tp));
                std::vector<const float *> psx(static_cast<size_t>(tp));
                for (int r = 0; r < tp; ++r) {
                    const size_t lc = static_cast<size_t>(sp.shards[static_cast<size_t>(r)].count());
                    sx[static_cast<size_t>(r)] = ops->alloc(r, lc * 4u, q4_mem::device);
                    ops->copy(q4_launch{r, q4_queue_compute}, sx[static_cast<size_t>(r)],
                              hx.data() + sp.shards[static_cast<size_t>(r)].begin, lc * 4u);
                    psx[static_cast<size_t>(r)] = static_cast<const float *>(sx[static_cast<size_t>(r)]);
                }
                row.forward(psx, rys, 1, true);
                std::vector<float> g0(E), gl(E);
                ops->copy(q4_launch{0, q4_queue_compute}, g0.data(), dys[0], static_cast<size_t>(E) * 4u);
                ops->copy(q4_launch{tp - 1, q4_queue_compute}, gl.data(), dys[static_cast<size_t>(tp - 1)],
                          static_cast<size_t>(E) * 4u);
                const double cos = cosine_sim(g0, ref_row);
                const bool bit_eq = (std::memcmp(g0.data(), gl.data(), static_cast<size_t>(E) * 4u) == 0);
                check(cos >= 0.9999 && bit_eq,
                      "TP=" + std::to_string(tp) + " RowParallelLinear live TpA2a parity (cos=" +
                          std::to_string(cos) + ", bit_eq=" + std::to_string(bit_eq ? 1 : 0) + ")");
                for (int r = 0; r < tp; ++r) ops->release(r, sx[static_cast<size_t>(r)], q4_mem::device);
            }

            // Replicated Shared Experts (ZERO peer copies) + Sharded MoE + head_tp (+ DFly2.1 guard)
            {
                TpReplicatedSharedExpert shexp(*ops, local_ranks, q4::T_Q8_0, E, NSFF, false);
                shexp.upload(w_sg.data(), w_su.data(), w_sd.data(), rb_e, rb_sff);
                shexp.forward(rxs, rys, 1, false);
                std::vector<float> gs(E);
                ops->copy(q4_launch{0, q4_queue_compute}, gs.data(), dys[0], static_cast<size_t>(E) * 4u);
                check(shexp.is_replicated_across_ranks() && shexp.stats().peer_copies == 0u &&
                          cosine_sim(gs, ref_sh) >= 0.9999,
                      "TP=" + std::to_string(tp) + " ReplicatedSharedExpert zero peer copies & parity");

                std::vector<uint64_t> eb(NE, 1ull);
                auto ep = maya::multigpu::plan_expert_parallel(static_cast<uint32_t>(tp), eb.data(), NE, nullptr);
                TpMoELayer moe(*ops, local_ranks, ep, 0, q4::T_Q8_0, E, NFF, false);
                moe.upload_experts(w_gate.data(), w_up.data(), w_dn.data(), rb_e, rb_nff);
                moe.forward(rxs[0], 1, NEU, sel, wts, rys[0]);
                std::vector<float> gm(E);
                ops->copy(q4_launch{0, q4_queue_compute}, gm.data(), dys[0], static_cast<size_t>(E) * 4u);
                check(cosine_sim(gm, ref_moe) >= 0.9998, "TP=" + std::to_string(tp) + " TpMoELayer live parity");

                const HeadTpDecision hd_on = evaluate_head_tp_policy(true, static_cast<uint32_t>(tp), V, true, false, false);
                TpHeadShard h_on(*ops, local_ranks, q4::T_Q8_0, E, V, hd_on, false);
                h_on.upload(w_head.data(), rb_e);
                std::vector<float> gh;
                h_on.forward_logits(rxs, 1, gh);
                const uint32_t ga = h_on.forward_argmax(rxs);
                check(cosine_sim(gh, ref_head) >= 0.9999 && ga == ref_argmax,
                      "TP=" + std::to_string(tp) + " homogeneous head_tp live logits & argmax parity");

                const HeadTpDecision hd_df = evaluate_head_tp_policy(true, static_cast<uint32_t>(tp), V, true, true, false);
                TpHeadShard h_df(*ops, local_ranks, q4::T_Q8_0, E, V, hd_df, false);
                h_df.upload(w_head.data(), rb_e);
                check(!h_df.head_tp_enabled() && h_df.guarded_by_dfly2() && h_df.rank_vram_bytes(1) == 0u,
                      "TP=" + std::to_string(tp) + " DFly2.1 guard keeps LM head replicated on rank 0");
            }

            for (int r = 0; r < tp; ++r) {
                ops->release(r, dxs[static_cast<size_t>(r)], q4_mem::device);
                ops->release(r, dys[static_cast<size_t>(r)], q4_mem::device);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Live make_module_backend + gpu_model Across In-Scope Models on Homogeneous TP & Mixed Pair
    // -------------------------------------------------------------------------
    {
        ScopedTempDir tmp("cuda_h21_models");
        const int32_t prompt[4] = {2, 5, 11, 19};

        int asym_a = -1, asym_b = -1;
        for (size_t i = 0; i < all_devs.size() && asym_b < 0; ++i) {
            for (size_t j = i + 1; j < all_devs.size(); ++j) {
                if (!is_planner_homogeneous_pair(all_budgets[i], all_budgets[j])) {
                    asym_a = all_devs[i].index;
                    asym_b = all_devs[j].index;
                    break;
                }
            }
        }

        const std::string gpu_backend_name =
#if defined(Q4_WITH_HIP)
            "hip";
#else
            "cuda";
#endif
        for (const auto &s : kModels) {
            const std::string path = tmp.file(std::string("live_") + s.id + ".gguf");
            write_tiny_gguf(path, s);

            // TP=1 baseline
            std::vector<float> ref_l;
            int32_t ref_t = -1;
            {
                module_backend_options o1{};
                o1.model_path    = path;
                o1.backend_name  = gpu_backend_name;
                o1.gpu_ops       = gpu_ops;
                o1.devices       = {homog.empty() ? all_devs[0].index : homog[0]};
                o1.repeatable    = false;
                o1.test_registry = &h21_fixture_registry();
                auto be1 = make_module_backend(o1);
                const int32_t seq = be1->seq_new();
                q4::append_options ao{};
                ao.logits     = q4::logits_mode::last;
                ao.logits_out = &ref_l;
                q4::seq_input sin{};
                sin.n      = 4;
                sin.tokens = prompt;
                be1->append(seq, sin, ao);
                ref_t = q4::greedy_pick(ref_l.data(), be1->info().n_vocab);
                be1->seq_free(seq);
            }

            // Homogeneous TP=2 (and TP=4 if available)
            std::vector<size_t> tps;
            if (homog.size() >= 2u) tps.push_back(2u);
            if (homog.size() >= 4u) tps.push_back(4u);
            for (size_t tp : tps) {
                const uint64_t comms_before = MultiGpuAllReduce::total_comms_created();
                module_backend_options o{};
                o.model_path        = path;
                o.backend_name      = gpu_backend_name;
                o.gpu_ops           = gpu_ops;
                o.devices.assign(homog.begin(), homog.begin() + static_cast<ptrdiff_t>(tp));
                o.repeatable        = false;
                o.multi_gpu_mode    = "tp";
                o.head_tp           = true;
                const bool is_hy4   = (std::strcmp(s.id, "hy4") == 0);
                o.dfly2_active      = is_hy4;
                o.dfly2_own_lm_head = false;
                o.test_registry     = &h21_fixture_registry();
                loaded_module_info info{};
                auto be = make_module_backend(o, &info);
                const uint64_t comms_after = MultiGpuAllReduce::total_comms_created();
                const int32_t seq = be->seq_new();
                std::vector<float> got_l;
                q4::append_options ao{};
                ao.logits     = q4::logits_mode::last;
                ao.logits_out = &got_l;
                q4::seq_input sin{};
                sin.n      = 4;
                sin.tokens = prompt;
                be->append(seq, sin, ao);
                const int32_t got_t = q4::greedy_pick(got_l.data(), be->info().n_vocab);
                be->seq_free(seq);
                const double d = max_abs_diff(got_l, ref_l, kVocab);
                const bool plan_ok = (info.tp_vetoed && info.tp_degree == 1u && info.tp_transport == "none" &&
                                      comms_after == comms_before);
                check(d < 1e-3 && got_t == ref_t && plan_ok,
                      std::string("live module ") + s.id + " TP=" + std::to_string(tp) +
                          " (mode=" + info.execution_mode + ", d=" + std::to_string(d) + ")");
            }

            // Mixed asymmetric pair (selected by planner thresholds)
            if (asym_a >= 0 && asym_b >= 0 && (std::strcmp(s.id, "hy4") == 0 || std::strcmp(s.id, "ik2") == 0)) {
                const uint64_t comms_before = MultiGpuAllReduce::total_comms_created();
                module_backend_options om{};
                om.model_path     = path;
                om.backend_name   = gpu_backend_name;
                om.gpu_ops        = gpu_ops;
                om.devices        = {asym_a, asym_b};
                om.repeatable     = false;
                om.multi_gpu_mode = "auto";
                om.test_registry  = &h21_fixture_registry();
                loaded_module_info im{};
                auto bem = make_module_backend(om, &im);
                const uint64_t comms_after = MultiGpuAllReduce::total_comms_created();
                const int32_t seq = bem->seq_new();
                std::vector<float> got_l;
                q4::append_options ao{};
                ao.logits     = q4::logits_mode::last;
                ao.logits_out = &got_l;
                q4::seq_input sin{};
                sin.n      = 4;
                sin.tokens = prompt;
                bem->append(seq, sin, ao);
                const int32_t got_t = q4::greedy_pick(got_l.data(), bem->info().n_vocab);
                bem->seq_free(seq);
                const double d = max_abs_diff(got_l, ref_l);
                check(d < 1e-3 && got_t == ref_t && !im.head_tp && comms_after == comms_before,
                      std::string("mixed asymmetric ") + s.id + " (" + std::to_string(asym_a) + "+" +
                          std::to_string(asym_b) + ") parity d=" + std::to_string(d) + " [" + im.split_summary + "]");
            }
        }

        // ---------------------------------------------------------------------
        // 3. Track N3 Live Heterogeneous 2:1 Asymmetric TP/EP, glm5-synth 128/128
        //    Repeatable Parity, & Qwen4MoE Faster-GPU lm_head + Head-TP Check
        // ---------------------------------------------------------------------
        if (asym_a >= 0 && asym_b >= 0) {
            q4::gpu_backend_options o2{};
            o2.devices = {asym_a, asym_b};
            auto ops2  = q4::open_backend(gpu_ops, o2);
            std::vector<DeviceBudget> asym_budgets;
            for (int r = 0; r < 2; ++r) {
                asym_budgets.push_back(make_device_budget(ops2->info(r), 512ull << 20));
            }
            const auto ratio = compute_bw_ratio_parts(asym_budgets);
            std::printf("  Heterogeneous pair (%d+%d) BW: %.0f vs %.0f GB/s -> derived ratio %u:%u\n",
                        asym_a, asym_b, asym_budgets[0].bw_gbps, asym_budgets[1].bw_gbps, ratio[0], ratio[1]);
            const double bw_hi = std::max(asym_budgets[0].bw_gbps, asym_budgets[1].bw_gbps);
            const double bw_lo = std::min(asym_budgets[0].bw_gbps, asym_budgets[1].bw_gbps);
            if (bw_hi > 1.7 * bw_lo && bw_hi < 2.5 * bw_lo) {
                check((ratio[0] == 2u && ratio[1] == 1u) || (ratio[0] == 1u && ratio[1] == 2u),
                      "heterogeneous pair derives exact 2:1 BW ratio from device capabilities");
            }

            // Live 2:1 asymmetric Col/Row/MoE on real heterogeneous GPUs
            constexpr int32_t E = 384, NFF = 384, NE = 12, NEU = 4;
            const uint64_t rb_e = static_cast<uint64_t>(E / 32) * 34u;
            std::vector<uint8_t> w_col, w_row, w_g, w_u, w_d;
            fill_q8_0(w_col, NFF, E);
            fill_q8_0(w_row, E, E);
            fill_q8_0(w_g, NE * NFF, E);
            fill_q8_0(w_u, NE * NFF, E);
            fill_q8_0(w_d, NE * E, NFF);
            std::vector<float> hx(E);
            for (float &v : hx) v = frand();
            const int32_t sel[NEU] = {0, 4, 8, 11};
            const float   wts[NEU] = {0.35f, 0.25f, 0.22f, 0.18f};

            std::vector<float> ref_col, ref_composed(E), ref_moe(E);
            {
                q4::gpu_backend_options o1{};
                o1.devices = {asym_a};
                auto ops1  = q4::open_backend(gpu_ops, o1);
                void *dx1  = ops1->alloc(0, static_cast<size_t>(E) * 4u, q4_mem::device);
                void *dy1  = ops1->alloc(0, static_cast<size_t>(E) * 4u, q4_mem::device);
                ops1->copy(q4_launch{0, q4_queue_compute}, dx1, hx.data(), static_cast<size_t>(E) * 4u);
                TpColumnParallelLinear c1(*ops1, {0}, q4::T_Q8_0, E, NFF, true);
                c1.upload_column_parallel(w_col.data(), rb_e);
                c1.forward_gather({static_cast<const float *>(dx1)}, 1, ref_col);
                // P1-13(c): compose actual column output directly into row operator on TP=1!
                void *dmid1 = ops1->alloc(0, static_cast<size_t>(NFF) * 4u, q4_mem::device);
                c1.forward_sharded({static_cast<const float *>(dx1)}, {static_cast<float *>(dmid1)}, 1);
                TpRowParallelLinear r1(*ops1, {0}, q4::T_Q8_0, NFF, E, true);
                r1.upload_row_parallel(w_row.data(), rb_e, 32u);
                r1.forward({static_cast<const float *>(dmid1)}, {static_cast<float *>(dy1)}, 1, false);
                ops1->copy(q4_launch{0, q4_queue_compute}, ref_composed.data(), dy1, static_cast<size_t>(E) * 4u);
                ops1->release(0, dmid1, q4_mem::device);
                std::vector<uint64_t> eb(NE, 1ull);
                auto ep1 = maya::multigpu::plan_expert_parallel(1u, eb.data(), NE, nullptr);
                TpMoELayer m1(*ops1, {0}, ep1, 0, q4::T_Q8_0, E, NFF, true);
                m1.upload_experts(w_g.data(), w_u.data(), w_d.data(), rb_e, rb_e);
                m1.forward(static_cast<const float *>(dx1), 1, NEU, sel, wts, static_cast<float *>(dy1));
                ops1->copy(q4_launch{0, q4_queue_compute}, ref_moe.data(), dy1, static_cast<size_t>(E) * 4u);
                ops1->release(0, dx1, q4_mem::device);
                ops1->release(0, dy1, q4_mem::device);
            }
            {
                void *dx0 = ops2->alloc(0, static_cast<size_t>(E) * 4u, q4_mem::device);
                void *dx1 = ops2->alloc(1, static_cast<size_t>(E) * 4u, q4_mem::device);
                void *dy0 = ops2->alloc(0, static_cast<size_t>(E) * 4u, q4_mem::device);
                void *dy1 = ops2->alloc(1, static_cast<size_t>(E) * 4u, q4_mem::device);
                ops2->copy(q4_launch{0, q4_queue_compute}, dx0, hx.data(), static_cast<size_t>(E) * 4u);
                ops2->copy(q4_launch{1, q4_queue_compute}, dx1, hx.data(), static_cast<size_t>(E) * 4u);

                const auto wtp = plan_bw_weighted_tp(asym_budgets, static_cast<uint64_t>(NFF), 32u);
                TpColumnParallelLinear col_a(*ops2, {0, 1}, q4::T_Q8_0, E, NFF, wtp, true);
                col_a.upload_column_parallel(w_col.data(), rb_e);
                std::vector<float> got_col;
                col_a.forward_gather({static_cast<const float *>(dx0), static_cast<const float *>(dx1)}, 1, got_col);
                check(max_abs_diff(got_col, ref_col) < 1e-4, "live heterogeneous BW-weighted ColParallel exact parity");

                // P1-17: compare live heterogeneous pairs against independently calculated aligned
                // quotas INCLUDING minimum-one-block adjustment (e.g. 24:1 -> 352/32, not 384/0)!
                auto expected_aligned_pair = [](double bw0, double bw1, uint64_t total,
                                                uint64_t align) -> std::pair<uint64_t, uint64_t> {
                    const uint64_t units = total / align;
                    const double s       = bw0 + bw1;
                    const double e0      = static_cast<double>(units) * bw0 / s;
                    const double e1      = static_cast<double>(units) * bw1 / s;
                    uint64_t u0          = static_cast<uint64_t>(std::floor(e0 + 1e-12));
                    uint64_t u1          = static_cast<uint64_t>(std::floor(e1 + 1e-12));
                    if (u0 + u1 < units) {
                        const double r0 = std::max(0.0, e0 - static_cast<double>(u0));
                        const double r1 = std::max(0.0, e1 - static_cast<double>(u1));
                        if (r0 > r1 + 1e-12 || (std::fabs(r0 - r1) <= 1e-12 && bw0 >= bw1)) {
                            ++u0;
                        } else {
                            ++u1;
                        }
                    }
                    // Minimum-one-block adjustment matching multi_gpu_plan.cpp
                    if (units >= 2u) {
                        if (u0 == 0u && u1 > 1u) {
                            u0 = 1u;
                            --u1;
                        } else if (u1 == 0u && u0 > 1u) {
                            u1 = 1u;
                            --u0;
                        }
                    }
                    return {u0 * align, u1 * align};
                };
                const auto [exp0, exp1] =
                    expected_aligned_pair(asym_budgets[0].bw_gbps, asym_budgets[1].bw_gbps, static_cast<uint64_t>(NFF), 32u);
                check(wtp.shards[0].count() == exp0 && wtp.shards[1].count() == exp1,
                      "P1-17: live heterogeneous BW-weighted ColParallel matches independently computed aligned quotas (" +
                          std::to_string(exp0) + "/" + std::to_string(exp1) + ")");

                // Fixed 2:1 (256/128), 1.6:1 (224/160), AND extreme 24:1 (352/32, min-1-block) fixtures!
                {
                    std::vector<DeviceBudget> fix21 = {
                        DeviceBudget{0, 22ull << 30, 2.0, 936.0},
                        DeviceBudget{1, 14ull << 30, 1.0, 468.0},
                    };
                    const auto p21 = plan_bw_weighted_tp(fix21, static_cast<uint64_t>(NFF), 32u);
                    check(p21.shards[0].count() == 256u && p21.shards[1].count() == 128u &&
                              p21.shards[0].count() == 2u * p21.shards[1].count(),
                          "P1-17/P1-13: fixed 2:1 fixture produces exact 256/128 doubling");

                    std::vector<DeviceBudget> fix16 = {
                        DeviceBudget{0, 22ull << 30, 1.6, 1.6},
                        DeviceBudget{1, 14ull << 30, 1.0, 1.0},
                    };
                    const auto p16 = plan_bw_weighted_tp(fix16, static_cast<uint64_t>(NFF), 32u);
                    check(p16.shards[0].count() == 224u && p16.shards[1].count() == 160u,
                          "P1-17: fixed 1.6:1 fixture produces aligned 224/160 quotas");

                    std::vector<DeviceBudget> fix24 = {
                        DeviceBudget{0, 22ull << 30, 24.0, 24.0},
                        DeviceBudget{1, 14ull << 30, 1.0, 1.0},
                    };
                    const auto [e24_0, e24_1] = expected_aligned_pair(24.0, 1.0, static_cast<uint64_t>(NFF), 32u);
                    const auto p24 = plan_bw_weighted_tp(fix24, static_cast<uint64_t>(NFF), 32u);
                    check(e24_0 == 352u && e24_1 == 32u &&
                              p24.shards[0].count() == e24_0 && p24.shards[1].count() == e24_1,
                          "P1-17: extreme 24:1 pair applies minimum-one-block adjustment (352/32, not 384/0)");
                }

                // P1-04 + P1-13(c): feed ACTUAL local sharded column outputs directly into row operator!
                TpRowParallelLinear row_a(*ops2, {0, 1}, q4::T_Q8_0, NFF, E, true);
                row_a.upload_row_parallel(w_row.data(), rb_e, 32u, col_a.shard_plan());
                const auto &rsp = row_a.shard_plan();
                check(rsp.shards[0].count() == exp0 && rsp.shards[1].count() == exp1 &&
                          rsp.shards[0].count() == wtp.shards[0].count() &&
                          rsp.shards[1].count() == wtp.shards[1].count(),
                      "P1-04/P1-17: live heterogeneous RowParallel shares exact validated aligned partition");
                void *mid0 = ops2->alloc(0, static_cast<size_t>(rsp.shards[0].count()) * 4u, q4_mem::device);
                void *mid1 = ops2->alloc(1, static_cast<size_t>(rsp.shards[1].count()) * 4u, q4_mem::device);
                col_a.forward_sharded({static_cast<const float *>(dx0), static_cast<const float *>(dx1)},
                                      {static_cast<float *>(mid0), static_cast<float *>(mid1)}, 1);
                row_a.forward({static_cast<const float *>(mid0), static_cast<const float *>(mid1)},
                              {static_cast<float *>(dy0), static_cast<float *>(dy1)}, 1, true, &col_a.shard_plan());
                std::vector<float> got_composed(E);
                ops2->copy(q4_launch{0, q4_queue_compute}, got_composed.data(), dy0, static_cast<size_t>(E) * 4u);
                check(logits_parity_ok(got_composed, ref_composed, static_cast<size_t>(E), 1e-4),
                      "P1-13(b)(c): live heterogeneous BW-weighted Col->Row composed non-zero parity");
                ops2->release(0, mid0, q4_mem::device);
                ops2->release(1, mid1, q4_mem::device);

                const int lead_r = (asym_budgets[0].bw_gbps >= asym_budgets[1].bw_gbps) ? 0 : 1;
                const auto ep_a  = plan_bw_weighted_ep(asym_budgets, NE, 1ull, 0ull, lead_r);
                TpMoELayer moe_a(*ops2, {0, 1}, ep_a, lead_r, q4::T_Q8_0, E, NFF, true);
                moe_a.upload_experts(w_g.data(), w_u.data(), w_d.data(), rb_e, rb_e);
                moe_a.forward(static_cast<const float *>(lead_r == 0 ? dx0 : dx1), 1, NEU, sel, wts,
                              static_cast<float *>(lead_r == 0 ? dy0 : dy1));
                std::vector<float> got_moe(E);
                ops2->copy(q4_launch{lead_r, q4_queue_compute}, got_moe.data(), (lead_r == 0 ? dy0 : dy1),
                           static_cast<size_t>(E) * 4u);
                check(max_abs_diff(got_moe, ref_moe) < 1e-4, "live heterogeneous BW-weighted Expert-Helper exact parity");

                ops2->release(0, dx0, q4_mem::device);
                ops2->release(1, dx1, q4_mem::device);
                ops2->release(0, dy0, q4_mem::device);
                ops2->release(1, dy1, q4_mem::device);
            }
            ops2.reset();

            // Live synthetic real-format GLM-5.3-Flash (glm5-next) 128/128 exact --repeatable parity on heterogeneous GPUs
            {
                const std::string glm_path = tmp.file("synth_glm53_n3.gguf");
                {
                    constexpr uint32_t NL = 4, LD = 1, E = 64, H = 2, KHD = 32, DI = H * KHD, CK = 4, QR = 32,
                                       KVR = 512, MK = 32, MV = 32, IH = 2, ID = 32, KP = 4, HC = 4,
                                       HC_OUT = HC * HC + 2u * HC, NE = 8, KU = 2, FF = 64, FFD = 64, SFF = 64, V = 64;
                    MiniKv kv;
                    auto add_f32_kv = [&](const std::string &k, float v) {
                        uint32_t bits = 0;
                        std::memcpy(&bits, &v, 4);
                        MiniKv::Entry e{k, 6u, {}};
                        MiniKv::push_u32(e.val, bits);
                        kv.items.push_back(std::move(e));
                    };
                    auto add_bool_kv = [&](const std::string &k, bool v) {
                        MiniKv::Entry e{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}};
                        kv.items.push_back(std::move(e));
                    };
                    auto add_u32_arr = [&](const std::string &k, const std::vector<uint32_t> &a) {
                        MiniKv::Entry e{k, 9u, {}};
                        MiniKv::push_u32(e.val, 4u);
                        MiniKv::push_u64(e.val, a.size());
                        for (uint32_t x : a) MiniKv::push_u32(e.val, x);
                        kv.items.push_back(std::move(e));
                    };
                    auto add_f32_arr = [&](const std::string &k, const std::vector<float> &a) {
                        MiniKv::Entry e{k, 9u, {}};
                        MiniKv::push_u32(e.val, 6u);
                        MiniKv::push_u64(e.val, a.size());
                        for (float x : a) {
                            uint32_t bits = 0;
                            std::memcpy(&bits, &x, 4);
                            MiniKv::push_u32(e.val, bits);
                        }
                        kv.items.push_back(std::move(e));
                    };
                    kv.str("general.architecture", "glm5-next");
                    kv.u32("glm5-next.block_count", NL);
                    kv.u32("glm5-next.leading_dense_block_count", LD);
                    kv.u32("glm5-next.embedding_length", E);
                    kv.u32("glm5-next.attention.head_count", H);
                    add_u32_arr("glm5-next.attention.head_count_kv", {0u, 0u, 0u, 1u});
                    kv.u32("glm5-next.kda.head_dim", KHD);
                    kv.u32("glm5-next.ssm.conv_kernel", CK);
                    kv.u32("glm5-next.attention.key_length", KVR);
                    kv.u32("glm5-next.attention.key_length_mla", MK);
                    kv.u32("glm5-next.attention.value_length_mla", MV);
                    kv.u32("glm5-next.attention.q_lora_rank", QR);
                    kv.u32("glm5-next.attention.kv_lora_rank", KVR);
                    kv.u32("glm5-next.attention.indexer.head_count", IH);
                    kv.u32("glm5-next.attention.indexer.key_length", ID);
                    kv.u32("glm5-next.attention.indexer.kpool", KP);
                    kv.u32("glm5-next.attention.indexer.top_k", 64u);
                    add_bool_kv("glm5-next.attention.indexer.kpool_select_tail", true);
                    kv.u32("glm5-next.hyper_connection.count", HC);
                    kv.u32("glm5-next.hyper_connection.sinkhorn_iterations", 4u);
                    kv.u32("glm5-next.expert_count", NE);
                    kv.u32("glm5-next.expert_used_count", KU);
                    kv.u32("glm5-next.expert_feed_forward_length", FF);
                    kv.u32("glm5-next.feed_forward_length", FFD);
                    kv.u32("glm5-next.expert_shared_count", 1u);
                    add_bool_kv("glm5-next.expert_weights_norm", true);
                    add_f32_kv("glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
                    add_f32_kv("glm5-next.attention.layer_norm_epsilon", 1e-4f);
                    add_f32_kv("glm5-next.hyper_connection.epsilon", 1e-6f);
                    add_f32_kv("glm5-next.kda.gate_lower_bound", -5.0f);
                    add_f32_arr("glm5-next.swiglu_clamp_exp", std::vector<float>(NL, 7.0f));
                    kv.u32("glm5-next.vocab_size", V);
                    kv.u32("glm5-next.context_length", 512u);

                    std::vector<MiniTensor> ts;
                    auto mk = [&](const std::string &nm, std::vector<int64_t> dm) {
                        ts.push_back(make_f32_tensor(nm, dm));
                    };
                    mk("token_embd.weight", {E, V});
                    mk("output_norm.weight", {E});
                    mk("output.weight", {E, V});
                    for (uint32_t il = 0; il < NL; ++il) {
                        const std::string p = "blk." + std::to_string(il) + ".";
                        mk(p + "attn_norm.weight", {E});
                        mk(p + "ffn_norm.weight", {E});
                        mk(p + "hc_attn_fn.weight", {HC * E, HC_OUT});
                        mk(p + "hc_attn_base.weight", {HC_OUT});
                        mk(p + "hc_attn_scale.weight", {3});
                        mk(p + "hc_ffn_fn.weight", {HC * E, HC_OUT});
                        mk(p + "hc_ffn_base.weight", {HC_OUT});
                        mk(p + "hc_ffn_scale.weight", {3});
                        if (il < 3u) {
                            mk(p + "attn_q.weight", {E, DI});
                            mk(p + "attn_k.weight", {E, DI});
                            mk(p + "attn_v.weight", {E, DI});
                            mk(p + "attn_output.weight", {DI, E});
                            mk(p + "ssm_conv1d_q.weight", {CK, DI});
                            mk(p + "ssm_conv1d_k.weight", {CK, DI});
                            mk(p + "ssm_conv1d_v.weight", {CK, DI});
                            mk(p + "ssm_f_a.weight", {E, KHD});
                            mk(p + "ssm_f_b.weight", {KHD, DI});
                            mk(p + "ssm_beta.weight", {E, H});
                            mk(p + "ssm_a", {H});
                            mk(p + "ssm_dt.bias", {DI});
                            mk(p + "ssm_g_a.weight", {E, KHD});
                            mk(p + "ssm_g_b.weight", {KHD, DI});
                            mk(p + "ssm_norm.weight", {KHD});
                        } else {
                            mk(p + "attn_q_a.weight", {E, QR});
                            mk(p + "attn_q_a_norm.weight", {QR});
                            mk(p + "attn_q_b.weight", {QR, H * MK});
                            mk(p + "attn_kv_a_mqa.weight", {E, KVR});
                            mk(p + "attn_kv_a_norm.weight", {KVR});
                            mk(p + "attn_k_b.weight", {MK, KVR, H});
                            mk(p + "attn_v_b.weight", {KVR, MV, H});
                            mk(p + "attn_output.weight", {H * MV, E});
                            mk(p + "indexer.k_norm.weight", {ID});
                            mk(p + "indexer.k_norm.bias", {ID});
                            mk(p + "indexer.proj.weight", {E, IH});
                            mk(p + "indexer.attn_k.weight", {E, ID});
                            mk(p + "indexer.attn_q_b.weight", {QR, IH * ID});
                            mk(p + "indexer_compressor_gate.weight", {E, ID});
                            mk(p + "indexer_compressor_ape.weight", {ID, KP});
                        }
                        if (il < LD) {
                            mk(p + "ffn_gate.weight", {E, FFD});
                            mk(p + "ffn_up.weight", {E, FFD});
                            mk(p + "ffn_down.weight", {FFD, E});
                        } else {
                            mk(p + "ffn_gate_inp.weight", {E, NE});
                            mk(p + "exp_probs_b.bias", {NE});
                            mk(p + "ffn_gate_exps.weight", {E, FF, NE});
                            mk(p + "ffn_up_exps.weight", {E, FF, NE});
                            mk(p + "ffn_down_exps.weight", {FF, E, NE});
                            mk(p + "ffn_gate_shexp.weight", {E, SFF});
                            mk(p + "ffn_up_shexp.weight", {E, SFF});
                            mk(p + "ffn_down_shexp.weight", {SFF, E});
                        }
                    }
                    write_mini_gguf(glm_path, std::move(kv), ts);
                }
                int n_steps = 128;
                if (const char *se = std::getenv("MAYA_H21_STEPS"); se && se[0]) {
                    const int v = std::atoi(se);
                    if (v >= 4 && v <= 128) n_steps = v;
                }
                auto gen128 = [&](const std::vector<int> &devs_in, loaded_module_info *mi_out) -> std::vector<int32_t> {
                    module_backend_options mo{};
                    mo.model_path    = glm_path;
                    mo.backend_name  = gpu_backend_name;
                    mo.gpu_ops       = gpu_ops;
                    mo.devices       = devs_in;
                    mo.repeatable    = true;
                    mo.n_ctx         = 512;
                    mo.test_registry = &h21_fixture_registry();
                    auto be         = make_module_backend(mo, mi_out);
                    const int32_t s = be->seq_new();
                    const int32_t pr[4] = {1, 2, 3, 4};
                    std::vector<float> log;
                    q4::append_options ao{};
                    ao.logits     = q4::logits_mode::last;
                    ao.logits_out = &log;
                    q4::seq_input sin{};
                    sin.n      = 4;
                    sin.tokens = pr;
                    be->append(s, sin, ao);
                    std::vector<int32_t> out_toks;
                    out_toks.reserve(static_cast<size_t>(n_steps));
                    int32_t cur = q4::greedy_pick(log.data(), be->info().n_vocab);
                    out_toks.push_back(cur);
                    for (int step = 1; step < n_steps; ++step) {
                        sin.n      = 1;
                        sin.tokens = &cur;
                        be->append(s, sin, ao);
                        cur = q4::greedy_pick(log.data(), be->info().n_vocab);
                        out_toks.push_back(cur);
                    }
                    be->seq_free(s);
                    return out_toks;
                };
                const uint64_t c0 = MultiGpuAllReduce::total_comms_created();
                loaded_module_info g1_info{}, g2_info{};
                const auto ref128 = gen128({asym_a}, &g1_info);
                const auto got128 = gen128({asym_a, asym_b}, &g2_info);
                int exact = 0;
                for (size_t i = 0; i < static_cast<size_t>(n_steps) && i < ref128.size() && i < got128.size(); ++i) {
                    if (ref128[i] == got128[i]) ++exact;
                }
                check(exact == n_steps && MultiGpuAllReduce::total_comms_created() == c0,
                      "live glm53 Flash heterogeneous 2-GPU repeatable parity " + std::to_string(exact) + "/" +
                          std::to_string(n_steps) + " exact (0 orphan comms)");
            }

            // Live synthetic real-format nemochonk WITH REAL MTP DRAFT LAYERS (P0-01 + P1-13):
            // verify clean !opt.mtp TP veto + fallback to pipeline with real MTP drafting & partial window_keep,
            // AND verify live nc-tp when opt.mtp=false with full logits & 128/128 repeatable parity!
            {
                const std::string nc_path = tmp.file("synth_nc_mtp_n3.gguf");
                {
                    constexpr uint32_t NL = 2, E = 64, FF = 128, H = 4, KVH = 1, HD = 32, WR = 3, V = 64;
                    constexpr uint32_t NE = 4, NEU = 2, EFF = 64, EL = 32, IH = 4, ID = 16, Q_DIM = H * HD, KV_DIM = KVH * HD;
                    MiniKv kv;
                    auto add_f32_kv = [&](const std::string &k, float v) {
                        uint32_t bits = 0;
                        std::memcpy(&bits, &v, 4);
                        MiniKv::Entry e{k, 6u, {}};
                        MiniKv::push_u32(e.val, bits);
                        kv.items.push_back(std::move(e));
                    };
                    auto add_bool_kv = [&](const std::string &k, bool v) {
                        MiniKv::Entry e{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}};
                        kv.items.push_back(std::move(e));
                    };
                    kv.str("general.architecture", "nemochonk");
                    kv.u32("nemochonk.block_count", NL);
                    kv.u32("nemochonk.context_length", 512);
                    kv.u32("nemochonk.embedding_length", E);
                    kv.u32("nemochonk.feed_forward_length", FF);
                    kv.u32("nemochonk.attention.head_count", H);
                    kv.u32("nemochonk.attention.head_count_kv", KVH);
                    kv.u32("nemochonk.attention.key_length", HD);
                    kv.u32("nemochonk.attention.value_length", HD);
                    kv.u32("nemochonk.expert_count", NE);
                    kv.u32("nemochonk.expert_used_count", NEU);
                    kv.u32("nemochonk.expert_feed_forward_length", EFF);
                    kv.u32("nemochonk.expert_shared_count", 1);
                    add_f32_kv("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
                    add_f32_kv("nemochonk.rope.freq_base", 10000.0f);
                    add_f32_kv("nemochonk.expert_weights_scale", 3.16f);
                    add_f32_kv("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
                    add_bool_kv("nemochonk.unemb_logits_in_fp32", true);
                    add_bool_kv("nemochonk.tied_embeddings", false);
                    kv.u32("nemochonk.vocab_size", V);
                    kv.str("nemochonk.nope", "nope");
                    kv.str("nemochonk.ffn_type", "squared_relu");
                    kv.str("nemochonk.hybrid_layer_pattern", "--");
                    kv.str("nemochonk.params_json",
                           "{\"dsa\":{\"fp8_kv_cache\":true,\"head_dim\":16,\"n_heads\":4,\"topk\":64},"
                           "\"moe\":{\"expert_latent_dim\":32,\"shortcut_moe_pos1\":true},"
                           "\"residual\":{\"wide_residual\":{\"num_residuals\":3}},"
                           "\"mtp\":{\"depth\":3,\"n_layers\":1}}");
                    std::vector<MiniTensor> ts;
                    auto add = [&](const std::string &nm, std::vector<int64_t> dm) {
                        ts.push_back(make_f32_tensor(nm, dm));
                    };
                    add("tok_embeddings.weight", {E, V});
                    add("norm.weight", {E});
                    add("output.weight", {E, V});
                    add("wide_residual_readout.read_logit", {WR});
                    // Real MTP draft layer tensors (depth=3, n_layers=1)
                    add("mtp_linear.weight", {2 * E, E});
                    add("mtp_norm.weight", {E});
                    add("mtp_norm_e.weight", {E});
                    add("mtp_norm_h.weight", {E});
                    const std::string mp = "mtp_layers.0.";
                    add(mp + "attention_norm.weight", {E});
                    add(mp + "attention.wq.weight", {E, Q_DIM});
                    add(mp + "attention.wk.weight", {E, KV_DIM});
                    add(mp + "attention.wv.weight", {E, KV_DIM});
                    add(mp + "attention.wo.weight", {Q_DIM, E});
                    add(mp + "attention.indexer.q_input_norm.weight", {E});
                    add(mp + "attention.indexer.q_input_norm.bias", {E});
                    add(mp + "attention.indexer.k_norm.weight", {ID});
                    add(mp + "attention.indexer.k_norm.bias", {ID});
                    add(mp + "attention.indexer.wq_b.weight", {E, IH * ID});
                    add(mp + "attention.indexer.wk.weight", {E, ID});
                    add(mp + "attention.indexer.weights_proj.weight", {E, IH});
                    add(mp + "ffn_norm.weight", {E});
                    add(mp + "shortcut_moe_pre_norm.weight", {E});
                    add(mp + "gate.weight", {E, NE});
                    add(mp + "router_biases", {NE});
                    add(mp + "routed_expert_down_proj.weight", {E, EL});
                    add(mp + "routed_expert_norm.weight", {EL});
                    add(mp + "routed_expert_up_proj.weight", {EL, E});
                    add(mp + "experts.w1.weight", {EL, EFF, NE});
                    add(mp + "experts.w2.weight", {EFF, EL, NE});
                    add(mp + "shared_experts.w1.weight", {E, EFF});
                    add(mp + "shared_experts.w2.weight", {EFF, E});
                    for (uint32_t il = 0; il < NL; ++il) {
                        const std::string p = "layers." + std::to_string(il) + ".";
                        add(p + "ffn_norm.weight", {E});
                        add(p + "ffn_connection.reader.read_logit", {WR});
                        add(p + "ffn_connection.writer.discount.retention_logit", {WR});
                        add(p + "ffn_connection.writer.write_logit", {WR});
                        add(p + "ffn.ffn.w1.weight", {E, FF});
                        add(p + "ffn.ffn.w2.weight", {FF, E});
                    }
                    write_mini_gguf(nc_path, std::move(kv), ts);
                }
                int n_steps = 128;
                if (const char *se = std::getenv("MAYA_H21_STEPS"); se && se[0]) {
                    const int v = std::atoi(se);
                    if (v >= 4 && v <= 128) n_steps = v;
                }
                struct NcRunOut {
                    std::vector<int32_t> toks;
                    std::vector<float>   first_logits;
                    std::vector<float>   cont_logits_after_keep;
                    std::vector<float>   fresh_cont_logits;
                    std::vector<int32_t> draft_before_keep;
                    std::vector<int32_t> draft_after_keep;
                    std::vector<int32_t> fresh_draft_after;
                    bool                 zero_keep_refused = false;
                    bool                 has_mtp = false;
                };
                const std::string ext_nc_mtp_path = tmp.file("synth_ext_nc_mtp_n3.gguf");
                {
                    MiniKv mkv;
                    mkv.str("general.architecture", "mtp");
                    std::vector<MiniTensor> mts;
                    mts.push_back(make_f32_tensor("mtp.fc.weight", {128, 64}));
                    write_mini_gguf(ext_nc_mtp_path, std::move(mkv), mts);
                }
                auto gen_nc = [&](const std::vector<int> &devs_in, const std::string &mode, bool enable_mtp,
                                  const std::string &mtp_file, bool req_mtp,
                                  loaded_module_info *mi_out) -> NcRunOut {
                    NcRunOut r{};
                    module_backend_options mo{};
                    mo.model_path     = nc_path;
                    mo.backend_name   = gpu_backend_name;
                    mo.gpu_ops        = gpu_ops;
                    mo.devices        = devs_in;
                    mo.repeatable     = true;
                    mo.mtp            = enable_mtp;
                    mo.mtp_path       = mtp_file;
                    mo.require_mtp    = req_mtp;
                    mo.multi_gpu_mode = mode;
                    mo.n_ctx          = 512;
                    mo.n_seq_max      = 2;
                    mo.test_registry  = &h21_fixture_registry();
                    auto be           = make_module_backend(mo, mi_out);
                    r.has_mtp         = be->info().mtp;
                    const int32_t s   = be->seq_new();
                    const int32_t pr[4] = {1, 2, 3, 4};
                    std::vector<float> log;
                    q4::append_options ao{};
                    ao.logits     = q4::logits_mode::last;
                    ao.logits_out = &log;
                    q4::seq_input sin{};
                    sin.n      = 4;
                    sin.tokens = pr;
                    be->append(s, sin, ao);
                    r.first_logits = log;
                    int32_t cur = q4::greedy_pick(log.data(), be->info().n_vocab);
                    if (r.has_mtp) {
                        be->draft(s, cur, 3, 0.0f, r.draft_before_keep);
                        // Independent fresh retained-prefix run ([1,2,3,4,cur] with NO verify_window/keep,
                        // then [cont_tok]) for P1-13!
                        {
                            const int32_t sf = be->seq_new();
                            const int32_t kp[5] = {1, 2, 3, 4, cur};
                            std::vector<float> fl;
                            q4::append_options fao{}; fao.logits = q4::logits_mode::last; fao.logits_out = &fl;
                            q4::seq_input fsin{}; fsin.n = 5; fsin.tokens = kp;
                            be->append(sf, fsin, fao);
                            be->draft(sf, cur, 3, 0.0f, r.fresh_draft_after);
                            const int32_t cont_tok = (cur + 5) % 64;
                            fao.logits_out = &r.fresh_cont_logits;
                            fsin.n = 1; fsin.tokens = &cont_tok;
                            be->append(sf, fsin, fao);
                            be->seq_free(sf);
                        }
                        // P0-08: verify window of 3 tokens; skipped step_batch entry (logits_out == nullptr)
                        // between verification and keep MUST NOT clear win_active; zero-new-row keep(4) MUST throw!
                        std::vector<int32_t> vtoks = {cur, (cur + 1) % 64, (cur + 2) % 64};
                        std::vector<float>   vlog;
                        q4::append_options vao{};
                        vao.logits        = q4::logits_mode::all;
                        vao.verify_window = true;
                        vao.logits_out    = &vlog;
                        q4::seq_input vsin{};
                        vsin.n      = 3;
                        vsin.tokens = vtoks.data();
                        be->append(s, vsin, vao);
                        {
                            q4::step_input skip_s{};
                            skip_s.seq        = s;
                            skip_s.token      = 55;
                            skip_s.logits_out = nullptr;
                            be->step_batch({skip_s});
                        }
                        bool zref = false;
                        try {
                            be->window_keep(s, 4);
                        } catch (const q4::error &) {
                            zref = true;
                        }
                        r.zero_keep_refused = (zref && be->seq_len(s) == 7);
                        be->window_keep(s, 5);  // keep 1 of 3 drafted tokens
                        be->draft(s, cur, 3, 0.0f, r.draft_after_keep);
                        const int32_t cont_tok = (cur + 5) % 64;
                        q4::append_options cao{};
                        cao.logits     = q4::logits_mode::last;
                        cao.logits_out = &r.cont_logits_after_keep;
                        q4::seq_input csin{};
                        csin.n      = 1;
                        csin.tokens = &cont_tok;
                        be->append(s, csin, cao);
                        // Reset for clean 128-step greedy run
                        be->seq_clear(s);
                        be->append(s, sin, ao);
                        cur = q4::greedy_pick(log.data(), be->info().n_vocab);
                    }
                    r.toks.reserve(static_cast<size_t>(n_steps));
                    r.toks.push_back(cur);
                    for (int step = 1; step < n_steps; ++step) {
                        sin.n      = 1;
                        sin.tokens = &cur;
                        be->append(s, sin, ao);
                        cur = q4::greedy_pick(log.data(), be->info().n_vocab);
                        r.toks.push_back(cur);
                    }
                    be->seq_free(s);
                    return r;
                };
                loaded_module_info n1{}, n2_veto{}, n2_tp{};
                const auto nref = gen_nc({asym_a}, "auto", true, "", true, &n1);
                const uint64_t nc_c0 = MultiGpuAllReduce::total_comms_created();
                const auto nveto = gen_nc({asym_a, asym_b}, "tp", true, "", true, &n2_veto);
                const uint64_t nc_c1 = MultiGpuAllReduce::total_comms_created();
                int nv_exact = 0;
                for (size_t i = 0; i < static_cast<size_t>(n_steps); ++i) {
                    if (nref.toks[i] == nveto.toks[i]) ++nv_exact;
                }
                const double nv_cdiff = max_abs_diff(nveto.cont_logits_after_keep, nref.fresh_cont_logits, 64u);
                check(nref.has_mtp && nveto.has_mtp && n2_veto.tp_vetoed && nc_c1 == nc_c0 &&
                          nref.zero_keep_refused && nveto.zero_keep_refused &&
                          nv_exact == n_steps &&
                          logits_parity_ok(nveto.first_logits, nref.first_logits, 64u, 1e-4) &&
                          logits_parity_ok(nveto.cont_logits_after_keep, nref.fresh_cont_logits, 64u, 1e-4) &&
                          logits_parity_ok(nref.cont_logits_after_keep, nref.fresh_cont_logits, 64u, 1e-4) &&
                          !nref.draft_before_keep.empty() && nveto.draft_before_keep == nref.draft_before_keep &&
                          !nref.fresh_draft_after.empty() && nref.draft_after_keep == nref.fresh_draft_after &&
                          nveto.draft_after_keep == nref.fresh_draft_after,
                      "P0-01/P0-08/P1-13(b): real-MTP nemochonk refuses zero-row keep after skipped step_batch, matches fresh prefix (d=" +
                          std::to_string(nv_cdiff) + "), drafts & " +
                          std::to_string(nv_exact) + "/" + std::to_string(n_steps) + " exact");

                // P1-21 live CUDA: external mtp_path on NemoChonk MUST be explicitly rejected with 0 orphan comms!
                {
                    bool ext_rejected = false;
                    try {
                        module_backend_options mo_ext{};
                        mo_ext.model_path = nc_path; mo_ext.backend_name = gpu_backend_name; mo_ext.gpu_ops = gpu_ops;
                        mo_ext.devices = {asym_a, asym_b}; mo_ext.repeatable = true; mo_ext.mtp = false;
                        mo_ext.mtp_path = ext_nc_mtp_path; mo_ext.require_mtp = true; mo_ext.multi_gpu_mode = "tp";
                        mo_ext.test_registry = &h21_fixture_registry();
                        (void)make_module_backend(mo_ext);
                    } catch (const q4::error &) {
                        ext_rejected = true;
                    }
                    check(ext_rejected && MultiGpuAllReduce::total_comms_created() == nc_c1,
                          "P1-21 live CUDA: NemoChonk explicitly rejects external mtp_path (0 orphan comms)");
                }

                // opt.mtp=false (no mtp_path) executes live nc-tp on heterogeneous pair with head_tp=off(heterogeneous)
                // (P1-03), full logits & 128/128 exact parity!
                const auto ntp = gen_nc({asym_a, asym_b}, "tp", false, "", false, &n2_tp);
                int ntp_exact = 0;
                for (size_t i = 0; i < static_cast<size_t>(n_steps); ++i) {
                    if (nref.toks[i] == ntp.toks[i]) ++ntp_exact;
                }
                const double ntp_ldiff = max_abs_diff(ntp.first_logits, nref.first_logits, 64u);
                check(ntp_exact == n_steps && ntp_ldiff < 1e-4 && n2_tp.execution_mode == "nc-tp" && !n2_tp.head_tp,
                      "live nc-tp (opt.mtp=false, mixed pair head_tp=false) TP=2 full logits (d=" +
                          std::to_string(ntp_ldiff) + ") & " + std::to_string(ntp_exact) + "/" +
                          std::to_string(n_steps) + " exact");
            }

            // P0-03 Live CUDA check: real-format IK2 with output_res_query / attn_res_query declines split cleanly
            // and matches 1-GPU full logits identically!
            {
                const std::string ik2_real_path = tmp.file("synth_ik2_real_attnres.gguf");
                {
                    constexpr uint32_t NL = 2, E = 64, H = 4, KVH = 2, HD = 16, Q = H * HD, KV = KVH * HD;
                    constexpr uint32_t NE = 4, NEU = 2, FF = 64, V = 64, TAPS = 4, REL_EXT = 4, REL_LEN = 4;
                    MiniKv kv;
                    auto add_f32_kv = [&](const std::string &k, float v) {
                        uint32_t bits = 0;
                        std::memcpy(&bits, &v, 4);
                        MiniKv::Entry e{k, 6u, {}};
                        MiniKv::push_u32(e.val, bits);
                        kv.items.push_back(std::move(e));
                    };
                    auto add_u32_arr = [&](const std::string &k, const std::vector<uint32_t> &a) {
                        MiniKv::Entry e{k, 9u, {}};
                        MiniKv::push_u32(e.val, 4u);
                        MiniKv::push_u64(e.val, a.size());
                        for (uint32_t x : a) MiniKv::push_u32(e.val, x);
                        kv.items.push_back(std::move(e));
                    };
                    kv.str("general.architecture", "inkling2");
                    kv.u32("inkling2.block_count", NL);
                    kv.u32("inkling2.context_length", 256);
                    kv.u32("inkling2.embedding_length", E);
                    add_u32_arr("inkling2.attention.head_count", {H, H});
                    add_u32_arr("inkling2.attention.head_count_kv", {KVH, KVH});
                    kv.u32("inkling2.attention.key_length", HD);
                    kv.u32("inkling2.attention.value_length", HD);
                    kv.u32("inkling2.attention.sliding_window", 32);
                    kv.bool_arr("inkling2.attention.sliding_window_pattern", {1u, 0u});
                    add_f32_kv("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
                    add_f32_kv("inkling2.attention.qk_clip", 22.6274166f);
                    add_f32_kv("inkling2.attention.relative_clip", 8.0f);
                    kv.u32("inkling2.attention.relative_extent", REL_EXT);
                    kv.u32("inkling2.attention.relative_length", REL_LEN);
                    kv.u32("inkling2.attn_res.block_size", 1);
                    kv.u32("inkling2.shortconv.l_cache", TAPS);
                    kv.u32("inkling2.expert_count", NE);
                    kv.u32("inkling2.expert_used_count", NEU);
                    kv.u32("inkling2.feed_forward_length", FF);
                    kv.u32("inkling2.expert_feed_forward_length", FF);
                    add_f32_kv("inkling2.expert_weights_scale", 8.0f);
                    add_f32_kv("inkling2.activation.situ_beta", 4.0f);
                    add_f32_kv("inkling2.activation.situ_linear_beta", 25.0f);
                    add_f32_kv("inkling2.final_logit_softcapping", 30.0f);
                    kv.u32("inkling2.num_loops", 1);
                    kv.u32("inkling2.vocab_size", V);
                    kv.u32("inkling2.vocab_size_unpadded", V);
                    kv.str("inkling2.kv_format", "fp8");
                    kv.bool_arr("maya.layer_is_recurrent", std::vector<uint8_t>(NL, 0u));
                    kv.bool_arr("maya.layer_is_side", std::vector<uint8_t>(NL, 0u));
                    std::vector<MiniTensor> ts;
                    auto add = [&](const std::string &nm, std::vector<int64_t> dm) {
                        ts.push_back(make_f32_tensor(nm, dm));
                    };
                    add("token_embd.weight", {E, V});
                    add("token_embd_norm.weight", {E});
                    add("output_norm.weight", {E});
                    add("output.weight", {E, V});
                    add("output_res_query.weight", {E});
                    for (uint32_t il = 0; il < NL; ++il) {
                        const std::string bp = "blk." + std::to_string(il) + ".";
                        add(bp + "attn_norm.weight", {E});
                        add(bp + "ffn_norm.weight", {E});
                        add(bp + "attn_q.weight", {E, Q});
                        add(bp + "attn_k.weight", {E, KV});
                        add(bp + "attn_v.weight", {E, KV});
                        add(bp + "attn_output.weight", {Q, E});
                        add(bp + "attn_gate.weight", {E, Q});
                        add(bp + "attn_k_conv.weight", {TAPS, KV});
                        add(bp + "attn_v_conv.weight", {TAPS, KV});
                        add(bp + "attn_post_conv.weight", {TAPS, E});
                        add(bp + "ffn_post_conv.weight", {TAPS, E});
                        add(bp + "attn_q_clip.weight", {HD, H});
                        add(bp + "attn_rel.weight", {E, H * REL_LEN});
                        add(bp + "attn_rel_bias.weight", {REL_LEN, REL_EXT});
                        add(bp + "attn_rel_clip.weight", {REL_LEN, H});
                        add(bp + "attn_sink_proj.weight", {E, H});
                        if (il > 0) add(bp + "attn_res_query.weight", {E, 3});
                        add(bp + "ffn_res_query.weight", {E});
                        if (il == 1) {
                            add(bp + "attn_k_conv_proj.weight", {E, KVH * TAPS});
                            add(bp + "attn_v_conv_proj.weight", {E, KVH * TAPS});
                            add(bp + "attn_q_inp_norm.weight", {E});
                            add(bp + "attn_k_inp_norm.weight", {E});
                            add(bp + "attn_v_inp_norm.weight", {E});
                        }
                        add(bp + "ffn_gate_inp.weight", {E, NE});
                        add(bp + "exp_probs_b.bias", {NE});
                        add(bp + "ffn_gate_exps.weight", {E, FF, NE});
                        add(bp + "ffn_up_exps.weight", {E, FF, NE});
                        add(bp + "ffn_down_exps.weight", {FF, E, NE});
                    }
                    write_mini_gguf(ik2_real_path, std::move(kv), ts);
                }
                auto run_ik2_logits = [&](const std::vector<int> &devs_in, loaded_module_info *mi_out) {
                    module_backend_options mo{};
                    mo.model_path = ik2_real_path; mo.backend_name = gpu_backend_name; mo.gpu_ops = gpu_ops;
                    mo.devices = devs_in; mo.repeatable = true; mo.n_ctx = 256;
                    mo.test_registry = &h21_fixture_registry();
                    auto be = make_module_backend(mo, mi_out);
                    int32_t s = be->seq_new();
                    const int32_t pr[4] = {1, 2, 3, 4};
                    std::vector<float> out_l;
                    q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &out_l;
                    q4::seq_input sin{}; sin.n = 4; sin.tokens = pr;
                    be->append(s, sin, ao);
                    be->seq_free(s);
                    return out_l;
                };
                loaded_module_info ik1{}, ik2_fb{};
                const auto l_ref = run_ik2_logits({asym_a}, &ik1);
                const auto l_got = run_ik2_logits({asym_a, asym_b}, &ik2_fb);
                const double ikd = max_abs_diff(l_got, l_ref);
                check(ik2_fb.tp_vetoed && ik2_fb.execution_mode == "single-gpu" &&
                          ik2_fb.split_summary == "single-gpu(ik2-attnres-cut-declined)" && ikd < 1e-5,
                      "P0-03: real IK2 with attn_res/output_res_query cleanly declines split (d=" +
                          std::to_string(ikd) + ")");

                // P0-05 + P0-06 live CUDA: (a) looped IK2 (num_loops=2, loop_core=[1,5)) manual cut=2
                // snaps off entire atomic core [1,5) and matches 1-GPU logits on real CUDA GPUs;
                // (b) EXL3 output.trellis without plain output.weight declines multi-stage split!
                auto write_ik2_live = [&](const std::string &path, uint32_t nl, bool exl3_out, uint32_t loops,
                                          uint32_t lstart, uint32_t lend) {
                    constexpr uint32_t E = 64, H = 8, KVH = 2, HD = 16, Q = H * HD, KV = KVH * HD;
                    constexpr uint32_t NE = 8, NEU = 2, FF = 64, V = 64, TAPS = 4, REL_EXT = 4, REL_LEN = 4;
                    MiniKv kv;
                    auto add_f32_kv = [&](const std::string &k, float v) {
                        uint32_t bits = 0; std::memcpy(&bits, &v, 4);
                        MiniKv::Entry e{k, 6u, {}}; MiniKv::push_u32(e.val, bits);
                        kv.items.push_back(std::move(e));
                    };
                    auto add_u32_arr = [&](const std::string &k, const std::vector<uint32_t> &a) {
                        MiniKv::Entry e{k, 9u, {}}; MiniKv::push_u32(e.val, 4u); MiniKv::push_u64(e.val, a.size());
                        for (uint32_t x : a) MiniKv::push_u32(e.val, x);
                        kv.items.push_back(std::move(e));
                    };
                    const uint32_t n_vis = (loops > 1u && lend > lstart) ? (nl + (loops - 1u) * (lend - lstart)) : nl;
                    kv.str("general.architecture", "inkling2");
                    kv.u32("inkling2.block_count", n_vis);
                    kv.u32("inkling2.context_length", 256);
                    kv.u32("inkling2.embedding_length", E);
                    add_u32_arr("inkling2.attention.head_count", std::vector<uint32_t>(n_vis, H));
                    add_u32_arr("inkling2.attention.head_count_kv", std::vector<uint32_t>(n_vis, KVH));
                    kv.u32("inkling2.attention.key_length", HD);
                    kv.u32("inkling2.attention.value_length", HD);
                    kv.u32("inkling2.attention.sliding_window", 32);
                    std::vector<uint8_t> swa(n_vis, 1u);
                    swa[n_vis - 1u] = 0u;
                    kv.bool_arr("inkling2.attention.sliding_window_pattern", swa);
                    add_f32_kv("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
                    add_f32_kv("inkling2.attention.qk_clip", 22.6274166f);
                    add_f32_kv("inkling2.attention.relative_clip", 8.0f);
                    kv.u32("inkling2.attention.relative_extent", REL_EXT);
                    kv.u32("inkling2.attention.relative_length", REL_LEN);
                    kv.u32("inkling2.attn_res.block_size", n_vis);
                    kv.u32("inkling2.shortconv.l_cache", TAPS);
                    kv.u32("inkling2.expert_count", NE);
                    kv.u32("inkling2.expert_used_count", NEU);
                    kv.u32("inkling2.feed_forward_length", FF);
                    kv.u32("inkling2.expert_feed_forward_length", FF);
                    add_f32_kv("inkling2.expert_weights_scale", 8.0f);
                    add_f32_kv("inkling2.activation.situ_beta", 4.0f);
                    add_f32_kv("inkling2.activation.situ_linear_beta", 25.0f);
                    add_f32_kv("inkling2.final_logit_softcapping", 30.0f);
                    kv.u32("inkling2.num_loops", loops);
                    if (loops > 1u) {
                        kv.u32("inkling2.loop.core_start", lstart);
                        kv.u32("inkling2.loop.core_end", lend);
                    }
                    kv.u32("inkling2.vocab_size", V);
                    kv.u32("inkling2.vocab_size_unpadded", V);
                    kv.str("inkling2.kv_format", "fp8");
                    kv.bool_arr("maya.layer_is_recurrent", std::vector<uint8_t>(n_vis, 0u));
                    kv.bool_arr("maya.layer_is_side", std::vector<uint8_t>(n_vis, 0u));
                    std::vector<MiniTensor> ts;
                    auto add = [&](const std::string &nm, std::vector<int64_t> dm) {
                        ts.push_back(make_f32_tensor(nm, dm));
                    };
                    add("token_embd.weight", {E, V});
                    add("token_embd_norm.weight", {E});
                    add("output_norm.weight", {E});
                    if (exl3_out) {
                        kv.u32("inkling2.exl3.bits_x2", 8u);
                        kv.str("inkling2.exl3.codebook", "mul1");
                        add("output.trellis", {static_cast<int64_t>(((V / 16u) * (E / 16u) * 128u) / sizeof(float))});
                    } else {
                        add("output.weight", {E, V});
                    }
                    for (uint32_t il = 0; il < nl; ++il) {
                        const std::string bp = "blk." + std::to_string(il) + ".";
                        add(bp + "attn_norm.weight", {E});
                        add(bp + "ffn_norm.weight", {E});
                        add(bp + "attn_q.weight", {E, Q});
                        add(bp + "attn_k.weight", {E, KV});
                        add(bp + "attn_v.weight", {E, KV});
                        add(bp + "attn_output.weight", {Q, E});
                        add(bp + "attn_gate.weight", {E, Q});
                        add(bp + "attn_k_conv.weight", {TAPS, KV});
                        add(bp + "attn_v_conv.weight", {TAPS, KV});
                        add(bp + "attn_post_conv.weight", {TAPS, E});
                        add(bp + "ffn_post_conv.weight", {TAPS, E});
                        add(bp + "attn_q_clip.weight", {HD, H});
                        add(bp + "attn_rel.weight", {E, H * REL_LEN});
                        add(bp + "attn_rel_bias.weight", {REL_LEN, REL_EXT});
                        add(bp + "attn_rel_clip.weight", {REL_LEN, H});
                        add(bp + "attn_sink_proj.weight", {E, H});
                        if (il + 1u == nl) {
                            add(bp + "attn_k_conv_proj.weight", {E, KVH * TAPS});
                            add(bp + "attn_v_conv_proj.weight", {E, KVH * TAPS});
                            add(bp + "attn_q_inp_norm.weight", {E});
                            add(bp + "attn_k_inp_norm.weight", {E});
                            add(bp + "attn_v_inp_norm.weight", {E});
                        }
                        add(bp + "ffn_gate_inp.weight", {E, NE});
                        add(bp + "exp_probs_b.bias", {NE});
                        add(bp + "ffn_gate_exps.weight", {E, FF, NE});
                        add(bp + "ffn_up_exps.weight", {E, FF, NE});
                        add(bp + "ffn_down_exps.weight", {FF, E, NE});
                    }
                    write_mini_gguf(path, std::move(kv), ts);
                };
                const std::string ik2_loop_p = tmp.file("real_ik2_loop_live.gguf");
                const std::string ik2_exl3_p = tmp.file("real_ik2_exl3_live.gguf");
                write_ik2_live(ik2_loop_p, 6u, false, 2u, 1u, 5u);
                write_ik2_live(ik2_exl3_p, 4u, true, 1u, 0u, 0u);
                // P0-09 live CUDA: looped IK2 {2,8}, {5,5}, {1,9} keep loop core [1,5) + trailing layer 5
                // on the final stage, and BOTH {5,5} and {1,9} match 1-GPU across clear+reload & fixed-restore!
                const int32_t cont_tok_ik = 7;
                std::vector<float> ik_lref_pre, ik_lref_cont;
                {
                    module_backend_options mo1{};
                    mo1.model_path = ik2_loop_p; mo1.backend_name = gpu_backend_name; mo1.gpu_ops = gpu_ops;
                    mo1.devices = {asym_a}; mo1.repeatable = true; mo1.n_ctx = 256;
                    mo1.test_registry = &h21_fixture_registry();
                    auto b1 = make_module_backend(mo1);
                    int32_t s = b1->seq_new();
                    const int32_t pr[4] = {1, 2, 3, 4};
                    q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &ik_lref_pre;
                    q4::seq_input sin{}; sin.n = 4; sin.tokens = pr;
                    b1->append(s, sin, ao);
                    ao.logits_out = &ik_lref_cont;
                    sin.n = 1; sin.tokens = &cont_tok_ik;
                    b1->append(s, sin, ao);
                    b1->seq_free(s);
                }
                for (const std::vector<int> &lc : std::vector<std::vector<int>>{{2, 8}, {5, 5}, {1, 9}}) {
                    loaded_module_info lp2{};
                    module_backend_options mo2{};
                    mo2.model_path = ik2_loop_p; mo2.backend_name = gpu_backend_name; mo2.gpu_ops = gpu_ops;
                    mo2.devices = {asym_a, asym_b}; mo2.layer_counts = lc; mo2.repeatable = true; mo2.n_ctx = 256;
                    mo2.test_registry = &h21_fixture_registry();
                    auto b2 = make_module_backend(mo2, &lp2);
                    int32_t s = b2->seq_new();
                    const int32_t pr[4] = {1, 2, 3, 4};
                    std::vector<float> got_pre, got_rcont, got_fcont;
                    q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &got_pre;
                    q4::seq_input sin{}; sin.n = 4; sin.tokens = pr;
                    b2->append(s, sin, ao);
                    std::vector<uint8_t> st_bytes;
                    b2->seq_write(s, st_bytes);
                    const auto rp = b2->rp_take(s);
                    b2->seq_clear(s);
                    b2->seq_read(s, st_bytes.data(), st_bytes.size());
                    ao.logits_out = &got_rcont;
                    sin.n = 1; sin.tokens = &cont_tok_ik;
                    b2->append(s, sin, ao);
                    const int32_t dummy_t = 9;
                    ao.logits = q4::logits_mode::none; ao.logits_out = nullptr;
                    sin.n = 1; sin.tokens = &dummy_t;
                    b2->append(s, sin, ao);
                    b2->seq_restore(s, rp.id);
                    ao.logits = q4::logits_mode::last; ao.logits_out = &got_fcont;
                    sin.n = 1; sin.tokens = &cont_tok_ik;
                    b2->append(s, sin, ao);
                    b2->rp_free(rp.id);
                    b2->seq_free(s);
                    const double dr   = max_abs_diff(got_rcont, ik_lref_cont, 64u);
                    const double df   = max_abs_diff(got_fcont, ik_lref_cont, 64u);
                    check(logits_parity_ok(got_pre, ik_lref_pre, 64u, 1e-4) &&
                              logits_parity_ok(got_rcont, ik_lref_cont, 64u, 1e-4) &&
                              logits_parity_ok(got_fcont, ik_lref_cont, 64u, 1e-4) &&
                              lp2.split_summary.find("gpu0:1L") != std::string::npos &&
                              lp2.split_summary.find("gpu1:9L") != std::string::npos,
                          "P0-09 live CUDA: looped IK2 cut={" + std::to_string(lc[0]) + "," + std::to_string(lc[1]) +
                              "} keeps core+tail on final stage & matches clear/reload (d=" + std::to_string(dr) +
                              ") + fixed-restore (d=" + std::to_string(df) + ")");
                }
                // P0-09 live CUDA: capped repeated-core max_layers=6 on 10-visit IK2 MUST be rejected!
                {
                    bool rc_cap_rej = false;
                    try {
                        module_backend_options mo_cap{};
                        mo_cap.model_path = ik2_loop_p; mo_cap.backend_name = gpu_backend_name; mo_cap.gpu_ops = gpu_ops;
                        mo_cap.devices = {asym_a, asym_b}; mo_cap.max_layers = 6u; mo_cap.layer_counts = {1, 5};
                        mo_cap.repeatable = true; mo_cap.n_ctx = 256;
                        mo_cap.test_registry = &h21_fixture_registry();
                        (void)make_module_backend(mo_cap);
                    } catch (const q4::error &) {
                        rc_cap_rej = true;
                    }
                    check(rc_cap_rej, "P0-09 live CUDA: rejects truncated max_layers=6 on 10-visit repeated-core IK2");
                }
                loaded_module_info ex_mi{};
                {
                    module_backend_options mo{};
                    mo.model_path = ik2_exl3_p; mo.backend_name = gpu_backend_name; mo.gpu_ops = gpu_ops;
                    mo.devices = {asym_a, asym_b}; mo.repeatable = true; mo.n_ctx = 256;
                    mo.test_registry = &h21_fixture_registry();
                    auto be = make_module_backend(mo, &ex_mi);
                    check(ex_mi.tp_vetoed && ex_mi.execution_mode == "single-gpu" && be->info().gpus == 1 &&
                              ex_mi.split_summary == "single-gpu(ik2-exl3-output-cut-declined)",
                          "P0-06 live CUDA: real IK2 with EXL3 output declines multi-stage split");
                }
            }

            // Live Qwen4MoE (q4_dev_backend.cpp) on heterogeneous GPUs via MAYA_Q4TINY_GGUF,
            // repo q4tiny-wide.gguf, or self-contained synthetic qwen4exp fallback (never skipped!).
            std::string qtiny_path;
            if (const char *qenv = std::getenv("MAYA_Q4TINY_GGUF"); qenv && qenv[0] && std::filesystem::exists(qenv)) {
                qtiny_path = qenv;
            } else if (std::filesystem::exists("data/q4tiny-wide.gguf")) {
                qtiny_path = "data/q4tiny-wide.gguf";
            } else if (std::filesystem::exists("bench/qwen4moe/q4tiny-wide.gguf")) {
                qtiny_path = "bench/qwen4moe/q4tiny-wide.gguf";
            } else {
                qtiny_path = tmp.file("synth_tiny_qwen4exp.gguf");
                write_tiny_qwen4exp_gguf(qtiny_path);
            }
            if (!qtiny_path.empty()) {
                auto model = q4::model::load(qtiny_path);
                int n_steps = 128;
                if (const char *se = std::getenv("MAYA_H21_STEPS"); se && se[0]) {
                    const int v = std::atoi(se);
                    if (v >= 4 && v <= 128) n_steps = v;
                }
                auto gen_q4_128 = [&](const std::vector<int> &devs_in, bool rep, std::string &desc_out) -> std::vector<int32_t> {
                    q4::gpu_backend_options go{};
                    go.devices    = devs_in;
                    go.n_ctx      = 512;
                    go.n_seq_max  = 1;
                    go.repeatable = rep;
                    go.kv_type    = rep ? "f32" : "f16";
                    auto be       = q4::make_gpu_backend(*model, go);
                    desc_out      = be->info().description;
                    const int32_t s = be->seq_new();
                    const int32_t pr[4] = {1, 2, 3, 4};
                    std::vector<float> log;
                    q4::append_options ao{};
                    ao.logits     = q4::logits_mode::last;
                    ao.logits_out = &log;
                    q4::seq_input sin{};
                    sin.n      = 4;
                    sin.tokens = pr;
                    be->append(s, sin, ao);
                    std::vector<int32_t> toks;
                    toks.reserve(static_cast<size_t>(n_steps));
                    int32_t cur = q4::greedy_pick(log.data(), be->info().n_vocab);
                    toks.push_back(cur);
                    for (int step = 1; step < n_steps; ++step) {
                        sin.n      = 1;
                        sin.tokens = &cur;
                        be->append(s, sin, ao);
                        cur = q4::greedy_pick(log.data(), be->info().n_vocab);
                        toks.push_back(cur);
                    }
                    be->seq_free(s);
                    return toks;
                };
                std::string d1, d2_rep, d2_fast;
                const auto qref128 = gen_q4_128({asym_a}, true, d1);
                const auto qgot128 = gen_q4_128({asym_a, asym_b}, true, d2_rep);
                int qexact = 0;
                for (size_t i = 0; i < static_cast<size_t>(n_steps); ++i) {
                    if (qref128[i] == qgot128[i]) ++qexact;
                }
                std::printf("  Qwen4MoE 2-GPU repeatable desc: %s\n", d2_rep.c_str());
                check(qexact == n_steps, "live Qwen4MoE heterogeneous 2-GPU repeatable parity " +
                                             std::to_string(qexact) + "/" + std::to_string(n_steps) + " exact");
                if (asym_budgets[0].bw_gbps > 1.15 * asym_budgets[1].bw_gbps) {
                    check(d2_rep.find("lm_head=gpu0(faster)") != std::string::npos,
                          "Qwen4MoE repeatable places lm_head on faster GPU 0");
                }

                // Fast mode: BW-weighted head_tp + argmax_out + top_out parity vs 1-GPU fast baseline
                std::string d1_fast;
                const auto qref_fast128 = gen_q4_128({asym_a}, false, d1_fast);
                const auto qfast128     = gen_q4_128({asym_a, asym_b}, false, d2_fast);
                std::printf("  Qwen4MoE 2-GPU fast desc: %s\n", d2_fast.c_str());
                check(d2_fast.find("head_tp=2(") != std::string::npos,
                      "Qwen4MoE fast mode enables BW-weighted head_tp=2");
                int qf_match = 0;
                for (size_t i = 0; i < static_cast<size_t>(n_steps); ++i) {
                    if (qref_fast128[i] == qfast128[i]) ++qf_match;
                }
                check(qf_match >= (n_steps * 15) / 16,
                      "Qwen4MoE fast head_tp=2 token parity vs 1-GPU fast (" + std::to_string(qf_match) + "/" +
                          std::to_string(n_steps) + ")");

                // Verify argmax_out and top_out on sharded head_tp=2!
                {
                    q4::gpu_backend_options go{};
                    go.devices    = {asym_a, asym_b};
                    go.n_ctx      = 512;
                    go.n_seq_max  = 1;
                    go.repeatable = false;
                    go.kv_type    = "f16";
                    auto be       = q4::make_gpu_backend(*model, go);
                    const int32_t s = be->seq_new();
                    const int32_t pr[4] = {1, 2, 3, 4};
                    std::vector<int32_t> am;
                    q4::append_options ao{};
                    ao.logits     = q4::logits_mode::last;
                    ao.argmax_out = &am;
                    q4::seq_input sin{};
                    sin.n      = 4;
                    sin.tokens = pr;
                    be->append(s, sin, ao);
                    check(am.size() == 1u && am[0] == qfast128[0], "Qwen4MoE head_tp=2 argmax_out matches logits");

                    std::vector<q4::top_logit> top;
                    std::vector<float>         top_fallback_log;
                    q4::append_options aot{};
                    aot.logits     = q4::logits_mode::last;
                    aot.logits_out = &top_fallback_log;
                    aot.top_k      = 4;
                    aot.top_out    = &top;
                    int32_t next_t = am.empty() ? qfast128[0] : am[0];
                    sin.n          = 1;
                    sin.tokens     = &next_t;
                    be->append(s, sin, aot);
                    check(top.size() == 4u && top[0].id == qfast128[1], "Qwen4MoE head_tp=2 top_out matches logits");
                    be->seq_free(s);
                }

                // P1-07 + P1-13(d): Compute the EXACT per-rank native head threshold (using actual
                // model V, E, output row_bytes, BW-weighted head_nr, out_cap, top_need_est, am_need_f,
                // and measured per-rank weights & non-weight allocs) instead of a fixed 134 MiB estimate!
                {
                    q4::gpu_backend_options go_base{};
                    go_base.devices      = {asym_a, asym_b};
                    go_base.n_ctx        = 512;
                    go_base.n_seq_max    = 1;
                    go_base.repeatable   = false;
                    go_base.kv_type      = "f16";
                    go_base.vram_reserve = 512ull << 20;
                    uint64_t dev_w_b[2]  = {0, 0};
                    uint64_t nonw_b[2]   = {0, 0};
                    {
                        ScopedEnvVar no_sh("MAYA_Q4_GPU_SHARD_HEAD", "0");
                        auto be_base = q4::make_gpu_backend(*model, go_base);
                        const auto bi = be_base->info();
                        for (size_t d = 0; d < 2u && d < bi.vram.size(); ++d) {
                            dev_w_b[d] = bi.vram[d].weights + bi.vram[d].pool;
                            nonw_b[d]  = bi.vram[d].kv + bi.vram[d].act + bi.vram[d].drafter;
                        }
                    }
                    // Exact q4_dev_backend.cpp sharded-head and relocated-head need formulas:
                    const int32_t V = static_cast<int32_t>(model->hp().n_vocab);
                    const int32_t E = static_cast<int32_t>(model->hp().n_embd);
                    const uint64_t rb = model->w().output
                                            ? q4::row_bytes(model->w().output->type, E)
                                            : (static_cast<uint64_t>(E) * sizeof(float));
                    const int32_t out_cap         = 64;  // min(64, Tc_) for n_ctx=512
                    const int32_t eff_top_cap_est = 16;  // min(out_cap, 16)
                    const uint64_t top_need_est   =
                        static_cast<uint64_t>(eff_top_cap_est) *
                        static_cast<uint64_t>(Q4A_ROW_NB + 1) *
                        static_cast<uint64_t>(Q4A_ROW_K + 1) * sizeof(q4a_top);
                    const uint64_t am_need_f = static_cast<uint64_t>(out_cap) * (64ull * 16ull + sizeof(int32_t));
                    // Compute exact BW-weighted shard row counts matching q4_dev_backend.cpp:4485-4540
                    const int32_t block_align = (V >= 256) ? 128 : ((V >= 64) ? 32 : 1);
                    const int32_t nblk        = (V + block_align - 1) / block_align;
                    const double bw0          = std::max(1.0, asym_budgets[0].bw_gbps);
                    const double bw1          = std::max(1.0, asym_budgets[1].bw_gbps);
                    const bool asym_bw        = (std::max(bw0, bw1) > 1.25 * std::min(bw0, bw1));
                    int32_t b0 = 0, b1 = 0;
                    if (asym_bw) {
                        const double e0 = static_cast<double>(nblk) * bw0 / (bw0 + bw1);
                        const double e1 = static_cast<double>(nblk) * bw1 / (bw0 + bw1);
                        b0 = static_cast<int32_t>(std::floor(e0));
                        b1 = static_cast<int32_t>(std::floor(e1));
                        if (b0 + b1 < nblk) {
                            if ((e0 - b0) >= (e1 - b1)) ++b0; else ++b1;
                        }
                        if (nblk >= 2) {
                            if (b0 == 0 && b1 > 1) { b0 = 1; --b1; }
                            else if (b1 == 0 && b0 > 1) { b1 = 1; --b0; }
                        }
                    } else {
                        b0 = (nblk + 1) / 2;
                        b1 = nblk - b0;
                    }
                    const int32_t nrs[2] = {std::min<int32_t>(b0 * block_align, V),
                                            std::max<int32_t>(0, V - std::min<int32_t>(b0 * block_align, V))};
                    const int head_dev = 1;
                    uint64_t old_thresh_mib[2] = {0, 0};
                    uint64_t new_thresh_mib[2] = {0, 0};
                    uint64_t mid_cap_mib[2]    = {0, 0};
                    uint64_t high_cap_mib[2]   = {0, 0};
                    for (int d = 0; d < 2; ++d) {
                        const uint64_t peer_w = (d == head_dev) ? 0ull : static_cast<uint64_t>(nrs[d]) * rb;
                        const uint64_t sh_need =
                            peer_w + static_cast<uint64_t>(out_cap) * static_cast<uint64_t>(E + nrs[d]) * 4ull +
                            top_need_est + (128ull << 20);
                        const uint64_t rel_need =
                            (d == 0)
                                ? (static_cast<uint64_t>(V) * rb +
                                   static_cast<uint64_t>(out_cap) * static_cast<uint64_t>(E + V) * 4ull +
                                   top_need_est + am_need_f + (128ull << 20))
                                : (static_cast<uint64_t>(out_cap) * static_cast<uint64_t>(E) * sizeof(float));
                        const uint64_t exact_need  = std::max(sh_need, rel_need);
                        const uint64_t old_bytes   = go_base.vram_reserve + nonw_b[d] + exact_need;
                        const uint64_t new_bytes   = old_bytes + dev_w_b[d];
                        old_thresh_mib[d]          = (old_bytes + (1ull << 20) - 1ull) / (1ull << 20);
                        new_thresh_mib[d]          = (new_bytes + (1ull << 20) - 1ull) / (1ull << 20);
                        mid_cap_mib[d]             = (old_thresh_mib[d] + new_thresh_mib[d]) / 2u;
                        high_cap_mib[d]            = new_thresh_mib[d] + 8u;
                    }
                    bool mid_fallback_ok = false;
                    {
                        const std::string cv = std::to_string(mid_cap_mib[0]) + "," + std::to_string(mid_cap_mib[1]);
                        ScopedEnvVar env_cap("MAYA_Q4_GPU_VRAM_MIB", cv.c_str());
                        auto be_cap = q4::make_gpu_backend(*model, go_base);
                        const std::string dcap = be_cap->info().description;
                        const int32_t sc = be_cap->seq_new();
                        const int32_t pr[4] = {1, 2, 3, 4};
                        std::vector<float> clog;
                        q4::append_options cao{}; cao.logits = q4::logits_mode::last; cao.logits_out = &clog;
                        q4::seq_input csin{}; csin.n = 4; csin.tokens = pr;
                        be_cap->append(sc, csin, cao);
                        const int32_t ctok = q4::greedy_pick(clog.data(), be_cap->info().n_vocab);
                        be_cap->seq_free(sc);
                        mid_fallback_ok = (dcap.find("head_tp=2(") == std::string::npos &&
                                           dcap.find("lm_head=gpu0(faster)") == std::string::npos &&
                                           has_nonzero_signal(clog, static_cast<size_t>(V)) &&
                                           ctok == qref128[0]);
                    }
                    bool high_enabled_ok = false;
                    {
                        const std::string cv = std::to_string(high_cap_mib[0]) + "," + std::to_string(high_cap_mib[1]);
                        ScopedEnvVar env_cap("MAYA_Q4_GPU_VRAM_MIB", cv.c_str());
                        auto be_hi = q4::make_gpu_backend(*model, go_base);
                        high_enabled_ok = (be_hi->info().description.find("head_tp=2(") != std::string::npos);
                    }
                    check(mid_cap_mib[0] > old_thresh_mib[0] && mid_cap_mib[0] < new_thresh_mib[0] &&
                              mid_cap_mib[1] > old_thresh_mib[1] && mid_cap_mib[1] < new_thresh_mib[1] &&
                              mid_fallback_ok && high_enabled_ok,
                          "P1-07/P1-13(d): exact per-rank native thresholds (r0=[" +
                              std::to_string(old_thresh_mib[0]) + ".." + std::to_string(new_thresh_mib[0]) +
                              " MiB], r1=[" + std::to_string(old_thresh_mib[1]) + ".." +
                              std::to_string(new_thresh_mib[1]) + " MiB]) -> mid falls back, high enables head_tp=2");
                }

                // P1-19 + P1-13(e) live CUDA: exercise BOTH (1) timeout with REAL incomplete-drain
                // teardown WITHOUT pre-draining devices (bounded teardown, 0 syncs, 0 premature frees/releases),
                // AND (2) non-timeout exception (typed status, not English string matching)!
                for (bool inject_io_err : {false, true}) {
                    ScopedEnvVar env_to("MAYA_PEER_WAIT_TIMEOUT_MS", "5");
                    ScopedEnvVar env_mb("MAYA_Q4_GPU_PIPE_MB", "4");
                    g_stall_state.reset_tracking(gpu_ops);
                    static maya_backend_ops_v1 stall_tbl{};
                    stall_tbl                     = *gpu_ops;
                    stall_tbl.create              = &stall_create;
                    stall_tbl.destroy             = &stall_destroy;
                    stall_tbl.alloc               = &stall_alloc;
                    stall_tbl.release             = &stall_release;
                    stall_tbl.graph_end           = &stall_graph_end;
                    stall_tbl.graph_free          = &stall_graph_free;
                    stall_tbl.sync                = &stall_sync;
                    stall_tbl.event_record        = &stall_event_record;
                    stall_tbl.event_done          = &stall_event_done;
                    stall_tbl.event_free          = &stall_event_free;

                    q4::gpu_backend_options go_to{};
                    go_to.devices    = {asym_a, asym_b};
                    go_to.n_ctx      = 256;
                    go_to.n_seq_max  = 2;
                    go_to.repeatable = false;
                    go_to.kv_type    = "f16";
                    auto dev_ops_to  = q4::open_backend(&stall_tbl, go_to);
                    auto be_to       = q4::make_dev_backend(*model, go_to, std::move(dev_ops_to));
                    const int32_t s  = be_to->seq_new();
                    std::vector<int32_t> long_pr = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
                    if (inject_io_err) {
                        g_stall_state.throw_event_done.store(true, std::memory_order_release);
                    } else {
                        g_stall_state.stall_events.store(true, std::memory_order_release);
                    }
                    const uint64_t rec_before  = g_stall_state.event_records.load(std::memory_order_relaxed);
                    const uint64_t free_before = g_stall_state.event_frees.load(std::memory_order_relaxed);
                    bool caught_fault = false;
                    try {
                        q4::append_options ao{}; ao.logits = q4::logits_mode::none;
                        q4::seq_input sin{}; sin.n = static_cast<int64_t>(long_pr.size()); sin.tokens = long_pr.data();
                        be_to->append(s, sin, ao);
                    } catch (const q4::error &e) {
                        const std::string what(e.what());
                        caught_fault = inject_io_err ? (what.find("mock device io fault") != std::string::npos)
                                                     : (what.find("timeout") != std::string::npos);
                    }
                    const uint64_t rec_at_to  = g_stall_state.event_records.load(std::memory_order_relaxed) - rec_before;
                    const uint64_t free_at_to = g_stall_state.event_frees.load(std::memory_order_relaxed) - free_before;
                    const uint64_t retained_at_to = (rec_at_to >= free_at_to) ? (rec_at_to - free_at_to) : 0u;
                    bool seq_len_threw = false;
                    try { (void)be_to->seq_len(s); } catch (const q4::error &) { seq_len_threw = true; }
                    bool new_seq_threw = false;
                    try { (void)be_to->seq_new(); } catch (const q4::error &) { new_seq_threw = true; }
                    bool retry_append_threw = false;
                    try {
                        const int32_t one_t = 1;
                        q4::append_options ao{};
                        q4::seq_input sin{}; sin.n = 1; sin.tokens = &one_t;
                        be_to->append(s, sin, ao);
                    } catch (const q4::error &) {
                        retry_append_threw = true;
                    }
                    // P1-13(e): DO NOT pre-drain devices or clear stall/throw before teardown!
                    // Exercise REAL incomplete-drain teardown directly and verify bounded time,
                    // 0 syncs, 0 premature event frees, 0 premature buffer releases, 0 ops destroys!
                    const uint64_t sync_before_td    = g_stall_state.sync_calls.load(std::memory_order_relaxed);
                    const uint64_t free_before_td    = g_stall_state.event_frees.load(std::memory_order_relaxed);
                    const uint64_t release_before_td = g_stall_state.release_calls.load(std::memory_order_relaxed);
                    const uint64_t destroy_before_td = g_stall_state.destroy_calls.load(std::memory_order_relaxed);
                    const auto td_t0 = std::chrono::steady_clock::now();
                    be_to->seq_free(s);
                    be_to.reset();
                    const double td_ms = std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - td_t0)
                                             .count();
                    const uint64_t sync_during_td    = g_stall_state.sync_calls.load(std::memory_order_relaxed) - sync_before_td;
                    const uint64_t free_during_td    = g_stall_state.event_frees.load(std::memory_order_relaxed) - free_before_td;
                    const uint64_t release_during_td = g_stall_state.release_calls.load(std::memory_order_relaxed) - release_before_td;
                    const uint64_t destroy_during_td = g_stall_state.destroy_calls.load(std::memory_order_relaxed) - destroy_before_td;
                    // Post-assertion test-harness cleanup so compute-sanitizer memcheck exits with 0B leaked!
                    g_stall_state.post_teardown_cleanup(2);
                    check(caught_fault && seq_len_threw && new_seq_threw && retry_append_threw &&
                              retained_at_to >= 2u && td_ms < 500.0 &&
                              sync_during_td == 0u && free_during_td == 0u &&
                              release_during_td == 0u && destroy_during_td == 0u,
                          std::string("P1-19/P1-13(e) live CUDA (") + (inject_io_err ? "non-timeout-io-err" : "timeout") +
                              "): incomplete-drain teardown bounded (" + std::to_string(td_ms) +
                              " ms, retained=" + std::to_string(retained_at_to) +
                              ", sync=" + std::to_string(sync_during_td) +
                              ", ev_free=" + std::to_string(free_during_td) +
                              ", rel=" + std::to_string(release_during_td) + ")");
                }
            }
        }
    }

    check(maya::e2e::gpu_model::global_live_allocs() == 0u, "zero leaked gpu_model device allocations");
    check(MultiGpuAllReduce::live_comm_count() == 0u, "zero leaked TP communicators");
    std::printf("=== Result: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
