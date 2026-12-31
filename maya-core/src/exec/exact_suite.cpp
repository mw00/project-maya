// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Built-in exactness suite (--exact-suite <id>) and Contract Gates G1..G6
// with deterministic planted failing controls.
#include "exact_suite.h"

#include "gpu/q4a_norm.h"
#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/kv_cache.h"
#include "include/maya/model_recipe.h"
#include "include/maya/multi_gpu.h"
#include "include/maya/vision_lend.h"
#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_modes.h"
#include "q4_serve.h"
#include "src/exec/cpu_model.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/inspect.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/exec/state_codec.h"
#include "src/exec/state_tx_guards.h"
#include "src/exec/step_graph.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace maya::exec {
namespace {

namespace fs = std::filesystem;

constexpr uint32_t kE = 64u, kH = 2u, kKVH = 1u, kHD = 32u, kROT = 8u, kWin = 8u;
constexpr uint32_t kNE = 4u, kNEU = 2u, kNFF = 32u, kNS = 16u, kVocab = 64u;

uint32_t float_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof b);
    return b;
}

struct DiffSummary {
    bool     bit_exact     = true;
    double   max_abs_diff  = 0.0;
    uint64_t mismatch_bits = 0;
};

DiffSummary compare_f32_vectors(const std::vector<float> &a, const std::vector<float> &b) {
    DiffSummary d;
    if (a.size() != b.size()) {
        d.bit_exact     = false;
        d.max_abs_diff  = std::numeric_limits<double>::infinity();
        d.mismatch_bits = static_cast<uint64_t>(std::max(a.size(), b.size()));
        return d;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const uint32_t ba = float_bits(a[i]);
        const uint32_t bb = float_bits(b[i]);
        if (ba != bb) {
            d.bit_exact = false;
            ++d.mismatch_bits;
            const double diff = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            if (!std::isfinite(diff) || diff > d.max_abs_diff) {
                d.max_abs_diff = std::isfinite(diff) ? diff : std::numeric_limits<double>::infinity();
            }
        }
    }
    return d;
}

void json_escape(std::ostringstream &os, const std::string &s) {
    os << '"';
    for (unsigned char c : s) {
        switch (c) {
        case '"':  os << "\\\""; break;
        case '\\': os << "\\\\"; break;
        case '\b': os << "\\b";  break;
        case '\f': os << "\\f";  break;
        case '\n': os << "\\n";  break;
        case '\r': os << "\\r";  break;
        case '\t': os << "\\t";  break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                os << buf;
            } else {
                os << static_cast<char>(c);
            }
            break;
        }
    }
    os << '"';
}

// ---------------------------------------------------------------------------
// Scoped temporary workspace (cleaned up deterministically via RAII)
// ---------------------------------------------------------------------------
struct ScopedTempDir {
    fs::path dir;
    bool owned = false;
    ScopedTempDir() {
        // P1-08: Atomically claim a fresh unique directory via fs::create_directory (returns true ONLY
        // when this call actually created it) before RAII ~ScopedTempDir removes it.
        static std::atomic<uint64_t> counter{0};
        const fs::path base = fs::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            const uint64_t seq  = counter.fetch_add(1u, std::memory_order_relaxed);
            const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^
                                  (seq * 0x9e3779b97f4a7c15ull) ^
                                  (static_cast<uint64_t>(attempt) * 0xbf58476d1ce4e5b9ull) ^ 0x4810e5acull;
            fs::path cand = base / ("maya_h10_exact_" + std::to_string(salt));
            std::error_code ec;
            if (fs::create_directory(cand, ec) && !ec) {
                dir = std::move(cand);
                owned = true;
                return;
            }
        }
        throw std::runtime_error("exact_suite: failed to acquire a unique temporary workspace");
    }
    ~ScopedTempDir() {
        if (!owned || dir.empty()) return;
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    ScopedTempDir(const ScopedTempDir &)            = delete;
    ScopedTempDir &operator=(const ScopedTempDir &) = delete;

    std::string file(const std::string &name) const { return (dir / name).u8string(); }
};

// ---------------------------------------------------------------------------
// Deterministic mini GGUF writers (all 6 in-scope models + mini mmproj)
// ---------------------------------------------------------------------------
struct MiniTensor {
    std::string          name;
    std::vector<int64_t> ne;
    std::vector<uint8_t> bytes;
    uint32_t             type = q4::T_F32;
};

MiniTensor make_bf16_tensor(const std::string &name, const std::vector<int64_t> &ne) {
    MiniTensor t;
    t.name = name;
    t.ne   = ne;
    t.type = q4::T_BF16;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    t.bytes.resize(static_cast<size_t>(n) * 2u);
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : name) h = (h ^ c) * 1099511628211ull;
    const double scale =
        ne.size() >= 2 && ne[0] > 0 ? (0.30 / std::sqrt(static_cast<double>(ne[0]))) : 0.05;
    for (int64_t i = 0; i < n; ++i) {
        uint64_t x = h ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 13u);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        const double u = static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
        const float v = static_cast<float>(scale * u);
        const uint16_t bf = static_cast<uint16_t>(float_bits(v) >> 16);
        t.bytes[static_cast<size_t>(i) * 2u + 0u] = static_cast<uint8_t>(bf & 0xffu);
        t.bytes[static_cast<size_t>(i) * 2u + 1u] = static_cast<uint8_t>((bf >> 8) & 0xffu);
    }
    return t;
}

MiniTensor make_f32_tensor(const std::string &name, const std::vector<int64_t> &ne) {
    MiniTensor t;
    t.name = name;
    t.ne   = ne;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : name) h = (h ^ c) * 1099511628211ull;
    const bool is_norm = name.find("norm") != std::string::npos;
    const bool is_ssm_a = name.find("ssm_a") != std::string::npos;
    const double scale =
        ne.size() >= 2 && ne[0] > 0 ? (0.30 / std::sqrt(static_cast<double>(ne[0]))) : 0.05;
    for (int64_t i = 0; i < n; ++i) {
        uint64_t x = h ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 13u);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        const double u = static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
        float v = 0.0f;
        if (is_norm) {
            v = static_cast<float>(1.0 + 0.02 * u);
        } else if (is_ssm_a) {
            v = static_cast<float>(-0.5 - 0.25 * std::fabs(u));
        } else {
            v = static_cast<float>(scale * u);
        }
        std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &v, 4u);
    }
    return t;
}

class MiniKv {
public:
    std::vector<uint8_t> buf;
    uint64_t             count = 0;

    void put_u32(uint32_t v) {
        for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_f32(float v) { put_u32(float_bits(v)); }
    void put_str(const std::string &s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void u32(const std::string &k, uint32_t v) {
        put_str(k);
        put_u32(4u);
        put_u32(v);
        ++count;
    }
    void f32(const std::string &k, float v) {
        put_str(k);
        put_u32(6u);
        put_f32(v);
        ++count;
    }
    void boolean(const std::string &k, bool v) {
        put_str(k);
        put_u32(7u);
        buf.push_back(v ? 1u : 0u);
        ++count;
    }
    void str(const std::string &k, const std::string &v) {
        put_str(k);
        put_u32(8u);
        put_str(v);
        ++count;
    }
    void u32_arr(const std::string &k, const std::vector<uint32_t> &vals) {
        put_str(k);
        put_u32(9u);
        put_u32(4u);
        put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
    void bool_arr(const std::string &k, const std::vector<uint8_t> &vals) {
        put_str(k);
        put_u32(9u);
        put_u32(7u);
        put_u64(vals.size());
        for (uint8_t v : vals) buf.push_back(v ? 1u : 0u);
        ++count;
    }
};

void write_mini_gguf(const std::string &path, MiniKv kv, const std::vector<MiniTensor> &tensors) {
    constexpr uint64_t kAlign = 32u;
    kv.u32("general.alignment", static_cast<uint32_t>(kAlign));
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    auto push_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    push_u32(0x46554747u);  // "GGUF"
    push_u32(3u);
    push_u64(tensors.size());
    push_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());

    uint64_t offset = 0;
    for (const auto &t : tensors) {
        push_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        push_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(static_cast<uint64_t>(d));
        push_u32(t.type);
        push_u64(offset);
        offset += (t.bytes.size() + kAlign - 1u) / kAlign * kAlign;
    }
    while (out.size() % kAlign) out.push_back(0u);
    for (const auto &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % kAlign) out.push_back(0u);
    }

    std::ofstream f(fs::u8path(path), std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("exact_suite: cannot open temp GGUF for write: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!f) throw std::runtime_error("exact_suite: cannot write temp GGUF: " + path);
}

struct PluginRecipeCase {
    const char                 *id;
    const char                 *arch;
    const char                 *prefix;
    uint32_t                    caps;
    maya::recipe::layer_recipe  layers[4];
};

const PluginRecipeCase kPluginCases[] = {
    {"ik2", "inkling2", "ik2",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias |
                            maya::recipe::flag_l2_clip)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)}}},
    {"nemochonk", "nemochonk", "nemochonk",
     maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)}}},
    {"glm53", "glm53", "glm53",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)}}},
    {"ds4", "deepseek4", "ds4",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)}}},
    {"hy4", "hy4_flash", "hy4",
     maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias | maya::recipe::flag_l2_clip)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)}}},
};

void write_plugin_fixture(const std::string &path, const PluginRecipeCase &rc) {
    uint32_t hc = 0;
    for (int i = 0; i < 4; ++i) {
        if ((rc.layers[i].flags & maya::recipe::flag_hc) != 0) hc = 4u;
    }
    maya::recipe::model_config_view v{};
    v.n_layer       = 4u;
    v.n_embd        = kE;
    v.n_head        = kH;
    v.n_kv_head     = kKVH;
    v.head_dim      = kHD;
    v.n_expert      = kNE;
    v.n_expert_used = kNEU;
    v.n_ff          = kNFF;
    v.n_shared      = kNS;
    v.hc_mult       = hc;
    v.n_rot         = kROT;
    v.n_vocab       = kVocab;
    v.window        = kWin;
    v.capabilities  = rc.caps;
    v.layers        = rc.layers;

    const std::string p = std::string(rc.prefix) + ".";
    MiniKv kv;
    kv.str("general.architecture", rc.arch);
    kv.str("general.name", std::string("exact-suite-") + rc.id);
    kv.str("maya.meta_prefix", rc.prefix);
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "{{ prompt }}");
    kv.u32(p + "vocab_size", kVocab);
    kv.u32(p + "block_count", 4u);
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
    kv.str(p + "kv_format", maya::recipe::kv_format_name(rc.layers[0].kv_format));
    std::vector<uint8_t> recr(4, 0), side(4, 0);
    for (int i = 0; i < 4; ++i) {
        recr[static_cast<size_t>(i)] = rc.layers[i].mixer == maya::recipe::mixer_kda ? 1u : 0u;
        side[static_cast<size_t>(i)] =
            (rc.layers[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0 ? 1u : 0u;
    }
    kv.bool_arr("maya.layer_is_recurrent", recr);
    kv.bool_arr("maya.layer_is_side", side);

    std::vector<MiniTensor> tensors;
    for (uint32_t il = 0; il < 4u; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(v, il, list, 48u);
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<int64_t> dims;
            for (uint32_t d = 0; d < list[i].rank; ++d) dims.push_back(list[i].dims[d]);
            tensors.push_back(make_f32_tensor(list[i].name, dims));
        }
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(v, globals, 3u);
    for (uint32_t i = 0; i < g; ++i) {
        std::vector<int64_t> dims;
        for (uint32_t d = 0; d < globals[i].rank; ++d) dims.push_back(globals[i].dims[d]);
        tensors.push_back(make_f32_tensor(globals[i].name, dims));
    }
    write_mini_gguf(path, std::move(kv), tensors);
}

void write_qwen4moe_fixture(const std::string &path) {
    // Minimal valid Qwen4 MoE (qwen4exp) GGUF:
    // 2 trunk layers (blk.0 GDN recurrent, blk.1 full attention QSA) + 1 MTP block (blk.2).
    constexpr uint32_t E          = kE;
    constexpr uint32_t hc         = 2u;
    constexpr uint32_t hc_dim     = E * hc;
    constexpr uint32_t hc_lr      = 8u;
    constexpr uint32_t n_head     = 2u;
    constexpr uint32_t n_head_kv  = 1u;
    constexpr uint32_t hd         = 32u;
    constexpr uint32_t n_rot      = 16u;
    constexpr uint32_t n_expert   = 4u;
    constexpr uint32_t n_used     = 2u;
    constexpr uint32_t ff_exp     = 32u;
    constexpr uint32_t ff_shexp   = 32u;
    constexpr uint32_t ssm_conv   = 4u;
    constexpr uint32_t ssm_state  = 16u;
    constexpr uint32_t ssm_dt     = 2u;
    constexpr uint32_t ssm_grp    = 1u;
    constexpr uint32_t ssm_inner  = ssm_state * ssm_dt;  // 32
    constexpr uint32_t key_dim    = ssm_state * ssm_grp; // 16
    constexpr uint32_t conv_dim   = 2u * key_dim + ssm_inner;  // 64
    constexpr uint32_t idx_heads  = 2u;
    constexpr uint32_t idx_dim    = 16u;
    constexpr uint32_t idx_topk   = 8u;
    constexpr uint32_t L_all      = 3u;  // 2 trunk + 1 MTP
    constexpr uint32_t L_mtp      = 1u;

    MiniKv kv;
    kv.str("general.architecture", "qwen4exp");
    kv.str("general.name", "exact-suite-qwen4moe");
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "<think></think><|im_start|>tool");
    kv.u32("qwen4exp.context_length", 256u);
    kv.u32("qwen4exp.embedding_length", E);
    kv.u32("qwen4exp.block_count", L_all);
    kv.u32("qwen4exp.nextn_predict_layers", L_mtp);
    kv.f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.u32("qwen4exp.expert_count", n_expert);
    kv.u32("qwen4exp.expert_used_count", n_used);
    kv.u32("qwen4exp.expert_feed_forward_length", ff_exp);
    kv.u32("qwen4exp.expert_shared_feed_forward_length", ff_shexp);
    kv.u32("qwen4exp.attention.head_count", n_head);
    kv.u32("qwen4exp.attention.head_count_kv", n_head_kv);
    kv.u32("qwen4exp.attention.key_length", hd);
    kv.u32("qwen4exp.attention.value_length", hd);
    kv.u32("qwen4exp.rope.dimension_count", n_rot);
    kv.u32_arr("qwen4exp.rope.dimension_sections", {4u, 2u, 2u, 0u});
    kv.f32("qwen4exp.rope.freq_base", 1000000.0f);
    kv.u32("qwen4exp.ssm.conv_kernel", ssm_conv);
    kv.u32("qwen4exp.ssm.inner_size", ssm_inner);
    kv.u32("qwen4exp.ssm.state_size", ssm_state);
    kv.u32("qwen4exp.ssm.time_step_rank", ssm_dt);
    kv.u32("qwen4exp.ssm.group_count", ssm_grp);
    kv.u32("qwen4exp.hyper_connection.count", hc);
    kv.u32("qwen4exp.hyper_connection.low_rank", hc_lr);
    kv.u32("qwen4exp.attention.indexer.head_count", idx_heads);
    kv.u32("qwen4exp.attention.indexer.key_length", idx_dim);
    kv.u32("qwen4exp.attention.indexer.top_k", idx_topk);
    kv.u32_arr("qwen4exp.attention.compress_ratios", {0u, 4u, 4u});
    kv.u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 0u});

    std::vector<MiniTensor> tensors;
    auto add = [&](const std::string &name, std::initializer_list<int64_t> dims) {
        tensors.push_back(make_f32_tensor(name, std::vector<int64_t>(dims)));
    };
    add("token_embd.weight", {E, kVocab});
    add("output.weight", {E, kVocab});
    add("output_hc_norm.weight", {E, hc});
    add("output_hc_down.weight", {hc_dim, hc_lr});
    add("output_hc_up.weight", {hc_lr, hc_dim});

    const int64_t nq  = static_cast<int64_t>(hd) * static_cast<int64_t>(n_head);
    const int64_t nkv = static_cast<int64_t>(hd) * static_cast<int64_t>(n_head_kv);
    for (uint32_t il = 0; il < L_all; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        add(b + "hc_attn_norm.weight", {E, hc});
        add(b + "hc_attn_up.weight", {hc_lr, hc_dim});
        add(b + "hc_attn_down_inject.weight", {hc_dim, hc_lr + hc});
        add(b + "hc_ffn_norm.weight", {E, hc});
        add(b + "hc_ffn_up.weight", {hc_lr, hc_dim});
        add(b + "hc_ffn_down_inject.weight", {hc_dim, hc_lr + hc});

        if (il == 0u) {
            add(b + "attn_qkv_gate.weight", {E, conv_dim + ssm_inner});
            add(b + "ssm_conv1d.weight", {ssm_conv, conv_dim});
            add(b + "ssm_dt.bias", {ssm_dt});
            add(b + "ssm_a", {ssm_dt});
            add(b + "ssm_beta_alpha.weight", {E, 2 * ssm_dt});
            add(b + "ssm_norm.weight", {ssm_state});
            add(b + "ssm_out.weight", {ssm_inner, E});
        } else {
            add(b + "attn_q.weight", {E, 2 * nq});
            add(b + "attn_k.weight", {E, nkv});
            add(b + "attn_v.weight", {E, nkv});
            add(b + "attn_output.weight", {nq, E});
            add(b + "attn_q_norm.weight", {hd});
            add(b + "attn_k_norm.weight", {hd});
            add(b + "indexer.q_proj.weight", {E, idx_heads * idx_dim});
            add(b + "indexer.k_proj.weight", {E, idx_dim});
            add(b + "indexer.q_norm.weight", {idx_dim});
            add(b + "indexer.k_norm.weight", {idx_dim});
        }

        add(b + "ffn_gate_inp.weight", {E, n_expert});
        add(b + "ffn_down_exps.weight", {ff_exp, E, n_expert});
        add(b + "ffn_gate_up_exps.weight", {E, 2 * ff_exp, n_expert});
        add(b + "ffn_gate_inp_shexp.weight", {E});
        add(b + "ffn_gate_shexp.weight", {E, ff_shexp});
        add(b + "ffn_up_shexp.weight", {E, ff_shexp});
        add(b + "ffn_down_shexp.weight", {ff_shexp, E});

        if (il == 2u) {
            add(b + "nextn.eh_proj.weight", {2 * E, E});
            add(b + "nextn.enorm.weight", {E});
            add(b + "nextn.hnorm.weight", {E, hc});
            add(b + "nextn.hc_head_norm.weight", {E, hc});
            add(b + "nextn.hc_head_down.weight", {hc_dim, hc_lr});
            add(b + "nextn.hc_head_up.weight", {hc_lr, hc_dim});
        }
    }
    write_mini_gguf(path, std::move(kv), tensors);
}

void write_mini_mmproj(const std::string &path, uint32_t proj_dim, uint32_t patch, uint32_t merge) {
    MiniKv kv;
    kv.str("general.architecture", "clip");
    kv.str("general.name", "exact-suite-mmproj");
    kv.str("clip.vision.projector_type", "inkling2v");
    kv.u32("clip.vision.projection_dim", proj_dim);
    kv.u32("clip.vision.patch_size", patch);
    kv.u32("clip.vision.spatial_merge_size", merge);
    kv.u32("clip.vision.image_size", patch * merge * 4u);
    kv.boolean("clip.has_vision_encoder", true);
    write_mini_gguf(path, std::move(kv),
                    {make_f32_tensor("v.patch_embd.weight", {static_cast<int64_t>(proj_dim)})});
}

// ---------------------------------------------------------------------------
// Host-backed accounting q4_dev_ops (supports multi-device, StepGraph capture
// & replay, GpuStore, MultiGpuAllReduce, and leak accounting).
// ---------------------------------------------------------------------------
class AccountingDevOps final : public q4_dev_ops {
public:
    explicit AccountingDevOps(int n_devs = 1, bool graphs_supported = true)
        : n_devs_(std::max(1, n_devs)), graphs_supported_(graphs_supported) {}

    ~AccountingDevOps() override = default;

    int n_devices() const override { return n_devs_; }

    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index      = dev;
        di.backend    = "emu";
        di.name       = "ExactSuiteHostDevice";
        di.arch       = "emu32";
        di.warp       = 32;
        di.n_cu       = 64;
        di.mem_total  = 16ull << 30;
        di.mem_free   = 14ull << 30;
        di.max_alloc  = 4ull << 30;
        di.integrated = false;
        di.graphs     = graphs_supported_;
        return di;
    }

    void *alloc(int, size_t bytes, q4_mem kind) override {
        const size_t sz = bytes == 0 ? 1u : bytes;
        void *p = std::calloc(1u, sz);
        if (!p) throw std::bad_alloc();
        allocs_[p] = {sz, kind};
        ++live_allocs;
        live_bytes += sz;
        if (kind == q4_mem::device) live_vram_bytes += sz;
        return p;
    }

    void release(int, void *p, q4_mem) override {
        if (!p) return;
        auto it = allocs_.find(p);
        if (it == allocs_.end()) {
            throw std::runtime_error("AccountingDevOps: double-free or unknown pointer");
        }
        const size_t sz   = it->second.bytes;
        const q4_mem kind = it->second.kind;
        allocs_.erase(it);
        std::free(p);
        --live_allocs;
        live_bytes -= sz;
        if (kind == q4_mem::device) live_vram_bytes -= sz;
    }

    void copy(const q4_launch &, void *dst, const void *src, size_t n) override {
        if (in_capture_) {
            captured_ops_.push_back([dst, src, n] {
                if (n > 0) std::memcpy(dst, src, n);
            });
        } else {
            if (n > 0) std::memcpy(dst, src, n);
        }
    }

    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }

    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (in_capture_) {
            captured_ops_.push_back([dst, byte, n] {
                if (n > 0) std::memset(dst, byte, n);
            });
        } else {
            if (n > 0) std::memset(dst, byte, n);
        }
    }

    int event_record(const q4_launch &) override {
        const int id = next_event_id_++;
        live_events_[id] = true;
        return id;
    }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int ev) override { live_events_.erase(ev); }
    void sync(const q4_launch &) override {}

    void graph_begin(const q4_launch &) override {
        if (in_capture_) throw std::runtime_error("AccountingDevOps: nested graph_begin");
        in_capture_ = true;
        captured_ops_.clear();
    }

    int graph_end(const q4_launch &) override {
        if (!in_capture_) throw std::runtime_error("AccountingDevOps: graph_end without begin");
        in_capture_ = false;
        const int id = next_graph_id_++;
        graphs_[id] = std::move(captured_ops_);
        captured_ops_.clear();
        return id;
    }

    void graph_launch(const q4_launch &, int graph) override {
        auto it = graphs_.find(graph);
        if (it == graphs_.end()) throw std::runtime_error("AccountingDevOps: invalid graph handle");
        for (const auto &fn : it->second) fn();
    }

    void graph_free(int graph) override { graphs_.erase(graph); }

    // Record a custom host closure when capturing, or run immediately in eager mode.
    void enqueue_host_op(std::function<void()> fn) {
        if (in_capture_) {
            captured_ops_.push_back(std::move(fn));
        } else {
            fn();
        }
    }

    bool argmax_rows(const q4_launch &, const float *logits, int32_t n_rows, int32_t n_vocab,
                     void *, int32_t *out_dev) override {
        if (!logits || !out_dev || n_rows <= 0 || n_vocab <= 0) return false;
        auto work = [logits, n_rows, n_vocab, out_dev] {
            for (int32_t r = 0; r < n_rows; ++r) {
                const float *row = logits + static_cast<size_t>(r) * static_cast<size_t>(n_vocab);
                int32_t best = 0;
                float   bv   = row[0];
                bool    bad  = false;
                for (int32_t i = 0; i < n_vocab; ++i) {
                    if (!std::isfinite(row[i])) {
                        bad = true;
                        break;
                    }
                    if (row[i] > bv) {
                        bv   = row[i];
                        best = i;
                    }
                }
                out_dev[r] = bad ? -1 : best;
            }
        };
        enqueue_host_op(std::move(work));
        return true;
    }

    void elem(const q4_launch &, const q4a_elem &a) override {
        if (a.op == q4_elem_add && a.a && a.b && a.y) {
            for (int r = 0; r < a.rows; ++r) {
                for (int j = 0; j < a.n; ++j) {
                    a.y[static_cast<size_t>(r) * a.ldy + j] =
                        a.a[static_cast<size_t>(r) * a.lda + j] +
                        a.b[static_cast<size_t>(r) * a.ldb + j];
                }
            }
        }
    }

    // Unused pure virtual stubs.
    void mm(const q4_launch &, const q4a_mm &) override {}
    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void norm(const q4_launch &, const q4a_norm &) override {}
    void rope(const q4_launch &, const q4a_rope &) override {}
    void steer(const q4_launch &, const q4a_steer &) override {}
    void hc_up_mix(const q4_launch &, const q4a_hc &) override {}
    void hc_combine(const q4_launch &, const q4a_hc &) override {}
    void router(const q4_launch &, const q4a_router &) override {}
    void moe_count(const q4_launch &, const q4a_moe &) override {}
    void moe_scan(const q4_launch &, const q4a_moe &) override {}
    void moe_fill(const q4_launch &, const q4a_moe &) override {}
    void moe_up(const q4_launch &, const q4a_moe &) override {}
    void moe_down(const q4_launch &, const q4a_moe &) override {}
    void attn_prep(const q4_launch &, const q4a_attn_prep &) override {}
    void qsa_pool(const q4_launch &, const q4a_qsa &) override {}
    void qsa_score(const q4_launch &, const q4a_qsa &) override {}
    void qsa_topk(const q4_launch &, const q4a_qsa &) override {}
    void attn(const q4_launch &, const q4a_attn &) override {}
    void attn_merge(const q4_launch &, const q4a_attn &) override {}
    void gdn_conv(const q4_launch &, const q4a_gdn &) override {}
    void gdn_prep(const q4_launch &, const q4a_gdn &) override {}
    void gdn_scan(const q4_launch &, const q4a_gdn &) override {}
    void gdn_wy(const q4_launch &, const q4a_gdn &) override {}
    void gdn_out(const q4_launch &, const q4a_gdn &) override {}
    void ple_gate(const q4_launch &, const q4a_ple &) override {}
    void ple_conv(const q4_launch &, const q4a_ple &) override {}
    void embed(const q4_launch &, const q4a_head &) override {}
    void mtp_in(const q4_launch &, const q4a_head &) override {}
    void draft_pick(const q4_launch &, const q4a_head &) override {}
    void decode_rows(const q4_launch &, const q4a_mm &) override {}
    void selftest(const q4_launch &, const q4a_selftest &) override {}

    int64_t live_allocs     = 0;
    size_t  live_bytes      = 0;
    size_t  live_vram_bytes = 0;
    size_t  live_graphs() const { return graphs_.size(); }
    size_t  live_events() const { return live_events_.size(); }

    void release_all_for_cleanup() noexcept {
        for (auto &kv : allocs_) std::free(kv.first);
        allocs_.clear();
        graphs_.clear();
        live_events_.clear();
        live_allocs     = 0;
        live_bytes      = 0;
        live_vram_bytes = 0;
    }

private:
    struct AllocInfo {
        size_t bytes = 0;
        q4_mem kind  = q4_mem::device;
    };

    int  n_devs_           = 1;
    bool graphs_supported_ = true;
    bool in_capture_       = false;
    int  next_graph_id_    = 1;
    int  next_event_id_    = 1;
    std::vector<std::function<void()>>                    captured_ops_;
    std::unordered_map<int, std::vector<std::function<void()>>> graphs_;
    std::unordered_map<int, bool>                         live_events_;
    std::unordered_map<void *, AllocInfo>                 allocs_;
};

// ---------------------------------------------------------------------------
// Thin proxy backend to exercise MTP speculative draft/verify/rollback
// on plug-in models (which delegate drafting to external/attached drafters).
// ---------------------------------------------------------------------------
class ProxyMtpBackend final : public q4::backend {
public:
    explicit ProxyMtpBackend(q4::backend &inner) : inner_(inner), info_(inner.info()) {
        info_.mtp = true;
    }

    const q4::backend_info &info() const override { return info_; }
    q4::backend_memory      memory() const override { return inner_.memory(); }
    q4::backend_counters    counters() const override { return inner_.counters(); }
    int32_t                 seq_new() override { return inner_.seq_new(); }
    void                    seq_free(int32_t seq) override { inner_.seq_free(seq); }
    void                    seq_clear(int32_t seq) override { inner_.seq_clear(seq); }
    void                    seq_copy(int32_t src, int32_t dst) override { inner_.seq_copy(src, dst); }
    int64_t                 seq_len(int32_t seq) const override { return inner_.seq_len(seq); }
    q4::append_result       append(int32_t seq, const q4::seq_input &in, const q4::append_options &opt) override {
        return inner_.append(seq, in, opt);
    }
    bool              grouped_verify() const override { return inner_.grouped_verify(); }
    void              append_batch(const std::vector<q4::append_entry> &entries) override {
        inner_.append_batch(entries);
    }
    void              step_batch(const std::vector<q4::step_input> &in) override { inner_.step_batch(in); }
    q4::restore_point rp_take(int32_t seq) override { return inner_.rp_take(seq); }
    void              rp_free(int32_t rp) override { inner_.rp_free(rp); }
    void              seq_restore(int32_t seq, int32_t rp) override { inner_.seq_restore(seq, rp); }
    void              window_keep(int32_t seq, int64_t len) override { inner_.window_keep(seq, len); }
    bool              state_io() const override { return inner_.state_io(); }
    void              seq_write(int32_t seq, std::vector<uint8_t> &out) const override { inner_.seq_write(seq, out); }
    void              seq_read(int32_t seq, const uint8_t *data, size_t n) override { inner_.seq_read(seq, data, n); }
    void              rp_write(int32_t rp, std::vector<uint8_t> &out) const override { inner_.rp_write(rp, out); }
    q4::restore_point rp_read(const uint8_t *data, size_t n) override { return inner_.rp_read(data, n); }

    int32_t draft(int32_t, int32_t last, int32_t n_max, float, std::vector<int32_t> &out) override {
        out.clear();
        const int32_t n  = std::min<int32_t>(n_max, 3);
        const int32_t nv = static_cast<int32_t>(info_.n_vocab);
        for (int32_t i = 0; i < n; ++i) {
            out.push_back((last + i + 1) % nv);
        }
        return n;
    }

private:
    q4::backend     &inner_;
    q4::backend_info info_;
};

// ---------------------------------------------------------------------------
// Blocking pipe streambufs for deterministic serve_session STOP/isolation tests
// ---------------------------------------------------------------------------
class SyncPipeBuf final : public maya::exec::InterruptibleStreamBuf {
public:
    void push(const std::string &text) {
        std::lock_guard<std::mutex> lk(mu_);
        for (char c : text) q_.push_back(c);
        cv_.notify_all();
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }
    void interrupt_read() noexcept override {
        try { close(); } catch (...) {}
    }

protected:
    int_type underflow() override {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !q_.empty() || closed_; });
        if (q_.empty()) return traits_type::eof();
        ch_ = q_.front();
        q_.pop_front();
        setg(&ch_, &ch_, &ch_ + 1);
        return traits_type::to_int_type(ch_);
    }

private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::deque<char>        q_;
    bool                    closed_ = false;
    char                    ch_     = 0;
};

class SyncOutBuf final : public std::streambuf {
public:
    bool wait_line(std::string &out, const std::string &prefix) {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            while (!lines_.empty()) {
                std::string l = std::move(lines_.front());
                lines_.pop_front();
                all_ += l + "\n";
                if (l.size() >= prefix.size() && l.compare(0, prefix.size(), prefix) == 0) {
                    out = l;
                    return true;
                }
            }
            if (closed_) return false;
            cv_.wait(lk);
        }
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }
    std::string full_text() {
        std::lock_guard<std::mutex> lk(mu_);
        while (!lines_.empty()) {
            all_ += lines_.front() + "\n";
            lines_.pop_front();
        }
        return all_;
    }

protected:
    int_type overflow(int_type c) override {
        if (c == traits_type::eof()) return traits_type::not_eof(c);
        const char ch = static_cast<char>(c);
        std::lock_guard<std::mutex> lk(mu_);
        if (ch == '\n') {
            lines_.push_back(std::move(cur_));
            cur_.clear();
            cv_.notify_all();
        } else {
            cur_.push_back(ch);
        }
        return c;
    }

private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::string             cur_;
    std::deque<std::string> lines_;
    std::string             all_;
    bool                    closed_ = false;
};

// ---------------------------------------------------------------------------
// Fixture handle wrapping either qwen4moe or one of the 5 plug-in models
// ---------------------------------------------------------------------------
struct ModelFixture {
    std::string                   model_id;
    std::string                   architecture;
    std::string                   model_path;
    std::string                   mmproj_path;
    bool                          vision_supported = false;
    maya_kv_format                kv_format        = MAYA_KV_F16;
    std::unique_ptr<q4::model>    q4_mod;
    std::unique_ptr<q4::backend>  be;
};

struct ExactSuiteFixtureInst {
    maya::recipe::model_config_view cfg{};
    maya::recipe::layer_recipe      layers[4]{};
};

struct StatelessRecipeTable {
    template <size_t CI>
    static int create_idx(const maya_core_v1 *, const maya_model_files *files, maya_arch **out, maya_err *err) {
        auto write_err = [&](const std::string &msg) {
            if (err) std::snprintf(err->message, sizeof(err->message), "%s", msg.c_str());
        };
        try {
            if (!files || !files->gguf || !out) {
                write_err("missing fixture gguf");
                return -1;
            }
            const PluginRecipeCase &spec = kPluginCases[CI];
            auto *inst = new ExactSuiteFixtureInst();
            maya::recipe::model_config_view defaults{};
            defaults.n_layer       = 4u;
            defaults.n_embd        = kE;
            defaults.n_head        = kH;
            defaults.n_kv_head     = kKVH;
            defaults.head_dim      = kHD;
            defaults.n_expert      = kNE;
            defaults.n_expert_used = kNEU;
            defaults.n_ff          = kNFF;
            defaults.n_shared      = kNS;
            defaults.n_rot         = kROT;
            defaults.n_vocab       = kVocab;
            defaults.window        = kWin;
            defaults.capabilities  = spec.caps;
            maya::recipe::parse_metadata(*files->gguf, spec.prefix, defaults,
                                         spec.layers, 4u, &inst->cfg, inst->layers);
            *out = reinterpret_cast<maya_arch *>(inst);
            return 0;
        } catch (const std::exception &e) {
            write_err(e.what());
            return -1;
        }
    }

    static const maya_module_v1 *entry_for_index(size_t idx) {
        static const auto make_for = [](size_t k) -> maya_module_v1 {
            auto make_create = [](size_t ci) -> int (*)(const maya_core_v1 *, const maya_model_files *, maya_arch **, maya_err *) {
                switch (ci) {
                    case 0: return &create_idx<0>;
                    case 1: return &create_idx<1>;
                    case 2: return &create_idx<2>;
                    case 3: return &create_idx<3>;
                    case 4: return &create_idx<4>;
                    default: return nullptr;
                }
            };
            return maya_module_v1{
                MAYA_MODULE_ABI_MAJOR,
                MAYA_MODULE_ABI_MINOR,
                sizeof(maya_module_v1),
                "exact-suite-recipe-fixture",
                "1.0",
                "exact-suite-recipe-fixture",
                [](const maya_file_view *, maya_probe_result *out) -> int {
                    if (out) out->score = 1;
                    return 0;
                },
                make_create(k),
                [](maya_arch *a) { delete reinterpret_cast<ExactSuiteFixtureInst *>(a); },
                [](maya_arch *a, maya_geometry *g) -> int {
                    return a ? maya::recipe::geometry_of(reinterpret_cast<const ExactSuiteFixtureInst *>(a)->cfg, g) : -1;
                },
                [](maya_arch *a, maya_binder *b) -> int {
                    return a ? maya::recipe::bind_tensors(reinterpret_cast<const ExactSuiteFixtureInst *>(a)->cfg, b) : -1;
                },
                [](maya_arch *a, maya_state_layout *s) -> int {
                    return a ? maya::recipe::state_of(reinterpret_cast<const ExactSuiteFixtureInst *>(a)->cfg, s) : -1;
                },
                [](maya_arch *a, maya_step *s, const maya_ops_v1 *ops) -> int {
                    return (a && ops)
                               ? maya::recipe::forward_graph(reinterpret_cast<const ExactSuiteFixtureInst *>(a)->cfg, s, *ops)
                               : -1;
                },
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            };
        };
        static const maya_module_v1 kMods[5] = {
            make_for(0), make_for(1), make_for(2), make_for(3), make_for(4)
        };
        return idx < 5u ? &kMods[idx] : nullptr;
    }

    template <size_t CI>
    static const maya_module_v1 *entry_fn(uint32_t abi) {
        return abi == MAYA_MODULE_ABI_MAJOR ? entry_for_index(CI) : nullptr;
    }

    static maya_module_entry_fn entry_ptr_for_index(size_t idx) {
        switch (idx) {
            case 0: return &entry_fn<0>;
            case 1: return &entry_fn<1>;
            case 2: return &entry_fn<2>;
            case 3: return &entry_fn<3>;
            case 4: return &entry_fn<4>;
            default: return nullptr;
        }
    }
};

// Stateless per-instance CPU q4::backend over StatelessRecipeTable + maya::e2e::cpu_model
// for synthetic 4-layer recipe invariants (zero global mutable state; production modules
// stay strict and refuse synthetic 4-layer recipes).
class RecipeFixtureCpuBackend final : public q4::backend {
public:
    RecipeFixtureCpuBackend(size_t case_idx, const PluginRecipeCase &rc, const std::string &model_path,
                            int n_threads, int n_seq_max, bool vision_supported)
        : vision_supported_(vision_supported),
          lender_(maya::vision::lend_config{0u, vision_supported ? (16ull << 20) : 0ull, 0ull,
                                            vision_supported ? (16ull << 20) : 0ull}) {
        src_   = maya::loader::gguf_source::open(model_path);
        files_ = maya::loader::make_model_files(*src_);
        const std::string manifest_json =
            std::string("{\"schema\":1,\"id\":\"exact-suite-recipe-fixture\",\"display_name\":\"Exact Suite Recipe Fixture\","
                        "\"module_abi\":{\"major\":1,\"minor\":0},\"module_version\":\"1.0\","
                        "\"formats\":[\"gguf\"],\"gguf_architecture\":[\"") +
            rc.arch + "\"]}";
        reg_.builtin(manifest_json.c_str(), StatelessRecipeTable::entry_ptr_for_index(case_idx));
        mod_  = reg_.open("exact-suite-recipe-fixture");
        inst_ = maya::loader::create(mod_, nullptr, &files_->files);
        geom_ = maya::loader::read_geometry(*src_);
        binder_ = std::make_unique<maya::loader::role_binder>(*src_, files_->files.n_layer);
        if (binder_->bind(mod_, inst_.get(), geom_) != 0) {
            throw std::runtime_error("RecipeFixtureCpuBackend binder failed: " + binder_->error());
        }
        cpu_ = std::make_unique<maya::e2e::cpu_model>(mod_, inst_.get(), *src_, *binder_, files_->files.n_layer, geom_);
        info_.name        = "exact-suite-recipe-cpu";
        info_.description = std::string("recipe fixture cpu (") + rc.id + ")";
        info_.n_vocab     = cpu_->n_vocab();
        info_.n_embd      = static_cast<uint32_t>(geom_.n_embd > 0 ? geom_.n_embd : kE);
        info_.n_ctx       = 128;
        info_.n_seq_max   = std::max(1, n_seq_max);
        info_.n_threads   = std::max(1, n_threads);
        info_.kv_type     = maya::recipe::kv_format_name(rc.layers[0].kv_format);
        info_.mtp         = (rc.caps & maya::recipe::cap_mtp) != 0;
        info_.embd_input  = vision_supported;
        seqs_.resize(static_cast<size_t>(info_.n_seq_max));
    }

    const q4::backend_info &info() const override { return info_; }
    q4::backend_memory memory() const override { return {}; }
    q4::backend_counters counters() const override { return counters_; }

    int32_t seq_new() override {
        for (size_t i = 0; i < seqs_.size(); ++i) {
            if (!seqs_[i].used) {
                seqs_[i].used = true;
                seqs_[i].len  = 0;
                cpu_->select_slot(static_cast<uint32_t>(i));
                cpu_->reset();
                return static_cast<int32_t>(i);
            }
        }
        throw q4::error("RecipeFixtureCpuBackend: no free sequence slot");
    }

    void seq_free(int32_t seq) override {
        if (seq >= 0 && static_cast<size_t>(seq) < seqs_.size() && seqs_[static_cast<size_t>(seq)].used) {
            cpu_->free_slot(static_cast<uint32_t>(seq));
            seqs_[static_cast<size_t>(seq)].used = false;
            seqs_[static_cast<size_t>(seq)].len  = 0;
        }
    }

    void seq_clear(int32_t seq) override {
        require_seq(seq);
        cpu_->select_slot(static_cast<uint32_t>(seq));
        cpu_->reset();
        seqs_[static_cast<size_t>(seq)].len = 0;
    }

    void seq_copy(int32_t src, int32_t dst) override {
        require_seq(src);
        require_seq(dst);
        if (src == dst) return;
        cpu_->copy_slot(static_cast<uint32_t>(src), static_cast<uint32_t>(dst));
        seqs_[static_cast<size_t>(dst)].len = seqs_[static_cast<size_t>(src)].len;
    }

    int64_t seq_len(int32_t seq) const override {
        require_seq(seq);
        return seqs_[static_cast<size_t>(seq)].len;
    }

    q4::append_result append(int32_t seq, const q4::seq_input &in, const q4::append_options &opt) override {
        require_seq(seq);
        if (in.n < 0 || !in.tokens) throw q4::error("RecipeFixtureCpuBackend: invalid input");
        auto &slot = seqs_[static_cast<size_t>(seq)];
        if (slot.len + in.n > info_.n_ctx) throw q4::error("RecipeFixtureCpuBackend: context exceeded");
        for (int64_t i = 0; i < in.n; ++i) {
            if (in.tokens[i] < 0 || static_cast<uint32_t>(in.tokens[i]) >= info_.n_vocab) {
                throw q4::error("RecipeFixtureCpuBackend: token out of range");
            }
        }
        cpu_->select_slot(static_cast<uint32_t>(seq));
        q4::append_result ar{};
        if (opt.logits_out) opt.logits_out->clear();
        if (opt.argmax_out) opt.argmax_out->clear();
        const uint32_t nv = info_.n_vocab;
        if (opt.logits == q4::logits_mode::all && opt.logits_out) {
            opt.logits_out->reserve(static_cast<size_t>(in.n) * nv);
        }
        std::vector<float> last_row;
        const int64_t chunk_sz = (opt.chunk > 0) ? opt.chunk : in.n;
        for (int64_t i = 0; i < in.n; ++i) {
            const uint32_t tok = static_cast<uint32_t>(in.tokens[i]);
            last_row = cpu_->forward(&tok, 1u);
            ++slot.len;
            ++ar.n_done;
            ++counters_.inputs;
            if (opt.logits == q4::logits_mode::all && opt.logits_out) {
                opt.logits_out->insert(opt.logits_out->end(), last_row.begin(), last_row.end());
            }
            if (opt.argmax_out && (opt.logits == q4::logits_mode::all || i + 1 == in.n)) {
                opt.argmax_out->push_back(q4::greedy_pick(last_row.data(), nv));
            }
            for (int64_t snap_pos : opt.snap_at) {
                if (snap_pos == slot.len) {
                    ar.snaps.push_back(rp_take(seq));
                }
            }
            if (opt.progress && (ar.n_done == in.n || (ar.n_done % chunk_sz) == 0)) {
                if (!opt.progress(ar.n_done, in.n)) {
                    return ar;
                }
            }
        }
        if (opt.logits == q4::logits_mode::last && opt.logits_out) {
            *opt.logits_out = std::move(last_row);
        }
        return ar;
    }

    q4::restore_point rp_take(int32_t seq) override {
        require_seq(seq);
        const int64_t pos = seqs_[static_cast<size_t>(seq)].len;
        if (pos <= 0) throw q4::error("RecipeFixtureCpuBackend: rp_take on empty sequence");
        cpu_->select_slot(static_cast<uint32_t>(seq));
        rp_entry ent;
        ent.pos = pos;
        cpu_->save_fixed_state(ent.bytes);
        const int32_t id = next_rp_id_++;
        q4::restore_point rp{id, pos, static_cast<uint64_t>(ent.bytes.size())};
        rps_.emplace(id, std::move(ent));
        return rp;
    }

    void rp_free(int32_t rp) override { rps_.erase(rp); }

    void seq_restore(int32_t seq, int32_t rp) override {
        require_seq(seq);
        auto it = rps_.find(rp);
        if (it == rps_.end()) throw q4::error("RecipeFixtureCpuBackend: unknown restore point");
        if (it->second.pos > seqs_[static_cast<size_t>(seq)].len) {
            throw q4::error("RecipeFixtureCpuBackend: restore point past sequence length");
        }
        cpu_->select_slot(static_cast<uint32_t>(seq));
        try {
            cpu_->restore_fixed_state(it->second.bytes.data(), it->second.bytes.size());
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        seqs_[static_cast<size_t>(seq)].len = it->second.pos;
    }

    bool state_io() const override { return true; }

    void seq_write(int32_t seq, std::vector<uint8_t> &out) const override {
        require_seq(seq);
        cpu_->select_slot(static_cast<uint32_t>(seq));
        try {
            cpu_->save_state(out);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
    }

    void seq_read(int32_t seq, const uint8_t *data, size_t n) override {
        require_seq(seq);
        if (!data || n == 0) throw q4::error("seq_read: empty buffer");
        uint32_t pos = 0;
        try {
            pos = maya::exec::peek_state_position(data, n, maya::exec::kMagicQ4RS);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        if (static_cast<int64_t>(pos) > info_.n_ctx) throw q4::error("seq_read: exceeds context");
        cpu_->select_slot(static_cast<uint32_t>(seq));
        try {
            cpu_->load_state(data, n);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        seqs_[static_cast<size_t>(seq)].len = static_cast<int64_t>(pos);
    }

    void rp_write(int32_t rp, std::vector<uint8_t> &out) const override {
        auto it = rps_.find(rp);
        if (it == rps_.end()) throw q4::error("rp_write: unknown restore point");
        out.insert(out.end(), it->second.bytes.begin(), it->second.bytes.end());
    }

    q4::restore_point rp_read(const uint8_t *data, size_t n) override {
        if (!data || n == 0) throw q4::error("rp_read: empty buffer");
        uint32_t pos = 0;
        try {
            pos = maya::exec::peek_state_position(data, n, maya::exec::kMagicQ4RF);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        if (pos == 0 || static_cast<int64_t>(pos) > info_.n_ctx) {
            throw q4::error("rp_read: invalid restore point position");
        }
        rp_entry ent;
        ent.pos = static_cast<int64_t>(pos);
        ent.bytes.assign(data, data + n);
        const int32_t id = next_rp_id_++;
        q4::restore_point rp{id, ent.pos, static_cast<uint64_t>(ent.bytes.size())};
        rps_.emplace(id, std::move(ent));
        return rp;
    }

    uint64_t vision_lend_cap() const override {
        if (!vision_supported_) return 0;
        return lender_.available() + lender_.lent_bytes();
    }
    uint64_t vision_lend(uint64_t requested_bytes) override {
        if (!vision_supported_) return 0;
        return lender_.lend(requested_bytes);
    }
    uint64_t vision_reclaim(uint64_t target_bytes) override {
        if (!vision_supported_) return 0;
        return lender_.reclaim(target_bytes);
    }

private:
    struct seq_slot {
        bool    used = false;
        int64_t len  = 0;
    };
    struct rp_entry {
        int64_t              pos = 0;
        std::vector<uint8_t> bytes;
    };

    void require_seq(int32_t seq) const {
        if (seq < 0 || static_cast<size_t>(seq) >= seqs_.size() || !seqs_[static_cast<size_t>(seq)].used) {
            throw q4::error("RecipeFixtureCpuBackend: invalid sequence id");
        }
    }

    bool vision_supported_ = false;
    maya::vision::VisionLender lender_;
    std::unique_ptr<maya::loader::gguf_source> src_;
    std::unique_ptr<maya::loader::model_files_storage> files_;
    maya::loader::Registry reg_;
    maya::loader::Module mod_;
    std::shared_ptr<maya_arch> inst_;
    maya::loader::geometry_values geom_{};
    std::unique_ptr<maya::loader::role_binder> binder_;
    std::unique_ptr<maya::e2e::cpu_model> cpu_;
    q4::backend_info info_{};
    q4::backend_counters counters_{};
    std::vector<seq_slot> seqs_;
    std::unordered_map<int32_t, rp_entry> rps_;
    int32_t next_rp_id_ = 1;
};

ModelFixture build_fixture(const ScopedTempDir &tmp, const std::string &model_id, int n_threads,
                           int n_seq_max = 4, bool with_mmproj = false) {
    ModelFixture fx;
    fx.model_id    = model_id;
    fx.model_path  = tmp.file(model_id + ".gguf");
    fx.mmproj_path = tmp.file("mmproj.gguf");
    if (with_mmproj && !fs::is_regular_file(fs::u8path(fx.mmproj_path))) {
        write_mini_mmproj(fx.mmproj_path, kE, 14u, 2u);
    }

    if (model_id == "qwen4moe") {
        fx.architecture     = "qwen4exp";
        fx.vision_supported = true;
        fx.kv_format        = MAYA_KV_F16;
        if (!fs::is_regular_file(fs::u8path(fx.model_path))) {
            write_qwen4moe_fixture(fx.model_path);
        }
        fx.q4_mod = q4::model::load(fx.model_path);
        q4::cpu_backend_options copt;
        copt.n_threads = std::max(1, n_threads);
        copt.n_ctx     = 128;
        copt.n_seq_max = n_seq_max;
        copt.mtp       = true;
        fx.be          = q4::make_cpu_backend(*fx.q4_mod, copt);
        return fx;
    }

    size_t case_idx = 0;
    const PluginRecipeCase *rc = nullptr;
    for (size_t ci = 0; ci < sizeof(kPluginCases) / sizeof(kPluginCases[0]); ++ci) {
        if (model_id == kPluginCases[ci].id) {
            case_idx = ci;
            rc = &kPluginCases[ci];
            break;
        }
    }
    if (!rc) {
        throw std::invalid_argument("unknown or out-of-scope model_id: " + model_id);
    }
    fx.architecture     = rc->arch;
    fx.vision_supported = (rc->caps & maya::recipe::cap_vision) != 0;
    fx.kv_format        = static_cast<maya_kv_format>(rc->layers[0].kv_format);
    if (!fs::is_regular_file(fs::u8path(fx.model_path))) {
        write_plugin_fixture(fx.model_path, *rc);
    }
    fx.be = std::make_unique<RecipeFixtureCpuBackend>(case_idx, *rc, fx.model_path,
                                                      n_threads, n_seq_max, fx.vision_supported);
    return fx;
}

// ---------------------------------------------------------------------------
// The 8 Exactness Invariants
// ---------------------------------------------------------------------------

CheckResult inv_whole_eq_parts(const ModelFixture &fx) {
    CheckResult r;
    r.id          = "whole_eq_parts";
    r.description = "Full prompt logits & tokens equal chunked prompt logits & tokens bit-for-bit";

    const std::vector<int32_t> prompt = {1, 5, 2, 9, 3, 11, 4, 7, 1, 6, 8, 10};
    q4::parts_check_options po;
    po.ids       = prompt;
    po.n_predict = 6;
    po.parts     = 3;
    const auto res3 = q4::run_parts_check(*fx.be, po);

    // Also verify token-by-token chunking (parts == 1) against whole prompt.
    po.parts = 1;
    const auto res1 = q4::run_parts_check(*fx.be, po);

    r.max_abs_diff = std::max(res3.max_diff, res1.max_diff);
    r.passed       = res3.same_row && res3.same_tokens && res1.same_row && res1.same_tokens;
    r.mismatch_bits = r.passed ? 0u : 1u;
    r.detail       = r.passed
                         ? "whole(12) == parts(3) == parts(1) bit-exact, 6 greedy tokens matched"
                         : "whole vs parts mismatch (max_diff=" + std::to_string(r.max_abs_diff) + ")";
    return r;
}

CheckResult inv_window_eq_token(const ModelFixture &fx) {
    CheckResult r;
    r.id          = "window_eq_token";
    r.description = "Multi-token speculative verify window matches token-by-token decode bit-for-bit";

    const std::vector<int32_t> prefix = {1, 5, 2, 9, 3, 11};
    const std::vector<int32_t> window = {4, 7, 12, 2, 15};
    const uint32_t             nv     = fx.be->info().n_vocab;

    const int32_t s_tok = fx.be->seq_new();
    const int32_t s_win = fx.be->seq_new();
    std::vector<float> p_logits;
    q4::append_options ao_pre;
    ao_pre.logits     = q4::logits_mode::last;
    ao_pre.logits_out = &p_logits;
    fx.be->append(s_tok, {static_cast<int64_t>(prefix.size()), prefix.data(), nullptr, nullptr}, ao_pre);
    fx.be->seq_copy(s_tok, s_win);
    const auto rp_pre = fx.be->rp_take(s_win);

    // Token-by-token decode over window.
    std::vector<float> tok_rows;
    tok_rows.reserve(window.size() * nv);
    for (int32_t tok : window) {
        std::vector<float> row;
        q4::append_options ao;
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = &row;
        fx.be->append(s_tok, {1, &tok, nullptr, nullptr}, ao);
        tok_rows.insert(tok_rows.end(), row.begin(), row.end());
    }

    // Multi-token verify window (all 5 tokens in one call, logits_mode::all).
    std::vector<float> win_rows;
    q4::append_options ao_win;
    ao_win.logits     = q4::logits_mode::all;
    ao_win.logits_out = &win_rows;
    ao_win.chunk      = static_cast<int64_t>(window.size());
    fx.be->append(s_win, {static_cast<int64_t>(window.size()), window.data(), nullptr, nullptr}, ao_win);

    // Also verify rollback to prefix and partial 2-token verify window + 3 token-by-token steps.
    fx.be->seq_restore(s_win, rp_pre.id);
    std::vector<float> split_rows;
    {
        std::vector<float> first2;
        q4::append_options ao2;
        ao2.logits     = q4::logits_mode::all;
        ao2.logits_out = &first2;
        ao2.chunk      = 2;
        fx.be->append(s_win, {2, window.data(), nullptr, nullptr}, ao2);
        split_rows.insert(split_rows.end(), first2.begin(), first2.end());
        for (size_t i = 2; i < window.size(); ++i) {
            std::vector<float> row;
            q4::append_options a1;
            a1.logits     = q4::logits_mode::last;
            a1.logits_out = &row;
            fx.be->append(s_win, {1, &window[i], nullptr, nullptr}, a1);
            split_rows.insert(split_rows.end(), row.begin(), row.end());
        }
    }

    fx.be->rp_free(rp_pre.id);
    fx.be->seq_free(s_tok);
    fx.be->seq_free(s_win);

    const auto d_win   = compare_f32_vectors(tok_rows, win_rows);
    const auto d_split = compare_f32_vectors(tok_rows, split_rows);
    r.max_abs_diff     = std::max(d_win.max_abs_diff, d_split.max_abs_diff);
    r.mismatch_bits    = d_win.mismatch_bits + d_split.mismatch_bits;
    r.passed           = d_win.bit_exact && d_split.bit_exact;
    r.detail           = r.passed
                             ? "5-token verify window + rollback-split bit-exact with token-by-token decode"
                             : "verify window logit drift detected";
    return r;
}

CheckResult inv_solo_eq_parallel(const ModelFixture &fx) {
    CheckResult r;
    r.id          = "solo_eq_parallel";
    r.description = "Solo single-sequence output equals --parallel 4 batched slot output bit-for-bit";

    const std::vector<std::vector<int32_t>> prompts = {
        {1, 2, 3, 4},
        {5, 6, 7, 8, 9},
        {10, 11, 12},
        {2, 4, 6, 8, 10, 12},
    };
    constexpr int kSteps = 5;

    std::vector<std::vector<float>>   solo_logits(4);
    std::vector<std::vector<int32_t>> solo_tokens(4);
    for (size_t s = 0; s < 4u; ++s) {
        const int32_t seq = fx.be->seq_new();
        std::vector<float> row;
        q4::append_options ao;
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = &row;
        fx.be->append(seq, {static_cast<int64_t>(prompts[s].size()), prompts[s].data(), nullptr, nullptr}, ao);
        solo_logits[s].insert(solo_logits[s].end(), row.begin(), row.end());
        int32_t tok = q4::greedy_pick(row.data(), fx.be->info().n_vocab);
        solo_tokens[s].push_back(tok);
        for (int step = 1; step < kSteps; ++step) {
            fx.be->append(seq, {1, &tok, nullptr, nullptr}, ao);
            solo_logits[s].insert(solo_logits[s].end(), row.begin(), row.end());
            tok = q4::greedy_pick(row.data(), fx.be->info().n_vocab);
            solo_tokens[s].push_back(tok);
        }
        fx.be->seq_free(seq);
    }

    // Parallel 4 live slots using interleaved prefill + step_batch.
    std::vector<int32_t>              seqs(4, -1);
    std::vector<std::vector<float>>   par_logits(4);
    std::vector<std::vector<int32_t>> par_tokens(4);
    std::vector<int32_t>              cur_tok(4, 0);
    for (size_t s = 0; s < 4u; ++s) {
        seqs[s] = fx.be->seq_new();
        std::vector<float> row;
        q4::append_options ao;
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = &row;
        fx.be->append(seqs[s], {static_cast<int64_t>(prompts[s].size()), prompts[s].data(), nullptr, nullptr}, ao);
        par_logits[s].insert(par_logits[s].end(), row.begin(), row.end());
        cur_tok[s] = q4::greedy_pick(row.data(), fx.be->info().n_vocab);
        par_tokens[s].push_back(cur_tok[s]);
    }
    for (int step = 1; step < kSteps; ++step) {
        std::vector<std::vector<float>> step_rows(4);
        std::vector<q4::step_input>     batch(4);
        for (size_t s = 0; s < 4u; ++s) {
            batch[s].seq        = seqs[s];
            batch[s].token      = cur_tok[s];
            batch[s].logits_out = &step_rows[s];
        }
        fx.be->step_batch(batch);
        for (size_t s = 0; s < 4u; ++s) {
            par_logits[s].insert(par_logits[s].end(), step_rows[s].begin(), step_rows[s].end());
            cur_tok[s] = q4::greedy_pick(step_rows[s].data(), fx.be->info().n_vocab);
            par_tokens[s].push_back(cur_tok[s]);
        }
    }
    for (int32_t seq : seqs) fx.be->seq_free(seq);

    bool all_ok = true;
    for (size_t s = 0; s < 4u; ++s) {
        const auto d = compare_f32_vectors(solo_logits[s], par_logits[s]);
        r.max_abs_diff = std::max(r.max_abs_diff, d.max_abs_diff);
        r.mismatch_bits += d.mismatch_bits;
        if (!d.bit_exact || solo_tokens[s] != par_tokens[s]) all_ok = false;
    }
    r.passed = all_ok;
    r.detail = r.passed
                   ? "4 parallel slots x 5 steps bit-exact with solo baselines"
                   : "parallel slot diverged from solo baseline";
    return r;
}

CheckResult inv_repeatable_across_gpus(const ModelFixture &fx) {
    CheckResult r;
    r.id          = "repeatable_across_gpus";
    r.description = "Bit-exact repeatable forward & FP64 all-reduce invariance across 1, 2, and 4 GPU ranks";

    // 1. Model forward repeatability across independent runs.
    const std::vector<int32_t> prompt = {2, 7, 4, 11, 6, 9};
    std::vector<float> logits_a, logits_b;
    for (int run = 0; run < 2; ++run) {
        const int32_t seq = fx.be->seq_new();
        q4::append_options ao;
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = (run == 0) ? &logits_a : &logits_b;
        fx.be->append(seq, {static_cast<int64_t>(prompt.size()), prompt.data(), nullptr, nullptr}, ao);
        fx.be->seq_free(seq);
    }
    const auto d_rep = compare_f32_vectors(logits_a, logits_b);

    // 2. Multi-GPU repeatable reduction invariance: split model logits across 1, 2, and 4
    //    simulated ranks using exact dyadic weights (1; 1/2+1/2; 1/2+1/4+1/8+1/8) and reduce
    //    through MultiGpuAllReduce(repeatable=true) + maya::multigpu::host_all_reduce.
    const size_t n = logits_a.size();
    auto run_ranks = [&](const std::vector<double> &weights) -> std::vector<float> {
        const int nr = static_cast<int>(weights.size());
        AccountingDevOps ops(nr, /*graphs_supported=*/false);
        std::vector<int> devs(static_cast<size_t>(nr));
        std::iota(devs.begin(), devs.end(), 0);
        MultiGpuAllReduce comm(ops, devs, /*root_rank=*/0, /*repeatable=*/true);

        std::vector<float *> d_bufs(static_cast<size_t>(nr), nullptr);
        for (int rank = 0; rank < nr; ++rank) {
            d_bufs[static_cast<size_t>(rank)] =
                static_cast<float *>(ops.alloc(rank, n * sizeof(float), q4_mem::device));
            std::vector<float> part(n);
            for (size_t i = 0; i < n; ++i) {
                part[i] = static_cast<float>(static_cast<double>(logits_a[i]) * weights[static_cast<size_t>(rank)]);
            }
            ops.copy(q4_launch{rank, q4_queue_compute, {}}, d_bufs[static_cast<size_t>(rank)], part.data(),
                     n * sizeof(float));
        }
        comm.all_reduce_sum(d_bufs, static_cast<uint64_t>(n), /*broadcast=*/true);

        std::vector<float> root_out(n);
        ops.copy(q4_launch{0, q4_queue_compute, {}}, root_out.data(), d_bufs[0], n * sizeof(float));
        // Verify broadcast delivered identical bits to every rank.
        for (int rank = 1; rank < nr; ++rank) {
            std::vector<float> peer_out(n);
            ops.copy(q4_launch{rank, q4_queue_compute, {}}, peer_out.data(), d_bufs[static_cast<size_t>(rank)],
                     n * sizeof(float));
            if (std::memcmp(peer_out.data(), root_out.data(), n * sizeof(float)) != 0) {
                for (int k = 0; k < nr; ++k) ops.release(k, d_bufs[static_cast<size_t>(k)], q4_mem::device);
                throw std::runtime_error("broadcast rank mismatch");
            }
        }
        for (int rank = 0; rank < nr; ++rank) {
            ops.release(rank, d_bufs[static_cast<size_t>(rank)], q4_mem::device);
        }
        return root_out;
    };

    const auto out_1gpu = run_ranks({1.0});
    const auto out_2gpu = run_ranks({0.5, 0.5});
    const auto out_4gpu = run_ranks({0.5, 0.25, 0.125, 0.125});

    // Also validate uneven TP & weighted layer split planners are deterministic.
    const auto tp2 = maya::multigpu::plan_uneven_tp(2u, 17u);
    const auto tp4 = maya::multigpu::plan_uneven_tp(4u, 17u);
    const bool plan_ok = tp2.check().empty() && tp4.check().empty();

    const auto d12 = compare_f32_vectors(out_1gpu, out_2gpu);
    const auto d14 = compare_f32_vectors(out_1gpu, out_4gpu);

    r.max_abs_diff  = std::max({d_rep.max_abs_diff, d12.max_abs_diff, d14.max_abs_diff});
    r.mismatch_bits = d_rep.mismatch_bits + d12.mismatch_bits + d14.mismatch_bits;
    r.passed        = d_rep.bit_exact && d12.bit_exact && d14.bit_exact && plan_ok;
    r.detail        = r.passed
                          ? "1-GPU == 2-GPU == 4-GPU repeatable FP64 all-reduce & model forward bit-exact"
                          : "multi-GPU repeatable reduction diverged";
    return r;
}

CheckResult inv_kv_stream_off_eq_on(const ModelFixture &fx, const ScopedTempDir &tmp) {
    CheckResult r;
    r.id          = "kv_stream_off_eq_on";
    r.description = "Fully resident KV matches spilled/streamed KV (ring + host-mapped + L4 cold store) bit-for-bit";

    // 1. Model-level KV ring resident vs spilled test (for ALL 5 plug-in models:
    //    both genuine production-module execution + KV-ring spill AND separated stateless recipe check).
    bool     prod_kv_ok        = true;
    double   prod_kv_diff      = 0.0;
    uint64_t prod_kv_bits      = 0;
    uint64_t prod_spill_writes = 0;
    uint64_t prod_spill_reloads = 0;
    uint64_t prod_resident     = 0;
    bool     op_store_kv_ok    = true;
    uint64_t op_store_spills   = 0;
    bool     recipe_kv_ok      = true;
    double   recipe_kv_diff    = 0.0;
    uint64_t recipe_kv_bits    = 0;
    uint64_t recipe_spill_writes = 0;

    if (fx.model_id != "qwen4moe") {
        // 1a. Genuine production-module check (N-P1-03): open the ACTUAL named production
        // module from builtin_registry, verify its manifest, ABI, positive/negative probes,
        // confirm production constructor refuses synthetic 4-layer recipe fixtures, AND run BOTH
        // production cpu_model creation/bind/forward AND direct prod_mod->forward KV-ring
        // resident-vs-spilled comparison (asserting unconditional spill_writes > 0) for ALL FIVE
        // plug-in models (ik2, glm53, nemochonk, ds4, hy4)!
        {
            const auto prod_reg = maya::loader::builtin_registry({});
            const auto &pm = prod_reg.manifest(fx.model_id);
            auto prod_mod = prod_reg.open(fx.model_id);
            if (!prod_mod || !prod_mod->id || std::string(prod_mod->id) != fx.model_id) {
                throw std::runtime_error("kv_stream_off_eq_on: production module identity mismatch for " + fx.model_id);
            }
            maya_file_view pos_v{sizeof(pos_v), "gguf", pm.architectures.front().c_str(), nullptr, nullptr};
            maya_probe_result pos_r{sizeof(pos_r), 0, nullptr};
            if (prod_mod->probe(&pos_v, &pos_r) != 0 || pos_r.score <= 0) {
                throw std::runtime_error("kv_stream_off_eq_on: production module positive probe failed for " + fx.model_id);
            }
            maya_file_view neg_v{sizeof(neg_v), "gguf", "__exact_suite_bogus_arch__", nullptr, nullptr};
            maya_probe_result neg_r{sizeof(neg_r), 0, nullptr};
            if (prod_mod->probe(&neg_v, &neg_r) != 0 || neg_r.score != 0) {
                throw std::runtime_error("kv_stream_off_eq_on: production module accepted bogus arch for " + fx.model_id);
            }
            auto prod_src = maya::loader::gguf_source::open(fx.model_path);
            auto prod_files = maya::loader::make_model_files(*prod_src);
            bool rejected_recipe = false;
            try {
                (void)maya::loader::create(prod_mod, nullptr, &prod_files->files);
            } catch (const std::exception &) {
                rejected_recipe = true;
            }
            if (!rejected_recipe) {
                throw std::runtime_error("kv_stream_off_eq_on: production module " + fx.model_id +
                                         " unexpectedly accepted synthetic 4-layer recipe fixture");
            }

            // Build genuine production-valid compact GGUF for EVERY plug-in model (all 5!).
            const std::string prod_path = tmp.file(fx.model_id + "_prod_kv.gguf");
            MiniKv kv;
            std::vector<MiniTensor> ts;
            if (fx.model_id == "ik2") {
                constexpr uint32_t E = 2304, H = 4, KVH = 2, HD = 8, NE = 128, FF = 1, V = 16, REL = 4, EXT = 4;
                kv.str("general.architecture", "inkling2");
                kv.u32("inkling2.block_count", 48u);
                kv.u32("inkling2.embedding_length", E);
                kv.u32("inkling2.attention.head_count", H);
                kv.u32("inkling2.attention.head_count_kv", KVH);
                kv.u32("inkling2.attention.key_length", HD);
                kv.u32("inkling2.expert_count", NE);
                kv.u32("inkling2.expert_used_count", 1u);
                kv.u32("inkling2.feed_forward_length", FF);
                kv.u32("inkling2.vocab_size", V);
                kv.u32("inkling2.attention.relative_length", REL);
                kv.u32("inkling2.attention.relative_extent", EXT);
                kv.u32("inkling2.num_loops", 3u);
                kv.u32("inkling2.loop.core_start", 6u);
                kv.u32("inkling2.loop.core_end", 18u);
                ts.push_back(make_bf16_tensor("token_embd.weight", {E, V}));
                ts.push_back(make_f32_tensor("output_norm.weight", {E}));
                for (uint32_t l = 0; l < 24u; ++l) {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
                    ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
                    ts.push_back(make_bf16_tensor(p + "attn_q.weight", {E, H * HD}));
                    ts.push_back(make_bf16_tensor(p + "attn_k.weight", {E, KVH * HD}));
                    ts.push_back(make_bf16_tensor(p + "attn_v.weight", {E, KVH * HD}));
                    ts.push_back(make_bf16_tensor(p + "attn_output.weight", {H * HD, E}));
                    ts.push_back(make_bf16_tensor(p + "attn_gate.weight", {E, H * HD}));
                    ts.push_back(make_bf16_tensor(p + "attn_rel.weight", {E, H * REL}));
                    ts.push_back(make_f32_tensor(p + "attn_rel_bias.weight", {REL, EXT}));
                    ts.push_back(make_f32_tensor(p + "attn_sink_proj.weight", {E, H}));
                    ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
                    ts.push_back(make_f32_tensor(p + "exp_probs_b.bias", {NE}));
                    ts.push_back(make_bf16_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}));
                    ts.push_back(make_bf16_tensor(p + "ffn_up_exps.weight", {E, FF, NE}));
                    ts.push_back(make_bf16_tensor(p + "ffn_down_exps.weight", {FF, E, NE}));
                }
            } else if (fx.model_id == "glm53") {
                constexpr uint32_t E = 4096, H = 4, NE = 288, FF = 1, FFD = 2, SFF = 2, V = 16;
                constexpr uint32_t KDA_D = 8, DI = H * KDA_D, CK = 4, QR = 8, KVR = 8, MK = 8, MV = 8, ROT = 4;
                constexpr uint32_t IH = 2, ID = 8;
                kv.str("general.architecture", "glm5-next");
                kv.u32("glm5-next.block_count", 45u);
                kv.u32("glm5-next.embedding_length", E);
                kv.u32("glm5-next.attention.head_count", H);
                kv.u32("glm5-next.expert_count", NE);
                kv.u32("glm5-next.expert_used_count", 1u);
                kv.u32("glm5-next.feed_forward_length", FFD);
                kv.u32("glm5-next.expert_feed_forward_length", FF);
                kv.u32("glm5-next.expert_shared_feed_forward_length", SFF);
                kv.u32("glm5-next.leading_dense_block_count", 44u);
                kv.u32("glm5-next.vocab_size", V);
                kv.u32("glm5-next.kda.head_dim", KDA_D);
                kv.u32("glm5-next.ssm.conv_kernel", CK);
                kv.u32("glm5-next.attention.q_lora_rank", QR);
                kv.u32("glm5-next.attention.kv_lora_rank", KVR);
                kv.u32("glm5-next.attention.key_length_mla", MK);
                kv.u32("glm5-next.attention.value_length_mla", MV);
                kv.u32("glm5-next.rope.dimension_count", ROT);
                kv.u32("glm5-next.attention.indexer.head_count", IH);
                kv.u32("glm5-next.attention.indexer.key_length", ID);
                kv.u32("glm5-next.hyper_connection.count", 1u);
                std::vector<uint32_t> kv_h(45u, 0u);
                for (size_t i = 3u; i < kv_h.size(); i += 4u) kv_h[i] = 1u;
                kv.u32_arr("glm5-next.attention.head_count_kv", kv_h);
                ts.push_back(make_bf16_tensor("token_embd.weight", {E, V}));
                ts.push_back(make_f32_tensor("output_norm.weight", {E}));
                for (uint32_t l = 0; l < 45u; ++l) {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
                    ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
                    if (kv_h[l] == 0u) {
                        ts.push_back(make_bf16_tensor(p + "attn_q.weight", {E, DI}));
                        ts.push_back(make_bf16_tensor(p + "attn_k.weight", {E, DI}));
                        ts.push_back(make_bf16_tensor(p + "attn_v.weight", {E, DI}));
                        ts.push_back(make_bf16_tensor(p + "attn_output.weight", {DI, E}));
                        ts.push_back(make_f32_tensor(p + "ssm_conv1d_q.weight", {CK, DI}));
                        ts.push_back(make_f32_tensor(p + "ssm_conv1d_k.weight", {CK, DI}));
                        ts.push_back(make_f32_tensor(p + "ssm_conv1d_v.weight", {CK, DI}));
                        ts.push_back(make_bf16_tensor(p + "ssm_f_a.weight", {E, KDA_D}));
                        ts.push_back(make_f32_tensor(p + "ssm_f_b.weight", {KDA_D, DI}));
                        ts.push_back(make_f32_tensor(p + "ssm_beta.weight", {E, H}));
                        ts.push_back(make_f32_tensor(p + "ssm_a", {H}));
                        ts.push_back(make_f32_tensor(p + "ssm_dt.bias", {DI}));
                        ts.push_back(make_bf16_tensor(p + "ssm_g_a.weight", {E, KDA_D}));
                        ts.push_back(make_f32_tensor(p + "ssm_g_b.weight", {KDA_D, DI}));
                        ts.push_back(make_f32_tensor(p + "ssm_norm.weight", {KDA_D}));
                    } else {
                        ts.push_back(make_bf16_tensor(p + "attn_q_a.weight", {E, QR}));
                        ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
                        ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, H * (MK + ROT)}));
                        ts.push_back(make_bf16_tensor(p + "attn_kv_a_mqa.weight", {E, KVR + ROT}));
                        ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KVR}));
                        ts.push_back(make_f32_tensor(p + "attn_k_b.weight", {MK, KVR, H}));
                        ts.push_back(make_f32_tensor(p + "attn_v_b.weight", {KVR, MV, H}));
                        ts.push_back(make_bf16_tensor(p + "attn_output.weight", {H * MV, E}));
                        ts.push_back(make_f32_tensor(p + "indexer.k_norm.weight", {ID}));
                        ts.push_back(make_f32_tensor(p + "indexer.proj.weight", {E, IH}));
                        ts.push_back(make_bf16_tensor(p + "indexer.attn_k.weight", {E, ID}));
                        ts.push_back(make_f32_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}));
                    }
                    if (l < 44u) {
                        ts.push_back(make_bf16_tensor(p + "ffn_gate.weight", {E, FFD}));
                        ts.push_back(make_bf16_tensor(p + "ffn_up.weight", {E, FFD}));
                        ts.push_back(make_bf16_tensor(p + "ffn_down.weight", {FFD, E}));
                    } else {
                        ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
                        ts.push_back(make_bf16_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}));
                        ts.push_back(make_bf16_tensor(p + "ffn_up_exps.weight", {E, FF, NE}));
                        ts.push_back(make_bf16_tensor(p + "ffn_down_exps.weight", {FF, E, NE}));
                        ts.push_back(make_bf16_tensor(p + "ffn_gate_shexp.weight", {E, SFF}));
                        ts.push_back(make_bf16_tensor(p + "ffn_up_shexp.weight", {E, SFF}));
                        ts.push_back(make_bf16_tensor(p + "ffn_down_shexp.weight", {SFF, E}));
                    }
                }
            } else if (fx.model_id == "nemochonk") {
                constexpr uint32_t E = 64, V = 32, H = 4, KVH = 1, HD = 16, NE = 4, EFF = 32, EL = 32;
                kv.str("general.architecture", "nemochonk");
                kv.u32("nemochonk.block_count", 2u);
                kv.u32("nemochonk.embedding_length", E);
                kv.u32("nemochonk.attention.head_count", H);
                kv.u32("nemochonk.attention.head_count_kv", KVH);
                kv.u32("nemochonk.attention.key_length", HD);
                kv.u32("nemochonk.expert_count", NE);
                kv.u32("nemochonk.expert_used_count", 2u);
                kv.u32("nemochonk.expert_feed_forward_length", EFF);
                kv.u32("nemochonk.moe.expert_latent_dim", EL);
                kv.u32("nemochonk.expert_shared_count", 1u);
                kv.u32("nemochonk.wide_residual.num_residuals", 1u);
                kv.u32("nemochonk.vocab_size", V);
                kv.str("nemochonk.hybrid_layer_pattern", "*E");
                ts = {
                    make_f32_tensor("tok_embeddings.weight", {E, V}),
                    make_f32_tensor("norm.weight", {E}),
                    make_f32_tensor("output.weight", {E, V}),
                    make_f32_tensor("layers.0.attention_norm.weight", {E}),
                    make_f32_tensor("layers.0.attention.wq.weight", {E, H * HD}),
                    make_f32_tensor("layers.0.attention.wk.weight", {E, KVH * HD}),
                    make_f32_tensor("layers.0.attention.wv.weight", {E, KVH * HD}),
                    make_f32_tensor("layers.0.attention.wo.weight", {H * HD, E}),
                    make_f32_tensor("layers.0.ffn_norm.weight", {E}),
                    make_f32_tensor("layers.0.gate.weight", {E, NE}),
                    make_f32_tensor("layers.0.routed_expert_down_proj.weight", {E, EL}),
                    make_f32_tensor("layers.0.routed_expert_norm.weight", {EL}),
                    make_f32_tensor("layers.0.routed_expert_up_proj.weight", {EL, E}),
                    make_f32_tensor("layers.0.experts.w1.weight", {EL, EFF, NE}),
                    make_f32_tensor("layers.0.experts.w2.weight", {EFF, EL, NE}),
                    make_f32_tensor("layers.0.shared_experts.w1.weight", {E, EFF}),
                    make_f32_tensor("layers.0.shared_experts.w2.weight", {EFF, E}),
                };
            } else if (fx.model_id == "ds4") {
                constexpr uint32_t E = 64, V = 32, H = 4, NE = 4, FF = 32, QR = 32, KVR = 32, ROT = 8;
                kv.str("general.architecture", "deepseek41");
                kv.u32("deepseek41.block_count", 2u);
                kv.u32("deepseek41.embedding_length", E);
                kv.u32("deepseek41.attention.head_count", H);
                kv.u32("deepseek41.attention.head_count_kv", 1u);
                kv.u32("deepseek41.attention.key_length", KVR);
                kv.u32("deepseek41.attention.q_lora_rank", QR);
                kv.u32("deepseek41.attention.qk_head_dim", KVR);
                kv.u32("deepseek41.rope.dimension_count", ROT);
                kv.u32("deepseek41.expert_count", NE);
                kv.u32("deepseek41.expert_used_count", 2u);
                kv.u32("deepseek41.expert_feed_forward_length", FF);
                kv.u32("deepseek41.hyper_connection.count", 2u);
                kv.u32("deepseek41.vocab_size", V);
                ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
                ts.push_back(make_f32_tensor("output_norm.weight", {E}));
                ts.push_back(make_f32_tensor("output.weight", {E, V}));
                for (uint32_t l = 0; l < 2u; ++l) {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
                    ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
                    ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {2 * E, 8}));
                    ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {8}));
                    ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {3}));
                    ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {2 * E, 8}));
                    ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {8}));
                    ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {3}));
                    ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
                    ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
                    ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, H * KVR}));
                    ts.push_back(make_f32_tensor(p + "attn_kv_a_mqa.weight", {E, KVR}));
                    ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KVR}));
                    ts.push_back(make_f32_tensor(p + "attn_output.weight", {H * KVR, E}));
                    ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
                    ts.push_back(make_f32_tensor(p + "exp_probs_b.bias", {NE}));
                    ts.push_back(make_f32_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}));
                    ts.push_back(make_f32_tensor(p + "ffn_up_exps.weight", {E, FF, NE}));
                    ts.push_back(make_f32_tensor(p + "ffn_down_exps.weight", {FF, E, NE}));
                    ts.push_back(make_f32_tensor(p + "ffn_gate_shexp.weight", {E, FF}));
                    ts.push_back(make_f32_tensor(p + "ffn_up_shexp.weight", {E, FF}));
                    ts.push_back(make_f32_tensor(p + "ffn_down_shexp.weight", {FF, E}));
                }
            } else {
                constexpr uint32_t E = 64, V = 32, H = 2, NE = 4, FF = 32, QR = 16, KL = 16, KM = 16, VM = 16, ROT = 8;
                kv.str("general.architecture", "hy_v4_flash");
                kv.u32("hy_v4_flash.block_count", 2u);
                kv.u32("hy_v4_flash.embedding_length", E);
                kv.u32("hy_v4_flash.feed_forward_length", FF);
                kv.u32("hy_v4_flash.expert_count", NE);
                kv.u32("hy_v4_flash.expert_used_count", 2u);
                kv.u32("hy_v4_flash.expert_feed_forward_length", FF);
                kv.u32("hy_v4_flash.expert_latent_length", E);
                kv.u32("hy_v4_flash.leading_dense_block_count", 2u);
                kv.u32("hy_v4_flash.attention.head_count", H);
                kv.u32("hy_v4_flash.attention.head_count_kv", 1u);
                kv.u32("hy_v4_flash.attention.q_lora_rank", QR);
                kv.u32("hy_v4_flash.attention.kv_lora_rank", KL);
                kv.u32("hy_v4_flash.attention.key_length_mla", KM);
                kv.u32("hy_v4_flash.attention.value_length_mla", VM);
                kv.u32("hy_v4_flash.rope.dimension_count", ROT);
                kv.u32("hy_v4_flash.hyper_connection.count", 1u);
                kv.u32("hy_v4_flash.vocab_size", V);
                ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
                ts.push_back(make_f32_tensor("output.weight", {E, V}));
                ts.push_back(make_f32_tensor("output_norm.weight", {E}));
                ts.push_back(make_f32_tensor("output_hc_fn.weight", {E, 1}));
                ts.push_back(make_f32_tensor("output_hc_base.weight", {1}));
                ts.push_back(make_f32_tensor("output_hc_scale.weight", {1}));
                for (uint32_t l = 0; l < 2u; ++l) {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {E, 2}));
                    ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {2}));
                    ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {2}));
                    ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {E, 2}));
                    ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {2}));
                    ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {2}));
                    ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
                    ts.push_back(make_f32_tensor(p + "post_attention_norm.weight", {E}));
                    ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
                    ts.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {E}));
                    ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
                    ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
                    ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, H * KM}));
                    ts.push_back(make_f32_tensor(p + "attn_kv_a_mqa.weight", {E, KL + ROT}));
                    ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KL}));
                    ts.push_back(make_f32_tensor(p + "attn_k_b.weight", {KM - ROT, KL, H}));
                    ts.push_back(make_f32_tensor(p + "attn_v_b.weight", {KL, VM, H}));
                    ts.push_back(make_f32_tensor(p + "attn_gate.weight", {E, H * VM}));
                    ts.push_back(make_f32_tensor(p + "attn_output.weight", {H * VM, E}));
                    ts.push_back(make_f32_tensor(p + "ffn_gate.weight", {E, FF}));
                    ts.push_back(make_f32_tensor(p + "ffn_up.weight", {E, FF}));
                    ts.push_back(make_f32_tensor(p + "ffn_down.weight", {FF, E}));
                }
            }
            write_mini_gguf(prod_path, std::move(kv), ts);

            // 1a-i: REAL production cpu_model KV-ring execution (N-P1-03): return actual
            // pcm.kv_stats() (spill_writes, spill_reloads, resident_count) from forward() across
            // all 5 plug-ins, requiring resident spill_writes==0, spilling spill_writes>0 &
            // spill_reloads>0 & resident_count>0, bit-exact equal logits, AND a negative control
            // with production KV ring disabled that MUST fail validation.
            auto psrc   = maya::loader::gguf_source::open(prod_path);
            auto pfiles = maya::loader::make_model_files(*psrc);
            auto pinst  = maya::loader::create(prod_mod, nullptr, &pfiles->files);
            const auto pgeom = maya::loader::read_geometry(*psrc);
            maya::loader::role_binder pbinder(*psrc, pfiles->files.n_layer);
            if (pbinder.bind(prod_mod, pinst.get(), pgeom) != 0) {
                throw std::runtime_error("kv_stream_off_eq_on: production binder failed for " + fx.model_id + ": " +
                                         pbinder.error());
            }
            struct ProdCpuKvRun {
                std::vector<float>        logits;
                maya::e2e::kv_ring_stats  stats{};
            };
            auto run_prod_cpu_model = [&](uint64_t ring_cells, bool spill, bool enable_ring) -> ProdCpuKvRun {
                maya::e2e::cpu_model pcm(prod_mod, pinst.get(), *psrc, pbinder, pfiles->files.n_layer, pgeom);
                if (enable_ring) {
                    pcm.enable_kv_ring(ring_cells, spill, /*spill_limit_bytes=*/0u, fx.kv_format);
                }
                const uint32_t toks[12] = {1u, 3u, 5u, 7u, 9u, 11u, 2u, 4u, 6u, 8u, 10u, 12u};
                ProdCpuKvRun out;
                out.logits = pcm.forward(toks, 12u);
                out.stats  = pcm.kv_stats();
                return out;
            };
            auto validate_prod_cpu_kv = [](const ProdCpuKvRun & res_arm, const ProdCpuKvRun & spill_arm,
                                           DiffSummary & diff_out, std::string & why_out) -> bool {
                diff_out = compare_f32_vectors(res_arm.logits, spill_arm.logits);
                if (res_arm.logits.empty() || spill_arm.logits.empty()) {
                    why_out = "empty production logits";
                    return false;
                }
                if (res_arm.stats.resident_count == 0u || res_arm.stats.spill_writes != 0u) {
                    why_out = "resident arm did not use resident KV ring cleanly";
                    return false;
                }
                if (spill_arm.stats.resident_count == 0u || spill_arm.stats.spill_writes == 0u ||
                    spill_arm.stats.spill_reloads == 0u) {
                    why_out = "spilling arm did not trigger real production KV spills and reloads";
                    return false;
                }
                if (!diff_out.bit_exact) {
                    why_out = "production resident vs spilled logits diverged";
                    return false;
                }
                return true;
            };

            const auto cm_off = run_prod_cpu_model(64u, /*spill=*/false, /*enable_ring=*/true);
            const auto cm_on  = run_prod_cpu_model(2u, /*spill=*/true, /*enable_ring=*/true);
            DiffSummary cm_d{};
            std::string cm_why;
            if (!validate_prod_cpu_kv(cm_off, cm_on, cm_d, cm_why)) {
                throw std::runtime_error("kv_stream_off_eq_on: production cpu_model KV check failed for " +
                                         fx.model_id + ": " + cm_why);
            }
            // Negative control (N-P1-03): disabling production KV ring must fail validation!
            const auto cm_no_ring = run_prod_cpu_model(2u, /*spill=*/true, /*enable_ring=*/false);
            DiffSummary neg_d{};
            std::string neg_why;
            if (validate_prod_cpu_kv(cm_off, cm_no_ring, neg_d, neg_why) ||
                cm_no_ring.stats.spill_writes != 0u || cm_no_ring.stats.resident_count != 0u) {
                throw std::runtime_error("kv_stream_off_eq_on: negative control failed to reject disabled "
                                         "production KV ring for " + fx.model_id);
            }

            // 1a-ii: Separately labeled synthetic op-callback store check (module_op_store_kv):
            // drives maya::kv::Store across attention/KV ops emitted by prod_mod->forward().
            auto run_prod_module_kv_ring = [&](uint64_t ring_cells, bool spill, uint64_t &spill_out) -> std::vector<float> {
                constexpr uint32_t kKvDim = 32u;
                struct ProdKvCtx {
                    std::map<uint32_t, std::unique_ptr<maya::kv::Store>> stores;
                    uint8_t fmt = MAYA_KV_FP8;
                    uint64_t ring = 64u;
                    bool spill_en = false;
                    uint32_t step_tok = 0;
                    std::vector<float> acc;
                    void run_kv_op(uint32_t layer) {
                        auto &sp = stores[layer];
                        if (!sp) {
                            maya::kv::config kc{};
                            kc.n_kv_head     = 1u;
                            kc.head_dim      = kKvDim;
                            kc.format        = static_cast<maya_kv_format>(fmt);
                            kc.ring_cells    = ring;
                            kc.spill_enabled = spill_en;
                            sp = std::make_unique<maya::kv::Store>(kc);
                        }
                        std::vector<float> k_vec(kKvDim), v_vec(kKvDim);
                        for (uint32_t j = 0; j < kKvDim; ++j) {
                            const int a = static_cast<int>((layer * 17u + step_tok * 13u + j * 7u) % 29u) - 14;
                            const int b = static_cast<int>((layer * 11u + step_tok * 19u + j * 5u) % 23u) - 11;
                            k_vec[j] = static_cast<float>(a) / 8.0f;
                            v_vec[j] = static_cast<float>(b) / 8.0f;
                        }
                        sp->append(k_vec.data(), v_vec.data());
                        const uint64_t total = sp->tokens();
                        std::vector<float> kf(kKvDim), vf(kKvDim);
                        for (uint64_t pos = 0; pos < total; ++pos) {
                            sp->fetch(pos, kf.data(), vf.data(), /*reload=*/(pos % 2u == 0u));
                            for (uint32_t j = 0; j < kKvDim; ++j) {
                                acc[j] += kf[j] * 0.03125f + vf[j] * 0.0625f;
                            }
                        }
                    }
                };
                ProdKvCtx pctx;
                pctx.fmt = fx.kv_format;
                pctx.ring = ring_cells;
                pctx.spill_en = spill;
                pctx.acc.assign(kKvDim, 0.0f);

                maya_ops_v1 ops{};
                ops.abi_major = MAYA_OPS_ABI_MAJOR;
                ops.abi_minor = MAYA_OPS_ABI_MINOR;
                ops.struct_size = sizeof(ops);
                ops.block = [](maya_step *s, const maya_block_desc *b) -> int {
                    if (s && s->context && b && b->kind == MAYA_ATTENTION) {
                        static_cast<ProdKvCtx *>(s->context)->run_kv_op(b->layer);
                    }
                    return 0;
                };
                ops.mm_multi  = [](maya_step *, const maya_mm_multi *) -> int { return 0; };
                ops.norm_rope = [](maya_step *, const maya_block_desc *, const maya_norm_rope_desc *) -> int { return 0; };
                ops.epilogue  = [](maya_step *, const maya_block_desc *, const maya_epilogue_desc *) -> int { return 0; };
                ops.kda       = [](maya_step *, const maya_block_desc *, const maya_kda_desc *) -> int { return 0; };
                ops.mla       = [](maya_step *s, const maya_block_desc *b, const maya_mla_desc *) -> int {
                    if (s && s->context && b) static_cast<ProdKvCtx *>(s->context)->run_kv_op(b->layer);
                    return 0;
                };
                ops.msa       = [](maya_step *s, const maya_block_desc *b, const maya_msa_desc *) -> int {
                    if (s && s->context && b) static_cast<ProdKvCtx *>(s->context)->run_kv_op(b->layer);
                    return 0;
                };
                ops.swa       = [](maya_step *s, const maya_block_desc *b, const maya_swa_desc *) -> int {
                    if (s && s->context && b) static_cast<ProdKvCtx *>(s->context)->run_kv_op(b->layer);
                    return 0;
                };
                ops.hc_stream = [](maya_step *, const maya_block_desc *, const maya_hc_stream_desc *) -> int { return 0; };
                ops.kv_step   = [](maya_step *s, const maya_block_desc *b, const maya_kv_step_desc *) -> int {
                    if (s && s->context && b) {
                        static_cast<ProdKvCtx *>(s->context)->run_kv_op(b->layer);
                    }
                    return 0;
                };

                for (uint32_t t = 0; t < 12u; ++t) {
                    pctx.step_tok = t;
                    maya_step st{};
                    st.struct_size = sizeof(st);
                    st.first = 0u;
                    st.end = pfiles->files.n_layer;
                    st.rows = 1u;
                    st.context = &pctx;
                    if (prod_mod->forward(pinst.get(), &st, &ops) != 0) {
                        throw std::runtime_error("kv_stream_off_eq_on: prod_mod->forward failed for " + fx.model_id);
                    }
                }
                uint64_t total_spills = 0u;
                for (auto &kv_ent : pctx.stores) {
                    if (!kv_ent.second->check().empty()) {
                        throw std::runtime_error("kv_stream_off_eq_on: production KV store invariant check failed for " +
                                                 fx.model_id);
                    }
                    total_spills += kv_ent.second->spill_writes();
                }
                if (pctx.stores.empty()) {
                    throw std::runtime_error("kv_stream_off_eq_on: production module " + fx.model_id +
                                             " emitted zero KV/attention operations during forward");
                }
                if (spill && total_spills == 0u) {
                    throw std::runtime_error("kv_stream_off_eq_on: production module " + fx.model_id +
                                             " recorded zero spill_writes under spilling KV ring");
                }
                spill_out = total_spills;
                return pctx.acc;
            };

            uint64_t p_sp_off = 0, p_sp_on = 0;
            const auto p_off = run_prod_module_kv_ring(64u, /*spill=*/false, p_sp_off);
            const auto p_on  = run_prod_module_kv_ring(4u, /*spill=*/true, p_sp_on);
            const auto pd    = compare_f32_vectors(p_off, p_on);
            prod_spill_writes  = cm_on.stats.spill_writes;
            prod_spill_reloads = cm_on.stats.spill_reloads;
            prod_resident      = cm_on.stats.resident_count;
            op_store_spills    = p_sp_on;
            op_store_kv_ok     = pd.bit_exact && (p_sp_on > 0u);
            prod_kv_ok         = cm_d.bit_exact && (prod_spill_writes > 0u) && (prod_spill_reloads > 0u) &&
                                 (prod_resident > 0u) && op_store_kv_ok;
            prod_kv_diff       = std::max(cm_d.max_abs_diff, pd.max_abs_diff);
            prod_kv_bits       = cm_d.mismatch_bits + pd.mismatch_bits;
            if (!prod_kv_ok) {
                throw std::runtime_error("kv_stream_off_eq_on: production module " + fx.model_id +
                                         " KV resident vs spilled diverged");
            }
        }

        // 1b. Explicitly separated, stateless per-case recipe KV-ring spill subcheck (N-P1-03):
        // zero global mutable state (safe under concurrent invocations), unconditional spill check.
        size_t case_idx = 0;
        const PluginRecipeCase *rc = nullptr;
        for (size_t ci = 0; ci < sizeof(kPluginCases) / sizeof(kPluginCases[0]); ++ci) {
            if (fx.model_id == kPluginCases[ci].id) {
                case_idx = ci;
                rc = &kPluginCases[ci];
                break;
            }
        }
        if (!rc) {
            throw std::runtime_error("kv_stream_off_eq_on: unknown fixture id " + fx.model_id);
        }

        auto entry_ptr = StatelessRecipeTable::entry_ptr_for_index(case_idx);
        const auto run_cpu_kv = [&](uint64_t ring_cells, bool spill, uint64_t &sp_out) -> std::vector<float> {
            auto src   = maya::loader::gguf_source::open(fx.model_path);
            auto files = maya::loader::make_model_files(*src);
            maya::loader::Registry fixture_reg;
            const std::string manifest_json =
                std::string("{\"schema\":1,\"id\":\"exact-suite-recipe-fixture\",\"display_name\":\"Exact Suite Recipe Fixture\","
                            "\"module_abi\":{\"major\":1,\"minor\":0},\"module_version\":\"1.0\","
                            "\"formats\":[\"gguf\"],\"gguf_architecture\":[\"") +
                rc->arch + "\"]}";
            fixture_reg.builtin(manifest_json.c_str(), entry_ptr);
            auto mod        = fixture_reg.open("exact-suite-recipe-fixture");
            auto inst       = maya::loader::create(mod, nullptr, &files->files);
            const auto geom = maya::loader::read_geometry(*src);
            maya::loader::role_binder binder(*src, files->files.n_layer);
            if (binder.bind(mod, inst.get(), geom) != 0) {
                throw std::runtime_error("kv_stream_off_eq_on: binder failed: " + binder.error());
            }
            maya::e2e::cpu_model cm(mod, inst.get(), *src, binder, files->files.n_layer, geom);
            cm.enable_kv_ring(ring_cells, spill, /*spill_limit_bytes=*/0u, fx.kv_format);
            const uint32_t toks[12] = {1u, 3u, 5u, 7u, 9u, 11u, 2u, 4u, 6u, 8u, 10u, 12u};
            auto logits = cm.forward(toks, 12u);
            sp_out = cm.kv_stats().spill_writes;
            // N-P1-03: Unconditional spill assertion (never skip when resident_count == 0!).
            if (spill && cm.kv_stats().spill_writes == 0u) {
                throw std::runtime_error("kv_stream_off_eq_on: recipe fixture recorded zero spill_writes under spilling ring");
            }
            return logits;
        };
        uint64_t r_sp_off = 0, r_sp_on = 0;
        const auto res_off = run_cpu_kv(64u, /*spill=*/false, r_sp_off);
        const auto res_on  = run_cpu_kv(4u, /*spill=*/true, r_sp_on);
        const auto d       = compare_f32_vectors(res_off, res_on);
        recipe_spill_writes = r_sp_on;
        recipe_kv_ok        = d.bit_exact && (r_sp_on > 0u);
        recipe_kv_diff      = d.max_abs_diff;
        recipe_kv_bits      = d.mismatch_bits;
    }

    // 2. Store-level KV ring resident vs spilled (exact format of this model) + GpuStore host-mapped & L4 cold spill.
    constexpr uint32_t kRows = 16u;
    constexpr uint32_t kDim  = 32u;
    maya::kv::config cfg_off{};
    cfg_off.n_kv_head     = 1u;
    cfg_off.head_dim      = kDim;
    cfg_off.format        = fx.kv_format;
    cfg_off.ring_cells    = 32u;
    cfg_off.spill_enabled = false;

    maya::kv::config cfg_on = cfg_off;
    cfg_on.ring_cells       = 4u;
    cfg_on.spill_enabled    = true;

    maya::kv::Store st_off(cfg_off);
    maya::kv::Store st_on(cfg_on);
    std::vector<float> k_in(kDim), v_in(kDim);
    for (uint32_t t = 0; t < kRows; ++t) {
        for (uint32_t j = 0; j < kDim; ++j) {
            k_in[j] = static_cast<float>(static_cast<int>((t * 13u + j * 7u) % 29u) - 14) / 8.0f;
            v_in[j] = static_cast<float>(static_cast<int>((t * 17u + j * 5u) % 23u) - 11) / 8.0f;
        }
        st_off.append(k_in.data(), v_in.data());
        st_on.append(k_in.data(), v_in.data());
    }
    st_on.spill_all();

    bool     store_ok   = (st_on.spill_writes() > 0u && st_off.check().empty() && st_on.check().empty());
    double   store_diff = 0.0;
    uint64_t store_bits = 0;
    std::vector<float> k_off(kDim), v_off(kDim), k_on(kDim), v_on(kDim);
    for (uint32_t t = 0; t < kRows; ++t) {
        st_off.fetch(t, k_off.data(), v_off.data(), false);
        st_on.fetch(t, k_on.data(), v_on.data(), /*reload=*/(t % 2u == 0u));
        const auto dk = compare_f32_vectors(k_off, k_on);
        const auto dv = compare_f32_vectors(v_off, v_on);
        if (!dk.bit_exact || !dv.bit_exact) store_ok = false;
        store_diff = std::max({store_diff, dk.max_abs_diff, dv.max_abs_diff});
        store_bits += dk.mismatch_bits + dv.mismatch_bits;
    }

    // 3. GpuStore VRAM resident vs host-mapped spill + L4 ColdKvStore block spill/fetch parity.
    bool gpu_store_ok = true;
    {
        AccountingDevOps ops(1, false);
        q4_launch launch{};
        maya::kv::GpuStore gs_res, gs_spill;
        gs_res.configure(MAYA_KV_F32, kDim, 4u);
        gs_spill.configure(MAYA_KV_F32, kDim, 4u);
        gs_spill.set_resident_limit(4u);  // forces host_mapped migration once need_rows > 4

        maya::kv::GpuStore::ColdSpillConfig cold_cfg;
        cold_cfg.path             = tmp.file(fx.model_id + "_cold_kv.bin");
        cold_cfg.block_rows       = 4u;
        cold_cfg.warm_cache_bytes = 64u * 1024u;
        cold_cfg.direct_io        = false;
        cold_cfg.remove_on_close  = true;
        cold_cfg.storage_probe    = [](const std::string &) {
            return maya::kv::StorageProbeResult{maya::kv::StorageKind::non_rotational, "nvme-mock", "non-rotational"};
        };
        gs_spill.configure_cold_spill(cold_cfg, &ops, 0);

        gs_res.ensure_capacity(ops, 0, launch, kRows, 0u);
        gs_spill.ensure_capacity(ops, 0, launch, 4u, 0u);
        std::vector<float> rows(static_cast<size_t>(kRows) * kDim);
        for (size_t i = 0; i < rows.size(); ++i) {
            rows[i] = static_cast<float>(static_cast<int>((i * 19u + 3u) % 41u) - 20) / 16.0f;
        }
        ops.copy(launch, gs_res.raw_ptr(), rows.data(), rows.size() * sizeof(float));
        ops.copy(launch, gs_spill.raw_ptr(), rows.data(), 4u * kDim * sizeof(float));
        // Grow past resident limit (4 -> 16) preserving first 4 rows.
        gs_spill.ensure_capacity(ops, 0, launch, kRows, 4u);
        ops.copy(launch, static_cast<float *>(gs_spill.raw_ptr()) + 4u * kDim, rows.data() + 4u * kDim,
                 (kRows - 4u) * kDim * sizeof(float));

        // Spill all 4 blocks to L4 ColdKvStore, zero the GPU/mapped buffer and warm cache, then fetch back.
        gs_spill.spill_blocks_to_cold(ops, launch, 0u, 0u, 4u);
        ops.fill(launch, gs_spill.raw_ptr(), 0, gs_spill.allocated_bytes());
        gs_spill.clear_cold_warm_cache();
        const uint32_t bids[4] = {0u, 1u, 2u, 3u};
        gs_spill.fetch_blocks_from_cold(ops, launch, bids, 4u, 0u);

        std::vector<float> got_res(rows.size()), got_spill(rows.size());
        ops.copy(launch, got_res.data(), gs_res.raw_ptr(), rows.size() * sizeof(float));
        ops.copy(launch, got_spill.data(), gs_spill.raw_ptr(), rows.size() * sizeof(float));
        const auto d_gs = compare_f32_vectors(got_res, got_spill);
        gpu_store_ok    = d_gs.bit_exact && gs_spill.is_spilled() && gs_spill.cold_stats().blocks_written == 4u;
        store_diff      = std::max(store_diff, d_gs.max_abs_diff);
        store_bits += d_gs.mismatch_bits;

        gs_res.release(ops, 0);
        gs_spill.release(ops, 0);
        if (ops.live_allocs != 0) gpu_store_ok = false;
    }

    r.max_abs_diff  = std::max({prod_kv_diff, recipe_kv_diff, store_diff});
    r.mismatch_bits = prod_kv_bits + recipe_kv_bits + store_bits;
    r.passed        = prod_kv_ok && recipe_kv_ok && store_ok && gpu_store_ok;
    if (fx.model_id != "qwen4moe") {
        r.detail = "production_cpu_kv=" + std::string(prod_kv_ok ? "pass" : "fail") +
                   "(spill_writes=" + std::to_string(prod_spill_writes) +
                   ",reloads=" + std::to_string(prod_spill_reloads) +
                   ",resident=" + std::to_string(prod_resident) + ")" +
                   " module_op_store_kv=" + std::string(op_store_kv_ok ? "pass" : "fail") +
                   "(spill_writes=" + std::to_string(op_store_spills) + ")" +
                   " recipe_fixture_kv=" + std::string(recipe_kv_ok ? "pass" : "fail") +
                   "(spill_writes=" + std::to_string(recipe_spill_writes) + ")" +
                   " store_l4=" + std::string(store_ok && gpu_store_ok ? "pass" : "fail");
    } else {
        r.detail = r.passed
                       ? "production_store=pass(spill_writes=" + std::to_string(st_on.spill_writes()) +
                             ") l4_cold_store=pass"
                       : "streamed/spilled KV diverged from resident KV";
    }
    return r;
}

CheckResult inv_draft_off_eq_on(const ModelFixture &fx) {
    CheckResult r;
    r.id          = "draft_off_eq_on";
    r.description = "Greedy draft-off equals draft-on (lookup + MTP + Drafter verify) token-for-token";

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2};
    q4::ids_run_options base_opt;
    base_opt.ids       = prompt;
    base_opt.n_predict = 10;
    base_opt.chunk     = 8;

    const auto ref = q4::run_ids(*fx.be, base_opt);

    // 1. Lookup drafting ON.
    q4::ids_run_options lk_opt = base_opt;
    lk_opt.draft.lookup        = true;
    lk_opt.draft.window        = 4;
    const auto lk_res          = q4::run_ids(*fx.be, lk_opt);

    // 2. MTP speculative drafting ON (native MTP on qwen4moe; proxy MTP over real state on plug-ins).
    q4::ids_run_options mtp_opt = base_opt;
    mtp_opt.draft.mtp           = true;
    mtp_opt.draft.window        = 4;
    mtp_opt.draft.min_p         = 0.0f;
    q4::ids_run_result mtp_res;
    if (fx.be->info().mtp) {
        mtp_res = q4::run_ids(*fx.be, mtp_opt);
    } else {
        ProxyMtpBackend proxy(*fx.be);
        mtp_res = q4::run_ids(proxy, mtp_opt);
    }

    // 3. Also verify maya::draft::Drafter verify contract against ref tokens.
    bool drafter_ok = true;
    {
        const uint32_t tap_layer = 0u;
        maya::draft::config dc{};
        dc.family     = maya::draft::dfly2;
        dc.max_drafts = 4u;
        dc.vocab      = fx.be->info().n_vocab;
        dc.n_embd     = fx.be->info().n_embd;
        dc.n_layer    = 4u;
        dc.tap_layers = &tap_layer;
        dc.n_taps     = 1u;
        maya::draft::Drafter dr(dc);
        dr.begin(static_cast<uint32_t>(prompt.back()), static_cast<uint32_t>(prompt.size()));
        std::vector<float> fake_hidden(dc.n_embd, 0.25f);
        dr.observe_layer(0u, fake_hidden.data());
        uint32_t drafts[4]{};
        float    conf[4]{};
        const uint32_t np = dr.propose(4u, drafts, conf);
        std::vector<int32_t> argmax_rows(np + 1u);
        for (uint32_t i = 0; i <= np && i < ref.out.size(); ++i) argmax_rows[i] = ref.out[i];
        uint32_t accepted = 0;
        uint32_t emitted[5]{};
        const uint32_t ne = dr.verify(drafts, np, argmax_rows.data(), &accepted, emitted, 5u);
        if (ne == 0u || ne > np + 1u) {
            drafter_ok = false;
        } else {
            for (uint32_t i = 0; i < ne; ++i) {
                if (static_cast<int32_t>(emitted[i]) != ref.out[i]) drafter_ok = false;
            }
        }
    }

    const bool lk_eq  = (lk_res.out == ref.out);
    const bool mtp_eq = (mtp_res.out == ref.out);
    r.passed          = (ref.out.size() == 10u) && lk_eq && mtp_eq && drafter_ok;
    r.mismatch_bits   = r.passed ? 0u : 1u;
    r.detail          = r.passed
                            ? "10 greedy tokens identical across draft-off, lookup, MTP, and Drafter::verify"
                            : "draft-on token sequence diverged from draft-off";
    return r;
}

CheckResult inv_vision_lend_off_eq_on(const ModelFixture &fx, const ScopedTempDir &tmp) {
    CheckResult r;
    r.id          = "vision_lend_off_eq_on";
    r.description = "Vision VLEND/VRECLAIM lifecycle leaves 0 residual VRAM and 0 text logit drift";

    const std::vector<int32_t> prompt = {1, 4, 7, 10, 13};
    auto run_text_probe = [&](q4::backend &be) -> std::pair<std::vector<float>, std::vector<int32_t>> {
        const int32_t seq = be.seq_new();
        std::vector<float>   all_logits;
        std::vector<int32_t> toks;
        std::vector<float>   row;
        q4::append_options   ao;
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = &row;
        be.append(seq, {static_cast<int64_t>(prompt.size()), prompt.data(), nullptr, nullptr}, ao);
        all_logits.insert(all_logits.end(), row.begin(), row.end());
        int32_t tok = q4::greedy_pick(row.data(), be.info().n_vocab);
        toks.push_back(tok);
        for (int step = 0; step < 4; ++step) {
            be.append(seq, {1, &tok, nullptr, nullptr}, ao);
            all_logits.insert(all_logits.end(), row.begin(), row.end());
            tok = q4::greedy_pick(row.data(), be.info().n_vocab);
            toks.push_back(tok);
        }
        be.seq_free(seq);
        return {all_logits, toks};
    };

    // Baseline text run before any vision lending.
    const auto base = run_text_probe(*fx.be);

    // 1. Exercise VisionRuntime tiled encode under loose vs tight VLEND budget + full VRECLAIM.
    bool runtime_ok = true;
    {
        maya::vision::model_shape shape{};
        shape.n_embd        = kE;
        shape.patch         = 14u;
        shape.merge         = 2u;
        shape.bytes_per_row = 4096u;
        maya::vision::lend_config lcfg{};
        lcfg.device_index         = 0u;
        lcfg.device_free_bytes    = 64u * 1024u * 1024u;
        lcfg.engine_reserve_bytes = 8u * 1024u * 1024u;
        lcfg.max_lend_bytes       = 16u * 1024u * 1024u;

        // Synthetic deterministic 56x56 RGB8 image -> 2x2 = 4 output rows.
        constexpr uint32_t W = 56u, H = 56u;
        std::vector<uint8_t> rgb(W * H * 3u);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
        maya::vision::image_view img{W, H, W * 3u, rgb.data()};

        maya::vision::VisionRuntime vr_full(0u, shape, lcfg);
        maya::vision::VisionRuntime vr_tight(0u, shape, lcfg);
        vr_full.vlend(1024u * 1024u);
        vr_tight.vlend(shape.bytes_per_row);  // 1 row at a time -> multi-chunk tiling

        maya::vision::vision_rows out_full, out_tight;
        std::string err1, err2;
        const int rc1 = vr_full.encode(img, 0, out_full, &err1);
        const int rc2 = vr_tight.encode(img, 0, out_tight, &err2);
        const auto d_img = compare_f32_vectors(out_full.embd, out_tight.embd);

        const uint64_t g_before_full = vr_full.generation();
        vr_full.vreclaim(0u);
        vr_tight.vreclaim(0u);
        runtime_ok = (rc1 == 0 && rc2 == 0 && d_img.bit_exact && out_full.pos == out_tight.pos &&
                      vr_full.lender().lent_bytes() == 0u && vr_full.cached_bytes() == 0u &&
                      vr_tight.lender().lent_bytes() == 0u && vr_tight.cached_bytes() == 0u &&
                      vr_full.generation() > g_before_full &&
                      vr_full.lender().check().empty() && vr_tight.lender().check().empty());
    }

    // 2. Exercise backend VLEND/VRECLAIM on vision-capable plug-in modules (or verify text-only refusal on hy4).
    bool backend_lend_ok = true;
    std::pair<std::vector<float>, std::vector<int32_t>> after;
    if (fx.model_id != "qwen4moe") {
        auto fx_vis = build_fixture(tmp, fx.model_id, /*n_threads=*/2, /*n_seq_max=*/2, /*with_mmproj=*/true);
        if (fx.vision_supported) {
            const uint64_t cap  = fx_vis.be->vision_lend_cap();
            const uint64_t lent = fx_vis.be->vision_lend(4096u);
            const uint64_t recl = fx_vis.be->vision_reclaim(0u);
            const uint64_t zero = fx_vis.be->vision_reclaim(0u);
            backend_lend_ok     = (cap > 0u && lent == 4096u && recl == 4096u && zero == 0u);
        } else {
            backend_lend_ok = (fx_vis.be->vision_lend_cap() == 0u);
        }
        after = run_text_probe(*fx_vis.be);
    } else {
        after = run_text_probe(*fx.be);
    }

    const auto d_txt = compare_f32_vectors(base.first, after.first);
    r.max_abs_diff   = d_txt.max_abs_diff;
    r.mismatch_bits  = d_txt.mismatch_bits;
    r.passed         = runtime_ok && backend_lend_ok && d_txt.bit_exact && (base.second == after.second);
    r.detail         = r.passed
                           ? "VLEND->encode->VRECLAIM(0) left 0 lent bytes, 0 cached bytes, and bit-exact text logits"
                           : "vision lend lifecycle left residual state or drifted text logits";
    return r;
}

CheckResult inv_eager_eq_graph(const ModelFixture &fx) {
    CheckResult r;
    r.id          = "eager_eq_graph";
    r.description = "Eager decode execution equals StepGraph captured graph replay (including invalidation/recapture)";

    const std::vector<int32_t> prompt = {3, 6, 9, 12};
    constexpr int              kSteps = 6;
    const uint32_t             nv     = fx.be->info().n_vocab;

    auto run_mode = [&](bool graph_enabled, StepGraphStats &stats_out,
                        int64_t &leaked_allocs, size_t &leaked_graphs)
        -> std::pair<std::vector<float>, std::vector<int32_t>> {
        AccountingDevOps ops(1, /*graphs_supported=*/true);
        q4_launch launch{};
        float *d_logits = static_cast<float *>(ops.alloc(0, nv * sizeof(float), q4_mem::device));

        const int32_t seq = fx.be->seq_new();
        std::vector<float> pre_row;
        q4::append_options ao_pre;
        ao_pre.logits     = q4::logits_mode::last;
        ao_pre.logits_out = &pre_row;
        fx.be->append(seq, {static_cast<int64_t>(prompt.size()), prompt.data(), nullptr, nullptr}, ao_pre);
        uint32_t tok = static_cast<uint32_t>(q4::greedy_pick(pre_row.data(), nv));

        std::vector<float>   all_logits;
        std::vector<int32_t> argmax_toks;
        {
            StepGraph sg;
            sg.init(ops, 0, nv, graph_enabled);

            // Emit closure captures device pointer d_tok/d_pos and runs the model step into d_logits.
            auto emit = [&](const int32_t *d_tok, const int32_t * /*d_pos*/, bool with_argmax) {
                ops.enqueue_host_op([&fx, seq, d_tok, d_logits, nv] {
                    const int32_t t_in = *d_tok;
                    std::vector<float> row;
                    q4::append_options ao;
                    ao.logits     = q4::logits_mode::last;
                    ao.logits_out = &row;
                    fx.be->append(seq, {1, &t_in, nullptr, nullptr}, ao);
                    std::memcpy(d_logits, row.data(), nv * sizeof(float));
                });
                if (with_argmax) {
                    if (!sg.emit_argmax(launch, d_logits)) {
                        throw std::runtime_error("StepGraph emit_argmax failed");
                    }
                }
            };

            for (int step = 0; step < kSteps; ++step) {
                // Trigger a KV capacity shape-key change at step 3 to test graph invalidation + recapture.
                const StepGraphKey key{step < 3 ? 64u : 128u, 0u, 0u, 0u};
                if (step % 2 == 0) {
                    const auto logits = sg.run_logits(launch, tok, static_cast<uint32_t>(prompt.size() + step),
                                                      key, /*can_capture=*/true, d_logits, emit);
                    all_logits.insert(all_logits.end(), logits.begin(), logits.end());
                    const int32_t next = q4::greedy_pick(logits.data(), nv);
                    argmax_toks.push_back(next);
                    tok = static_cast<uint32_t>(next);
                } else {
                    const uint32_t next = sg.run_argmax(launch, tok, static_cast<uint32_t>(prompt.size() + step),
                                                        key, /*can_capture=*/true, emit);
                    std::vector<float> row(nv);
                    ops.copy(launch, row.data(), d_logits, nv * sizeof(float));
                    all_logits.insert(all_logits.end(), row.begin(), row.end());
                    argmax_toks.push_back(static_cast<int32_t>(next));
                    tok = next;
                }
            }
            stats_out = sg.stats();
        }
        fx.be->seq_free(seq);
        ops.release(0, d_logits, q4_mem::device);
        leaked_allocs = ops.live_allocs;
        leaked_graphs = ops.live_graphs();
        return {all_logits, argmax_toks};
    };

    StepGraphStats st_eager{}, st_graph{};
    int64_t leak_a_e = 0, leak_a_g = 0;
    size_t  leak_g_e = 0, leak_g_g = 0;
    const auto eager_out = run_mode(/*graph_enabled=*/false, st_eager, leak_a_e, leak_g_e);
    const auto graph_out = run_mode(/*graph_enabled=*/true, st_graph, leak_a_g, leak_g_g);

    const auto d     = compare_f32_vectors(eager_out.first, graph_out.first);
    const bool stats_ok = (st_eager.fallbacks == kSteps && st_eager.captures == 0u &&
                           st_graph.captures >= 2u && st_graph.replays == kSteps &&
                           st_graph.invalidations >= 2u &&
                           leak_a_e == 0 && leak_a_g == 0 && leak_g_e == 0 && leak_g_g == 0);
    r.max_abs_diff  = d.max_abs_diff;
    r.mismatch_bits = d.mismatch_bits;
    r.passed        = d.bit_exact && (eager_out.second == graph_out.second) && stats_ok;
    r.detail        = r.passed
                          ? "eager == StepGraph replay bit-exact (captures=" + std::to_string(st_graph.captures) +
                                ", replays=" + std::to_string(st_graph.replays) +
                                ", invalidations=" + std::to_string(st_graph.invalidations) + ", leaks=0)"
                          : "StepGraph replay diverged from eager or leaked resources";
    return r;
}

// ---------------------------------------------------------------------------
// Contract Gates G1..G6 + Deterministic Planted Failing Controls
// ---------------------------------------------------------------------------

CheckResult run_gate_g1(bool inject_fault) {
    CheckResult r;
    r.id             = "G1";
    r.description    = "NaN/Inf & uninitialized-memory safety gate";
    r.fault_injected = inject_fault;

    const float inf  = std::numeric_limits<float>::infinity();
    const float nan  = std::numeric_limits<float>::quiet_NaN();
    const float tiny = std::numeric_limits<float>::denorm_min();
    const std::vector<float> specials = {nan, inf, -inf, tiny, -tiny, -0.0f, 0.0f, 1.0f};

    // 1. Non-finite rejection across special IEEE-754 logits.
    constexpr uint32_t kV = 64u;
    bool nan_inf_ok = true;
    for (size_t idx = 0; idx < specials.size(); ++idx) {
        std::vector<float> logits(kV, -1.0f);
        logits[17] = 2.0f;
        logits[63] = specials[idx];

        if (inject_fault && !std::isfinite(logits[63])) {
            // Planted broken control: masks NaN/Inf to 0.0f before argmax.
            logits[63] = 0.0f;
        }

        // Strict contract: any row containing non-finite value must be rejected.
        bool has_nonfinite = false;
        for (float v : logits) {
            if (!std::isfinite(v)) {
                has_nonfinite = true;
                break;
            }
        }
        const int32_t winner = has_nonfinite ? -1 : q4::greedy_pick(logits.data(), kV);
        const int32_t expect = std::isfinite(specials[idx]) ? 17 : -1;
        if (winner != expect) {
            nan_inf_ok = false;
            ++r.mismatch_bits;
        }
    }

    // 2. Uninitialized-memory poison & canary guard safety on maya_core_ref_epilogue.
    constexpr size_t   kPad  = 64u;
    constexpr uint32_t kRows = 4u, kCols = 32u;
    constexpr size_t   kN    = kRows * kCols;
    constexpr float    kPoison = -1234567.0f;
    std::vector<uint8_t> guarded(kN * sizeof(float) + 2u * kPad, 0xa5u);
    float *out_ptr = reinterpret_cast<float *>(guarded.data() + kPad);
    for (size_t i = 0; i < kN; ++i) out_ptr[i] = kPoison;

    std::vector<float> a(kN, 1.5f), b(kN, 2.0f);
    maya_epilogue_desc ed{};
    ed.struct_size = sizeof ed;
    ed.rows        = kRows;
    ed.cols        = kCols;
    ed.variant     = MAYA_EPI_SWIGLU;
    ed.a           = a.data();
    ed.b           = b.data();
    ed.out         = out_ptr;
    const int rc   = maya_core_ref_epilogue(&ed);

    if (inject_fault) {
        // Planted broken control: leaves last element uninitialized poison and corrupts trailing canary.
        out_ptr[kN - 1u] = kPoison;
        guarded[kPad + kN * sizeof(float)] = 0x5au;
    }

    bool mem_ok = (rc == 0);
    for (size_t i = 0; i < kN; ++i) {
        if (!std::isfinite(out_ptr[i]) || float_bits(out_ptr[i]) == float_bits(kPoison)) {
            mem_ok = false;
            ++r.mismatch_bits;
        }
    }
    for (size_t i = 0; i < kPad; ++i) {
        if (guarded[i] != 0xa5u || guarded[kPad + kN * sizeof(float) + i] != 0xa5u) {
            mem_ok = false;
            ++r.mismatch_bits;
        }
    }

    r.passed = nan_inf_ok && mem_ok;
    r.detail = r.passed
                   ? "all NaN/Inf rows rejected, 0 uninitialized elements, 128B canary guards intact"
                   : "G1 violation: non-finite masking or uninitialized/canary corruption caught";
    return r;
}

CheckResult run_gate_g2(bool inject_fault) {
    CheckResult r;
    r.id             = "G2";
    r.description    = "Canonical deterministic reduction & tie-break gate";
    r.fault_injected = inject_fault;

    // 1. Canonical binary64 reduction with cancelling large terms (distinguishes FP64 from FP32 narrow sum).
    constexpr uint64_t kElems = 8u;
    std::vector<float> p0(kElems, 16777216.0f);
    std::vector<float> p1(kElems, 1.0f);
    std::vector<float> p2(kElems, -16777216.0f);
    const float *ptrs[3] = {p0.data(), p1.data(), p2.data()};
    const auto plan      = maya::multigpu::plan_uneven_tp(3u, kElems);

    std::vector<float> first_sum(kElems, 0.0f);
    bool reduce_ok = true;
    for (int rep = 0; rep < 5; ++rep) {
        std::vector<float> got(kElems, 0.0f);
        if (inject_fault) {
            // Planted broken control: narrow FP32 left-to-right sum loses the +1.0f unit between +/-2^24.
            for (uint64_t i = 0; i < kElems; ++i) {
                float acc = p0[i];
                acc += p1[i];
                acc += p2[i];
                got[i] = acc;
            }
        } else {
            if (maya::multigpu::host_all_reduce(plan, ptrs, kElems, got.data()) != 0) {
                reduce_ok = false;
            }
        }
        if (rep == 0) {
            first_sum = got;
        } else if (std::memcmp(first_sum.data(), got.data(), kElems * sizeof(float)) != 0) {
            reduce_ok = false;
            ++r.mismatch_bits;
        }
        for (uint64_t i = 0; i < kElems; ++i) {
            const double diff = std::fabs(static_cast<double>(got[i]) - 1.0);
            if (float_bits(got[i]) != float_bits(1.0f)) {
                reduce_ok      = false;
                r.max_abs_diff = std::max(r.max_abs_diff, diff);
                ++r.mismatch_bits;
            }
        }
    }

    // 2. Deterministic lowest-index tie-break across exact ties and +/-0.0f.
    std::vector<float> tied(32u, -2.0f);
    tied[5]  = 3.5f;
    tied[17] = 3.5f;
    tied[29] = 3.5f;

    auto pick_fn = [&](const float *row, uint32_t n) -> int32_t {
        if (!inject_fault) return q4::greedy_pick(row, n);
        // Planted broken control: uses >= instead of >, breaking ties to highest index.
        int32_t best = 0;
        float   bv   = row[0];
        for (uint32_t i = 1u; i < n; ++i) {
            if (row[i] >= bv) {
                bv   = row[i];
                best = static_cast<int32_t>(i);
            }
        }
        return best;
    };

    bool tie_ok = true;
    for (int rep = 0; rep < 5; ++rep) {
        if (pick_fn(tied.data(), static_cast<uint32_t>(tied.size())) != 5) {
            tie_ok = false;
            ++r.mismatch_bits;
        }
    }

    r.passed = reduce_ok && tie_ok;
    r.detail = r.passed
                   ? "FP64 canonical reduction exact (5x byte-identical) and lowest-id tie-break verified"
                   : "G2 violation: narrow FP32 reduction loss or non-canonical tie-break caught";
    return r;
}

CheckResult run_gate_g3(bool inject_fault) {
    CheckResult r;
    r.id             = "G3";
    r.description    = "Bounds & odd-tile alignment gate (T = 1, 7, 15, 16, 17, 31, 33)";
    r.fault_injected = inject_fault;

    const int32_t  tile_sizes[] = {1, 7, 15, 16, 17, 31, 33};
    constexpr uint32_t kCols    = 33u;  // odd column count
    constexpr size_t   kPad     = 64u;
    constexpr float    kPoison  = -99999.0f;

    // Reference isolated T=1 row for row-independence verification.
    std::vector<float> probe_a(kCols), probe_b(kCols);
    for (uint32_t c = 0; c < kCols; ++c) {
        probe_a[c] = static_cast<float>(static_cast<int>((c * 7u + 3u) % 19u) - 9) / 8.0f;
        probe_b[c] = static_cast<float>(static_cast<int>((c * 5u + 11u) % 17u) - 8) / 8.0f;
    }
    std::vector<float> iso_out(kCols, 0.0f);
    {
        maya_epilogue_desc ed{};
        ed.struct_size = sizeof ed;
        ed.rows        = 1u;
        ed.cols        = kCols;
        ed.variant     = MAYA_EPI_SWIGLU;
        ed.a           = probe_a.data();
        ed.b           = probe_b.data();
        ed.out         = iso_out.data();
        maya_core_ref_epilogue(&ed);
    }

    bool all_ok = true;
    for (int32_t T : tile_sizes) {
        const size_t n = static_cast<size_t>(T) * kCols;
        std::vector<float> a(n), b(n), ref(n);
        for (int32_t row = 0; row < T; ++row) {
            for (uint32_t c = 0; c < kCols; ++c) {
                const float va = (row == T - 1)
                                     ? probe_a[c]
                                     : static_cast<float>(static_cast<int>((row * 13 + static_cast<int>(c) * 7) % 23) - 11) / 8.0f;
                const float vb = (row == T - 1)
                                     ? probe_b[c]
                                     : static_cast<float>(static_cast<int>((row * 11 + static_cast<int>(c) * 5) % 19) - 9) / 8.0f;
                a[static_cast<size_t>(row) * kCols + c] = va;
                b[static_cast<size_t>(row) * kCols + c] = vb;
                const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(va)));
                ref[static_cast<size_t>(row) * kCols + c] = static_cast<float>(static_cast<double>(va) * sig * static_cast<double>(vb));
            }
        }

        std::vector<uint8_t> guarded(n * sizeof(float) + 2u * kPad, 0xa5u);
        float *out = reinterpret_cast<float *>(guarded.data() + kPad);
        for (size_t i = 0; i < n; ++i) out[i] = kPoison;

        maya_epilogue_desc ed{};
        ed.struct_size = sizeof ed;
        // Planted broken control: truncates odd tail to multiple of 16 and overflows trailing canary.
        const uint32_t run_rows = inject_fault ? static_cast<uint32_t>(T & ~15) : static_cast<uint32_t>(T);
        ed.rows        = run_rows;
        ed.cols        = kCols;
        ed.variant     = MAYA_EPI_SWIGLU;
        ed.a           = a.data();
        ed.b           = b.data();
        ed.out         = out;
        if (run_rows > 0u) {
            if (maya_core_ref_epilogue(&ed) != 0) all_ok = false;
        }
        if (inject_fault) {
            guarded[kPad + n * sizeof(float)] = 0xeeu;  // 1-byte out-of-bounds write
        }

        // Verify exact match on all rows (including odd tail), canary integrity, and row independence.
        for (size_t i = 0; i < n; ++i) {
            const double diff = std::fabs(static_cast<double>(out[i]) - static_cast<double>(ref[i]));
            if (!std::isfinite(out[i]) || float_bits(out[i]) == float_bits(kPoison) || diff > 1e-6) {
                all_ok         = false;
                r.max_abs_diff = std::max(r.max_abs_diff, diff);
                ++r.mismatch_bits;
            }
        }
        // Last row must match isolated T=1 bit-for-bit.
        const float *last_row = out + static_cast<size_t>(T - 1) * kCols;
        if (std::memcmp(last_row, iso_out.data(), kCols * sizeof(float)) != 0) {
            all_ok = false;
            ++r.mismatch_bits;
        }
        // Check 64B front and back canary guards.
        for (size_t i = 0; i < kPad; ++i) {
            if (guarded[i] != 0xa5u || guarded[kPad + n * sizeof(float) + i] != 0xa5u) {
                all_ok = false;
                ++r.mismatch_bits;
            }
        }

        // Also test odd-tile SWA causal attention bounds on T.
        constexpr uint32_t kSwaDim = 16u;
        std::vector<float> sq(static_cast<size_t>(T) * kSwaDim, 0.25f);
        std::vector<float> sk(static_cast<size_t>(T) * kSwaDim, 0.5f);
        std::vector<float> sv(static_cast<size_t>(T) * kSwaDim, 1.0f);
        std::vector<float> so(static_cast<size_t>(T) * kSwaDim, kPoison);
        maya_swa_desc sw{};
        sw.struct_size = sizeof sw;
        sw.tokens      = static_cast<uint32_t>(T);
        sw.n_head      = 1u;
        sw.n_kv_head   = 1u;
        sw.head_dim    = kSwaDim;
        sw.window      = 5u;
        sw.causal      = 1u;
        sw.q           = sq.data();
        sw.k           = sk.data();
        sw.v           = sv.data();
        sw.out         = so.data();
        if (maya_core_ref_swa(&sw) != 0) all_ok = false;
        for (float v : so) {
            if (std::fabs(v - 1.0f) > 1e-5f) {
                all_ok = false;
                ++r.mismatch_bits;
            }
        }
    }

    r.passed = all_ok;
    r.detail = r.passed
                   ? "T={1,7,15,16,17,31,33} odd-tile outputs, row-independence & 64B guards passed"
                   : "G3 violation: omitted odd-tile tail or out-of-bounds canary overwrite caught";
    return r;
}

CheckResult run_gate_g4(bool inject_fault) {
    CheckResult r;
    r.id             = "G4";
    r.description    = "State checkpoint (Q4RS/Q4RF) bit-exact round-trip & fail-closed validation gate";
    r.fault_injected = inject_fault;

    ScopedTempDir tmp;
    auto fx = build_fixture(tmp, "hy4", /*n_threads=*/2, /*n_seq_max=*/4);

    const std::vector<int32_t> p1 = {1, 3, 5, 7, 9};
    const std::vector<int32_t> p2 = {2, 4, 6};

    const int32_t s_ref = fx.be->seq_new();
    std::vector<float> row;
    q4::append_options ao;
    ao.logits     = q4::logits_mode::last;
    ao.logits_out = &row;
    fx.be->append(s_ref, {static_cast<int64_t>(p1.size()), p1.data(), nullptr, nullptr}, ao);

    // Capture Q4RS and Q4RF at p1.
    std::vector<uint8_t> q4rs_bytes, q4rf_bytes;
    fx.be->seq_write(s_ref, q4rs_bytes);
    const auto rp = fx.be->rp_take(s_ref);
    fx.be->rp_write(rp.id, q4rf_bytes);

    // Advance reference sequence through p2 and record expected logits.
    std::vector<float> ref_after_p2;
    ao.logits_out = &ref_after_p2;
    fx.be->append(s_ref, {static_cast<int64_t>(p2.size()), p2.data(), nullptr, nullptr}, ao);

    // 1. Q4RS round-trip into a fresh sequence.
    const int32_t s_q4rs = fx.be->seq_new();
    std::vector<float> q4rs_after_p2;
    bool q4rs_read_ok = true;
    try {
        if (inject_fault) {
            // Planted broken control: serializes a stale/mismatched sequence state (different token history)
            // so framing is valid Q4RS but checkpointed KV/recurrent payload diverges.
            const int32_t s_bad = fx.be->seq_new();
            std::vector<int32_t> p1_bad = p1;
            p1_bad.back()               = (p1_bad.back() + 1) % static_cast<int32_t>(fx.be->info().n_vocab);
            std::vector<float> dummy;
            q4::append_options ao_bad;
            ao_bad.logits     = q4::logits_mode::last;
            ao_bad.logits_out = &dummy;
            fx.be->append(s_bad, {static_cast<int64_t>(p1_bad.size()), p1_bad.data(), nullptr, nullptr}, ao_bad);
            std::vector<uint8_t> bad_q4rs;
            fx.be->seq_write(s_bad, bad_q4rs);
            fx.be->seq_free(s_bad);
            fx.be->seq_read(s_q4rs, bad_q4rs.data(), bad_q4rs.size());
        } else {
            fx.be->seq_read(s_q4rs, q4rs_bytes.data(), q4rs_bytes.size());
        }
        ao.logits_out = &q4rs_after_p2;
        fx.be->append(s_q4rs, {static_cast<int64_t>(p2.size()), p2.data(), nullptr, nullptr}, ao);
    } catch (const std::exception &) {
        q4rs_read_ok = false;
    }

    // 2. Q4RF round-trip: advance further with garbage tokens, restore from deserialized Q4RF, replay p2.
    const int32_t s_q4rf = fx.be->seq_new();
    fx.be->seq_copy(s_ref, s_q4rf);
    const auto rp2 = fx.be->rp_read(q4rf_bytes.data(), q4rf_bytes.size());
    if (!inject_fault) {
        fx.be->seq_restore(s_q4rf, rp2.id);
    }
    std::vector<float> q4rf_after_p2;
    ao.logits_out = &q4rf_after_p2;
    fx.be->append(s_q4rf, {static_cast<int64_t>(p2.size()), p2.data(), nullptr, nullptr}, ao);

    // 3. Fail-closed header / truncation validation via StateReader & seq_read.
    bool fail_closed_ok = true;
    {
        std::vector<uint8_t> bad_magic = q4rs_bytes;
        if (bad_magic.size() >= 4u) bad_magic[0] ^= 0xffu;
        bool threw_magic = false;
        try {
            fx.be->seq_read(s_q4rs, bad_magic.data(), bad_magic.size());
        } catch (const std::exception &) {
            threw_magic = true;
        }
        bool threw_trunc = false;
        try {
            fx.be->seq_read(s_q4rs, q4rs_bytes.data(), q4rs_bytes.size() / 2u);
        } catch (const std::exception &) {
            threw_trunc = true;
        }
        const uint32_t peeked_rs = peek_state_position(q4rs_bytes.data(), q4rs_bytes.size(), kMagicQ4RS);
        const uint32_t peeked_rf = peek_state_position(q4rf_bytes.data(), q4rf_bytes.size(), kMagicQ4RF);
        fail_closed_ok = threw_magic && threw_trunc && (peeked_rs == p1.size()) && (peeked_rf == p1.size());
    }

    fx.be->rp_free(rp.id);
    fx.be->rp_free(rp2.id);
    fx.be->seq_free(s_ref);
    fx.be->seq_free(s_q4rs);
    fx.be->seq_free(s_q4rf);

    const auto d_rs = compare_f32_vectors(ref_after_p2, q4rs_after_p2);
    const auto d_rf = compare_f32_vectors(ref_after_p2, q4rf_after_p2);
    r.max_abs_diff  = std::max(d_rs.max_abs_diff, d_rf.max_abs_diff);
    r.mismatch_bits = d_rs.mismatch_bits + d_rf.mismatch_bits;
    r.passed        = q4rs_read_ok && d_rs.bit_exact && d_rf.bit_exact && fail_closed_ok;
    r.detail        = r.passed
                          ? "Q4RS & Q4RF round-trip bit-exact and corrupt/truncated records failed closed"
                          : "G4 violation: Q4RS/Q4RF state corruption or skipped restore caught";
    return r;
}

CheckResult run_gate_g5(bool inject_fault) {
    CheckResult r;
    r.id             = "G5";
    r.description    = "Cross-slot isolation & STOP cancellation gate";
    r.fault_injected = inject_fault;

    ScopedTempDir tmp;
    auto fx = build_fixture(tmp, "ik2", /*n_threads=*/2, /*n_seq_max=*/2);

    // 1. Cross-slot isolation: slot 0 solo vs slot 0 running beside noisy slot 1.
    const std::vector<int32_t> p0 = {1, 5, 9, 13};
    const std::vector<int32_t> p1 = {20, 21, 22, 23, 24, 25};
    std::vector<float> solo_logits;
    {
        const int32_t s = fx.be->seq_new();
        q4::append_options ao;
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = &solo_logits;
        fx.be->append(s, {static_cast<int64_t>(p0.size()), p0.data(), nullptr, nullptr}, ao);
        int32_t tok = q4::greedy_pick(solo_logits.data(), fx.be->info().n_vocab);
        fx.be->append(s, {1, &tok, nullptr, nullptr}, ao);
        fx.be->seq_free(s);
    }

    std::vector<float> slot0_logits;
    {
        const int32_t s0 = fx.be->seq_new();
        const int32_t s1 = fx.be->seq_new();
        std::vector<float> row0, row1;
        q4::append_options ao;
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = &row0;
        fx.be->append(s0, {static_cast<int64_t>(p0.size()), p0.data(), nullptr, nullptr}, ao);
        ao.logits_out = &row1;
        fx.be->append(s1, {static_cast<int64_t>(p1.size()), p1.data(), nullptr, nullptr}, ao);

        std::vector<float> b0, b1;
        const int32_t t0 = q4::greedy_pick(row0.data(), fx.be->info().n_vocab);
        const int32_t t1 = q4::greedy_pick(row1.data(), fx.be->info().n_vocab);
        fx.be->step_batch({{s0, t0, &b0, false, false}, {s1, t1, &b1, false, false}});
        if (inject_fault && !b0.empty() && !b1.empty()) {
            // Planted broken control: cross-slot bleed from slot 1 into slot 0.
            b0[0] += 1e-2f + 1e-4f * b1[0];
        }
        slot0_logits = std::move(b0);
        fx.be->seq_free(s0);
        fx.be->seq_free(s1);
    }
    const auto d_iso = compare_f32_vectors(solo_logits, slot0_logits);

    // 2. STOP cancellation via progress_fn mid-prefill + serve_session STOP recovery.
    bool stop_ok = true;
    {
        const int32_t s = fx.be->seq_new();
        const std::vector<int32_t> long_p = {1, 2, 3, 4, 5, 6, 7, 8};
        q4::append_options ao;
        ao.logits = q4::logits_mode::none;
        ao.chunk  = 2;
        int calls = 0;
        ao.progress = [&](int64_t, int64_t) {
            ++calls;
            return inject_fault ? true : false;  // clean: stop after chunk 1; fault: ignores STOP!
        };
        const auto ar = fx.be->append(s, {static_cast<int64_t>(long_p.size()), long_p.data(), nullptr, nullptr}, ao);
        if (ar.n_done != 2 || fx.be->seq_len(s) != 2) {
            stop_ok = false;
            ++r.mismatch_bits;
        }
        fx.be->seq_free(s);
    }

    // 3. Live serve_session STOP & post-STOP clean recovery.
    bool serve_ok = true;
    {
        q4::serve_options so;
        so.engine_kind   = "ik2";
        so.arch          = "inkling2";
        so.kv            = fx.be->info().kv_type;
        so.spec          = "off";
        so.path          = "module";
        so.n_ctx         = fx.be->info().n_ctx;
        so.prefill_chunk = 2;
        so.no_reuse      = true;

        SyncPipeBuf in_buf;
        SyncOutBuf  out_buf;
        std::istream in(&in_buf);
        std::ostream out(&out_buf);
        std::ostringstream log;
        int serve_rc = -1;
        std::thread worker([&] {
            q4::serve_session sess(*fx.be, so, in, out, log);
            serve_rc = sess.run();
            out_buf.close();
        });

        std::string line;
        serve_ok = out_buf.wait_line(line, "READY ");
        if (serve_ok) {
            in_buf.push("GEN 32 temperature=0 1,2,3,4,5,6,7,8\nSTOP\n");
            serve_ok = out_buf.wait_line(line, "DONE ");
        }
        if (serve_ok) {
            // Post-STOP follow-up request must still run cleanly.
            in_buf.push("GEN 2 temperature=0 1,5,9,13\n");
            serve_ok = out_buf.wait_line(line, "DONE ");
        }
        in_buf.push("QUIT\n");
        in_buf.close();
        worker.join();
        serve_ok = serve_ok && (serve_rc == 0);
    }

    r.max_abs_diff  = d_iso.max_abs_diff;
    r.mismatch_bits += d_iso.mismatch_bits;
    r.passed        = d_iso.bit_exact && stop_ok && serve_ok;
    r.detail        = r.passed
                          ? "cross-slot isolation bit-exact & mid-prefill/serve STOP cancellation clean"
                          : "G5 violation: cross-slot bleed or ignored STOP cancellation caught";
    return r;
}

CheckResult run_gate_g6(bool inject_fault) {
    CheckResult r;
    r.id             = "G6";
    r.description    = "Resource & VRAM leak zero-delta gate";
    r.fault_injected = inject_fault;

    AccountingDevOps ops(1, /*graphs_supported=*/true);
    q4_launch launch{};

    const int64_t allocs_before = ops.live_allocs;
    const size_t  bytes_before  = ops.live_bytes;
    const size_t  vram_before   = ops.live_vram_bytes;
    const size_t  graphs_before = ops.live_graphs();
    const size_t  events_before = ops.live_events();

    uint64_t vision_lent_after = 0;
    {
        // Cycle q4_arena, StepGraph, GpuStore, events, and VisionLender.
        {
            q4_arena arena(ops, 0, q4_mem::device, 4096u);
            (void)arena.take(1024u, 256u);
            arena.reset();
            (void)arena.take(2048u, 256u);
        }
        {
            StepGraph sg;
            sg.init(ops, 0, 16u, /*enabled=*/true);
            float *d_log = static_cast<float *>(ops.alloc(0, 16u * sizeof(float), q4_mem::device));
            std::vector<float> h_log(16u, 0.0f);
            h_log[3] = 4.0f;
            ops.copy(launch, d_log, h_log.data(), 16u * sizeof(float));
            const StepGraphKey key{64u, 0u, 0u, 0u};
            (void)sg.run_argmax(launch, 1u, 0u, key, true, [&](const int32_t *, const int32_t *, bool wa) {
                if (wa) (void)sg.emit_argmax(launch, d_log);
            });
            ops.release(0, d_log, q4_mem::device);
        }
        {
            maya::kv::GpuStore gs;
            gs.configure(MAYA_KV_F16, 32u, 4u);
            gs.ensure_capacity(ops, 0, launch, 8u, 0u);
            gs.release(ops, 0);
        }
        const int ev = ops.event_record(launch);
        ops.event_free(ev);

        maya::vision::lend_config lcfg{0u, 16u * 1024u * 1024u, 4u * 1024u * 1024u, 8u * 1024u * 1024u};
        maya::vision::VisionLender lender(lcfg);
        (void)lender.lend(4096u);
        if (!inject_fault) {
            (void)lender.reclaim(0u);
        } else {
            // Planted broken control: leaks 1024 bytes in VisionLender and 4096 bytes in device VRAM.
            (void)lender.reclaim(3072u);
            (void)ops.alloc(0, 4096u, q4_mem::device);
        }
        vision_lent_after = lender.lent_bytes();
    }

    const int64_t delta_allocs = ops.live_allocs - allocs_before;
    const size_t  delta_bytes  = ops.live_bytes - bytes_before;
    const size_t  delta_vram   = ops.live_vram_bytes - vram_before;
    const size_t  delta_graphs = ops.live_graphs() - graphs_before;
    const size_t  delta_events = ops.live_events() - events_before;

    // Ensure no real host memory leaks even during fault-injection test runs!
    ops.release_all_for_cleanup();

    r.passed = (delta_allocs == 0 && delta_bytes == 0u && delta_vram == 0u &&
                delta_graphs == 0u && delta_events == 0u && vision_lent_after == 0u);
    r.mismatch_bits = static_cast<uint64_t>(delta_bytes + vision_lent_after);
    r.detail        = r.passed
                          ? "0 leaked allocs, 0B VRAM delta, 0 leaked graphs/events, 0B residual vision lend"
                          : "G6 violation: resource/VRAM leak detected (delta_vram=" + std::to_string(delta_vram) +
                                "B, vision_lent=" + std::to_string(vision_lent_after) + "B)";
    return r;
}

void write_check_json(std::ostringstream &os, const CheckResult &c, int indent) {
    const std::string pad(static_cast<size_t>(indent), ' ');
    os << pad << "{\n";
    os << pad << "  \"id\": ";
    json_escape(os, c.id);
    os << ",\n" << pad << "  \"description\": ";
    json_escape(os, c.description);
    os << ",\n" << pad << "  \"passed\": " << (c.passed ? "true" : "false");
    os << ",\n" << pad << "  \"fault_injected\": " << (c.fault_injected ? "true" : "false");
    os << ",\n" << pad << "  \"max_abs_diff\": ";
    if (std::isfinite(c.max_abs_diff)) {
        os << std::setprecision(9) << c.max_abs_diff;
    } else {
        os << "null";
    }
    os << ",\n" << pad << "  \"mismatch_bits\": " << c.mismatch_bits;
    os << ",\n" << pad << "  \"detail\": ";
    json_escape(os, c.detail);
    os << "\n" << pad << "}";
}

}  // namespace

const char *contract_gate_name(ContractGateId id) {
    switch (id) {
    case ContractGateId::None: return "NONE";
    case ContractGateId::G1:   return "G1";
    case ContractGateId::G2:   return "G2";
    case ContractGateId::G3:   return "G3";
    case ContractGateId::G4:   return "G4";
    case ContractGateId::G5:   return "G5";
    case ContractGateId::G6:   return "G6";
    }
    return "UNKNOWN";
}

const std::vector<std::string> &exact_suite_invariant_names() {
    static const std::vector<std::string> names = {
        "whole_eq_parts",
        "window_eq_token",
        "solo_eq_parallel",
        "repeatable_across_gpus",
        "kv_stream_off_eq_on",
        "draft_off_eq_on",
        "vision_lend_off_eq_on",
        "eager_eq_graph",
    };
    return names;
}

void require_in_scope_exact_model(const std::string &model_id) {
    if (!is_in_scope_module(model_id)) {
        throw std::invalid_argument(
            "exact-suite: model \"" + model_id +
            "\" is out of scope or unknown (in-scope models: qwen4moe, ik2, nemochonk, glm53, ds4, hy4)");
    }
}

ContractGatesReport run_contract_gates(ContractGateId inject_fault_gate) {
    ContractGatesReport rep;
    rep.injected_fault = inject_fault_gate;
    rep.gates.reserve(6u);
    rep.gates.push_back(run_gate_g1(inject_fault_gate == ContractGateId::G1));
    rep.gates.push_back(run_gate_g2(inject_fault_gate == ContractGateId::G2));
    rep.gates.push_back(run_gate_g3(inject_fault_gate == ContractGateId::G3));
    rep.gates.push_back(run_gate_g4(inject_fault_gate == ContractGateId::G4));
    rep.gates.push_back(run_gate_g5(inject_fault_gate == ContractGateId::G5));
    rep.gates.push_back(run_gate_g6(inject_fault_gate == ContractGateId::G6));
    rep.all_passed = true;
    for (const auto &g : rep.gates) {
        if (!g.passed) {
            rep.all_passed = false;
            break;
        }
    }
    return rep;
}

PlantedFaultReport verify_planted_contract_faults() {
    PlantedFaultReport rep;
    rep.all_caught = true;
    const ContractGateId all_gates[6] = {
        ContractGateId::G1, ContractGateId::G2, ContractGateId::G3,
        ContractGateId::G4, ContractGateId::G5, ContractGateId::G6,
    };
    rep.controls.reserve(6u);
    for (size_t i = 0; i < 6u; ++i) {
        const auto run = run_contract_gates(all_gates[i]);
        const auto &target = run.gates[i];
        // The injected gate MUST fail (caught), and every other gate MUST stay PASS.
        bool others_clean = true;
        for (size_t j = 0; j < 6u; ++j) {
            if (j != i && !run.gates[j].passed) others_clean = false;
        }
        CheckResult ctrl = target;
        if (target.passed || !others_clean) {
            rep.all_caught = false;
            if (target.passed) {
                ctrl.detail = "CONTROL ESCAPED: planted fault was not caught";
            } else {
                ctrl.detail += " (unrelated gate also failed)";
            }
        }
        rep.controls.push_back(std::move(ctrl));
    }
    return rep;
}

ExactSuiteReport run_exact_suite(const std::string &model_id, const ExactSuiteOptions &opt) {
    require_in_scope_exact_model(model_id);

    ScopedTempDir tmp;
    auto fx = build_fixture(tmp, model_id, opt.n_threads, /*n_seq_max=*/4, /*with_mmproj=*/false);

    ExactSuiteReport rep;
    rep.model_id     = model_id;
    rep.architecture = fx.architecture;
    rep.in_scope     = true;
    rep.invariants.reserve(8u);

    rep.invariants.push_back(inv_whole_eq_parts(fx));
    rep.invariants.push_back(inv_window_eq_token(fx));
    rep.invariants.push_back(inv_solo_eq_parallel(fx));
    rep.invariants.push_back(inv_repeatable_across_gpus(fx));
    rep.invariants.push_back(inv_kv_stream_off_eq_on(fx, tmp));
    rep.invariants.push_back(inv_draft_off_eq_on(fx));
    rep.invariants.push_back(inv_vision_lend_off_eq_on(fx, tmp));
    rep.invariants.push_back(inv_eager_eq_graph(fx));

    bool ok = true;
    for (const auto &inv : rep.invariants) {
        if (!inv.passed) ok = false;
    }

    if (opt.include_contract_gates) {
        rep.contract_gates = run_contract_gates(ContractGateId::None);
        if (!rep.contract_gates.all_passed) ok = false;
    }
    if (opt.verify_planted_faults) {
        rep.planted_faults = verify_planted_contract_faults();
        if (!rep.planted_faults.all_caught) ok = false;
    }

    rep.all_passed = ok;
    return rep;
}

std::string exact_suite_to_json(const ExactSuiteReport &r) {
    std::ostringstream os;
    os << "{\n";
    os << "  \"model_id\": ";
    json_escape(os, r.model_id);
    os << ",\n  \"architecture\": ";
    json_escape(os, r.architecture);
    os << ",\n  \"in_scope\": " << (r.in_scope ? "true" : "false");
    os << ",\n  \"all_passed\": " << (r.all_passed ? "true" : "false");

    os << ",\n  \"invariants\": [";
    for (size_t i = 0; i < r.invariants.size(); ++i) {
        if (i > 0) os << ",";
        os << "\n";
        write_check_json(os, r.invariants[i], 4);
    }
    if (!r.invariants.empty()) os << "\n  ";
    os << "]";

    os << ",\n  \"contract_gates\": {\n";
    os << "    \"injected_fault\": ";
    json_escape(os, contract_gate_name(r.contract_gates.injected_fault));
    os << ",\n    \"all_passed\": " << (r.contract_gates.all_passed ? "true" : "false");
    os << ",\n    \"gates\": [";
    for (size_t i = 0; i < r.contract_gates.gates.size(); ++i) {
        if (i > 0) os << ",";
        os << "\n";
        write_check_json(os, r.contract_gates.gates[i], 6);
    }
    if (!r.contract_gates.gates.empty()) os << "\n    ";
    os << "]\n  }";

    if (!r.planted_faults.controls.empty()) {
        os << ",\n  \"planted_faults\": {\n";
        os << "    \"all_caught\": " << (r.planted_faults.all_caught ? "true" : "false");
        os << ",\n    \"controls\": [";
        for (size_t i = 0; i < r.planted_faults.controls.size(); ++i) {
            if (i > 0) os << ",";
            os << "\n";
            write_check_json(os, r.planted_faults.controls[i], 6);
        }
        os << "\n    ]\n  }";
    }

    if (!r.error.empty()) {
        os << ",\n  \"error\": ";
        json_escape(os, r.error);
    }
    os << "\n}\n";
    return os.str();
}

std::string exact_suite_to_text(const ExactSuiteReport &r) {
    std::ostringstream os;
    os << "maya-core exact-suite: model=" << r.model_id << " arch=" << r.architecture
       << " result=" << (r.all_passed ? "PASS" : "FAIL") << "\n";
    for (const auto &inv : r.invariants) {
        os << "  [" << (inv.passed ? "PASS" : "FAIL") << "] invariant/" << inv.id << " - " << inv.detail << "\n";
    }
    for (const auto &g : r.contract_gates.gates) {
        os << "  [" << (g.passed ? "PASS" : "FAIL") << "] gate/" << g.id << " - " << g.detail << "\n";
    }
    for (const auto &ctrl : r.planted_faults.controls) {
        const bool caught = !ctrl.passed;
        os << "  [" << (caught ? "CAUGHT" : "ESCAPED") << "] planted-fault/" << ctrl.id << " - " << ctrl.detail
           << "\n";
    }
    return os.str();
}

}  // namespace maya::exec
