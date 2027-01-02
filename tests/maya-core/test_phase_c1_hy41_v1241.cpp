// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// Phase C.1 verification suite (v1.2.40 & v1.2.41 Hy4.1-Flash catch-up):
// 1. Clean-room refusal ablation (--ablate / q4::load_refusal_direction / GEN ablate=0|1 /
//    MAYA_ABLATE_CAPTURE / from=0 toggle) across all 5 in-scope plug-in families
//    (ik2, nemochonk, glm53, ds4, hy4).
// 2. Real refusal-direction GGUFs on disk (DeepSeek-V4.1-Flash & Qwen4-35B-A3B).
// 3. Maya-XS-8GB `.gguf_file` pointer resolution in resolve_model_input_path().
// 4. Bounded Engram LRU cache (side_table_ram_bytes == 0 default vs opt-in bounded LRU)
//    & Hy4.1-Flash `hy_v4_flash` vision support.

#include "include/maya/model_recipe.h"
#include "include/maya/side_table.h"
#include "q4_ablate_capture.h"
#include "q4_gguf.h"
#include "q4_serve.h"
#include "q4_steer.h"
#include "src/exec/inspect.h"
#include "src/exec/module_backend.h"
#include "test_prod_gguf_helper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_phase_c1 FAILED: " + msg);
}

struct MiniTensor {
    std::string name;
    std::vector<int64_t> ne;
    std::vector<uint8_t> bytes;
};

MiniTensor make_f32_tensor(const std::string &name, const std::vector<int64_t> &ne) {
    MiniTensor t;
    t.name = name;
    t.ne = ne;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : name) h = (h ^ c) * 1099511628211ull;
    const bool is_norm = name.find("norm") != std::string::npos;
    const double scale = ne.size() >= 2 && ne[0] > 0 ? (0.35 / std::sqrt(static_cast<double>(ne[0]))) : 0.05;
    for (int64_t i = 0; i < n; ++i) {
        uint64_t x = h ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 13u);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        const double u = static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
        const float v = is_norm ? static_cast<float>(1.0 + 0.02 * u) : static_cast<float>(scale * u);
        std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &v, 4u);
    }
    return t;
}

class MiniKv {
public:
    std::vector<uint8_t> buf;
    uint64_t count = 0;

    void put_u32(uint32_t v) {
        for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_f32(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        put_u32(u);
    }
    void put_str(const std::string &s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4u); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6u); put_f32(v); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8u); put_str(v); ++count; }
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
    constexpr uint64_t kAlign = 32;
    kv.u32("general.alignment", static_cast<uint32_t>(kAlign));
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    auto push_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    push_u32(0x46554747u);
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
        push_u32(q4::T_F32);
        push_u64(offset);
        offset += (t.bytes.size() + kAlign - 1) / kAlign * kAlign;
    }
    while (out.size() % kAlign) out.push_back(0u);
    for (const auto &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % kAlign) out.push_back(0u);
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "open for write: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

constexpr uint32_t kE = 64, kH = 2, kKVH = 1, kHD = 32, kROT = 8, kWin = 8, kNE = 4, kNEU = 2, kNFF = 32, kNS = 16,
                   kVocab = 64;

struct RecipeCase {
    const char *id;
    const char *arch;
    const char *prefix;
    uint32_t caps;
    maya::recipe::layer_recipe layers[4];
};

const RecipeCase kCases[] = {
    {"ik2", "inkling2", "ik2", maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)}}},
    {"nemochonk", "nemochonk", "nemochonk", maya::recipe::cap_vision | maya::recipe::cap_parallel,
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

void write_recipe_fixture(const std::string &path, const RecipeCase &rc) {
    uint32_t hc = 0;
    for (int i = 0; i < 4; ++i) {
        if ((rc.layers[i].flags & maya::recipe::flag_hc) != 0) hc = 4;
    }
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
    v.hc_mult = hc;
    v.n_rot = kROT;
    v.n_vocab = kVocab;
    v.window = kWin;
    v.capabilities = rc.caps;
    v.layers = rc.layers;

    const std::string p = std::string(rc.prefix) + ".";
    MiniKv kv;
    kv.str("general.architecture", rc.arch);
    kv.str("general.name", std::string("tiny-c1-") + rc.id);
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

    std::vector<MiniTensor> ts;
    for (uint32_t il = 0; il < 4; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(v, il, list, 48);
        require(n > 0, "collect_layer_bindings");
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<int64_t> dims;
            for (uint32_t d = 0; d < list[i].rank; ++d) dims.push_back(list[i].dims[d]);
            ts.push_back(make_f32_tensor(list[i].name, dims));
        }
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(v, globals, 3);
    require(g == 3, "collect_global_bindings");
    for (uint32_t i = 0; i < g; ++i) {
        std::vector<int64_t> dims;
        for (uint32_t d = 0; d < globals[i].rank; ++d) dims.push_back(globals[i].dims[d]);
        ts.push_back(make_f32_tensor(globals[i].name, dims));
    }
    write_mini_gguf(path, std::move(kv), ts);
}

void write_refusal_gguf(const std::string &path, uint32_t dim, float scale, uint32_t extra_layer = 0u) {
    MiniKv kv;
    kv.str("general.architecture", "controlvector");
    kv.str("controlvector.model_hint", "hy4");
    kv.f32("maya.ablate.scale", scale);
    MiniTensor t;
    t.name = "direction.1";
    t.ne = {static_cast<int64_t>(dim)};
    t.bytes.resize(static_cast<size_t>(dim) * 4u);
    double sq = 0.0;
    std::vector<float> v(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        v[i] = std::sin(static_cast<float>(i + 1) * 0.37f);
        sq += static_cast<double>(v[i]) * v[i];
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(sq));
    for (uint32_t i = 0; i < dim; ++i) {
        const float u = v[i] * inv;
        std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &u, 4u);
    }
    std::vector<MiniTensor> ts = {t};
    if (extra_layer > 1u) {
        MiniTensor t2;
        t2.name = "direction." + std::to_string(extra_layer);
        t2.ne = {static_cast<int64_t>(dim)};
        t2.bytes.resize(static_cast<size_t>(dim) * 4u);
        double sq2 = 0.0;
        std::vector<float> v2(dim);
        for (uint32_t i = 0; i < dim; ++i) {
            v2[i] = std::cos(static_cast<float>(i + 1) * 0.53f);
            sq2 += static_cast<double>(v2[i]) * v2[i];
        }
        const float inv2 = static_cast<float>(1.0 / std::sqrt(sq2));
        for (uint32_t i = 0; i < dim; ++i) {
            const float u2 = v2[i] * inv2;
            std::memcpy(t2.bytes.data() + static_cast<size_t>(i) * 4u, &u2, 4u);
        }
        ts.push_back(std::move(t2));
    }
    write_mini_gguf(path, std::move(kv), ts);
}

// P2-02: Independent ordered reference capture traces covering EVERY logical layer occurrence
// (all 96 IK2 capture positions including all 3 passes of looped layers 6..17, and all 90
// GLM53 capture positions covering every KDA, MLA, dense FFN, and MoE FFN layer), computed
// directly from GGUF weights without touching cpu_model or MAYA_ABLATE_CAPTURE!
std::vector<float> decode_gguf_tensor_f32(const q4::gguf_model_file &gf, const std::string &name) {
    const q4::gguf_tensor *t = gf.tensor(name);
    require(t != nullptr, "independent trace: missing tensor " + name);
    uint64_t nel = 1;
    for (uint32_t d = 0; d < t->n_dims; ++d) nel *= static_cast<uint64_t>(t->ne[d]);
    std::vector<float> out(static_cast<size_t>(nel));
    const uint8_t *src = t->data;
    require(src != nullptr, "independent trace: null tensor data " + name);
    if (t->type == q4::T_F32) {
        std::memcpy(out.data(), src, static_cast<size_t>(nel) * 4u);
    } else if (t->type == q4::T_BF16) {
        for (uint64_t i = 0; i < nel; ++i) {
            uint16_t bf = 0;
            std::memcpy(&bf, src + static_cast<size_t>(i) * 2u, 2u);
            const uint32_t u = static_cast<uint32_t>(bf) << 16;
            std::memcpy(&out[static_cast<size_t>(i)], &u, 4u);
        }
    } else {
        throw std::runtime_error("independent trace: unsupported tensor type for " + name);
    }
    return out;
}

double ref_dot_d(const float *a, const float *b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return s;
}

double ref_sigmoid_d(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double ref_silu_d(double x) {
    return x * ref_sigmoid_d(x);
}

void ref_softmax_d(std::vector<double> &v) {
    double mx = v[0];
    for (double x : v) if (x > mx) mx = x;
    double sum = 0.0;
    for (double &x : v) { x = std::exp(x - mx); sum += x; }
    for (double &x : v) x /= sum;
}

void ref_rms_row(const float *x, float *y, uint32_t n, const float *w, double eps) {
    double sq = 0.0;
    for (uint32_t i = 0; i < n; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const double inv = 1.0 / std::sqrt(sq / static_cast<double>(n) + eps);
    for (uint32_t i = 0; i < n; ++i) {
        double v = static_cast<double>(x[i]) * inv;
        if (w) v *= static_cast<double>(w[i]);
        y[i] = static_cast<float>(v);
    }
}

std::vector<float> ref_rms_mat(const std::vector<float> &x, uint32_t T, uint32_t cols, const float *w, double eps) {
    std::vector<float> y(static_cast<size_t>(T) * cols);
    for (uint32_t t = 0; t < T; ++t) {
        ref_rms_row(x.data() + static_cast<size_t>(t) * cols, y.data() + static_cast<size_t>(t) * cols, cols, w, eps);
    }
    return y;
}

std::vector<float> ref_matmul_t(const q4::gguf_model_file &gf, const std::string &name,
                                const std::vector<float> &x, uint32_t T) {
    const q4::gguf_tensor *t = gf.tensor(name);
    require(t != nullptr, "independent trace: missing matmul tensor " + name);
    const uint32_t K = static_cast<uint32_t>(t->ne[0]);
    const uint32_t N = static_cast<uint32_t>(t->ne[1]);
    const auto wd = decode_gguf_tensor_f32(gf, name);
    std::vector<float> out(static_cast<size_t>(T) * N);
    for (uint32_t r = 0; r < T; ++r) {
        const float *xr = x.data() + static_cast<size_t>(r) * K;
        float *yr = out.data() + static_cast<size_t>(r) * N;
        for (uint32_t j = 0; j < N; ++j) {
            yr[j] = static_cast<float>(ref_dot_d(wd.data() + static_cast<size_t>(j) * K, xr, K));
        }
    }
    return out;
}

struct IndependentTraceResult {
    std::vector<std::vector<float>> records;
    std::vector<float>              logits;
};

IndependentTraceResult compute_ik2_independent_trace(const std::string &mpath,
                                                     const int32_t *prompt, uint32_t T) {
    auto gf = q4::gguf_model_file::open(mpath);
    uint32_t E = 0, H = 0, KVH = 0, HD = 0, NE = 0, NEU = 0, NFF = 0, REL = 0, EXT = 0, V = 0;
    uint32_t num_loops = 1, core_start = 0, core_end = 0;
    require(gf->get("inkling2.embedding_length", E) &&
            gf->get("inkling2.attention.head_count", H) &&
            gf->get("inkling2.attention.head_count_kv", KVH) &&
            gf->get("inkling2.attention.key_length", HD) &&
            gf->get("inkling2.expert_count", NE) &&
            gf->get("inkling2.expert_used_count", NEU) &&
            gf->get("inkling2.feed_forward_length", NFF) &&
            gf->get("inkling2.attention.relative_length", REL) &&
            gf->get("inkling2.attention.relative_extent", EXT) &&
            gf->get("inkling2.vocab_size", V),
            "ik2 independent trace: read hparams");
    (void)gf->get("inkling2.num_loops", num_loops);
    (void)gf->get("inkling2.loop.core_start", core_start);
    (void)gf->get("inkling2.loop.core_end", core_end);
    const uint32_t Q = H * HD;
    const uint32_t blk_sz = 6u;
    const double rms_eps = 1e-6;
    const double qk_clip = 22.6274166;
    const double rel_clip = 8.0;
    const double situ_beta = 4.0;
    const double situ_lin_beta = 25.0;
    const double exp_w_scale = 8.0;
    const double final_softcap = 30.0;
    const double inv_sd = 1.0 / std::sqrt(static_cast<double>(HD));

    const auto tok_embd = decode_gguf_tensor_f32(*gf, "token_embd.weight");
    std::vector<float> h(static_cast<size_t>(T) * E);
    for (uint32_t t = 0; t < T; ++t) {
        std::memcpy(h.data() + static_cast<size_t>(t) * E,
                    tok_embd.data() + static_cast<size_t>(prompt[t]) * E, E * sizeof(float));
    }

    IndependentTraceResult res;
    res.records.reserve(96u);
    std::vector<float> pre_h;

    auto run_phys = [&](uint32_t phys) {
        const std::string p = "blk." + std::to_string(phys) + ".";
        const auto an = decode_gguf_tensor_f32(*gf, p + "attn_norm.weight");
        const auto xq = ref_rms_mat(h, T, E, an.data(), rms_eps);
        auto q = ref_matmul_t(*gf, p + "attn_q.weight", xq, T);
        auto k = ref_matmul_t(*gf, p + "attn_k.weight", xq, T);
        auto v = ref_matmul_t(*gf, p + "attn_v.weight", xq, T);
        auto r = ref_matmul_t(*gf, p + "attn_rel.weight", xq, T);
        const auto gate = ref_matmul_t(*gf, p + "attn_gate.weight", xq, T);
        const auto sinks = ref_matmul_t(*gf, p + "attn_sink_proj.weight", xq, T);

        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t hi = 0; hi < H; ++hi) {
                float *qp = q.data() + (static_cast<size_t>(t) * H + hi) * HD;
                double sq = 0.0;
                for (uint32_t d = 0; d < HD; ++d) sq += static_cast<double>(qp[d]) * qp[d];
                const double sc = std::min(1.0, qk_clip / (std::sqrt(sq) + 1e-6));
                for (uint32_t d = 0; d < HD; ++d) qp[d] = static_cast<float>(qp[d] * sc);

                float *rp = r.data() + (static_cast<size_t>(t) * H + hi) * REL;
                double rsq = 0.0;
                for (uint32_t u = 0; u < REL; ++u) rsq += static_cast<double>(rp[u]) * rp[u];
                const double rsc = std::min(1.0, rel_clip / (std::sqrt(rsq) + 1e-6));
                for (uint32_t u = 0; u < REL; ++u) rp[u] = static_cast<float>(rp[u] * rsc);
            }
            for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
                float *kp = k.data() + (static_cast<size_t>(t) * KVH + kvh) * HD;
                double sq = 0.0;
                for (uint32_t d = 0; d < HD; ++d) sq += static_cast<double>(kp[d]) * kp[d];
                const double sc = std::min(1.0, qk_clip / (std::sqrt(sq) + 1e-6));
                for (uint32_t d = 0; d < HD; ++d) kp[d] = static_cast<float>(kp[d] * sc);
                float *vp = v.data() + (static_cast<size_t>(t) * KVH + kvh) * HD;
                ref_rms_row(vp, vp, HD, nullptr, rms_eps);
            }
        }

        const auto rb_raw = decode_gguf_tensor_f32(*gf, p + "attn_rel_bias.weight");
        std::vector<float> ctx(static_cast<size_t>(T) * Q, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t n_keys = t + 1u;
            for (uint32_t hi = 0; hi < H; ++hi) {
                const uint32_t kvh = hi / (H / KVH);
                const float *qp = q.data() + (static_cast<size_t>(t) * H + hi) * HD;
                const float *rp = r.data() + (static_cast<size_t>(t) * H + hi) * REL;
                std::vector<double> lv(n_keys + 1u);
                for (uint32_t s = 0; s <= t; ++s) {
                    const float *kp = k.data() + (static_cast<size_t>(s) * KVH + kvh) * HD;
                    double dot = ref_dot_d(qp, kp, HD) * inv_sd;
                    const uint32_t dist = t - s;
                    if (dist < EXT) {
                        double bias = 0.0;
                        for (uint32_t u = 0; u < REL; ++u) bias += static_cast<double>(rp[u]) * rb_raw[static_cast<size_t>(dist) * REL + u];
                        dot += bias;
                    }
                    lv[s] = dot;
                }
                lv[n_keys] = static_cast<double>(sinks[static_cast<size_t>(t) * H + hi]);
                ref_softmax_d(lv);
                float *op = ctx.data() + (static_cast<size_t>(t) * H + hi) * HD;
                const float *gp = gate.data() + (static_cast<size_t>(t) * H + hi) * HD;
                for (uint32_t d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (uint32_t s = 0; s <= t; ++s) acc += lv[s] * v[(static_cast<size_t>(s) * KVH + kvh) * HD + d];
                    op[d] = static_cast<float>(acc * ref_sigmoid_d(gp[d]));
                }
            }
        }
        const auto a = ref_matmul_t(*gf, p + "attn_output.weight", ctx, T);
        res.records.emplace_back(a.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(T - 1u) * E), a.end());

        std::vector<float> r_stream(static_cast<size_t>(T) * E);
        if ((phys % blk_sz) == 0u) {
            r_stream = a;
        } else {
            for (size_t i = 0; i < r_stream.size(); ++i) r_stream[i] = h[i] + a[i];
        }

        const auto fn_w = decode_gguf_tensor_f32(*gf, p + "ffn_norm.weight");
        const auto fn = ref_rms_mat(r_stream, T, E, fn_w.data(), rms_eps);
        const auto rlog = ref_matmul_t(*gf, p + "ffn_gate_inp.weight", fn, T);
        const auto rbias = decode_gguf_tensor_f32(*gf, p + "exp_probs_b.bias");
        const auto g_d = decode_gguf_tensor_f32(*gf, p + "ffn_gate_exps.weight");
        const auto u_d = decode_gguf_tensor_f32(*gf, p + "ffn_up_exps.weight");
        const auto d_d = decode_gguf_tensor_f32(*gf, p + "ffn_down_exps.weight");

        std::vector<float> m_out(static_cast<size_t>(T) * E, 0.0f);
        std::vector<double> scores(NE), biased(NE);
        std::vector<uint32_t> ord(NE);
        std::vector<float> act(NFF);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t e = 0; e < NE; ++e) {
                scores[e] = ref_sigmoid_d(rlog[static_cast<size_t>(t) * NE + e]);
                biased[e] = scores[e] + static_cast<double>(rbias[e]);
                ord[e] = e;
            }
            std::partial_sort(ord.begin(), ord.begin() + NEU, ord.end(), [&](uint32_t x, uint32_t y) {
                return biased[x] != biased[y] ? biased[x] > biased[y] : x < y;
            });
            double sum = 0.0;
            for (uint32_t ki = 0; ki < NEU; ++ki) sum += scores[ord[ki]];
            const float *xt = fn.data() + static_cast<size_t>(t) * E;
            float *yt = m_out.data() + static_cast<size_t>(t) * E;
            for (uint32_t ki = 0; ki < NEU; ++ki) {
                const uint32_t ex = ord[ki];
                const double rw = (scores[ex] / (sum + 1e-20)) * exp_w_scale;
                for (uint32_t f = 0; f < NFF; ++f) {
                    const float *gr = g_d.data() + (static_cast<size_t>(ex) * NFF + f) * E;
                    const float *ur = u_d.data() + (static_cast<size_t>(ex) * NFF + f) * E;
                    const double gv = ref_dot_d(gr, xt, E);
                    const double uv = ref_dot_d(ur, xt, E);
                    const double gt = situ_beta * std::tanh(gv / situ_beta) * ref_sigmoid_d(gv);
                    const double ut = situ_lin_beta * std::tanh(uv / situ_lin_beta);
                    act[f] = static_cast<float>(gt * ut);
                }
                for (uint32_t e = 0; e < E; ++e) {
                    const float *dr = d_d.data() + (static_cast<size_t>(ex) * E + e) * NFF;
                    yt[e] = static_cast<float>(static_cast<double>(yt[e]) + ref_dot_d(dr, act.data(), NFF) * rw);
                }
            }
        }
        res.records.emplace_back(m_out.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(T - 1u) * E), m_out.end());
        for (size_t i = 0; i < h.size(); ++i) h[i] = r_stream[i] + m_out[i];
    };

    for (uint32_t L = 0; L < core_start; ++L) run_phys(L);
    pre_h = h;
    for (uint32_t pass = 0; pass < num_loops; ++pass) {
        if (pass > 0) h = pre_h;
        for (uint32_t L = core_start; L < core_end; ++L) run_phys(L);
    }
    for (uint32_t L = core_end; L < 24u; ++L) run_phys(L);

    const auto out_norm = decode_gguf_tensor_f32(*gf, "output_norm.weight");
    std::vector<float> hn(E);
    ref_rms_row(h.data() + static_cast<size_t>(T - 1u) * E, hn.data(), E, out_norm.data(), rms_eps);
    res.logits.resize(V);
    for (uint32_t i = 0; i < V; ++i) {
        double v = ref_dot_d(tok_embd.data() + static_cast<size_t>(i) * E, hn.data(), E);
        v = final_softcap * std::tanh(v / final_softcap);
        res.logits[i] = static_cast<float>(v);
    }
    return res;
}

IndependentTraceResult compute_glm53_independent_trace(const std::string &mpath,
                                                       const int32_t *prompt, uint32_t T) {
    auto gf = q4::gguf_model_file::open(mpath);
    uint32_t L = 0, E = 0, H = 0, NE = 0, NEU = 0, FFD = 0, FF = 0, SFF = 0, V = 0;
    uint32_t KDA_D = 0, CK = 0, QR = 0, KVR = 0, MK = 0, MV = 0, IH = 0, ID = 0, LDB = 0;
    require(gf->get("glm5-next.block_count", L) &&
            gf->get("glm5-next.embedding_length", E) &&
            gf->get("glm5-next.attention.head_count", H) &&
            gf->get("glm5-next.expert_count", NE) &&
            gf->get("glm5-next.expert_used_count", NEU) &&
            gf->get("glm5-next.feed_forward_length", FFD) &&
            gf->get("glm5-next.expert_feed_forward_length", FF) &&
            gf->get("glm5-next.expert_shared_feed_forward_length", SFF) &&
            gf->get("glm5-next.leading_dense_block_count", LDB) &&
            gf->get("glm5-next.vocab_size", V) &&
            gf->get("glm5-next.kda.head_dim", KDA_D) &&
            gf->get("glm5-next.ssm.conv_kernel", CK) &&
            gf->get("glm5-next.attention.q_lora_rank", QR) &&
            gf->get("glm5-next.attention.kv_lora_rank", KVR) &&
            gf->get("glm5-next.attention.key_length_mla", MK) &&
            gf->get("glm5-next.attention.value_length_mla", MV) &&
            gf->get("glm5-next.attention.indexer.head_count", IH) &&
            gf->get("glm5-next.attention.indexer.key_length", ID),
            "glm53 independent trace: read hparams");
    const uint32_t DI = H * KDA_D;
    const uint32_t KP = 4u;
    const uint32_t top_k = 2048u;
    const double rms_eps = 1e-5;
    const double kda_lb = -5.0;
    const double clamp_lim = 10.0;

    auto swiglu_clamp = [&](const std::vector<float> &g, const std::vector<float> &u) {
        std::vector<float> out(g.size());
        for (size_t i = 0; i < g.size(); ++i) {
            double gv = g[i], uv = u[i];
            if (gv > clamp_lim) gv = clamp_lim;
            if (uv > clamp_lim) uv = clamp_lim;
            if (uv < -clamp_lim) uv = -clamp_lim;
            out[i] = static_cast<float>(ref_silu_d(gv) * uv);
        }
        return out;
    };
    auto kda_conv_silu = [&](std::vector<float> &x, const std::string &cw_name) {
        const auto cw = decode_gguf_tensor_f32(*gf, cw_name);
        const uint32_t hist_n = CK - 1u;
        std::vector<float> ring(static_cast<size_t>(hist_n) * DI, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            float *xr = x.data() + static_cast<size_t>(t) * DI;
            for (uint32_t ch = 0; ch < DI; ++ch) {
                const float xv = xr[ch];
                double acc = 0.0;
                for (uint32_t k = 0; k < hist_n; ++k)
                    acc += static_cast<double>(ring[static_cast<size_t>(k) * DI + ch]) *
                           static_cast<double>(cw[static_cast<size_t>(ch) * CK + k]);
                acc += static_cast<double>(xv) * static_cast<double>(cw[static_cast<size_t>(ch) * CK + hist_n]);
                for (uint32_t k = 0; k + 1u < hist_n; ++k)
                    ring[static_cast<size_t>(k) * DI + ch] = ring[static_cast<size_t>(k + 1u) * DI + ch];
                if (hist_n > 0) ring[static_cast<size_t>(hist_n - 1u) * DI + ch] = xv;
                xr[ch] = static_cast<float>(ref_silu_d(acc));
            }
        }
    };
    auto l2_heads = [&](std::vector<float> &x) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h_i = 0; h_i < H; ++h_i) {
                float *row = x.data() + (static_cast<size_t>(t) * H + h_i) * KDA_D;
                double sq = 0.0;
                for (uint32_t d = 0; d < KDA_D; ++d) sq += static_cast<double>(row[d]) * row[d];
                const double inv = 1.0 / std::sqrt(sq + 1e-6);
                for (uint32_t d = 0; d < KDA_D; ++d) row[d] = static_cast<float>(row[d] * inv);
            }
        }
    };

    const auto tok_embd = decode_gguf_tensor_f32(*gf, "token_embd.weight");
    std::vector<float> h(static_cast<size_t>(T) * E);
    for (uint32_t t = 0; t < T; ++t) {
        std::memcpy(h.data() + static_cast<size_t>(t) * E,
                    tok_embd.data() + static_cast<size_t>(prompt[t]) * E, E * sizeof(float));
    }

    IndependentTraceResult res;
    res.records.reserve(2u * L);

    for (uint32_t il = 0; il < L; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const auto an = decode_gguf_tensor_f32(*gf, p + "attn_norm.weight");
        const auto cur = ref_rms_mat(h, T, E, an.data(), rms_eps);
        std::vector<float> attn_out;

        if ((il % 4u) != 3u) {
            auto q = ref_matmul_t(*gf, p + "attn_q.weight", cur, T);
            auto k = ref_matmul_t(*gf, p + "attn_k.weight", cur, T);
            auto v = ref_matmul_t(*gf, p + "attn_v.weight", cur, T);
            kda_conv_silu(q, p + "ssm_conv1d_q.weight");
            kda_conv_silu(k, p + "ssm_conv1d_k.weight");
            kda_conv_silu(v, p + "ssm_conv1d_v.weight");
            l2_heads(q);
            l2_heads(k);

            const auto fa = ref_matmul_t(*gf, p + "ssm_f_a.weight", cur, T);
            const auto fb = ref_matmul_t(*gf, p + "ssm_f_b.weight", fa, T);
            const auto dt_b = decode_gguf_tensor_f32(*gf, p + "ssm_dt.bias");
            const auto ssm_a = decode_gguf_tensor_f32(*gf, p + "ssm_a");
            const auto beta_raw = ref_matmul_t(*gf, p + "ssm_beta.weight", cur, T);

            std::vector<float> g1(static_cast<size_t>(T) * DI);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h_i = 0; h_i < H; ++h_i) {
                    for (uint32_t d = 0; d < KDA_D; ++d) {
                        const size_t col = static_cast<size_t>(h_i) * KDA_D + d;
                        const double lin = static_cast<double>(fb[static_cast<size_t>(t) * DI + col]) + dt_b[col];
                        g1[static_cast<size_t>(t) * DI + col] = static_cast<float>(kda_lb * ref_sigmoid_d(-lin * ssm_a[h_i]));
                    }
                }
            }
            std::vector<float> S_mat(static_cast<size_t>(H) * KDA_D * KDA_D, 0.0f);
            const double o_scale = 1.0 / std::sqrt(static_cast<double>(KDA_D));
            std::vector<float> kda_y(static_cast<size_t>(T) * DI, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h_i = 0; h_i < H; ++h_i) {
                    const size_t off = (static_cast<size_t>(t) * H + h_i) * KDA_D;
                    const double beta_h = ref_sigmoid_d(beta_raw[static_cast<size_t>(t) * H + h_i]);
                    float *S_h = S_mat.data() + static_cast<size_t>(h_i) * KDA_D * KDA_D;
                    for (uint32_t i = 0; i < KDA_D; ++i) {
                        const double eg = std::exp(static_cast<double>(g1[off + i]));
                        for (uint32_t j = 0; j < KDA_D; ++j) S_h[static_cast<size_t>(i) * KDA_D + j] = static_cast<float>(S_h[static_cast<size_t>(i) * KDA_D + j] * eg);
                    }
                    std::vector<double> delta(KDA_D, 0.0);
                    for (uint32_t j = 0; j < KDA_D; ++j) {
                        double u = 0.0;
                        for (uint32_t i = 0; i < KDA_D; ++i) u += static_cast<double>(S_h[static_cast<size_t>(i) * KDA_D + j]) * k[off + i];
                        delta[j] = (static_cast<double>(v[off + j]) - u) * beta_h;
                    }
                    for (uint32_t i = 0; i < KDA_D; ++i) {
                        const double ki = k[off + i];
                        for (uint32_t j = 0; j < KDA_D; ++j) S_h[static_cast<size_t>(i) * KDA_D + j] = static_cast<float>(static_cast<double>(S_h[static_cast<size_t>(i) * KDA_D + j]) + ki * delta[j]);
                    }
                    for (uint32_t j = 0; j < KDA_D; ++j) {
                        double o = 0.0;
                        for (uint32_t i = 0; i < KDA_D; ++i) o += static_cast<double>(S_h[static_cast<size_t>(i) * KDA_D + j]) * q[off + i];
                        kda_y[off + j] = static_cast<float>(o * o_scale);
                    }
                }
            }
            const auto ga = ref_matmul_t(*gf, p + "ssm_g_a.weight", cur, T);
            const auto gb = ref_matmul_t(*gf, p + "ssm_g_b.weight", ga, T);
            const auto knw = decode_gguf_tensor_f32(*gf, p + "ssm_norm.weight");
            std::vector<float> gated(static_cast<size_t>(T) * DI);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h_i = 0; h_i < H; ++h_i) {
                    const size_t off = (static_cast<size_t>(t) * H + h_i) * KDA_D;
                    ref_rms_row(kda_y.data() + off, gated.data() + off, KDA_D, knw.data(), rms_eps);
                    for (uint32_t d = 0; d < KDA_D; ++d) gated[off + d] = static_cast<float>(gated[off + d] * ref_sigmoid_d(gb[off + d]));
                }
            }
            attn_out = ref_matmul_t(*gf, p + "attn_output.weight", gated, T);
        } else {
            const auto qa_raw = ref_matmul_t(*gf, p + "attn_q_a.weight", cur, T);
            const auto qan = decode_gguf_tensor_f32(*gf, p + "attn_q_a_norm.weight");
            const auto qr = ref_rms_mat(qa_raw, T, QR, qan.data(), rms_eps);
            const auto q = ref_matmul_t(*gf, p + "attn_q_b.weight", qr, T);
            const auto wkb = decode_gguf_tensor_f32(*gf, p + "attn_k_b.weight");
            std::vector<float> q_abs(static_cast<size_t>(T) * H * KVR, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h_i = 0; h_i < H; ++h_i) {
                    const float *qh = q.data() + (static_cast<size_t>(t) * H + h_i) * MK;
                    float *dst = q_abs.data() + (static_cast<size_t>(t) * H + h_i) * KVR;
                    for (uint32_t j = 0; j < KVR; ++j) {
                        const float *row = wkb.data() + (static_cast<size_t>(h_i) * KVR + j) * MK;
                        dst[j] = static_cast<float>(ref_dot_d(row, qh, MK));
                    }
                }
            }
            const auto kva_raw = ref_matmul_t(*gf, p + "attn_kv_a_mqa.weight", cur, T);
            const auto kvan = decode_gguf_tensor_f32(*gf, p + "attn_kv_a_norm.weight");
            const auto kv_cmpr = ref_rms_mat(kva_raw, T, KVR, kvan.data(), rms_eps);
            const auto iq = ref_matmul_t(*gf, p + "indexer.attn_q_b.weight", qr, T);
            const auto ik_raw = ref_matmul_t(*gf, p + "indexer.attn_k.weight", cur, T);
            const auto ikn = decode_gguf_tensor_f32(*gf, p + "indexer.k_norm.weight");
            std::vector<float> ik(static_cast<size_t>(T) * ID);
            for (uint32_t t = 0; t < T; ++t) {
                const float *xr = ik_raw.data() + static_cast<size_t>(t) * ID;
                float *yr = ik.data() + static_cast<size_t>(t) * ID;
                double mean = 0.0;
                for (uint32_t i = 0; i < ID; ++i) mean += xr[i];
                mean /= static_cast<double>(ID);
                double var = 0.0;
                for (uint32_t i = 0; i < ID; ++i) { const double d = xr[i] - mean; var += d * d; }
                const double inv = 1.0 / std::sqrt(var / static_cast<double>(ID) + rms_eps);
                for (uint32_t i = 0; i < ID; ++i) yr[i] = static_cast<float>((xr[i] - mean) * inv * ikn[i]);
            }
            const auto iw = ref_matmul_t(*gf, p + "indexer.proj.weight", cur, T);
            const uint32_t n_pools = T / KP;
            std::vector<float> pool_k(static_cast<size_t>(n_pools) * ID, 0.0f);
            for (uint32_t pi = 0; pi < n_pools; ++pi) {
                for (uint32_t e = 0; e < ID; ++e) {
                    double acc = 0.0;
                    for (uint32_t m = 0; m < KP; ++m) acc += (1.0 / static_cast<double>(KP)) * ik[static_cast<size_t>(pi * KP + m) * ID + e];
                    pool_k[static_cast<size_t>(pi) * ID + e] = static_cast<float>(acc);
                }
            }
            const double iw_scale = 1.0 / std::sqrt(static_cast<double>(ID) * static_cast<double>(IH));
            const double mla_scale = 1.0 / std::sqrt(static_cast<double>(MK));
            const uint32_t top_pools = std::max(1u, top_k / KP);
            const uint32_t n_sel = top_pools * KP + (KP - 1u);
            std::vector<float> ctx(static_cast<size_t>(T) * H * KVR, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t n_vis = std::min(n_pools, (t + 1u) / KP);
                std::vector<double> sc(n_vis, 0.0);
                for (uint32_t pi = 0; pi < n_vis; ++pi) {
                    const float *pkp = pool_k.data() + static_cast<size_t>(pi) * ID;
                    double acc = 0.0;
                    for (uint32_t ih = 0; ih < IH; ++ih) {
                        const float *iqh = iq.data() + (static_cast<size_t>(t) * IH + ih) * ID;
                        const double dot = ref_dot_d(iqh, pkp, ID);
                        if (dot > 0.0) acc += dot * (static_cast<double>(iw[static_cast<size_t>(t) * IH + ih]) * iw_scale);
                    }
                    sc[pi] = acc;
                }
                std::vector<int32_t> cells(n_sel, -1);
                for (uint32_t pi = 0; pi < n_vis; ++pi) {
                    uint32_t rank = 0;
                    for (uint32_t qi = 0; qi < n_vis; ++qi) {
                        if (sc[qi] > sc[pi] || (qi < pi && sc[qi] == sc[pi])) ++rank;
                    }
                    if (rank < top_pools) {
                        for (uint32_t m = 0; m < KP; ++m) cells[static_cast<size_t>(rank) * KP + m] = static_cast<int32_t>(pi * KP + m);
                    }
                }
                for (uint32_t m = 0; m + 1u < KP; ++m) {
                    const uint32_t cell = n_vis * KP + m;
                    if (cell <= t) cells[static_cast<size_t>(top_pools) * KP + m] = static_cast<int32_t>(cell);
                }
                std::vector<int32_t> valid;
                for (int32_t cid : cells) if (cid >= 0) valid.push_back(cid);
                std::vector<double> att(valid.size(), 0.0);
                for (uint32_t h_i = 0; h_i < H; ++h_i) {
                    const float *qah = q_abs.data() + (static_cast<size_t>(t) * H + h_i) * KVR;
                    for (size_t ki = 0; ki < valid.size(); ++ki) {
                        att[ki] = ref_dot_d(qah, kv_cmpr.data() + static_cast<size_t>(valid[ki]) * KVR, KVR) * mla_scale;
                    }
                    ref_softmax_d(att);
                    float *dst = ctx.data() + (static_cast<size_t>(t) * H + h_i) * KVR;
                    for (uint32_t r_i = 0; r_i < KVR; ++r_i) {
                        double acc = 0.0;
                        for (size_t ki = 0; ki < valid.size(); ++ki) acc += att[ki] * kv_cmpr[static_cast<size_t>(valid[ki]) * KVR + r_i];
                        dst[r_i] = static_cast<float>(acc);
                    }
                }
            }
            const auto wvb = decode_gguf_tensor_f32(*gf, p + "attn_v_b.weight");
            std::vector<float> attn_h(static_cast<size_t>(T) * H * MV, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h_i = 0; h_i < H; ++h_i) {
                    const float *cx = ctx.data() + (static_cast<size_t>(t) * H + h_i) * KVR;
                    float *dst = attn_h.data() + (static_cast<size_t>(t) * H + h_i) * MV;
                    for (uint32_t j = 0; j < MV; ++j) {
                        const float *row = wvb.data() + (static_cast<size_t>(h_i) * MV + j) * KVR;
                        dst[j] = static_cast<float>(ref_dot_d(row, cx, KVR));
                    }
                }
            }
            attn_out = ref_matmul_t(*gf, p + "attn_output.weight", attn_h, T);
        }
        res.records.emplace_back(attn_out.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(T - 1u) * E), attn_out.end());
        for (size_t i = 0; i < h.size(); ++i) h[i] += attn_out[i];

        const auto fn_w = decode_gguf_tensor_f32(*gf, p + "ffn_norm.weight");
        const auto ffn_in = ref_rms_mat(h, T, E, fn_w.data(), rms_eps);
        std::vector<float> ffn_out(static_cast<size_t>(T) * E, 0.0f);
        if (il < LDB) {
            const auto g = ref_matmul_t(*gf, p + "ffn_gate.weight", ffn_in, T);
            const auto u = ref_matmul_t(*gf, p + "ffn_up.weight", ffn_in, T);
            const auto act = swiglu_clamp(g, u);
            ffn_out = ref_matmul_t(*gf, p + "ffn_down.weight", act, T);
        } else {
            const auto rlogits = ref_matmul_t(*gf, p + "ffn_gate_inp.weight", ffn_in, T);
            const auto wg = decode_gguf_tensor_f32(*gf, p + "ffn_gate_exps.weight");
            const auto wu = decode_gguf_tensor_f32(*gf, p + "ffn_up_exps.weight");
            const auto wd = decode_gguf_tensor_f32(*gf, p + "ffn_down_exps.weight");
            std::vector<float> eg(FF), eu(FF), eact(FF), eout(E);
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<double> probs(NE);
                std::vector<uint32_t> idx(NE);
                for (uint32_t e = 0; e < NE; ++e) {
                    idx[e] = e;
                    probs[e] = ref_sigmoid_d(rlogits[static_cast<size_t>(t) * NE + e]);
                }
                std::partial_sort(idx.begin(), idx.begin() + NEU, idx.end(),
                                  [&](uint32_t a, uint32_t b) { return probs[a] != probs[b] ? probs[a] > probs[b] : a < b; });
                double wsum = 0.0;
                for (uint32_t ki = 0; ki < NEU; ++ki) wsum += probs[idx[ki]];
                const double inv = 1.0 / std::max(wsum, 6.103515625e-5);
                const float *xt = ffn_in.data() + static_cast<size_t>(t) * E;
                float *yt = ffn_out.data() + static_cast<size_t>(t) * E;
                for (uint32_t ki = 0; ki < NEU; ++ki) {
                    const uint32_t ex = idx[ki];
                    const double wt = probs[ex] * inv;
                    for (uint32_t f = 0; f < FF; ++f) {
                        eg[f] = static_cast<float>(ref_dot_d(wg.data() + (static_cast<size_t>(ex) * FF + f) * E, xt, E));
                        eu[f] = static_cast<float>(ref_dot_d(wu.data() + (static_cast<size_t>(ex) * FF + f) * E, xt, E));
                    }
                    eact = swiglu_clamp(eg, eu);
                    for (uint32_t j = 0; j < E; ++j) {
                        eout[j] = static_cast<float>(ref_dot_d(wd.data() + (static_cast<size_t>(ex) * E + j) * FF, eact.data(), FF));
                        yt[j] = static_cast<float>(yt[j] + wt * eout[j]);
                    }
                }
            }
            const auto sg = ref_matmul_t(*gf, p + "ffn_gate_shexp.weight", ffn_in, T);
            const auto su = ref_matmul_t(*gf, p + "ffn_up_shexp.weight", ffn_in, T);
            const auto sact = swiglu_clamp(sg, su);
            const auto sout = ref_matmul_t(*gf, p + "ffn_down_shexp.weight", sact, T);
            for (size_t i = 0; i < ffn_out.size(); ++i) ffn_out[i] += sout[i];
        }
        res.records.emplace_back(ffn_out.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(T - 1u) * E), ffn_out.end());
        for (size_t i = 0; i < h.size(); ++i) h[i] += ffn_out[i];
    }

    const auto out_norm = decode_gguf_tensor_f32(*gf, "output_norm.weight");
    std::vector<float> hn(E);
    ref_rms_row(h.data() + static_cast<size_t>(T - 1u) * E, hn.data(), E, out_norm.data(), rms_eps);
    res.logits.resize(V);
    for (uint32_t i = 0; i < V; ++i) {
        res.logits[i] = static_cast<float>(ref_dot_d(tok_embd.data() + static_cast<size_t>(i) * E, hn.data(), E));
    }
    return res;
}

void test_real_refusal_ggufs() {
    std::vector<std::string> paths;
    if (const char * p1 = std::getenv("MAYA_DS4_REFUSAL_GGUF"); p1 && *p1) {
        paths.emplace_back(p1);
    }
    if (const char * p2 = std::getenv("MAYA_QWEN4_REFUSAL_GGUF"); p2 && *p2) {
        paths.emplace_back(p2);
    }
    if (paths.empty()) {
        if (const char * models_root = std::getenv("MAYA_MODELS_DIR"); models_root && *models_root) {
            paths.push_back((std::filesystem::path(models_root) / "refusal-directions" / "DeepSeek-V4.1-Flash-1214-refusal-direction.gguf").string());
            paths.push_back((std::filesystem::path(models_root) / "refusal-directions" / "Qwen4-35B-A3B-refusal-direction.gguf").string());
        }
    }
    if (paths.empty()) {
        std::cout << "[SKIP] real refusal directions (set MAYA_DS4_REFUSAL_GGUF / MAYA_QWEN4_REFUSAL_GGUF or MAYA_MODELS_DIR)\n";
        return;
    }
    for (const std::string & p : paths) {
        if (!std::filesystem::exists(p)) {
            std::cout << "[SKIP] real refusal direction not on disk: " << p << "\n";
            continue;
        }
        auto gf = q4::gguf_model_file::open(p);
        require(!gf->tensors().empty(), "refusal GGUF has tensors");
        const int64_t dim = gf->tensors()[0].ne[0];
        q4::steer_load_options slo;
        const q4::steer_table t = q4::load_refusal_direction(p, slo, 48, dim);
        require(t.n_embd == dim && !t.add && t.scale.size() == 48u, "real refusal direction loaded cleanly");
        std::cout << "[PASS] Real refusal direction: " << std::filesystem::path(p).filename().string()
                  << " (" << q4::describe_steer(t) << ", dim=" << dim << ", scale=" << t.scale[1] << ")\n";
    }
}

void test_gguf_file_pointer() {
    namespace fs = std::filesystem;
    const auto salt = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" +
                      std::to_string(std::random_device{}());
    const fs::path dir = fs::temp_directory_path() / ("maya_phase_c1_gguf_ptr_" + salt);
    fs::create_directories(dir);
    const fs::path target = dir / "Hy4.1-flash-XS8GB-Q4_K.gguf";
    {
        std::ofstream f(target, std::ios::binary | std::ios::trunc);
        f << "GGUF";
    }
    {
        std::ofstream pf(dir / ".gguf_file", std::ios::binary | std::ios::trunc);
        pf << "Hy4.1-flash-XS8GB-Q4_K.gguf\n";
    }
    const std::string resolved = maya::exec::resolve_model_input_path(dir.string());
    require(fs::equivalent(fs::path(resolved), target), ".gguf_file pointer resolved accurately");
    fs::remove_all(dir);
    std::cout << "[PASS] Maya-XS-8GB .gguf_file pointer resolution\n";
}

void test_engram_lru_budget() {
    maya::side::table_desc td{};
    td.struct_size = sizeof(td);
    td.kind = 1;
    td.type = maya::side::row_int8;
    td.rows = 128;
    td.values = 96;
    td.encoded = 96;
    td.scale = 1.0f;
    std::vector<uint8_t> raw(128u * 96u);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>((i * 29 + 7) & 0x7fu);

    // Default budget == 0 -> resident_bytes == 0
    {
        maya::side::Reader r0(td, maya::side::memory_source(raw.data(), raw.size()), /*cache_bytes=*/0u);
        require(r0.resident_bytes() == 0, "default budget=0 keeps resident_bytes == 0");
        uint32_t ids[4] = {1, 5, 1, 5};
        std::vector<float> out(4 * 96);
        r0.gather(ids, 4, out.data());
        require(r0.resident_bytes() == 0, "budget=0 still 0 after gather");
    }
    // Opt-in bounded LRU budget -> bounded hits on repeat lookup, exact same decoded values
    {
        maya::side::Reader r64(td, maya::side::memory_source(raw.data(), raw.size()), /*cache_bytes=*/1024u);
        require(r64.resident_bytes() <= 1024u && r64.capacity() == 10u, "bounded LRU capacity");
        uint32_t ids[4] = {1, 5, 1, 5};
        std::vector<float> out1(4 * 96), out2(4 * 96);
        r64.gather(ids, 4, out1.data());
        r64.gather(ids, 4, out2.data());
        require(out1 == out2, "LRU hit decodes identical bits");
        require(r64.stats().hits >= 4, "LRU recorded cache hits on second gather");
    }
    std::cout << "[PASS] Bounded Engram LRU (budget=0 default & opt-in bounded LRU)\n";
}

void test_ablate_all_five_families() {
    namespace fs = std::filesystem;
    const auto salt = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" +
                      std::to_string(std::random_device{}());
    const fs::path dir = fs::temp_directory_path() / ("maya_phase_c1_ablate_" + salt);
    fs::create_directories(dir);
    const fs::path ref_path = dir / "refusal.gguf";
    write_refusal_gguf(ref_path.string(), kE, 1.0f);

    const int32_t prompt[4] = {1, 5, 9, 13};
    for (const auto &rc : kCases) {
        const fs::path mpath = dir / (std::string("tiny_") + rc.id + ".gguf");
        const auto pdims = maya_test_prod::write_compact_prod_model_gguf(
            mpath.string(), rc.id, kVocab, /*with_tokenizer=*/true, /*tp_divisible=*/false, "hy_v4_flash",
            /*min_layers=*/3u);
        require(pdims.n_layer >= 3u, std::string(rc.id) + ": fixture must have >= 3 layers for multi-layer steering");
        const uint32_t last_steer_layer = pdims.n_layer - 1u;
        const fs::path ref_path_m = dir / (std::string("refusal_") + rc.id + ".gguf");
        write_refusal_gguf(ref_path_m.string(), pdims.n_embd, 1.0f, last_steer_layer);

        maya::exec::module_backend_options opt;
        opt.model_path = mpath.string();
        opt.backend_name = "cpu";
        opt.n_ctx = 128;
        opt.n_seq_max = 2;
        opt.repeatable = true;
        auto be = maya::exec::make_module_backend(opt);

        q4::steer_load_options slo_first;
        slo_first.layer = 1;
        const q4::steer_table st = q4::load_refusal_direction(ref_path_m.string(), slo_first, pdims.n_layer, pdims.n_embd);
        be->set_steer(st);

        q4::seq_input si{};
        si.tokens = prompt;
        si.n = 4;

        // 1. Plain baseline (ablate=false)
        int32_t s0 = be->seq_new();
        std::vector<float> log_plain;
        q4::append_options ao;
        ao.logits = q4::logits_mode::last;
        ao.logits_out = &log_plain;
        ao.ablate = false;
        be->append(s0, si, ao);

        // 2. Ablated run (ablate=true)
        int32_t s1 = be->seq_new();
        std::vector<float> log_abl;
        ao.logits_out = &log_abl;
        ao.ablate = true;
        be->append(s1, si, ao);

        double max_diff = 0.0;
        for (size_t i = 0; i < log_plain.size(); ++i) {
            require(std::isfinite(log_abl[i]), std::string(rc.id) + ": ablated logits finite");
            max_diff = std::max(max_diff, static_cast<double>(std::fabs(log_plain[i] - log_abl[i])));
        }
        require(max_diff > 1e-4, std::string(rc.id) + ": ablate=true must change logits");

        // 3. Toggle back to ablate=false (from=0 toggle) -> bit-exact match to plain baseline
        be->seq_clear(s1);
        std::vector<float> log_plain2;
        ao.logits_out = &log_plain2;
        ao.ablate = false;
        be->append(s1, si, ao);
        require(log_plain2 == log_plain, std::string(rc.id) + ": ablate=false toggle restores bit-exact plain logits");

        // 4. MAYA_ABLATE_CAPTURE: captures exact layer-ordered records without modifying logits
        auto read_capture_records = [&](const fs::path &p) -> std::vector<std::vector<float>> {
            const uint64_t expected_records =
                (std::string(rc.id) == "nemochonk") ? static_cast<uint64_t>(pdims.n_layer)
                                                    : (2ull * static_cast<uint64_t>(pdims.n_layer));
            const uint64_t rec_bytes = 8u + static_cast<uint64_t>(pdims.n_embd) * 4u;
            const uint64_t got_bytes = fs::file_size(p);
            require(got_bytes == expected_records * rec_bytes,
                    std::string(rc.id) + ": expected exact " + std::to_string(expected_records) +
                        " capture records (" + std::to_string(expected_records * rec_bytes) +
                        " bytes), got " + std::to_string(got_bytes));
            std::ifstream cf(p, std::ios::binary);
            require(static_cast<bool>(cf), std::string(rc.id) + ": open capture file");
            std::vector<std::vector<float>> recs(static_cast<size_t>(expected_records),
                                                 std::vector<float>(pdims.n_embd));
            const std::streamsize payload_bytes = static_cast<std::streamsize>(pdims.n_embd * 4u);
            for (uint64_t r = 0; r < expected_records; ++r) {
                int32_t hdr[2] = {};
                cf.read(reinterpret_cast<char *>(hdr), 8);
                require(cf.gcount() == 8 && static_cast<bool>(cf),
                        std::string(rc.id) + ": capture record header read completed");
                cf.read(reinterpret_cast<char *>(recs[static_cast<size_t>(r)].data()), payload_bytes);
                require(cf.gcount() == payload_bytes && static_cast<bool>(cf),
                        std::string(rc.id) + ": capture record payload read completed");
                require(hdr[0] == static_cast<int32_t>(si.n) && hdr[1] == static_cast<int32_t>(pdims.n_embd),
                        std::string(rc.id) + ": capture record header mismatch");
                for (float v : recs[static_cast<size_t>(r)]) {
                    require(std::isfinite(v), std::string(rc.id) + ": capture record finite");
                }
            }
            char trailing_byte = 0;
            require(!cf.read(&trailing_byte, 1) && cf.eof(),
                    std::string(rc.id) + ": capture file reached exact EOF after expected records");
            return recs;
        };

        auto run_capture_for_model = [&](const fs::path &model_file, const fs::path &out_cap,
                                         std::vector<float> *logits_dst) -> std::vector<std::vector<float>> {
            fs::remove(out_cap);
            maya::exec::module_backend_options copt = opt;
            copt.model_path = model_file.string();
            auto cbe = maya::exec::make_module_backend(copt);
            cbe->set_steer(st);
            const int32_t cs = cbe->seq_new();
            const std::string cpath_str = out_cap.string();
#ifdef _WIN32
            _putenv_s("MAYA_ABLATE_CAPTURE", cpath_str.c_str());
#else
            ::setenv("MAYA_ABLATE_CAPTURE", cpath_str.c_str(), 1);
#endif
            std::vector<float> lg;
            q4::append_options cao;
            cao.logits = q4::logits_mode::last;
            cao.logits_out = &lg;
            cao.ablate = true;
            cbe->append(cs, si, cao);
#ifdef _WIN32
            _putenv_s("MAYA_ABLATE_CAPTURE", "");
#else
            ::unsetenv("MAYA_ABLATE_CAPTURE");
#endif
            (void) q4::ablate_capture_on();
            cbe->seq_free(cs);
            if (logits_dst) *logits_dst = std::move(lg);
            return read_capture_records(out_cap);
        };

        const fs::path cap_path = dir / (std::string("cap_") + rc.id + ".bin");
        std::vector<float> log_cap;
        const auto base_recs = run_capture_for_model(mpath, cap_path, &log_cap);
        require(log_cap == log_plain, std::string(rc.id) + ": MAYA_ABLATE_CAPTURE must not alter logits");

        // P2-02 R9: Full ordered trace check (IK2 96 records; GLM53 90 records; GLM53 FFN/logits allow 1e-3 for 8-way FP32 BF16 matmul).
        if (std::string(rc.id) == "ik2" || std::string(rc.id) == "glm53") {
            const std::string id_s(rc.id);
            const double proj_tol = id_s == "glm53" ? 1e-3 : 1e-4;
            const auto ref_trace = (id_s == "ik2")
                                       ? compute_ik2_independent_trace(mpath.string(), prompt, 4u)
                                       : compute_glm53_independent_trace(mpath.string(), prompt, 4u);
            const size_t want_n = (id_s == "ik2") ? 96u : 90u;
            require(ref_trace.records.size() == want_n && base_recs.size() == want_n,
                    id_s + ": independent trace record count must equal " + std::to_string(want_n));
            for (size_t r = 0; r < want_n; ++r) {
                require(base_recs[r].size() == ref_trace.records[r].size(),
                        id_s + ": record " + std::to_string(r) + " width mismatch");
                double r_max_diff = 0.0;
                double r_l2 = 0.0;
                for (size_t j = 0; j < base_recs[r].size(); ++j) {
                    const double d = std::fabs(static_cast<double>(base_recs[r][j]) -
                                               static_cast<double>(ref_trace.records[r][j]));
                    if (d > r_max_diff) r_max_diff = d;
                    r_l2 += static_cast<double>(base_recs[r][j]) * static_cast<double>(base_recs[r][j]);
                }
                // The independent trace accumulates in double while the CPU model uses single-precision
                // kernels; GLM-5.3 hybrid layers can differ by ~2e-4..8e-4 on AVX-512/GCC15.
                const double trace_tol = (id_s == "glm53") ? 2e-3 : 1e-4;
                require(r_max_diff < trace_tol && r_l2 > 0.0,
                        id_s + ": independent ordered trace mismatch at logical record " + std::to_string(r) +
                            " (max_diff=" + std::to_string(r_max_diff) + ", l2=" + std::to_string(r_l2) + ")");
            }
            for (size_t pair_i = 0; pair_i + 1u < want_n; pair_i += 2u) {
                double pair_diff = 0.0;
                for (size_t j = 0; j < base_recs[pair_i].size(); ++j) {
                    pair_diff = std::max(pair_diff, std::fabs(static_cast<double>(base_recs[pair_i][j]) -
                                                              static_cast<double>(base_recs[pair_i + 1u][j])));
                }
                require(pair_diff > 1e-5,
                        id_s + ": adjacent attn/ffn capture records " + std::to_string(pair_i) + "/" +
                            std::to_string(pair_i + 1u) + " must be distinct");
            }
            require(ref_trace.logits.size() == log_plain.size(), id_s + ": independent trace logits size");
            double logit_diff = 0.0;
            for (size_t j = 0; j < log_plain.size(); ++j) {
                logit_diff = std::max(logit_diff, std::fabs(static_cast<double>(log_plain[j]) -
                                                            static_cast<double>(ref_trace.logits[j])));
            }
            require(logit_diff < proj_tol,
                    id_s + ": independent trace final logits must match backend (max_diff=" +
                        std::to_string(logit_diff) + ")");
        }

        // P2-02: Causal layer-sequence proof including INTERVENING layer positions!
        // Perturbing layer k's attention or FFN/MoE weight MUST leave all records [0..expected-1]
        // bit-for-bit identical and diverge FIRST at the exact expected record index, preventing
        // silent swapping of intervening records!
        {
            const std::string id_s(rc.id);
            const size_t n_rec = base_recs.size();
            std::vector<std::pair<std::string, int64_t>> probes;
            if (id_s == "ik2") {
                // 24 physical layers -> 48 logical layers (6 pre + 3*12 loop + 6 post) -> 96 records.
                probes = {
                    {"blk.0.attn_output.weight", 0},
                    {"blk.0.ffn_down_exps.weight", 1},
                    {"blk.1.attn_output.weight", 2},
                    {"blk.1.ffn_down_exps.weight", 3},
                    {"blk.5.attn_output.weight", 10},
                    {"blk.5.ffn_down_exps.weight", 11},
                    {"blk.6.attn_output.weight", 12},
                    {"blk.18.attn_output.weight", 84},
                    {"blk.18.ffn_down_exps.weight", 85},
                    {"blk.23.attn_output.weight", static_cast<int64_t>(n_rec - 2u)},
                    {"blk.23.ffn_down_exps.weight", static_cast<int64_t>(n_rec - 1u)},
                };
            } else if (id_s == "glm53") {
                // 45 layers (KDA + MLA every 4th layer; MoE at layer 44) -> 90 records.
                probes = {
                    {"blk.0.attn_output.weight", 0},
                    {"blk.0.ffn_down.weight", 1},
                    {"blk.3.attn_output.weight", 6},
                    {"blk.3.ffn_down.weight", 7},
                    {"blk.22.attn_output.weight", 44},
                    {"blk.22.ffn_down.weight", 45},
                    {"blk.23.attn_output.weight", 46},
                    {"blk.23.ffn_down.weight", 47},
                    {"blk.43.attn_output.weight", 86},
                    {"blk.43.ffn_down.weight", 87},
                    {"blk.44.attn_output.weight", static_cast<int64_t>(n_rec - 2u)},
                    {"blk.44.ffn_down_shexp.weight", static_cast<int64_t>(n_rec - 1u)},
                };
            } else if (id_s == "nemochonk") {
                // 4 layers (*E*E) -> ALL 4 capture records probed exhaustively!
                probes = {
                    {"layers.0.attention.wo.weight", 0},
                    {"layers.0.shared_experts.w2.weight", 1},
                    {"layers.2.attention.wo.weight", 2},
                    {"layers.2.shared_experts.w2.weight", 3},
                };
            } else if (id_s == "ds4") {
                // 3 layers -> ALL 6 capture records probed exhaustively!
                for (uint32_t l = 0; l < pdims.n_layer; ++l) {
                    probes.push_back({"blk." + std::to_string(l) + ".attn_output.weight", static_cast<int64_t>(2u * l)});
                    probes.push_back({"blk." + std::to_string(l) + ".ffn_down_shexp.weight", static_cast<int64_t>(2u * l + 1u)});
                }
            } else {  // hy4
                // 3 layers -> ALL 6 capture records probed exhaustively!
                for (uint32_t l = 0; l < pdims.n_layer; ++l) {
                    probes.push_back({"blk." + std::to_string(l) + ".attn_output.weight", static_cast<int64_t>(2u * l)});
                    probes.push_back({"blk." + std::to_string(l) + ".ffn_down.weight", static_cast<int64_t>(2u * l + 1u)});
                }
            }

            auto first_diff_record = [&](const std::vector<std::vector<float>> &a,
                                         const std::vector<std::vector<float>> &b) -> int64_t {
                require(a.size() == b.size(), id_s + ": capture length match");
                for (size_t r = 0; r < a.size(); ++r) {
                    if (a[r] != b[r]) return static_cast<int64_t>(r);
                }
                return -1;
            };

            for (size_t pi = 0; pi < probes.size(); ++pi) {
                const fs::path pmodel = dir / ("pert_" + id_s + "_" + std::to_string(pi) + ".gguf");
                const fs::path pcap   = dir / ("pert_cap_" + id_s + "_" + std::to_string(pi) + ".bin");
                (void) maya_test_prod::write_compact_prod_model_gguf(
                    pmodel.string(), rc.id, kVocab, /*with_tokenizer=*/true, /*tp_divisible=*/false,
                    "hy_v4_flash", /*min_layers=*/3u, probes[pi].first, 2.0f);
                const auto pert_recs = run_capture_for_model(pmodel, pcap, nullptr);
                const int64_t fd = first_diff_record(base_recs, pert_recs);
                require(fd == probes[pi].second,
                        id_s + ": capture sequence probe " + probes[pi].first + " expected first diff at record " +
                            std::to_string(probes[pi].second) + ", got " + std::to_string(fd));
            }
        }

        // Verify layer-ID-specific steering derived from fixture pdims.n_layer (layer 1 vs last steerable layer n_layer-1)!
        require(last_steer_layer > 1u, std::string(rc.id) + ": multi-layer steering must execute unconditionally");
        {
            q4::steer_load_options slo_last;
            slo_last.layer = static_cast<int>(last_steer_layer);  // 1-indexed last steerable layer (1..n_layer-1)
            const q4::steer_table st_last =
                q4::load_refusal_direction(ref_path_m.string(), slo_last, pdims.n_layer, pdims.n_embd);
            require(st_last.scale.size() == pdims.n_layer &&
                        st_last.dir.size() == static_cast<size_t>(pdims.n_layer) * pdims.n_embd &&
                        st_last.dir != st.dir,
                    std::string(rc.id) + ": derived layer-ID steer table selects distinct direction." +
                        std::to_string(last_steer_layer));
            // Out-of-range layer ID == pdims.n_layer must be rejected!
            bool oob_rejected = false;
            try {
                q4::steer_load_options slo_oob;
                slo_oob.layer = static_cast<int>(pdims.n_layer);
                (void) q4::load_refusal_direction(ref_path_m.string(), slo_oob, pdims.n_layer, pdims.n_embd);
            } catch (const std::exception &) {
                oob_rejected = true;
            }
            require(oob_rejected, std::string(rc.id) + ": out-of-range layer ID pdims.n_layer rejected");
            be->set_steer(st_last);
            be->seq_clear(s1);
            std::vector<float> log_last;
            ao.logits_out = &log_last;
            ao.ablate = true;
            be->append(s1, si, ao);
            double diff_plain = 0.0, diff_first = 0.0;
            for (size_t i = 0; i < log_plain.size(); ++i) {
                require(std::isfinite(log_last[i]), std::string(rc.id) + ": last-layer ablated logits finite");
                diff_plain = std::max(diff_plain, static_cast<double>(std::fabs(log_plain[i] - log_last[i])));
                diff_first = std::max(diff_first, static_cast<double>(std::fabs(log_abl[i] - log_last[i])));
            }
            require(diff_plain > 1e-5 && diff_first > 1e-5,
                    std::string(rc.id) + ": derived last-layer direction alters logits distinctly from direction.1");
            be->set_steer(st);
        }
        (void) &write_recipe_fixture;

        // 5. --serve protocol check on hy4: INFO ablate=1 ablate_default=1 & GEN ablate=0|1
        if (std::string(rc.id) == "hy4") {
            be->seq_free(s0);
            be->seq_free(s1);
            q4::serve_options so;
            so.engine_kind = "hy4";
            so.arch = pdims.arch;
            so.n_ctx = 128;
            so.parallel = 1;
            so.ablate_loaded = true;
            so.ablate_default = true;
            std::istringstream in("GEN ids=1,5,9,13 max_new=2 temp=0 ablate=0\n"
                                  "GEN ids=1,5,9,13 max_new=2 temp=0 ablate=1\n"
                                  "QUIT\n");
            std::ostringstream out, err;
            q4::serve_session sess(*be, so, in, out, err);
            sess.run();
            const std::string proto = out.str();
            require(proto.find("ablate=1 ablate_default=1") != std::string::npos,
                    "hy4 --serve INFO advertises ablate=1 ablate_default=1");
            require(proto.find("DONE") != std::string::npos, "hy4 --serve completed GEN ablate=0 & ablate=1");
        }
        std::cout << "[PASS] Clean-room --ablate + capture + toggle on " << rc.id
                  << " (max_diff=" << max_diff << ")\n";
    }
    fs::remove_all(dir);
}

}  // namespace

int main() {
    try {
        test_real_refusal_ggufs();
        test_gguf_file_pointer();
        test_engram_lru_budget();
        test_ablate_all_five_families();
        std::cout << "ALL PHASE C.1 TESTS PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
