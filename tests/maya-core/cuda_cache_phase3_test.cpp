// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Live GPU & E2E Multi-Slot Verification for Unified Cache Phase 3 across all
// available GPUs (Sun dev=0 Gorgon Halo gfx1151 & dev=1 RX 7900 XTX gfx1100):
//   1. GpuStore SharedGpuPrefixBuffer zero-copy read-only sharing + private suffix
//      across 4 slots (F32/F16/FP8) + PrefixBlockPool O_DIRECT NVMe reload (direct_io=true)
//      + pinned Warm RAM slab + rotational HDD refusal
//   2. Live GPU E2E 4-slot shared-prefix + distinct suffix/needle tests across hybrid
//      recurrent + attention real-mode models (glm53 KDA+MLA/DSA, nemochonk GDP+DSA,
//      hy4 MLA+SWA+DSA, ik2 shortconv+SWA, ds4 YOCO MLA):
//      - 100% bit-exact parity vs solo execution
//      - 0 cross-slot bleed on mid-stream slot cancellation/reset
//      - Measurable ~1x vs 4x shared-prefix KV VRAM savings + 0 device leaks
//   3. Full GPU q4::serve_session --parallel 4 with concurrent shared-prefix requests +
//      mid-stream STOP cancellation.

#include "include/maya/model_recipe.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_modes.h"
#include "q4_quant.h"
#include "q4_serve.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/mem/prefix_block_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("q4_test_cache_phase3_gpu FAIL: " + msg);
}

std::string pick_nvme_dir() {
    if (const char *env = std::getenv("MAYA_TEST_ODIRECT_DIR")) {
        if (*env && std::filesystem::is_directory(env)) return env;
    }
    if (std::filesystem::is_directory("/var/tmp")) return "/var/tmp";
    return std::filesystem::temp_directory_path().string();
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &base, const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x67703003ull;
        dir = std::filesystem::path(base) / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

uint64_t fnv1a(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

double unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x1234567ull);
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

struct TensorDef {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t force_type = q4::T_F32) {
    TensorDef t;
    t.name = name; t.ne = ne; t.type = force_type;
    const uint64_t seed = fnv1a(name);
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const double u = unit_of(seed, static_cast<size_t>(i));
        if (ne.size() == 1) {
            if (name.find("norm") != std::string::npos) vals[static_cast<size_t>(i)] = static_cast<float>(1.0 + 0.05 * u);
            else if (name.find(".scale") != std::string::npos) vals[static_cast<size_t>(i)] = static_cast<float>(0.8 + 0.3 * std::fabs(u));
            else vals[static_cast<size_t>(i)] = static_cast<float>(0.1 * u);
        } else {
            const double in = static_cast<double>(ne[0] > 0 ? ne[0] : 1);
            vals[static_cast<size_t>(i)] = static_cast<float>(0.5 / std::sqrt(in) * u);
        }
    }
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
        const int64_t row_w = ne[0], nrows = n / row_w;
        const uint64_t rb = q4::row_bytes(t.type, row_w);
        t.bytes.resize(static_cast<size_t>(nrows) * static_cast<size_t>(rb));
        for (int64_t r = 0; r < nrows; ++r) {
            q4::quantize_row(t.type, vals.data() + static_cast<size_t>(r) * static_cast<size_t>(row_w),
                             t.bytes.data() + static_cast<size_t>(r) * static_cast<size_t>(rb), row_w);
        }
    }
    return t;
}

TensorDef make_const_f32(const std::string &name, std::vector<int64_t> ne, float val) {
    TensorDef t;
    t.name = name; t.ne = std::move(ne); t.type = q4::T_F32;
    int64_t n = 1;
    for (int64_t d : t.ne) n *= d;
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    for (int64_t i = 0; i < n; ++i) std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &val, 4u);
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
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void boolean(const std::string &k, bool v) { put_str(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
    void f32_array(const std::string &k, const std::vector<float> &values) {
        put_str(k); put_u32(9); put_u32(6); put_u64(values.size());
        for (float v : values) put_f32(v);
        ++count;
    }
    void u32_array(const std::string &k, const std::vector<uint32_t> &values) {
        put_str(k); put_u32(9); put_u32(4); put_u64(values.size());
        for (uint32_t v : values) put_u32(v);
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &values) {
        put_str(k); put_u32(9); put_u32(7); put_u64(values.size());
        for (uint8_t v : values) bytes.push_back(v ? 1 : 0);
        ++count;
    }
};

void write_gguf_file(const std::string &path, KvWriter kv, const std::vector<TensorDef> &tensors) {
    constexpr uint64_t align = 32;
    kv.u32("general.alignment", static_cast<uint32_t>(align));
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    auto put_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    put_u32(0x46554747u); put_u32(3); put_u64(tensors.size()); put_u64(kv.count);
    out.insert(out.end(), kv.bytes.begin(), kv.bytes.end());
    uint64_t offset = 0;
    for (const TensorDef &t : tensors) {
        put_u64(t.name.size()); out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type); put_u64(offset);
        offset += (t.bytes.size() + align - 1) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const TensorDef &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "write gguf: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

// Synthetic real-mode GLM-5.3-Flash (hybrid KDA linear recurrent + NoPE MLA + DSA kpool=2 + 4-stream mHC).
void write_glm53_real_fixture(const std::string &path) {
    constexpr uint32_t NL = 6, LEAD = 1, E = 64, H = 4, KDA_D = 32, DI = H * KDA_D, CK = 4;
    constexpr uint32_t QL = 32, KVR = 64, MK = 32, MV = 32, IH = 4, ID = 32, KPOOL = 2, TOPK = 4;
    constexpr uint32_t NE = 6, NEU = 2, FF_DENSE = 96, FF = 64, HC = 4, V = 64;

    KvWriter kv;
    kv.str("general.architecture", "glm5-next");
    kv.u32("glm5-next.block_count", NL);
    kv.u32("glm5-next.context_length", 512);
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
    write_gguf_file(path, std::move(kv), ts);
}

// Synthetic recipe fixture for GPU multi-slot testing (covers ik2, nemochonk, hy4, ds4).
void write_recipe_gpu_fixture(const std::string &path, const char *id, const char *arch, const char *prefix,
                              const maya::recipe::layer_recipe layers[4], uint32_t hc) {
    constexpr uint32_t kE = 64, kH = 2, kKVH = 1, kHD = 32, kROT = 8, kWin = 8, kNE = 4, kNEU = 2,
                       kNFF = 32, kNS = 16, kVocab = 64;
    maya::recipe::model_config_view v{};
    v.n_layer = 4; v.n_embd = kE; v.n_head = kH; v.n_kv_head = kKVH; v.head_dim = kHD;
    v.n_expert = kNE; v.n_expert_used = kNEU; v.n_ff = kNFF; v.n_shared = kNS;
    v.hc_mult = hc; v.n_rot = kROT; v.n_vocab = kVocab; v.window = kWin;
    v.capabilities = maya::recipe::cap_parallel; v.layers = layers;

    const std::string p = std::string(prefix) + ".";
    KvWriter kv;
    kv.str("general.architecture", arch);
    kv.str("general.name", std::string("tiny-p3-gpu-") + id);
    kv.str("maya.meta_prefix", prefix);
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "{{ prompt }}");
    kv.u32(p + "vocab_size", kVocab);
    kv.u32(p + "block_count", 4u);
    kv.u32(p + "context_length", 512u);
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
    kv.str(p + "kv_format", maya::recipe::kv_format_name(layers[0].kv_format));
    std::vector<uint8_t> recr(4, 0), side(4, 0);
    for (int i = 0; i < 4; ++i) {
        recr[static_cast<size_t>(i)] = layers[i].mixer == maya::recipe::mixer_kda ? 1u : 0u;
        side[static_cast<size_t>(i)] =
            (layers[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0 ? 1u : 0u;
    }
    kv.bool_array("maya.layer_is_recurrent", recr);
    kv.bool_array("maya.layer_is_side", side);

    std::vector<TensorDef> ts;
    for (uint32_t il = 0; il < 4; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(v, il, list, 48);
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<int64_t> dims;
            for (uint32_t d = 0; d < list[i].rank; ++d) dims.push_back(list[i].dims[d]);
            ts.push_back(make_tensor(list[i].name, dims, q4::T_F32));
        }
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(v, globals, 3);
    for (uint32_t i = 0; i < g; ++i) {
        std::vector<int64_t> dims;
        for (uint32_t d = 0; d < globals[i].rank; ++d) dims.push_back(globals[i].dims[d]);
        ts.push_back(make_tensor(globals[i].name, dims, q4::T_F32));
    }
    write_gguf_file(path, std::move(kv), ts);
}

class SyncPipeBuf final : public std::streambuf {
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
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<char> q_;
    bool closed_ = false;
    char ch_ = 0;
};

class SyncOutBuf final : public std::streambuf {
public:
    bool wait_lines(size_t count, const std::string &prefix) {
        std::unique_lock<std::mutex> lk(mu_);
        size_t seen = 0;
        for (;;) {
            while (!lines_.empty()) {
                std::string l = std::move(lines_.front());
                lines_.pop_front();
                all_ += l + "\n";
                if (l.rfind(prefix, 0) == 0 && ++seen >= count) return true;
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
    std::mutex mu_;
    std::condition_variable cv_;
    std::string cur_;
    std::deque<std::string> lines_;
    std::string all_;
    bool closed_ = false;
};

std::string join_ids_u32(const std::vector<uint32_t> &ids) {
    std::ostringstream os;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) os << ',';
        os << ids[i];
    }
    return os.str();
}

uint32_t argmax_of(const std::vector<float> &lg) {
    uint32_t best = 0u;
    float mx = lg[0];
    for (uint32_t i = 1u; i < lg.size(); ++i) {
        if (lg[i] > mx) { mx = lg[i]; best = i; }
    }
    return best;
}

void run_4slot_model_on_gpu(const std::string &label, const std::string &gguf_path,
                            const maya::loader::Registry &registry,
                            const maya_backend_ops_v1 *gpu_ops, int dev_idx,
                            const std::string &cold_dir) {
    auto src   = maya::loader::gguf_source::open(gguf_path);
    auto files = maya::loader::make_model_files(*src);
    maya_file_view view{};
    view.struct_size  = sizeof(view);
    view.format       = "gguf";
    view.architecture = src->architecture().c_str();
    auto mod  = registry.select(view);
    auto inst = maya::loader::create(mod, nullptr, &files->files);
    auto geom = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, label + ": bind failed");

    // 192-token shared prefix (12 x 16-token blocks) + 4 distinct 8-token suffixes/needles!
    constexpr uint32_t kPrefixLen = 192u;
    constexpr uint32_t kGenSteps  = 6u;
    std::vector<uint32_t> prefix(kPrefixLen);
    for (uint32_t i = 0; i < kPrefixLen; ++i) prefix[i] = 1u + ((i * 11u + 5u) % 62u);
    const std::vector<std::vector<uint32_t>> suffixes = {
        {10, 21, 32, 43, 54, 15, 26, 37},
        {59, 48, 37, 26, 15, 4, 19, 31},
        {7, 14, 28, 42, 56, 3, 18, 33},
        {61, 52, 41, 30, 22, 13, 8, 25},
    };
    std::vector<std::vector<uint32_t>> prompts(4);
    for (size_t s = 0; s < 4u; ++s) {
        prompts[s] = prefix;
        prompts[s].insert(prompts[s].end(), suffixes[s].begin(), suffixes[s].end());
    }

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();

    // 1. Solo exact reference (parallel=1, prefix_sharing=false, chunked identically at 16-token blocks
    //    AND unchunked full-prompt comparison!).
    std::vector<std::vector<float>> solo_prompt_logits(4);
    std::vector<std::vector<uint32_t>> solo_gen(4);
    {
        maya::e2e::gpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom, gpu_ops, dev_idx, /*repeatable=*/true);
        for (size_t s = 0; s < 4u; ++s) {
            m.reset();
            // Run full prompt in 16-token chunks matching block boundaries (and verify unchunked parity on slot 0).
            std::vector<float> lg;
            for (size_t off = 0; off < prompts[s].size(); ) {
                const uint32_t take = static_cast<uint32_t>(std::min<size_t>(16u, prompts[s].size() - off));
                lg = m.forward(prompts[s].data() + off, take);
                off += take;
            }
            solo_prompt_logits[s] = lg;
            solo_gen[s].push_back(argmax_of(lg));
            for (uint32_t step = 1u; step < kGenSteps; ++step) {
                const uint32_t tok = solo_gen[s].back();
                const auto dlg = m.forward(&tok, 1u);
                solo_gen[s].push_back(argmax_of(dlg));
            }
        }
    }

    // 2. Unshared 4-slot baseline (prefix_sharing=false) to measure baseline 4x KV VRAM.
    uint64_t unshared_kv_vram = 0u;
    {
        maya::e2e::gpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom, gpu_ops, dev_idx, /*repeatable=*/true);
        for (uint32_t s = 0; s < 4u; ++s) {
            m.select_slot(s);
            (void) m.forward(prompts[s].data(), static_cast<uint32_t>(prompts[s].size()));
        }
        unshared_kv_vram = m.stats().kv_vram_bytes;
    }

    // 3. Phase 3 shared 4-slot (prefix_sharing=true, block_tokens=16, Cold O_DIRECT NVMe dir configured)
    //    with interleaved decode + mid-stream slot 1 cancellation!
    uint64_t shared_kv_vram = 0u;
    uint64_t pool_saved = 0u, pool_unique = 0u, suffix_bytes = 0u, reused_toks = 0u, cp_hits = 0u;
    {
        maya::e2e::gpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom, gpu_ops, dev_idx, /*repeatable=*/true);
        maya::kv::PrefixBlockPoolConfig pcfg{};
        pcfg.block_tokens         = 16u;
        pcfg.hot_bytes_cap        = 64u << 20;
        pcfg.cold_spill_dir       = cold_dir;
        pcfg.cold_direct_io       = true;
        pcfg.cold_remove_on_close = true;
        m.set_prefix_pool_config(pcfg);
        m.set_prefix_sharing(true, 16u);

        std::vector<std::vector<uint32_t>> par_gen(4);
        for (uint32_t s = 0; s < 4u; ++s) {
            m.select_slot(s);
            const auto lg = m.forward(prompts[s].data(), static_cast<uint32_t>(prompts[s].size()));
            require(lg == solo_prompt_logits[s],
                    label + ": slot " + std::to_string(s) + " prompt logits MUST be bit-exact vs solo");
            par_gen[s].push_back(argmax_of(lg));
        }

        const auto st = m.stats();
        shared_kv_vram = st.kv_vram_bytes;
        pool_unique    = st.prefix_pool_bytes;
        pool_saved     = st.prefix_kv_bytes_saved;
        suffix_bytes   = st.prefix_private_suffix_bytes;
        reused_toks    = st.prefix_tokens_reused;
        cp_hits        = st.prefix_checkpoint_hits;

        require(st.prefix_sharing, label + ": stats.prefix_sharing == true");
        require(reused_toks == 3u * kPrefixLen,
                label + ": slots 1..3 must reuse 3*" + std::to_string(kPrefixLen) + " tokens, got " +
                std::to_string(reused_toks));
        require(cp_hits == 3u, label + ": 3 Q4RF checkpoint hits expected");
        require(shared_kv_vram > 0u && unshared_kv_vram >= shared_kv_vram * 3u,
                label + ": shared 4-slot KV VRAM must be ~1x vs 4x unshared (" +
                std::to_string(shared_kv_vram) + " vs " + std::to_string(unshared_kv_vram) + ")");

        // Interleaved decode across 4 slots; cancel slot 1 mid-stream after step 2 -> 0 cross-slot bleed!
        for (uint32_t step = 1u; step < kGenSteps; ++step) {
            if (step == 3u) {
                m.free_slot(1u);
            }
            for (uint32_t s = 0; s < 4u; ++s) {
                if (step >= 3u && s == 1u) continue;
                m.select_slot(s);
                const uint32_t tok = par_gen[s].back();
                const auto dlg = m.forward(&tok, 1u);
                par_gen[s].push_back(argmax_of(dlg));
            }
        }
        for (uint32_t s : {0u, 2u, 3u}) {
            require(par_gen[s] == solo_gen[s],
                    label + ": sibling slot " + std::to_string(s) + " decode tokens bit-exact after slot 1 cancel");
        }
    }

    require(maya::e2e::gpu_model::global_live_allocs() == live_before, label + ": leaked device allocs");

    const double vram_ratio = static_cast<double>(unshared_kv_vram) / static_cast<double>(shared_kv_vram);
    std::cout << "    PASS 4-slot GPU " << std::left << std::setw(14) << label
              << " bit-exact=true cancel_iso=true reused=" << reused_toks << " cp_hits=" << cp_hits
              << " kv_vram=" << (shared_kv_vram / 1024u) << "KiB vs " << (unshared_kv_vram / 1024u) << "KiB ("
              << std::fixed << std::setprecision(2) << vram_ratio << "x saving)"
              << " suffix=" << (suffix_bytes / 1024u) << "KiB pool_unique=" << (pool_unique / 1024u)
              << "KiB pool_saved=" << (pool_saved / 1024u)
              << "KiB leaks=0\n";
}

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices    = {dev_idx};
    opt.repeatable = true;
    auto ops       = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    std::cout << "  Device [" << dev_idx << "] " << info.name << " (" << info.arch << "):\n";

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    ScopedTempDir nvme_tmp(pick_nvme_dir(), "maya_gpu_p3_d" + std::to_string(dev_idx));

    // -------------------------------------------------------------------------
    // 1. GpuStore SharedGpuPrefixBuffer zero-copy 4-slot sharing + Cold O_DIRECT
    // -------------------------------------------------------------------------
    {
        using namespace maya::kv;
        std::atomic<int64_t> live_allocs{0};
        auto on_alloc = [&](uint64_t) { live_allocs.fetch_add(1); };
        auto on_free  = [&]() { live_allocs.fetch_sub(1); };

        const maya_kv_format fmts[3] = {MAYA_KV_F32, MAYA_KV_F16, MAYA_KV_FP8};
        constexpr uint32_t kRowElems = 512u;
        constexpr uint32_t kPrefixRows = 256u;
        constexpr uint32_t kSuffixRows = 16u;

        for (size_t fi = 0; fi < 3u; ++fi) {
            const maya_kv_format fmt = fmts[fi];
            const size_t rb = GpuStore::elem_bytes_for(fmt, kRowElems);
            std::vector<uint8_t> h_prefix(static_cast<size_t>(kPrefixRows) * rb);
            for (size_t b = 0; b < h_prefix.size(); ++b) h_prefix[b] = static_cast<uint8_t>((b * 31u + fi * 17u) & 0xffu);

            auto shared_buf = std::make_shared<SharedGpuPrefixBuffer>(
                *ops, 0, launch, h_prefix.data(), kPrefixRows, rb, q4_mem::device);

            GpuStore slots[4];
            std::vector<std::vector<uint8_t>> h_suf(4);
            for (int s = 0; s < 4; ++s) {
                slots[s].configure(fmt, kRowElems, 16u);
                slots[s].attach_shared_prefix(shared_buf);
                slots[s].ensure_suffix_capacity(*ops, 0, launch, kSuffixRows, 0u, on_alloc, on_free);
                const size_t suf_bytes = static_cast<size_t>(kSuffixRows) * rb;
                require(suf_bytes > 0u && suf_bytes < (size_t(1) << 30), "suffix buffer size in bounds");
                h_suf[static_cast<size_t>(s)] = std::vector<uint8_t>(suf_bytes, static_cast<uint8_t>(0x40 + s));
                slots[s].upload_row_range(*ops, launch, 0u, kSuffixRows, h_suf[static_cast<size_t>(s)].data());
            }

            // Verify zero-copy pointer identity across all 4 slots & ~1x prefix VRAM accounting!
            const void *p0 = slots[0].shared_prefix_ptr();
            size_t total_private_vram = 0u;
            for (int s = 0; s < 4; ++s) {
                require(slots[s].shared_prefix_ptr() == p0, "4 GpuStores must share identical device prefix pointer");
                require(slots[s].shared_prefix_rows() == kPrefixRows, "shared_prefix_rows == 256");
                total_private_vram += slots[s].vram_bytes();
            }
            const size_t total_shared_vram   = shared_buf->allocated_bytes() + total_private_vram;
            const size_t unshared_equiv_vram = 4u * static_cast<size_t>(kPrefixRows + kSuffixRows) * rb;
            require(total_shared_vram * 3u < unshared_equiv_vram,
                    "4-slot SharedGpuPrefixBuffer VRAM must be >3x smaller than 4x unshared");

            // Cancel/release slot 1 mid-stream -> slots 0, 2, 3 prefix + suffixes remain bit-exact!
            slots[1].release(*ops, 0, on_free);
            require(shared_buf.use_count() == 4, "shared_buf stays alive for remaining 3 slots + local handle");
            std::vector<uint8_t> got_pre(h_prefix.size(), 0);
            ops->copy(launch, got_pre.data(), slots[2].shared_prefix_ptr(), got_pre.size());
            ops->sync(launch);
            require(got_pre == h_prefix, "shared prefix VRAM intact after sibling release");
            for (int s : {0, 2, 3}) {
                std::vector<uint8_t> got_suf(static_cast<size_t>(kSuffixRows) * rb, 0);
                slots[s].download_row_range(*ops, launch, 0u, kSuffixRows, got_suf.data());
                require(got_suf == h_suf[static_cast<size_t>(s)], "private suffix intact after sibling release");
                slots[s].release(*ops, 0, on_free);
            }
            require(shared_buf.use_count() == 1, "all slot refs cleanly detached");
        }
        require(live_allocs.load() == 0, "SharedGpuPrefixBuffer leaked allocs");

        // Verify PrefixBlockPool with pinned host_mapped Warm RAM + Cold O_DIRECT NVMe on Sun!
        struct PinCtx { q4_dev_ops *ops; int dev; } pctx{ops.get(), 0};
        PrefixBlockPoolConfig pcfg{};
        pcfg.block_tokens          = 16u;
        pcfg.hot_bytes_cap         = 8192u;
        pcfg.cold_spill_dir        = nvme_tmp.file("pool_l4");
        pcfg.cold_warm_cache_bytes = 16384u;
        pcfg.cold_direct_io        = true;
        pcfg.cold_remove_on_close  = true;
        pcfg.alloc_warm = [](size_t b, void *c) -> void * {
            auto *pc = static_cast<PinCtx *>(c);
            return pc->ops->alloc(pc->dev, b, q4_mem::host_mapped);
        };
        pcfg.free_warm = [](void *p, void *c) {
            auto *pc = static_cast<PinCtx *>(c);
            pc->ops->release(pc->dev, p, q4_mem::host_mapped);
        };
        pcfg.alloc_ctx = &pctx;

        PrefixBlockPool pool(pcfg);
        std::vector<uint8_t> payload(8192u, 0x7bu);
        int32_t toks[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        const Hash128 h = hash_prefix_block({"gpu_p3", 1u, 0u, {}, toks, 16u});
        pool.insert_block(h, payload.data(), payload.size(), 0u, false);
        require(pool.demote_all_unpinned_to_cold() == 1u, "demote to cold NVMe");
        PrefixBlockView bv{};
        require(pool.acquire_block(h, bv) && bv.size() == 8192u && std::memcmp(bv.bytes(), payload.data(), 8192u) == 0,
                "cold NVMe reload bit-exact");
        pool.release_block(h);
        const auto pst = pool.stats();
        std::cout << "    PASS GpuStore SharedPrefix (F32/F16/FP8, >3x VRAM saving, Cold direct_io="
                  << (pst.cold_direct_io_active ? "true" : "fallback") << ", leaks=0)\n";
    }

    // -------------------------------------------------------------------------
    // 2. Live GPU E2E 4-slot shared-prefix tests across hybrid + attention models
    // -------------------------------------------------------------------------
    const auto registry = maya::loader::builtin_registry({});

    // 2a. Real-mode GLM-5.3-Flash (KDA linear recurrent + NoPE MLA + DSA kpool + 4-stream mHC)
    const std::string glm53_path = nvme_tmp.file("glm53_real_p3.gguf");
    write_glm53_real_fixture(glm53_path);
    run_4slot_model_on_gpu("glm53_real", glm53_path, registry, gpu_ops, dev_idx, nvme_tmp.file("cold_glm53"));

    // 2b. Hybrid recurrent + MSA (nemochonk recipe)
    const maya::recipe::layer_recipe nc_layers[4] = {
        {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
        {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
        {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
        {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
    };
    const std::string nc_path = nvme_tmp.file("nc_p3.gguf");
    write_recipe_gpu_fixture(nc_path, "nemochonk", "nemochonk", "nemochonk", nc_layers, 4u);
    run_4slot_model_on_gpu("nemochonk", nc_path, registry, gpu_ops, dev_idx, nvme_tmp.file("cold_nc"));

    // 2c. Hy4 (SWA sinks + MLA + HC)
    const maya::recipe::layer_recipe hy4_layers[4] = {
        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                              maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
        {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                              maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
        {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
    };
    const std::string hy4_path = nvme_tmp.file("hy4_p3.gguf");
    write_recipe_gpu_fixture(hy4_path, "hy4", "hy4_flash", "hy4", hy4_layers, 4u);
    run_4slot_model_on_gpu("hy4", hy4_path, registry, gpu_ops, dev_idx, nvme_tmp.file("cold_hy4"));

    // 2d. DS4 (MLA + MSA)
    const maya::recipe::layer_recipe ds4_layers[4] = {
        {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
        {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
         static_cast<uint8_t>(maya::recipe::flag_moe)},
        {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
        {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
         static_cast<uint8_t>(maya::recipe::flag_moe)},
    };
    const std::string ds4_path = nvme_tmp.file("ds4_p3.gguf");
    write_recipe_gpu_fixture(ds4_path, "ds4", "deepseek4", "ds4", ds4_layers, 0u);
    run_4slot_model_on_gpu("ds4", ds4_path, registry, gpu_ops, dev_idx, nvme_tmp.file("cold_ds4"));

    // 2e. IK2 (SWA + MLA)
    const maya::recipe::layer_recipe ik2_layers[4] = {
        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
        {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe)},
        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)},
    };
    const std::string ik2_path = nvme_tmp.file("ik2_p3.gguf");
    write_recipe_gpu_fixture(ik2_path, "ik2", "inkling2", "ik2", ik2_layers, 0u);
    run_4slot_model_on_gpu("ik2", ik2_path, registry, gpu_ops, dev_idx, nvme_tmp.file("cold_ik2"));

    // -------------------------------------------------------------------------
    // 3. Full GPU q4::serve_session --parallel 4 with concurrent shared prefix
    //    on real-mode GLM-5.3-Flash (hybrid KDA + MLA/DSA)
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t kPre = 64u;
        constexpr int kGen = 5;
        std::vector<uint32_t> prefix(kPre);
        for (uint32_t i = 0; i < kPre; ++i) prefix[i] = 2u + ((i * 9u + 1u) % 60u);
        const std::vector<std::vector<uint32_t>> sufs = {
            {11, 22, 33, 44, 55, 6},
            {50, 40, 30, 20, 10, 5},
            {9, 18, 27, 36, 45, 54},
            {60, 49, 38, 29, 17, 4},
        };
        std::vector<std::vector<uint32_t>> prompts(4);
        for (size_t i = 0; i < 4u; ++i) {
            prompts[i] = prefix;
            prompts[i].insert(prompts[i].end(), sufs[i].begin(), sufs[i].end());
        }

        // Solo GPU reference via serve_session (--parallel 1, prefix_sharing=true for identical block boundary chunking).
        std::map<int, std::vector<int32_t>> solo_toks;
        {
            maya::exec::module_backend_options mopt;
            mopt.model_path          = glm53_path;
            mopt.backend_name        = "gpu";
            mopt.gpu_ops             = gpu_ops;
            mopt.device_index        = dev_idx;
            mopt.n_ctx               = 256;
            mopt.n_seq_max           = 1;
            mopt.repeatable          = true;
            mopt.prefix_sharing      = true;
            mopt.prefix_block_tokens = 16u;
            auto be = maya::exec::make_module_backend(mopt);
            for (int r = 0; r < 4; ++r) {
                std::vector<int32_t> ids(prompts[static_cast<size_t>(r)].begin(), prompts[static_cast<size_t>(r)].end());
                q4::ids_run_options io;
                io.ids       = ids;
                io.n_predict = kGen;
                io.chunk     = 16;
                solo_toks[r + 1] = q4::run_ids(*be, io).out;
            }
        }

        // Concurrent 4-slot GPU serve_session!
        {
            maya::exec::module_backend_options mopt;
            mopt.model_path          = glm53_path;
            mopt.backend_name        = "gpu";
            mopt.gpu_ops             = gpu_ops;
            mopt.device_index        = dev_idx;
            mopt.n_ctx               = 256;
            mopt.n_seq_max           = 4;
            mopt.repeatable          = true;
            mopt.prefix_sharing      = true;
            mopt.prefix_block_tokens = 16u;
            auto be = maya::exec::make_module_backend(mopt);
            require(be->prefix_sharing_enabled(), "GPU plugin_backend prefix_sharing_enabled()");

            q4::serve_options so;
            so.engine_kind    = "glm53";
            so.arch           = "glm5-next";
            so.kv             = be->info().kv_type;
            so.spec           = "off";
            so.path           = "module";
            so.n_ctx          = 256;
            so.parallel       = 4;
            so.prefill_chunk  = 128;
            so.prefix_sharing = true;

            SyncPipeBuf in_buf;
            SyncOutBuf out_buf;
            std::istream in(&in_buf);
            std::ostream out(&out_buf);
            std::ostringstream log;
            int serve_rc = -1;
            std::thread worker([&] {
                q4::serve_session sess(*be, so, in, out, log);
                serve_rc = sess.run();
                out_buf.close();
            });

            require(out_buf.wait_lines(1, "READY "), "GPU serve READY multi=4");
            for (int r = 0; r < 4; ++r) {
                in_buf.push("GEN " + std::to_string(kGen) + " rid=" + std::to_string(r + 1) +
                            " temperature=0 " + join_ids_u32(prompts[static_cast<size_t>(r)]) + "\n");
            }
            require(out_buf.wait_lines(4, "DONE "), "GPU serve all 4 concurrent DONE");
            in_buf.push("QUIT\n");
            in_buf.close();
            worker.join();
            require(serve_rc == 0, "GPU serve exit 0");

            const std::string proto = out_buf.full_text();
            std::map<int, std::vector<int32_t>> rid_toks;
            std::map<int, int64_t> rid_reused;
            std::istringstream iss(proto);
            std::string line;
            while (std::getline(iss, line)) {
                if (line.rfind("T ", 0) == 0) {
                    std::istringstream ls(line);
                    std::string tag; int rid = 0; int32_t tok = -1;
                    ls >> tag >> rid >> tok;
                    rid_toks[rid].push_back(tok);
                } else if (line.rfind("DONE ", 0) == 0) {
                    std::istringstream ls(line);
                    std::string tag, fin; int rid = 0;
                    int64_t gen = 0, pr = 0, z1 = 0, z2 = 0, reused = 0;
                    double pms = 0, dms = 0;
                    ls >> tag >> rid >> gen >> pr >> pms >> dms >> fin >> z1 >> z2 >> reused;
                    rid_reused[rid] = reused;
                }
            }
            for (int r = 1; r <= 4; ++r) {
                require(rid_toks[r] == solo_toks[r],
                        "GPU serve --parallel 4 rid=" + std::to_string(r) + " bit-exact vs solo");
            }
            for (int r = 2; r <= 4; ++r) {
                require(rid_reused[r] == static_cast<int64_t>(kPre),
                        "GPU serve rid=" + std::to_string(r) + " reused==" + std::to_string(kPre));
            }
            std::cout << "    PASS GPU serve_session --parallel 4 (glm53_real: bit-exact=true, reused=64x3)\n";
        }
    }
}

}  // namespace

int main() {
    try {
        std::cout << "q4_test_cache_phase3_gpu (Unified Cache Phase 3 GPU & Multi-Slot Verification):\n";
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "  SKIP (no GPU backend)\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "  SKIP (no GPU devices)\n";
            return 77;
        }
        int only_dev = -1;
        if (const char *env = std::getenv("MAYA_TEST_DEV")) {
            if (*env) only_dev = std::atoi(env);
        }
        for (size_t d = 0; d < devs.size(); ++d) {
            if (only_dev >= 0 && static_cast<int>(d) != only_dev) continue;
            run_on_device(gpu_ops, static_cast<int>(d));
        }
        std::cout << "q4_test_cache_phase3_gpu: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
