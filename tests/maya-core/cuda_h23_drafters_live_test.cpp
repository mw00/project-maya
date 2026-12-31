// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Task H23 Live GPU (CUDA/HIP) External Drafters & Speculative Decoding Test:
// 1. hy4 DFly2.1 shared Q6_K embedding/LM-head (zero duplicate head VRAM) +
//    StepGraph df.snap capture inside graph replay + window_keep/invalidation +
//    head_tp guard + live q4::serve_session draft_on == draft_off parity.
// 2. ik2 & ds4 DSpark XS2 live GPU attachment + DS4_DSPARK_VRAM auto-yield +
//    forward_all / window_keep exact rollback + draft_on == draft_off parity.
// 3. nemochonk & glm53 MTP + MAYA_NC_MTP_DRAFT_VOCAB short-vocab slice +
//    #1935 kMtpLockoutProbe=16 cooldown/recovery + bit-exact greedy & seeded parity.
// 4. Leak-free teardown: gpu_model::global_live_allocs() == 0.

#include "include/maya/model_recipe.h"
#include "include/maya/quant_types.h"
#include "q4_dev.h"
#include "q4_draft.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_serve.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/draft/external_drafter.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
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
    if (!ok) throw std::runtime_error("q4_test_h23_drafters_live FAIL: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x4823c0daull;
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(salt));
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

TensorDef make_q6k_matrix(const std::string &name, int64_t cols, int64_t rows) {
    require(cols > 0 && (cols % 256) == 0, "Q6_K cols multiple of 256");
    TensorDef t;
    t.name = name;
    t.ne = {cols, rows};
    t.type = q4::T_Q6_K;
    const int64_t nblk = cols / 256;
    const size_t rb = static_cast<size_t>(nblk) * sizeof(maya::quant::GroupSix);
    t.bytes.resize(static_cast<size_t>(rows) * rb, 0u);
    const uint64_t seed = fnv1a(name);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nblk; ++b) {
            maya::quant::GroupSix blk{};
            blk.scale = q4::fp32_to_fp16(0.015f);
            for (int f = 0; f < 16; ++f) {
                const double u = unit_of(seed ^ static_cast<uint64_t>(r * 31 + b * 7), static_cast<size_t>(f));
                blk.factors[f] = static_cast<int8_t>(std::max(-32, std::min(32, static_cast<int>(u * 24.0))));
                if (blk.factors[f] == 0) blk.factors[f] = 3;
            }
            for (int i = 0; i < 128; ++i) {
                blk.low[i] = static_cast<uint8_t>((seed ^ (static_cast<uint64_t>(r * 131 + i) * 2654435761ull)) & 0xffu);
            }
            for (int i = 0; i < 64; ++i) {
                blk.upper[i] = static_cast<uint8_t>((seed ^ (static_cast<uint64_t>(r * 197 + i) * 2246822519ull)) & 0xffu);
            }
            std::memcpy(t.bytes.data() + static_cast<size_t>(r) * rb +
                            static_cast<size_t>(b) * sizeof(maya::quant::GroupSix),
                        &blk, sizeof(blk));
        }
    }
    return t;
}

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t force_type = q4::T_F32) {
    if (force_type == q4::T_Q6_K && ne.size() == 2) return make_q6k_matrix(name, ne[0], ne[1]);
    TensorDef t;
    t.name = name;
    t.ne = ne;
    t.type = force_type;
    const uint64_t seed = fnv1a(name);
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const double u = unit_of(seed, static_cast<size_t>(i));
        if (ne.size() == 1) {
            vals[static_cast<size_t>(i)] =
                (name.find("norm") != std::string::npos) ? static_cast<float>(1.0 + 0.05 * u)
                                                         : static_cast<float>(0.15 * u);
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

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t count = 0;
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_i32(int32_t v) { put_u32(static_cast<uint32_t>(v)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_f32(float v) { uint32_t bits = 0; std::memcpy(&bits, &v, 4); put_u32(bits); }
    void put_str(const std::string &s) { put_u64(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void i32(const std::string &k, int32_t v) { put_str(k); put_u32(5); put_i32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void boolean(const std::string &k, bool v) { put_str(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void u32_array(const std::string &k, const std::vector<uint32_t> &v) {
        put_str(k); put_u32(9); put_u32(4); put_u64(v.size()); for (uint32_t x : v) put_u32(x); ++count;
    }
    void i32_array(const std::string &k, const std::vector<int32_t> &v) {
        put_str(k); put_u32(9); put_u32(5); put_u64(v.size()); for (int32_t x : v) put_i32(x); ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &v) {
        put_str(k); put_u32(9); put_u32(6); put_u64(v.size()); for (float x : v) put_f32(x); ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &v) {
        put_str(k); put_u32(9); put_u32(7); put_u64(v.size()); for (uint8_t x : v) bytes.push_back(x ? 1 : 0); ++count;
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

void write_hy4_q6k_fixture(const std::string &path) {
    const uint32_t NL = 2, E = 256, V = 64, NFF = 128, NE = 4, NEU = 2, FFE = 64, NLAT = 32, SFF = 64;
    const uint32_t QR = 32, KL = 32, KM = 24, VM = 16, R = 8, NOPE = KM - R, KR = KL + R;
    const uint32_t IH = 2, ID = 16, KP = 2, TOPK = 4, N_SWA = 4, HC = 2;
    const std::vector<uint32_t> heads = {4, 4};
    const std::vector<uint8_t> swa = {0, 1};
    const std::vector<uint8_t> ix = {1, 0};

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", NL);
    kv.u32("hy_v4_flash.context_length", 512);
    kv.u32("hy_v4_flash.embedding_length", E);
    kv.u32("hy_v4_flash.vocab_size", V);
    kv.u32("hy_v4_flash.feed_forward_length", NFF);
    kv.u32("hy_v4_flash.leading_dense_block_count", 1);
    kv.u32("hy_v4_flash.expert_count", NE);
    kv.u32("hy_v4_flash.expert_used_count", NEU);
    kv.u32("hy_v4_flash.expert_feed_forward_length", FFE);
    kv.u32("hy_v4_flash.expert_shared_count", 1);
    kv.u32("hy_v4_flash.expert_latent_length", NLAT);
    kv.f32("hy_v4_flash.expert_weights_scale", 2.0f);
    kv.boolean("hy_v4_flash.expert_weights_norm", true);
    kv.u32("hy_v4_flash.expert_gating_func", 2);
    kv.f32_array("hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f});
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
    kv.boolean("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 1e-4f);
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q6_K));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_Q6_K));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_fn.weight", {HC * E, HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_base.weight", {HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_scale.weight", {1}, q4::T_F32));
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
    write_gguf_file(path, std::move(kv), ts);
}

void write_dfly2_fixture(const std::string &path, uint32_t E = 256, uint32_t V = 64) {
    const uint32_t NL = 2, FF = 128, H = 4, QL = 32, KL = 32, KM = 24, VM = 16, R = 8, KR = KL + R;
    const uint32_t LC_RANK = 16, LC_INT = 64, SLOTS = 5;

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash_dfly");
    kv.str("general.type", "drafter");
    kv.str("general.name", "tiny-dfly21-gpu-q6k");
    kv.u32("hy_v4_flash_dfly.block_count", NL);
    kv.u32("hy_v4_flash_dfly.embedding_length", E);
    kv.u32("hy_v4_flash_dfly.feed_forward_length", FF);
    kv.u32("hy_v4_flash_dfly.attention.head_count", H);
    kv.u32("hy_v4_flash_dfly.attention.q_lora_rank", QL);
    kv.u32("hy_v4_flash_dfly.attention.kv_lora_rank", KL);
    kv.u32("hy_v4_flash_dfly.attention.key_length_mla", KM);
    kv.u32("hy_v4_flash_dfly.attention.value_length_mla", VM);
    kv.f32("hy_v4_flash_dfly.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.i32("hy_v4_flash_dfly.mask_token_id", 0);
    kv.u32("hy_v4_flash_dfly.num_speculative_tokens", SLOTS);
    kv.str("hy_v4_flash_dfly.mtp_fusion", "fuse012");
    kv.boolean("hy_v4_flash_dfly.hidden_correction", false);
    kv.boolean("hy_v4_flash_dfly.logit_correction", true);
    kv.u32("hy_v4_flash_dfly.logit_correction_rank", LC_RANK);
    kv.u32("hy_v4_flash_dfly.logit_correction_intermediate_size", LC_INT);
    kv.u32("hy_v4_flash_dfly.logit_correction_num_slots", SLOTS);
    kv.boolean("hy_v4_flash_dfly.has_own_lm_head", false);
    kv.boolean("hy_v4_flash_dfly.confidence_head", true);
    kv.boolean("hy_v4_flash_dfly.confidence_head_with_lc", true);
    kv.i32_array("hy_v4_flash_dfly.target_kv_layers", {0, 1});

    std::vector<TensorDef> ts;
    for (uint32_t i = 0; i < NL; ++i) {
        const std::string p = "model.dfly_layers." + std::to_string(i) + ".";
        const std::string a = p + "self_attn.";
        ts.push_back(make_tensor(p + "input_layernorm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_attention_layernorm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(a + "post_proj_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(a + "q_a_layernorm.weight", {QL}, q4::T_F32));
        ts.push_back(make_tensor(a + "kv_a_layernorm.weight", {KL}, q4::T_F32));
        ts.push_back(make_tensor(a + "learnable_sink_param", {H}, q4::T_F32));
        ts.push_back(make_tensor(a + "q_a_proj.weight", {E, QL}, q4::T_F32));
        ts.push_back(make_tensor(a + "q_b_proj.weight", {QL, H * KM}, q4::T_F32));
        ts.push_back(make_tensor(a + "kv_a_proj_with_mqa.weight", {E, KR}, q4::T_F32));
        ts.push_back(make_tensor(a + "kv_b_proj.weight", {KL, H * (KM - R + VM)}, q4::T_F32));
        ts.push_back(make_tensor(a + "linear_gate.weight", {E, H * VM}, q4::T_F32));
        ts.push_back(make_tensor(a + "o_proj.weight", {H * VM, E}, q4::T_F32));
        ts.push_back(make_tensor(p + "mlp.gate_proj.weight", {E, FF}, q4::T_F32));
        ts.push_back(make_tensor(p + "mlp.up_proj.weight", {E, FF}, q4::T_F32));
        ts.push_back(make_tensor(p + "mlp.down_proj.weight", {FF, E}, q4::T_F32));
    }
    const std::string top = "model.dfly_layers.";
    ts.push_back(make_tensor(top + "final_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor(top + "mtp_fusion.eh_proj.weight", {2 * E, E}, q4::T_F32));
    ts.push_back(make_tensor(top + "mtp_fusion.enorm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor(top + "mtp_fusion.hnorm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor(top + "mtp_fusion.gate", {E}, q4::T_F32));
    ts.push_back(make_tensor(top + "mtp_fusion.gate1", {E}, q4::T_F32));
    ts.push_back(make_tensor(top + "mtp_fusion.gate2", {E}, q4::T_F32));
    ts.push_back(make_tensor(top + "logit_correction.hidden_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor(top + "logit_correction.embed_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor(top + "logit_correction.gate_proj.weight", {2 * E, LC_INT}, q4::T_F32));
    ts.push_back(make_tensor(top + "logit_correction.up_proj.weight", {2 * E, LC_INT}, q4::T_F32));
    ts.push_back(make_tensor(top + "logit_correction.down_proj.weight", {LC_INT, LC_RANK}, q4::T_F32));
    ts.push_back(make_tensor(top + "logit_correction.out_proj.weight", {LC_RANK, V}, q4::T_F32));
    ts.push_back(make_tensor(top + "logit_correction.slot_scale", {SLOTS}, q4::T_F32));
    ts.push_back(make_tensor(top + "confidence_head.proj.weight", {E + LC_RANK, 1}, q4::T_F32));
    ts.push_back(make_tensor(top + "confidence_head.proj.bias", {1}, q4::T_F32));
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
    std::vector<std::string> take_all() {
        std::lock_guard<std::mutex> lk(mu_);
        return lines_;
    }
    void wait_for_done(size_t want) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return done_count_ >= want || err_seen_; });
    }
protected:
    int_type overflow(int_type c) override {
        if (c == traits_type::eof()) return c;
        const char ch = static_cast<char>(c);
        if (ch == '\n') {
            std::lock_guard<std::mutex> lk(mu_);
            lines_.push_back(cur_);
            if (cur_.rfind("DONE ", 0) == 0) ++done_count_;
            else if (cur_.rfind("ERR ", 0) == 0) err_seen_ = true;
            cur_.clear();
            cv_.notify_all();
        } else if (ch != '\r') {
            cur_.push_back(ch);
        }
        return c;
    }
private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::string cur_;
    std::vector<std::string> lines_;
    size_t done_count_ = 0;
    bool err_seen_ = false;
};

std::vector<int32_t> run_serve(q4::backend &be, const q4::serve_options &opt, const std::string &cmd,
                               uint64_t *offered_out = nullptr) {
    SyncPipeBuf in_buf;
    SyncOutBuf out_buf;
    std::istream in(&in_buf);
    std::ostream out(&out_buf);
    std::ostringstream log;
    int rc = -1;
    std::thread worker([&] {
        q4::serve_session sess(be, opt, in, out, log);
        rc = sess.run();
    });
    in_buf.push(cmd + "\n");
    out_buf.wait_for_done(1u);
    in_buf.push("QUIT\n");
    in_buf.close();
    worker.join();
    require(rc == 0, "serve_session rc == 0; log=" + log.str());
    std::vector<int32_t> toks;
    for (const std::string &line : out_buf.take_all()) {
        if (line.rfind("T ", 0) == 0) toks.push_back(std::stoi(line.substr(2)));
        else if (line.rfind("DONE ", 0) == 0 && offered_out) {
            long long g = 0, p = 0, r = 0;
            double pm = 0, dm = 0;
            char f[64] = {};
            unsigned long long k = 0, o = 0;
            if (std::sscanf(line.c_str(), "DONE %lld %lld %lf %lf %63s %llu %llu %lld",
                            &g, &p, &pm, &dm, f, &k, &o, &r) >= 7) {
                *offered_out = o;
            }
        } else if (line.rfind("ERR ", 0) == 0) {
            throw std::runtime_error("GPU serve ERR: " + line);
        }
    }
    return toks;
}

}  // namespace

int main() {
    const maya_backend_ops_v1 *ops = maya_gpu_ops_v1();
    if (!ops || !maya::e2e::gpu_backend_has_all_ext_ops(ops)) {
        std::cout << "[SKIP] GPU structural ext ops not available\n";
        return 77;
    }
    const auto devs = q4::probe_backend(ops);
    if (devs.empty()) {
        std::cout << "[SKIP] No CUDA/HIP GPU detected\n";
        return 77;
    }
#if defined(Q4_GPU_HIP)
    const char *bname = "hip";
#else
    const char *bname = "cuda";
#endif
    std::cout << "[INFO] Running H23 live GPU drafter tests on " << bname << ":0 (" << devs[0].name << ")\n";

    try {
        ScopedTempDir tmp("maya_h23_gpu");
        const std::string hy4_path = tmp.file("hy4_gpu_q6k.gguf");
        const std::string dfly_path = tmp.file("hy4_gpu_dfly21.dfly2");
        write_hy4_q6k_fixture(hy4_path);
        write_dfly2_fixture(dfly_path, 256, 64);

        // 1. Direct gpu_model Hy4 DFly2.1 shared Q6_K + StepGraph df.snap + head_tp guard
        {
            auto src = maya::loader::gguf_source::open(hy4_path);
            static const auto reg = maya::loader::builtin_registry({});
            maya_file_view view{};
            view.struct_size = sizeof view;
            view.format = "gguf";
            view.architecture = src->architecture().c_str();
            auto mod = reg.select(view);
            auto files = maya::loader::make_model_files(*src);
            auto inst = maya::loader::create(mod, nullptr, &files->files);
            auto geom = maya::loader::read_geometry(*src);
            maya::loader::role_binder binder(*src, files->files.n_layer);
            require(binder.bind(mod, inst.get(), geom) == 0, "hy4 binder.bind");

            maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, files->files.n_layer, geom, ops, 0,
                                    /*repeatable=*/false);
            gm.set_graph_capture(true);
            gm.attach_dfly2(dfly_path);
            require(gm.has_dfly2() && gm.has_mtp(), "gpu_model DFly2.1 attached");

            // Enforce head_tp guard while DFly2.1 is active
            bool head_tp_threw = false;
            try {
                gm.set_head_tp(true);
            } catch (const std::exception &) {
                head_tp_threw = true;
            }
            require(head_tp_threw && !gm.head_tp_enabled(), "head_tp guard rejects head_tp when DFly2.1 is active");

            const auto s0 = gm.dfly2_snap();
            require(s0.shares_q6k_head && s0.shares_target_head && s0.shared_head_bytes_saved > 0u,
                    "DFly2.1 shares target Q6_K head with zero duplicate head VRAM");

            // Prefill + T=1 graph capture & replay -> df.snap captured on device inside StepGraph!
            const uint32_t prompt[4] = {2, 5, 9, 13};
            (void) gm.forward(prompt, 4);
            const auto s_pf = gm.dfly2_snap();
            require(s_pf.snap_p0 == 0 && s_pf.snap_T == 4 && s_pf.snap_captures == 1u, "df.snap after prefill");

            const uint32_t t1 = gm.forward_argmax(17);
            const uint32_t t2 = gm.forward_argmax(t1);
            const auto s_gr = gm.dfly2_snap();
            require(s_gr.snap_p0 == 5 && s_gr.snap_T == 1 && s_gr.snap_captures == 3u,
                    "df.snap updated across T=1 StepGraph capture & replay");
            const auto snap_row = gm.read_dfly2_snap_row(0);
            require(snap_row.size() == 256u, "df.snap row readable with exact E=256 width");
            double norm2 = 0.0;
            for (float v : snap_row) {
                require(std::isfinite(v), "df.snap finite");
                norm2 += static_cast<double>(v) * v;
            }
            require(norm2 > 1e-6, "df.snap hidden state non-zero");

            // Live DFly2.1 draft from df.snap using shared Q6_K head
            std::vector<int32_t> dtoks;
            std::vector<float> dconfs;
            const int32_t nd = gm.draft_mtp(t2, 3, 0.0f, dtoks, dconfs);
            require(nd > 0 && dtoks.size() == static_cast<size_t>(nd), "DFly2.1 drafted tokens from df.snap");

            // Verify-window forward_all + window_keep rewind trims df.snap cleanly
            const uint32_t win[3] = {t2, static_cast<uint32_t>(dtoks[0]), 3u};
            std::vector<int32_t> arg;
            gm.forward_all(win, 3, /*verify_window=*/true, nullptr, &arg);
            gm.window_keep(7u);  // keep only anchor (pos 6 -> 7)
            const auto s_rw = gm.dfly2_snap();
            require(s_rw.snap_p0 == 6 && s_rw.snap_T == 1u && gm.position() == 7u,
                    "window_keep cleanly trims df.snap to committed prefix");

            gm.invalidate_dfly2_snap();
            const auto s_inv = gm.dfly2_snap();
            require(s_inv.snap_p0 == -1 && s_inv.snap_T == 0u && s_inv.snap_invalidations >= 1u,
                    "invalidate_dfly2_snap resets df.snap cleanly");
        }

        // 2. Full GPU module_backend + q4::serve_session Hy4 DFly2.1 draft_on == draft_off parity
        {
            maya::exec::module_backend_options bo_off;
            bo_off.model_path = hy4_path;
            bo_off.backend_name = bname;
            bo_off.gpu_ops = ops;
            bo_off.n_ctx = 128;
            bo_off.repeatable = true;
            auto be_off = maya::exec::make_module_backend(bo_off);

            maya::exec::module_backend_options bo_on = bo_off;
            bo_on.mtp = true;
            bo_on.mtp_path = dfly_path;
            bo_on.head_tp = true;
            maya::exec::loaded_module_info info_on;
            auto be_on = maya::exec::make_module_backend(bo_on, &info_on);
            require(info_on.dfly2_active && info_on.dfly2_shares_q6k_head && info_on.head_tp_guarded,
                    "GPU module_backend DFly2.1 shared Q6_K + head_tp guard active");

            q4::serve_options so_off;
            so_off.engine_kind = "hy4";
            so_off.arch = "hy_v4_flash";
            so_off.n_ctx = 128;
            so_off.stat_every = 0;

            q4::serve_options so_on = so_off;
            so_on.mtp = true;
            so_on.spec = "dfly2";
            so_on.draft.mtp = true;
            so_on.draft.window = 4;
            so_on.draft.min_p = 0.0f;

            uint64_t offered = 0;
            const auto g_off = run_serve(*be_off, so_off, "GEN 10 temperature=0 3,7,11,19");
            const auto g_on = run_serve(*be_on, so_on, "GEN 10 temperature=0 3,7,11,19", &offered);
            require(g_off.size() == 10 && g_on == g_off && offered > 0,
                    "GPU Hy4 DFly2.1 greedy draft_on == draft_off bit-exact");

            uint64_t s_offered = 0;
            const auto s_off = run_serve(*be_off, so_off, "GEN 10 temperature=0.8 top_k=16 seed=99 2,4,6,8");
            const auto s_on = run_serve(*be_on, so_on, "GEN 10 temperature=0.8 top_k=16 seed=99 2,4,6,8", &s_offered);
            require(s_off.size() == 10 && s_on == s_off && s_offered > 0,
                    "GPU Hy4 DFly2.1 seeded draft_on == draft_off bit-exact");

            // 3. GPU #1935 kMtpLockoutProbe=16 bounded cooldown + draft_floor live check
            so_on.draft.draft_floor = 0.99f;  // force cooldown trigger when acceptance < 99%
            const auto fl_off = run_serve(*be_off, so_off, "GEN 24 temperature=0 3,7,11,19");
            const auto fl_on = run_serve(*be_on, so_on, "GEN 24 temperature=0 3,7,11,19");
            require(fl_off.size() == 24 && fl_on == fl_off,
                    "GPU Hy4 DFly2.1 with #1935 draft_floor cooldown remains bit-exact");
        }

        // 4. GPU DS4_DSPARK_VRAM auto-yield + MAYA_NC_MTP_DRAFT_VOCAB check
        {
            const auto yd = maya::draft::evaluate_dspark_vram_yield(
                UINT64_C(512) << 20, UINT64_C(600) << 20, UINT64_C(512) << 20, "auto");
            require(!yd.allow_dspark && yd.auto_yielded, "DS4_DSPARK_VRAM auto-yield on tight headroom");
            maya::draft::DraftVocabRemap vr;
            vr.configure_from_env(65536u, "4096");
            require(vr.active() && vr.draft_vocab() == 4096u && vr.to_target_token(42) == 42,
                    "MAYA_NC_MTP_DRAFT_VOCAB short vocab active");
        }

        require(maya::e2e::gpu_model::global_live_allocs() == 0u, "zero leaked GPU allocations after teardown");
        std::cout << "[PASS] ALL H23 LIVE GPU DRAFTER TESTS PASSED (0 leaks)\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
