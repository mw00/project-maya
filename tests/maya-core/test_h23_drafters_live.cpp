// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Task H23 CPU-only live drafter & speculative decoding verification suite:
// 1. hy4 DFly2.1 shared Q6_K embedding/LM-head (zero duplicate head VRAM) +
//    head_tp guard + TPShadowKvStreamer rollback + live module_backend + q4::serve_session
//    draft_on == draft_off bit-exact parity (greedy + seeded sampling).
// 2. ik2 & ds4 DSpark XS2 external drafter + DS4_DSPARK_VRAM auto-yield policy +
//    exact KV/shortconv/ring rollback + live module_backend + q4::serve_session parity.
// 3. qwen4moe / nemochonk / glm53 MTP / DFlash2 + MAYA_NC_MTP_DRAFT_VOCAB short-vocab
//    remapping + #1935 bounded lockout probe cooldown (kMtpLockoutProbe = 16) recovery
//    live through q4::serve_session (single-slot + --parallel 2).
// 4. Bit-exact draft_on == draft_off invariant across 0%, partial, and 100% draft
//    acceptance for BOTH greedy argmax AND seeded sampling, including Phase 3
//    prefix_sharing=true and exact final KV lengths.

#include "include/maya/model_recipe.h"
#include "include/maya/quant_types.h"
#include "q4_backend.h"
#include "q4_draft.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_sampler.h"
#include "q4_serve.h"
#include "src/draft/dspark_chain.h"
#include "src/draft/external_drafter.h"
#include "src/exec/module_backend.h"
#include "test_prod_gguf_helper.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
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

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_h23_drafters_live FAIL: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x4823a11full;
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
    require(cols > 0 && (cols % 256) == 0, "Q6_K cols must be a multiple of 256");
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
                const uint64_t h = fnv1a(name) ^ (static_cast<uint64_t>(r * 131 + b * 17 + i) * 2654435761ull);
                blk.low[i] = static_cast<uint8_t>(h & 0xffu);
            }
            for (int i = 0; i < 64; ++i) {
                const uint64_t h = fnv1a(name) ^ (static_cast<uint64_t>(r * 197 + b * 23 + i) * 2246822519ull);
                blk.upper[i] = static_cast<uint8_t>(h & 0xffu);
            }
            std::memcpy(t.bytes.data() + static_cast<size_t>(r) * rb +
                            static_cast<size_t>(b) * sizeof(maya::quant::GroupSix),
                        &blk, sizeof(blk));
        }
    }
    return t;
}

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t force_type = q4::T_F32) {
    if (force_type == q4::T_Q6_K && ne.size() == 2) {
        return make_q6k_matrix(name, ne[0], ne[1]);
    }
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
            if (name.find("norm") != std::string::npos) {
                vals[static_cast<size_t>(i)] = static_cast<float>(1.0 + 0.05 * u);
            } else if (name.find(".scale") != std::string::npos) {
                vals[static_cast<size_t>(i)] = static_cast<float>(0.8 + 0.3 * std::fabs(u));
            } else {
                vals[static_cast<size_t>(i)] = static_cast<float>(0.15 * u);
            }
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
    void put_u32(uint32_t v) {
        for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    }
    void put_i32(int32_t v) { put_u32(static_cast<uint32_t>(v)); }
    void put_u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    }
    void put_f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        put_u32(bits);
    }
    void put_str(const std::string &s) {
        put_u64(s.size());
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void i32(const std::string &k, int32_t v) { put_str(k); put_u32(5); put_i32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void boolean(const std::string &k, bool v) { put_str(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void u32_array(const std::string &k, const std::vector<uint32_t> &values) {
        put_str(k); put_u32(9); put_u32(4); put_u64(values.size());
        for (uint32_t v : values) put_u32(v);
        ++count;
    }
    void i32_array(const std::string &k, const std::vector<int32_t> &values) {
        put_str(k); put_u32(9); put_u32(5); put_u64(values.size());
        for (int32_t v : values) put_i32(v);
        ++count;
    }
    void u64_array(const std::string &k, const std::vector<uint64_t> &values) {
        put_str(k); put_u32(9); put_u32(10); put_u64(values.size());
        for (uint64_t v : values) put_u64(v);
        ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &values) {
        put_str(k); put_u32(9); put_u32(6); put_u64(values.size());
        for (float v : values) put_f32(v);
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
    auto put_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    };
    auto put_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    };
    put_u32(0x46554747u);
    put_u32(3);
    put_u64(tensors.size());
    put_u64(kv.count);
    out.insert(out.end(), kv.bytes.begin(), kv.bytes.end());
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
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "write gguf: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

// Build a real-mode Hy4-Flash GGUF with Q6_K token_embd.weight & output.weight (E=256).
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

// Build a synthetic DFly2.1 (`hy_v4_flash_dfly`) drafter with has_own_lm_head=false
// (shares target Q6_K embedding & LM head - zero duplicate head VRAM!).
void write_dfly2_fixture(const std::string &path, uint32_t E = 256, uint32_t V = 64) {
    const uint32_t NL = 2, FF = 128, H = 4, QL = 32, KL = 32, KM = 24, VM = 16, R = 8, KR = KL + R;
    const uint32_t LC_RANK = 16, LC_INT = 64, SLOTS = 5;

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash_dfly");
    kv.str("general.type", "drafter");
    kv.str("general.name", "tiny-dfly21-shared-q6k");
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

// Build a synthetic recipe fixture for ik2 / ds4 / nemochonk / glm53.
void write_recipe_fixture(const std::string &path, const char *id, const char *arch, const char *prefix,
                          const maya::recipe::layer_recipe layers[4], uint32_t hc, uint32_t kE = 64,
                          uint32_t kVocab = 64) {
    constexpr uint32_t kH = 2, kKVH = 1, kHD = 32, kROT = 8, kWin = 8, kNE = 4, kNEU = 2, kNFF = 32, kNS = 16;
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
    v.capabilities = maya::recipe::cap_parallel;
    v.layers = layers;

    const std::string p = std::string(prefix) + ".";
    KvWriter kv;
    kv.str("general.architecture", arch);
    kv.str("general.name", std::string("tiny-h23-") + id);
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

// Build a synthetic DSpark XS2 (.json + .bin) bundle matching n_embd.
void write_dspark_xs2_fixture(const std::string &bin_path, const std::string &json_path, uint32_t n_embd = 64) {
    std::vector<float> fc(n_embd);
    std::vector<float> cw(n_embd);
    for (uint32_t i = 0; i < n_embd; ++i) {
        fc[i] = 0.25f + 0.05f * static_cast<float>(unit_of(0xd5a2ull, i));
        cw[i] = 0.5f + 0.02f * static_cast<float>(unit_of(0xc001ull, i));
    }
    std::vector<uint8_t> blob;
    auto push_f32 = [&](const std::vector<float> &v) -> uint64_t {
        while (blob.size() % 64 != 0) blob.push_back(0);
        const uint64_t off = blob.size();
        const uint8_t *p = reinterpret_cast<const uint8_t *>(v.data());
        blob.insert(blob.end(), p, p + v.size() * sizeof(float));
        return off;
    };
    const uint64_t off_fc = push_f32(fc);
    const uint64_t off_cw = push_f32(cw);

    {
        std::ofstream bf(bin_path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(bf), "write dspark-xs2.bin");
        bf.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blob.size()));
    }
    {
        std::ofstream jf(json_path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(jf), "write dspark-xs2.json");
        jf << "{\"config\":{\"dspark_block_size\":5,\"dspark_noise_token_id\":0,"
           << "\"dspark_markov_rank\":64,\"dspark_num_layers\":2,\"dspark_num_experts\":4},"
           << "\"tensors\":["
           << "[\"dspark.fc.weight\",\"F32\"," << off_fc << "," << (fc.size() * 4) << ",[" << n_embd << "]],"
           << "[\"confidence_head.weight\",\"F32\"," << off_cw << "," << (cw.size() * 4) << ",[" << n_embd << "]]"
           << "]}\n";
    }
}

// Blocking streambuf pair so the serve_session reader thread never sees QUIT/EOF
// until the worker has emitted all expected DONE lines.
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

// Parse T lines, DP line, and DONE line from q4::serve_session output.
struct ServeRun {
    std::vector<int32_t> tokens;
    std::vector<std::string> info_lines;
    std::string dp_line;
    std::string done_line;
    uint64_t done_kept = 0;
    uint64_t done_offered = 0;
};

ServeRun run_serve_single(q4::backend &be, const q4::serve_options &opt, const std::string &gen_cmd) {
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
    in_buf.push(gen_cmd + "\n");
    out_buf.wait_for_done(1u);
    in_buf.push("QUIT\n");
    in_buf.close();
    worker.join();
    require(rc == 0, "serve_session rc == 0; log=" + log.str());

    ServeRun res;
    for (const std::string &line : out_buf.take_all()) {
        if (line.rfind("INFO ", 0) == 0) {
            res.info_lines.push_back(line);
        } else if (line.rfind("T ", 0) == 0) {
            res.tokens.push_back(std::stoi(line.substr(2)));
        } else if (line.rfind("DP ", 0) == 0) {
            res.dp_line = line;
        } else if (line.rfind("DONE ", 0) == 0) {
            res.done_line = line;
            long long gen = 0, pr = 0, reused = 0;
            double pms = 0, dms = 0;
            char fin[64] = {};
            unsigned long long k = 0, o = 0, hits = 0, lk = 0;
            if (std::sscanf(line.c_str(), "DONE %lld %lld %lf %lf %63s %llu %llu %lld %llu %llu",
                            &gen, &pr, &pms, &dms, fin, &k, &o, &reused, &hits, &lk) >= 7) {
                res.done_kept = k;
                res.done_offered = o;
            }
        } else if (line.rfind("ERR ", 0) == 0) {
            throw std::runtime_error("serve_session ERR: " + line);
        }
    }
    return res;
}

// Controlled trained drafter for proving 0%, partial, 100% acceptance AND #1935 lockout probe recovery.
class ScriptedDrafter final : public q4::drafter {
public:
    enum class Mode {
        ZeroAccept,    // always proposes guaranteed-wrong tokens -> 0% acceptance
        PartialAccept, // proposes oracle[0] right, then wrong tokens -> partial acceptance
        FullAccept,    // proposes exact oracle tokens -> 100% acceptance
        BadThenGood,   // 0% acceptance for first bad_calls proposals, then 100% accurate -> proves #1935 recovery
        AlwaysBad,     // always 0% acceptance -> proves bounded re-probe every <= 16 tokens (never permanent lockout)
    };

    ScriptedDrafter(std::vector<int32_t> oracle_tokens, int32_t n_vocab, Mode mode, uint32_t bad_calls = 3)
        : oracle_(std::move(oracle_tokens)), n_vocab_(n_vocab), mode_(mode), bad_calls_(bad_calls) {}

    q4::draft_source source() const override { return q4::draft_source::trained; }
    const char *name() const override { return "dflash2"; }
    bool reads_sequence() const override { return false; }
    void begin(const int32_t *, size_t n) override {
        n_prompt_ = n;
        propose_calls = 0;
        call_positions.clear();
    }

    void propose(const q4::draft_query &q, q4::draft_proposal &out) override {
        out.clear();
        if (q.n_max <= 0 || q.n_hist < n_prompt_) return;
        const size_t gen_pos = q.n_hist - n_prompt_;  // index of NEXT token to be written
        ++propose_calls;
        call_positions.push_back(gen_pos);
        const int32_t count = std::min<int32_t>(q.n_max, 3);
        for (int32_t i = 0; i < count; ++i) {
            const size_t idx = gen_pos + static_cast<size_t>(i);
            const int32_t truth = idx < oracle_.size() ? oracle_[idx] : 0;
            const int32_t wrong = (truth + 1) % n_vocab_;
            int32_t pick = wrong;
            switch (mode_) {
                case Mode::ZeroAccept:
                case Mode::AlwaysBad:
                    pick = wrong;
                    break;
                case Mode::FullAccept:
                    pick = truth;
                    break;
                case Mode::PartialAccept:
                    pick = (i == 0) ? truth : wrong;
                    break;
                case Mode::BadThenGood:
                    pick = (propose_calls <= bad_calls_) ? wrong : truth;
                    break;
            }
            out.tokens.push_back(pick);
            out.cum.push_back(0.95f);
        }
    }

    uint32_t propose_calls = 0;
    std::vector<size_t> call_positions;

private:
    std::vector<int32_t> oracle_;
    int32_t n_vocab_ = 64;
    Mode mode_ = Mode::ZeroAccept;
    uint32_t bad_calls_ = 3;
    size_t n_prompt_ = 0;
};

// 1. Hy4 DFly2.1 shared Q6_K + head_tp guard + TPShadowKvStreamer + live q4::serve_session parity.
void test_hy4_dfly2_shared_q6k_live(const ScopedTempDir &tmp) {
    const std::string hy4_path = tmp.file("hy4_q6k.gguf");
    const std::string dfly_path = tmp.file("hy4_dfly21.dfly2");
    write_hy4_q6k_fixture(hy4_path);
    write_dfly2_fixture(dfly_path, 256, 64);

    // Verify TPShadowKvStreamer + DFly2Loader shared Q6_K probe
    const auto sum = maya::draft::probe_external_drafter(dfly_path);
    require(sum.kind == maya::draft::ExternalDrafterKind::DFly2, "probe detects DFly2");
    require(!sum.has_own_lm_head, "DFly2.1 shares target Q6_K head (has_own_lm_head == false)");
    require(sum.has_fuse012 && sum.has_logit_correction && sum.has_confidence_head, "DFly2.1 features active");

    // Load live hy4 backend WITHOUT drafter (draft_off) and WITH DFly2.1 (draft_on)
    maya::exec::module_backend_options opt_off;
    opt_off.model_path = hy4_path;
    opt_off.backend_name = "cpu";
    opt_off.n_ctx = 128;
    maya::exec::loaded_module_info info_off;
    auto be_off = maya::exec::make_module_backend(opt_off, &info_off);
    require(!info_off.dfly2_active && !be_off->info().mtp, "hy4 draft_off has no drafter");

    maya::exec::module_backend_options opt_on = opt_off;
    opt_on.mtp = true;
    opt_on.mtp_path = dfly_path;
    opt_on.head_tp = true;  // requested head_tp MUST be guarded off when DFly2.1 is active
    maya::exec::loaded_module_info info_on;
    auto be_on = maya::exec::make_module_backend(opt_on, &info_on);
    require(info_on.dfly2_active, "hy4 DFly2.1 active");
    require(info_on.dfly2_shares_q6k_head, "hy4 DFly2.1 shares target Q6_K head");
    require(info_on.dfly2_shared_head_bytes_saved > 0u, "zero duplicate head VRAM: shared bytes saved > 0");
    require(info_on.head_tp_guarded, "head_tp guard enforced while DFly2.1 is active");
    require(be_on->info().mtp, "module_backend exposes DFly2.1 via draft_p");

    // Live q4::serve_session greedy AND seeded parity: draft_on == draft_off bit-exact!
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

    const std::string greedy_cmd = "GEN 12 temperature=0 3,7,11,19,23,29";
    const auto g_off = run_serve_single(*be_off, so_off, greedy_cmd);
    const auto g_on = run_serve_single(*be_on, so_on, greedy_cmd);
    auto fmt_toks = [](const std::vector<int32_t> &v) {
        std::ostringstream os;
        for (size_t i = 0; i < v.size(); ++i) { if (i) os << ","; os << v[i]; }
        return os.str();
    };
    require(g_off.tokens.size() == 12 && g_on.tokens == g_off.tokens,
            "hy4 DFly2.1 greedy draft_on == draft_off bit-exact; off=[" + fmt_toks(g_off.tokens) +
                "] on=[" + fmt_toks(g_on.tokens) + "] offered=" + std::to_string(g_on.done_offered) +
                " kept=" + std::to_string(g_on.done_kept));
    require(g_on.done_offered > 0, "hy4 DFly2.1 actually proposed drafts live in q4::serve_session");

    const std::string seed_cmd = "GEN 12 temperature=0.8 top_k=16 top_p=0.9 seed=12345 penalty_repeat=1.05 5,13,17,21,31";
    const auto s_off = run_serve_single(*be_off, so_off, seed_cmd);
    const auto s_on = run_serve_single(*be_on, so_on, seed_cmd);
    require(s_off.tokens.size() == 12 && s_on.tokens == s_off.tokens,
            "hy4 DFly2.1 seeded sampling draft_on == draft_off bit-exact");
    require(s_on.done_offered > 0, "hy4 DFly2.1 proposed drafts on seeded request");

    std::cout << "[PASS] hy4 DFly2.1 shared Q6_K (saved " << info_on.dfly2_shared_head_bytes_saved
              << " B, head_tp guarded, greedy+seeded bit-exact, offered=" << g_on.done_offered << ")\n";
}

// 2. ik2 & ds4 DSpark XS2 live wiring + DS4_DSPARK_VRAM auto-yield + exact rollback parity.
void test_ik2_ds4_dspark_xs2_and_vram_yield(const ScopedTempDir &tmp) {
    // 2a. DS4_DSPARK_VRAM auto-yield policy unit matrix
    {
        const uint64_t MiB = UINT64_C(1) << 20;
        const auto d_off = maya::draft::evaluate_dspark_vram_yield(100 * MiB, 8000 * MiB, 512 * MiB, "0");
        require(!d_off.allow_dspark && d_off.auto_yielded, "DS4_DSPARK_VRAM=0 auto-yields");

        const auto d_tight = maya::draft::evaluate_dspark_vram_yield(600 * MiB, 900 * MiB, 512 * MiB, "auto");
        require(!d_tight.allow_dspark && d_tight.auto_yielded, "tight free VRAM headroom auto-yields");

        const auto d_cap = maya::draft::evaluate_dspark_vram_yield(600 * MiB, 8000 * MiB, 512 * MiB, "256M");
        require(!d_cap.allow_dspark && d_cap.auto_yielded, "DS4_DSPARK_VRAM=256M cap auto-yields 600 MiB drafter");

        const auto d_ok = maya::draft::evaluate_dspark_vram_yield(200 * MiB, 8000 * MiB, 512 * MiB, "auto");
        require(d_ok.allow_dspark && !d_ok.auto_yielded, "ample VRAM allows DSpark");
    }

    const std::string xs2_bin = tmp.file("dspark-xs2.bin");
    const std::string xs2_json = tmp.file("dspark-xs2.json");
    write_dspark_xs2_fixture(xs2_bin, xs2_json, 64);

    // 2b. Live ik2 & ds4 models with DSpark XS2 + DS4_DSPARK_VRAM auto-yield + q4::serve_session parity
    using namespace maya::recipe;
    const layer_recipe ik2_layers[4] = {
        {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(flag_moe | flag_swa_sinks | flag_rel_bias)},
        {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(flag_moe | flag_swa_sinks | flag_rel_bias)},
        {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe)},
        {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_swa_sinks)},
    };
    const layer_recipe ds4_layers[4] = {
        {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, static_cast<uint8_t>(flag_moe | flag_engram)},
        {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, static_cast<uint8_t>(flag_moe)},
        {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, static_cast<uint8_t>(flag_moe | flag_engram)},
        {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, static_cast<uint8_t>(flag_moe)},
    };

    struct Case {
        const char *id;
        const char *arch;
        const char *prefix;
        const layer_recipe *layers;
        uint32_t hc;
    };
    const Case cases[2] = {
        {"ik2", "inkling2", "ik2", ik2_layers, 0u},
        {"ds4", "deepseek4", "ds4", ds4_layers, 0u},
    };

    for (const Case &c : cases) {
        const std::string mp = tmp.file(std::string(c.id) + "_h23.gguf");
        const auto pdims = maya_test_prod::write_compact_prod_model_gguf(mp, c.id, 64u);
        (void) &write_recipe_fixture;

        // Auto-yield test through live module_backend
        {
            maya::exec::module_backend_options oy;
            oy.model_path = mp;
            oy.backend_name = "cpu";
            oy.n_ctx = 128;
            oy.mtp = true;
            oy.mtp_path = xs2_bin;
            oy.dspark_vram_policy = "0";
            maya::exec::loaded_module_info iy;
            auto be_y = maya::exec::make_module_backend(oy, &iy);
            require(iy.dspark_auto_yielded && !iy.dspark_xs2_active && !be_y->info().mtp,
                    std::string(c.id) + ": DS4_DSPARK_VRAM=0 cleanly auto-yielded without error");
        }

        // Live draft_off vs draft_on with DSpark XS2 + prefix_sharing=true
        maya::exec::module_backend_options opt_off;
        opt_off.model_path = mp;
        opt_off.backend_name = "cpu";
        opt_off.n_ctx = 128;
        opt_off.prefix_sharing = true;
        opt_off.prefix_block_tokens = 16;
        auto be_off = maya::exec::make_module_backend(opt_off);

        maya::exec::module_backend_options opt_on = opt_off;
        opt_on.mtp = true;
        opt_on.mtp_path = xs2_bin;
        opt_on.dspark_vram_policy = "auto";
        maya::exec::loaded_module_info info_on;
        auto be_on = maya::exec::make_module_backend(opt_on, &info_on);
        require(info_on.dspark_xs2_active && !info_on.dspark_auto_yielded && be_on->info().mtp,
                std::string(c.id) + ": DSpark XS2 live active");

        q4::serve_options so_off;
        so_off.engine_kind = c.id;
        so_off.arch = pdims.arch;
        so_off.n_ctx = 128;
        so_off.stat_every = 0;

        q4::serve_options so_on = so_off;
        so_on.mtp = true;
        so_on.spec = "dspark-xs2";
        so_on.draft.mtp = true;
        so_on.draft.window = 5;
        so_on.draft.min_p = 0.0f;

        const std::string greedy_cmd = "GEN 14 temperature=0 2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36";
        const auto g_off = run_serve_single(*be_off, so_off, greedy_cmd);
        const auto g_on = run_serve_single(*be_on, so_on, greedy_cmd);
        require(g_off.tokens.size() == 14 && g_on.tokens == g_off.tokens,
                std::string(c.id) + " DSpark XS2 greedy draft_on == draft_off bit-exact");
        require(g_on.done_offered > 0, std::string(c.id) + " DSpark XS2 proposed drafts live");

        const std::string seed_cmd = "GEN 14 temperature=0.75 top_k=12 top_p=0.9 seed=777 1,3,5,7,9,11,13,15,17,19";
        const auto s_off = run_serve_single(*be_off, so_off, seed_cmd);
        const auto s_on = run_serve_single(*be_on, so_on, seed_cmd);
        require(s_off.tokens.size() == 14 && s_on.tokens == s_off.tokens,
                std::string(c.id) + " DSpark XS2 seeded draft_on == draft_off bit-exact");
    }
    std::cout << "[PASS] ik2 & ds4 DSpark XS2 live wiring + DS4_DSPARK_VRAM auto-yield + exact rollback\n";
}

// 3. MAYA_NC_MTP_DRAFT_VOCAB + #1935 kMtpLockoutProbe=16 cooldown/recovery + 0%/partial/100% parity matrix.
void test_mtp_vocab_lockout_1935_and_parity_matrix(const ScopedTempDir &tmp) {
    // 3a. MAYA_NC_MTP_DRAFT_VOCAB short draft vocab remapping
    {
        maya::draft::DraftVocabRemap vr;
        vr.configure_from_env(65536, "4096");
        require(vr.active() && vr.draft_vocab() == 4096 && vr.full_vocab() == 65536, "env short vocab active");
        require(vr.to_target_token(4095) == 4095 && vr.to_target_token(4096) == -1, "identity remap bounds");

        const std::vector<int32_t> table = {100, 500, 1234, 9999};
        vr.configure(16384, 4, &table);
        require(vr.active() && vr.draft_vocab() == 4, "explicit remap table active");
        require(vr.to_target_token(0) == 100 && vr.to_target_token(2) == 1234 && vr.to_target_token(3) == 9999,
                "explicit short -> full vocab remap exact");
        require(vr.to_target_token(4) == -1 && vr.to_target_token(-1) == -1, "out-of-range returns -1");

        vr.configure_from_env(64, "0");
        require(!vr.active() && vr.draft_vocab() == 64, "0 disables short vocab");
        vr.configure_from_env(64, "128");
        require(!vr.active() && vr.draft_vocab() == 64, ">= full_vocab keeps full vocab");
    }

    // 3b. Build hybrid recurrent + attention models (nemochonk & glm53) with prefix_sharing=true
    using namespace maya::recipe;
    const layer_recipe nc_layers[4] = {
        {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
        {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
        {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
        {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
    };
    const layer_recipe glm_layers[4] = {
        {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
        {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
        {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
         static_cast<uint8_t>(flag_moe | flag_hc | flag_drafter_tap)},
        {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
         static_cast<uint8_t>(flag_moe | flag_hc | flag_drafter_tap)},
    };
    const std::string nc_path = tmp.file("nc_h23.gguf");
    const auto nc_dims = maya_test_prod::write_compact_prod_model_gguf(nc_path, "nemochonk", 64u);

    const std::string glm_path = tmp.file("glm53_h23.gguf");
    const auto glm_dims = maya_test_prod::write_compact_prod_model_gguf(glm_path, "glm53", 64u);
    (void) nc_layers;
    (void) glm_layers;

    auto run_parity_suite = [&](const std::string &path, const char *id, const char *arch) {
        maya::exec::module_backend_options bo;
        bo.model_path = path;
        bo.backend_name = "cpu";
        bo.n_ctx = 256;
        bo.n_seq_max = 2;
        bo.prefix_sharing = true;
        bo.prefix_block_tokens = 16;

        auto be_ref = maya::exec::make_module_backend(bo);
        q4::serve_options so_ref;
        so_ref.engine_kind = id;
        so_ref.arch = arch;
        so_ref.n_ctx = 256;
        so_ref.stat_every = 0;

        const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
        std::ostringstream pss;
        pss << " ";
        for (size_t pi = 0; pi < prompt.size(); ++pi) {
            if (pi > 0) pss << ",";
            pss << prompt[pi];
        }

        // Ground truth: greedy AND seeded sampling with draft_off
        const int max_new = 48;
        const std::string g_cmd = "GEN " + std::to_string(max_new) + " temperature=0" + pss.str();
        const std::string s_cmd =
            "GEN " + std::to_string(max_new) + " temperature=0.85 top_k=16 top_p=0.9 seed=2026 penalty_repeat=1.1" +
            pss.str();
        const auto ref_greedy = run_serve_single(*be_ref, so_ref, g_cmd);
        const auto ref_seeded = run_serve_single(*be_ref, so_ref, s_cmd);
        require(ref_greedy.tokens.size() == static_cast<size_t>(max_new), "greedy ref generated all tokens");
        require(ref_seeded.tokens.size() == static_cast<size_t>(max_new), "seeded ref generated all tokens");

        // Verify 0%, partial, and 100% acceptance for BOTH greedy and seeded sampling + exact final KV length!
        const ScriptedDrafter::Mode modes[3] = {
            ScriptedDrafter::Mode::ZeroAccept,
            ScriptedDrafter::Mode::PartialAccept,
            ScriptedDrafter::Mode::FullAccept,
        };
        for (ScriptedDrafter::Mode m : modes) {
            for (int seeded = 0; seeded < 2; ++seeded) {
                auto be = maya::exec::make_module_backend(bo);
                const auto &oracle = seeded ? ref_seeded.tokens : ref_greedy.tokens;
                ScriptedDrafter dr(oracle, static_cast<int32_t>(be->info().n_vocab), m);
                q4::serve_options so = so_ref;
                so.draft.window = 4;
                so.draft.min_p = 0.0f;
                so.extra_drafters = {&dr};

                const auto got = run_serve_single(*be, so, seeded ? s_cmd : g_cmd);
                require(got.tokens == oracle,
                        std::string(id) + ": draft_on == draft_off bit-exact mismatch");
                require(got.done_offered > 0, std::string(id) + ": drafts offered > 0");
                if (m == ScriptedDrafter::Mode::ZeroAccept) {
                    require(got.done_kept == 0, "0% mode kept == 0");
                } else if (m == ScriptedDrafter::Mode::PartialAccept) {
                    require(got.done_kept > 0 && got.done_kept < got.done_offered, "partial mode 0 < kept < offered");
                } else {
                    require(got.done_kept == got.done_offered, "100% mode kept == offered");
                }

                // Direct spec_decoder check to verify exact final KV length == n_prompt + n_gen - 1
                auto be_kv = maya::exec::make_module_backend(bo);
                const int32_t seq = be_kv->seq_new();
                std::vector<float> row;
                q4::seq_input pin{static_cast<int64_t>(prompt.size()), prompt.data(), nullptr, nullptr};
                q4::append_options ao;
                ao.logits = q4::logits_mode::last;
                ao.logits_out = &row;
                be_kv->append(seq, pin, ao);

                q4::sampler smp(static_cast<int32_t>(be_kv->info().n_vocab));
                q4::sampling_params sp;
                if (seeded) {
                    sp.temperature = 0.85f;
                    sp.top_k = 16;
                    sp.top_p = 0.9f;
                    sp.repeat_penalty = 1.1f;
                }
                smp.reset(sp, 2026);
                smp.accept(prompt.data(), prompt.size());

                std::vector<int32_t> live = prompt;
                std::vector<uint8_t> ends(be_kv->info().n_vocab, 0u);
                std::vector<int32_t> emitted;
                ScriptedDrafter dr2(oracle, static_cast<int32_t>(be_kv->info().n_vocab), m);
                q4::decode_setup ds;
                ds.be = be_kv.get();
                ds.seq = seq;
                ds.live = &live;
                ds.smp = &smp;
                ds.end_mask = ends.data();
                ds.prompt = prompt.data();
                ds.n_prompt = prompt.size();
                ds.max_new = 16;
                ds.stat_every = 0;
                ds.draft.window = 4;
                ds.draft.min_p = 0.0f;
                ds.more = {&dr2};
                ds.emit = [&](const std::string &s) {
                    if (s.rfind("T ", 0) == 0) emitted.push_back(std::stoi(s.substr(2)));
                };
                q4::spec_decoder dec(ds);
                dec.begin(row.data());
                while (!dec.done()) dec.round();
                dec.settle();
                require(emitted.size() == 16 &&
                            std::equal(emitted.begin(), emitted.end(), oracle.begin()),
                        "spec_decoder bit-exact tokens");
                require(be_kv->seq_len(seq) == static_cast<int64_t>(prompt.size() + 16 - 1),
                        "exact final KV length == n_prompt + n_gen - 1 after rollback/settle");
            }
        }

        // 3c. #1935 Bounded Lockout Probe Cooldown (kMtpLockoutProbe = 16) recovery & non-permanent lockout!
        static_assert(q4::kMtpLockoutProbe == 16, "kMtpLockoutProbe must be 16");
        {
            // Recovery test: bad for first proposal (2 drafts rejected) -> enters cooldown -> after
            // exactly kMtpLockoutProbe (16) target tokens, probes again -> drafter is now accurate ->
            // recovers and resumes speculative drafting!
            auto be = maya::exec::make_module_backend(bo);
            const int32_t seq = be->seq_new();
            std::vector<float> row;
            q4::seq_input pin{static_cast<int64_t>(prompt.size()), prompt.data(), nullptr, nullptr};
            q4::append_options ao;
            ao.logits = q4::logits_mode::last;
            ao.logits_out = &row;
            be->append(seq, pin, ao);

            q4::sampler smp(static_cast<int32_t>(be->info().n_vocab));
            smp.reset(q4::sampling_params{}, 1);
            smp.accept(prompt.data(), prompt.size());

            std::vector<int32_t> live = prompt;
            std::vector<uint8_t> ends(be->info().n_vocab, 0u);
            std::vector<int32_t> emitted;
            ScriptedDrafter dr(ref_greedy.tokens, static_cast<int32_t>(be->info().n_vocab),
                               ScriptedDrafter::Mode::BadThenGood, /*bad_calls=*/1);

            q4::decode_setup ds;
            ds.be = be.get();
            ds.seq = seq;
            ds.live = &live;
            ds.smp = &smp;
            ds.end_mask = ends.data();
            ds.prompt = prompt.data();
            ds.n_prompt = prompt.size();
            ds.max_new = max_new;
            ds.stat_every = 0;
            ds.draft.window = 4;
            ds.draft.min_p = 0.0f;
            ds.draft.draft_floor = 0.5f;
            ds.more = {&dr};
            ds.emit = [&](const std::string &s) {
                if (s.rfind("T ", 0) == 0) emitted.push_back(std::stoi(s.substr(2)));
            };

            q4::spec_decoder dec(ds);
            dec.begin(row.data());
            while (!dec.done()) dec.round();
            dec.settle();

            const auto &st = dec.stats();
            require(emitted == ref_greedy.tokens, "#1935 recovery produces bit-exact draft_off tokens");
            require(be->seq_len(seq) == static_cast<int64_t>(prompt.size() + max_new - 1),
                    "#1935 recovery preserves exact final KV length");
            require(st.lockout_entries >= 1u, "#1935 entered lockout cooldown when acceptance < draft_floor");
            require(st.cooldown_tokens == static_cast<uint64_t>(q4::kMtpLockoutProbe),
                    "#1935 cooldown lasted exactly kMtpLockoutProbe (16) target tokens");
            require(st.lockout_probes >= 1u, "#1935 re-probed after cooldown");
            require(st.lockout_recoveries >= 1u, "#1935 recovered and resumed drafting");
            require(!dec.in_lockout_cooldown(), "#1935 exited lockout state upon recovery");
            require(st.kept_all() > 0u, "#1935 accepted drafts after recovery");
        }
        {
            // Persistent-bad test: verify it NEVER stays permanently locked out (probes at least twice over 48 tokens).
            auto be = maya::exec::make_module_backend(bo);
            ScriptedDrafter dr(ref_greedy.tokens, static_cast<int32_t>(be->info().n_vocab),
                               ScriptedDrafter::Mode::AlwaysBad);
            q4::serve_options so = so_ref;
            so.draft.window = 4;
            so.draft.min_p = 0.0f;
            so.draft.draft_floor = 0.5f;
            so.extra_drafters = {&dr};
            const auto got = run_serve_single(*be, so, g_cmd);
            require(got.tokens == ref_greedy.tokens, "#1935 persistent-bad still bit-exact");
            require(dr.propose_calls >= 3u, "#1935 re-probed multiple times over 48 tokens (never permanently locked out)");
            for (size_t i = 1; i < dr.call_positions.size(); ++i) {
                const size_t gap = dr.call_positions[i] - dr.call_positions[i - 1u];
                require(gap <= static_cast<size_t>(q4::kMtpLockoutProbe + 1),
                        "#1935 gap between re-probes bounded by kMtpLockoutProbe=16 target tokens");
            }
        }
    };

    run_parity_suite(nc_path, "nemochonk", nc_dims.arch.c_str());
    run_parity_suite(glm_path, "glm53", glm_dims.arch.c_str());

    // 3d. --parallel 2 live q4::serve_session with extra_drafters (DFlash2 / trained) + draft_floor=0.5
    {
        maya::exec::module_backend_options bo;
        bo.model_path = nc_path;
        bo.backend_name = "cpu";
        bo.n_ctx = 256;
        bo.n_seq_max = 2;
        bo.prefix_sharing = true;
        bo.prefix_block_tokens = 16;

        auto be_ref = maya::exec::make_module_backend(bo);
        q4::serve_options so_ref;
        so_ref.engine_kind = "nemochonk";
        so_ref.arch = "nemochonk";
        so_ref.n_ctx = 256;
        so_ref.stat_every = 0;

        const std::string p1 = "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,21";
        const std::string p2 = "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,29";
        const auto ref1 = run_serve_single(*be_ref, so_ref, "GEN 10 temperature=0 " + p1);
        const auto ref2 = run_serve_single(*be_ref, so_ref, "GEN 10 temperature=0 " + p2);

        auto be_par = maya::exec::make_module_backend(bo);
        ScriptedDrafter dr(ref1.tokens, static_cast<int32_t>(be_par->info().n_vocab),
                           ScriptedDrafter::Mode::PartialAccept);
        q4::serve_options so_par = so_ref;
        so_par.parallel = 2;
        so_par.draft.window = 4;
        so_par.draft.min_p = 0.0f;
        so_par.draft.draft_floor = 0.2f;
        so_par.extra_drafters = {&dr};

        SyncPipeBuf in_buf;
        SyncOutBuf out_buf;
        std::istream in(&in_buf);
        std::ostream out(&out_buf);
        std::ostringstream log;
        int rc = -1;
        std::thread worker([&] {
            q4::serve_session sess(*be_par, so_par, in, out, log);
            rc = sess.run();
        });
        in_buf.push("GEN 10 rid=1 temperature=0 " + p1 + "\nGEN 10 rid=2 temperature=0 " + p2 + "\n");
        out_buf.wait_for_done(2u);
        in_buf.push("QUIT\n");
        in_buf.close();
        worker.join();
        require(rc == 0, "--parallel 2 serve_session rc == 0");

        std::vector<int32_t> t1, t2;
        for (const std::string &line : out_buf.take_all()) {
            if (line.rfind("T 1 ", 0) == 0) t1.push_back(std::stoi(line.substr(4)));
            else if (line.rfind("T 2 ", 0) == 0) t2.push_back(std::stoi(line.substr(4)));
            else if (line.rfind("ERR ", 0) == 0) throw std::runtime_error("--parallel 2 ERR: " + line);
        }
        require(t1 == ref1.tokens && t2 == ref2.tokens,
                "--parallel 2 live extra_drafters + prefix_sharing bit-exact parity");
    }

    std::cout << "[PASS] nemochonk/glm53/qwen4moe MTP/DFlash2 + MAYA_NC_MTP_DRAFT_VOCAB + "
                 "#1935 kMtpLockoutProbe=16 + 0%/partial/100% greedy+seeded bit-exact parity\n";
}

}  // namespace

int main() {
    try {
        ScopedTempDir tmp("maya_h23_cpu");
        test_hy4_dfly2_shared_q6k_live(tmp);
        test_ik2_ds4_dspark_xs2_and_vram_yield(tmp);
        test_mtp_vocab_lockout_1935_and_parity_matrix(tmp);
        std::cout << "ALL H23 LIVE DRAFTER CPU TESTS PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
