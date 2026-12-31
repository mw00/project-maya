// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h40b_hy4_tp_dfly2_test.cpp - Live CUDA/HIP verification for Wave-4 H40b:
//   1. Heterogeneous multi-GPU topology planner (1x 24 GiB Lead + 8x 16 GiB Workers)
//      automatically selects intra-layer TP=8 + dedicated Lead head_helper for hy4.
//   2. End-to-end 1-GPU vs 2-GPU TP=2 vs 3-GPU (TP=2 + dedicated Lead head_helper)
//      parity on synthetic hy_v4_flash (dense + Q4_0 MoE + SWA + Indexed + YOCO):
//      - --repeatable (ExactFp64 AllReduce): max_abs < 1e-4, exact greedy & verify-window match
//      - fast mode (HostBf16 / P2P BF16 AllReduce): cos > 0.9999, exact greedy match
//   3. Multi-GPU DFly2.1 attachment + cross-stage trunk KV tap streaming into
//      TPShadowKvStreamer + window_keep rollback + 0-leak teardown.

#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/client.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/loader/modules.h"

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const std::string &msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg.c_str());
    } else {
        std::printf("  PASS  %s\n", msg.c_str());
    }
}

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("h40b_test: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x40b01226ull;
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

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t force_type = q4::T_F32) {
    TensorDef t;
    t.name = name;
    t.ne   = ne;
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
            t.bytes[static_cast<size_t>(i) * 2u]      = static_cast<uint8_t>(b & 0xffu);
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
    void put_f32(float f) {
        uint32_t v = 0;
        std::memcpy(&v, &f, 4);
        put_u32(v);
    }
    void put_str(const std::string &s) {
        put_u64(s.size());
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
    void str(const std::string &k, const std::string &v) {
        put_str(k); put_u32(8); put_str(v); ++count;
    }
    void u32(const std::string &k, uint32_t v) {
        put_str(k); put_u32(4); put_u32(v); ++count;
    }
    void i32(const std::string &k, int32_t v) {
        put_str(k); put_u32(5); put_i32(v); ++count;
    }
    void f32(const std::string &k, float v) {
        put_str(k); put_u32(6); put_f32(v); ++count;
    }
    void boolean(const std::string &k, bool v) {
        put_str(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count;
    }
    void u32_array(const std::string &k, const std::vector<uint32_t> &arr) {
        put_str(k); put_u32(9); put_u32(4); put_u64(arr.size());
        for (uint32_t v : arr) put_u32(v);
        ++count;
    }
    void i32_array(const std::string &k, const std::vector<int32_t> &arr) {
        put_str(k); put_u32(9); put_u32(5); put_u64(arr.size());
        for (int32_t v : arr) put_i32(v);
        ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &arr) {
        put_str(k); put_u32(9); put_u32(6); put_u64(arr.size());
        for (float v : arr) put_f32(v);
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &arr) {
        put_str(k); put_u32(9); put_u32(7); put_u64(arr.size());
        for (uint8_t v : arr) bytes.push_back(v ? 1 : 0);
        ++count;
    }
};

void write_gguf_file(const std::string &path, KvWriter kv, const std::vector<TensorDef> &tensors) {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    };
    auto push_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    };
    auto push_str = [&](const std::string &s) {
        push_u64(s.size());
        out.insert(out.end(), s.begin(), s.end());
    };
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3);
    push_u64(tensors.size());
    push_u64(kv.count);
    out.insert(out.end(), kv.bytes.begin(), kv.bytes.end());
    const uint64_t align = 32;
    uint64_t offset = 0;
    for (const TensorDef &t : tensors) {
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(static_cast<uint64_t>(d));
        push_u32(t.type);
        push_u64(offset);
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

// Synthetic 4-layer hy_v4_flash (layer 0 dense+indexed, layers 1..3 Q4_0 MoE with SWA & Indexed)
// where H=8, VM=32, FFE=128, NFF=256 so TP=2 and TP=4 shard cleanly on 32-element quant block boundaries.
void write_hy4_tp_fixture(const std::string &path) {
    const uint32_t NL = 4, E = 256, V = 64, NFF = 256, NE = 8, NEU = 2, FFE = 128, NLAT = 64, SFF = 128;
    const uint32_t QR = 64, KL = 64, KM = 40, VM = 32, R = 8, NOPE = KM - R, KR = KL + R;
    const uint32_t IH = 2, ID = 32, KP = 2, TOPK = 4, N_SWA = 4, HC = 2;
    const std::vector<uint32_t> heads = {8, 8, 8, 8};
    const std::vector<uint8_t> swa = {0, 1, 0, 1};
    const std::vector<uint8_t> ix  = {1, 0, 1, 0};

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
    kv.boolean("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 1e-4f);
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_BF16));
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
        ts.push_back(make_tensor(p + "attn_k_b.weight", {NOPE, KL, Hl}, q4::T_Q8_0));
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
            ts.push_back(make_tensor(p + "ffn_gate.weight", {E, NFF}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, NFF}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_down.weight", {NFF, E}, q4::T_Q4_0));
        } else {
            ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_routed_down.weight", {E, NLAT}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_routed_up.weight", {NLAT, E}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {NLAT, FFE, NE}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_up_exps.weight", {NLAT, FFE, NE}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FFE, NLAT, NE}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {SFF, E}, q4::T_Q8_0));
        }
    }
    write_gguf_file(path, std::move(kv), ts);
}

void write_dfly2_fixture(const std::string &path) {
    const uint32_t NL = 2, E = 256, V = 64, FF = 128, H = 4, QL = 32, KL = 64, KM = 40, VM = 32, R = 8, KR = KL + R;
    const uint32_t LC_RANK = 16, LC_INT = 64, SLOTS = 5;

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash_dfly");
    kv.str("general.type", "drafter");
    kv.str("general.name", "h40b-dfly21-taps");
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
    kv.i32_array("hy_v4_flash_dfly.target_kv_layers", {1, 3});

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

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty()) return -1.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -1.0;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return 1e9;
    double ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        ma = std::max(ma, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return ma;
}

int32_t greedy_pick_row(const float *logits, uint32_t n) {
    int32_t best = 0;
    float mx = logits[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (logits[i] > mx) {
            mx   = logits[i];
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

void test_planner_9gpu_heterogeneous() {
    std::printf("\n[1] Planner: 1x 24 GiB Lead + 8x 16 GiB homogeneous workers -> hy4 TP=8 + helper(head=gpu0)\n");
    using namespace maya::exec;
    std::vector<DeviceBudget> devs;
    {
        DeviceBudget lead{};
        lead.device_index = 0;
        lead.name         = "NVIDIA GeForce RTX 3090";
        lead.arch         = "sm_86";
        lead.usable_vram  = 22ull << 30;
        lead.n_cu         = 82;
        lead.bw_gbps      = 936.0;
        lead.speed_score  = 936.0;
        devs.push_back(lead);
    }
    for (int i = 1; i <= 8; ++i) {
        DeviceBudget w{};
        w.device_index = i;
        w.name         = "NVIDIA GeForce RTX 5060 Ti";
        w.arch         = "sm_120";
        w.usable_vram  = 15ull << 30;
        w.n_cu         = 36;
        w.bw_gbps      = 448.0;
        w.speed_score  = 448.0;
        devs.push_back(w);
    }
    TopologyInput in{};
    in.module_id              = "hy4";
    in.architecture           = "hy_v4_flash";
    in.n_head                 = 32;
    in.n_kv_head              = 1;
    in.n_expert               = 512;
    in.n_vocab                = 128000;
    in.layer_in.n_layer       = 42;
    in.layer_in.embed_bytes   = 416ull << 20;
    in.layer_in.head_bytes    = 670ull << 20;
    in.layer_in.layer_bytes.assign(42, 2000ull << 20);
    in.expert_bytes_per_layer = 2016ull << 20;  // sharded MoE + sharded attention/dense (~82.7 GiB / 42)
    in.dense_bytes_total      = 1850ull << 20;  // replicated small projections/norms/shexp/indexer (~1.8 GiB)
    in.has_shared_experts     = true;
    in.dfly2_active           = true;
    in.dfly2_own_lm_head      = true;

    const MultiGpuPlan p = plan_multi_gpu_topology(devs, in);
    const std::vector<int> phys = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    const std::string sum = format_tp_split_summary(p, phys, "host-bf16");
    std::printf("    plan summary: %s\n", sum.c_str());

    check(p.topology == MultiGpuTopology::TensorParallel, "9-GPU hy4 selects TensorParallel topology");
    check(p.tp_worker_ranks.size() == 8u, "9-GPU hy4 assigns 8 homogeneous TP worker ranks");
    check(p.tp_head_helper_rank == 0, "9-GPU hy4 assigns GPU 0 (24 GiB RTX 3090) as dedicated head_helper");
    check(sum.find("TP=8") != std::string::npos && sum.find("helper(head=gpu0)") != std::string::npos,
          "split_summary reports TP=8 and helper(head=gpu0)");
}

struct RunTrace {
    std::vector<float> prefill_logits;
    std::vector<int32_t> decode_tokens;
    std::vector<float> last_decode_logits;
    std::vector<int32_t> verify_argmax;
    std::vector<float> verify_logits;
    maya::exec::loaded_module_info info;
    q4::backend_info binfo;
};

RunTrace run_backend_trace(const maya_backend_ops_v1 *gpu_ops, const std::string &model_path,
                           const std::string &dfly2_path, const std::vector<int> &devices, bool repeatable) {
    maya::exec::module_backend_options mopt{};
    mopt.model_path   = model_path;
#if defined(Q4_WITH_HIP)
    mopt.backend_name = "hip";
#else
    mopt.backend_name = "cuda";
#endif
    mopt.gpu_ops      = gpu_ops;
    mopt.device_index = devices[0];
    mopt.devices      = devices;
    mopt.repeatable   = repeatable;
    mopt.n_ctx        = 512;
    mopt.kv_type      = repeatable ? "f32" : "f16";
    if (!dfly2_path.empty()) {
        mopt.mtp      = true;
        mopt.mtp_path = dfly2_path;
    }

    RunTrace tr{};
    auto be  = maya::exec::make_module_backend(mopt, &tr.info);
    tr.binfo = be->info();

    const int32_t seq = be->seq_new();
    const std::vector<int32_t> prompt = {1, 5, 12, 3, 27, 8, 41, 19, 2, 33, 7, 14, 9, 22, 6, 11};
    {
        q4::seq_input in{};
        in.tokens = prompt.data();
        in.n      = static_cast<int64_t>(prompt.size());
        q4::append_options aopt{};
        aopt.logits     = q4::logits_mode::last;
        aopt.logits_out = &tr.prefill_logits;
        be->append(seq, in, aopt);
    }

    int32_t cur = greedy_pick_row(tr.prefill_logits.data(), tr.binfo.n_vocab);
    tr.decode_tokens.push_back(cur);

    for (int step = 0; step < 7; ++step) {
        q4::seq_input in{};
        in.tokens = &cur;
        in.n      = 1;
        q4::append_options aopt{};
        aopt.logits = q4::logits_mode::last;
        if (step == 6) {
            aopt.logits_out = &tr.last_decode_logits;
            be->append(seq, in, aopt);
            cur = greedy_pick_row(tr.last_decode_logits.data(), tr.binfo.n_vocab);
        } else {
            std::vector<int32_t> am;
            aopt.argmax_out = &am;
            be->append(seq, in, aopt);
            require(am.size() == 1u, "decode argmax_out size 1");
            cur = am[0];
        }
        tr.decode_tokens.push_back(cur);
    }

    // Also test logits_mode::all verify window (T=5).
    const std::vector<int32_t> ver_toks = {cur, (cur + 1) % 64, (cur + 2) % 64, (cur + 3) % 64, (cur + 4) % 64};
    {
        q4::seq_input in{};
        in.tokens = ver_toks.data();
        in.n      = static_cast<int64_t>(ver_toks.size());
        q4::append_options aopt{};
        aopt.logits        = q4::logits_mode::all;
        aopt.verify_window = true;
        aopt.logits_out    = &tr.verify_logits;
        aopt.argmax_out    = &tr.verify_argmax;
        be->append(seq, in, aopt);
    }

    // Exercise window_keep rollback + DFly2.1 draft if attached.
    if (!dfly2_path.empty()) {
        be->window_keep(seq, static_cast<int64_t>(prompt.size() + 8));
        std::vector<int32_t> draft_toks;
        std::vector<float> draft_p;
        const int32_t n_draft = be->draft_p(seq, tr.decode_tokens.back(), 4, 0.0f, draft_toks, draft_p);
        check(n_draft > 0 && static_cast<size_t>(n_draft) == draft_toks.size() && draft_p.size() == draft_toks.size(),
              "multi-GPU DFly2.1 draft_p returns valid draft tokens & confidences (" + std::to_string(n_draft) + ")");
        bool toks_ok = true;
        for (size_t i = 0; i < draft_toks.size(); ++i) {
            if (draft_toks[i] < 0 || static_cast<uint32_t>(draft_toks[i]) >= tr.binfo.n_vocab ||
                !std::isfinite(draft_p[i]) || draft_p[i] < 0.0f || draft_p[i] > 1.0f) {
                toks_ok = false;
            }
        }
        check(toks_ok, "multi-GPU DFly2.1 draft tokens in vocab range and confidences finite in [0,1]");
    }

    be->seq_free(seq);
    return tr;
}

void test_dfly2_shadow_kv_streaming(const maya_backend_ops_v1 *gpu_ops, const std::string &model_path,
                                    const std::string &dfly2_path, const std::vector<int> &devs3) {
    std::printf("\n[4] Direct TP=2 + helper(head=gpu%d) DFly2.1 trunk KV tap streaming & rollback\n", devs3[0]);
    q4::gpu_backend_options gopt{};
    gopt.devices    = devs3;
    gopt.repeatable = true;
    auto ops        = q4::open_backend(gpu_ops, gopt);

    auto src   = maya::loader::gguf_source::open(model_path);
    auto files = maya::loader::make_model_files(*src);
    static const auto reg = maya::loader::builtin_registry({});
    maya_file_view view{};
    view.struct_size  = sizeof view;
    view.format       = "gguf";
    view.architecture = src->architecture().c_str();
    auto mod   = reg.select(view);
    auto inst  = maya::loader::create(mod, nullptr, &files->files);
    auto geom  = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, "bind hy4");

    // Local dev indices inside ops: 0 = head_helper, 1..2 = TP=2 workers.
    auto w0 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 1, false);
    auto w1 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 2, false);
    auto hh = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, false);

    const uint32_t nt = w0->hy4_n_trunk();
    maya::e2e::gpu_model::tp_rank_config c0{}, c1{};
    c0.tp_degree = 2; c0.tp_rank = 0; c0.tp_devices = {devs3[1], devs3[2]};
    c1.tp_degree = 2; c1.tp_rank = 1; c1.tp_devices = {devs3[1], devs3[2]};
    w0->configure_tp(c0); w0->set_stage_roles(0, nt, true, false, false);
    w1->configure_tp(c1); w1->set_stage_roles(0, nt, true, false, false);

    hh->attach_dfly2(dfly2_path);
    hh->set_stage_roles(nt, nt, false, true, true);

    maya::exec::MultiGpuAllReduce comm(*ops, {1, 2}, 0, /*repeatable=*/false, 65536u);
    std::vector<maya::e2e::gpu_model *> ranks = {w0.get(), w1.get()};
    std::vector<int> rdevs = {1, 2};

    const uint32_t prompt[6] = {3, 7, 11, 15, 19, 23};
    uint32_t tok = 0;
    maya::e2e::run_hy4_tp_step(*ops, ranks, rdevs, comm, hh.get(), 0, prompt, 6, false, true, false, &tok, nullptr);
    check(hh->hy4_dfly2_shadow_rows() == 12u, "DFly2.1 shadow ring streamed 2 layers x 6 prompt rows = 12 rows");
    check(hh->hy4_dfly2_shadow_committed_len(1) == 6u && hh->hy4_dfly2_shadow_committed_len(3) == 6u,
          "DFly2.1 shadow committed_len == 6 on target_kv_layers [1, 3]");

    // Speculative verify window of 2 tokens -> len 8, then window_keep(6) -> rollback to len 6.
    const uint32_t ver2[2] = {tok, (tok + 1u) % 64u};
    std::vector<int32_t> ver_am;
    maya::e2e::run_hy4_tp_step(*ops, ranks, rdevs, comm, hh.get(), 0, ver2, 2, /*all_logits=*/true,
                               /*want_argmax=*/true, /*want_logits=*/false, nullptr, nullptr, &ver_am,
                               /*record_window=*/true);
    check(hh->hy4_dfly2_shadow_committed_len(1) == 8u && hh->hy4_dfly2_shadow_committed_len(3) == 8u,
          "DFly2.1 shadow committed_len advanced to 8 after verify window");

    w0->window_keep(6u);
    w1->window_keep(6u);
    hh->window_keep(6u);
    check(hh->hy4_dfly2_shadow_committed_len(1) == 6u && hh->hy4_dfly2_shadow_committed_len(3) == 6u,
          "DFly2.1 shadow ring rolled back to 6 on window_keep(6)");
}

}  // namespace

int main() {
    std::printf("=== H40b: hy4 intra-layer TP + Lead head_helper + multi-GPU DFly2.1 ===\n");
    const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
    if (!gpu_ops) {
        std::printf("SKIP: no GPU backend compiled\n");
        return 77;
    }
    const auto devs = q4::probe_backend(gpu_ops);
    std::printf("Probed %zu GPU(s):\n", devs.size());
    for (size_t i = 0; i < devs.size(); ++i) {
        std::printf("  [%zu] %s (%.2f GiB)\n", i, devs[i].name.c_str(),
                    static_cast<double>(devs[i].mem_total) / (1024.0 * 1024.0 * 1024.0));
    }

    test_planner_9gpu_heterogeneous();

    if (devs.size() < 2u) {
        std::printf("SKIP: need >= 2 GPUs for live TP execution\n");
        return 77;
    }

    ScopedTempDir tmp("maya_h40b_test");
    const std::string hy4_path   = tmp.file("hy4_tp.gguf");
    const std::string dfly2_path = tmp.file("hy4_dfly2.gguf");
    write_hy4_tp_fixture(hy4_path);
    write_dfly2_fixture(dfly2_path);

    // Pick 2 homogeneous GPUs if available (e.g., GPUs 1,2 = 2x RTX 5060 Ti), else {0, 1}.
    std::vector<int> tp2_devs = {0, 1};
    int lead_helper_dev       = -1;
    for (size_t i = 0; i < devs.size(); ++i) {
        for (size_t j = i + 1; j < devs.size(); ++j) {
            if (devs[i].name == devs[j].name) {
                tp2_devs = {static_cast<int>(i), static_cast<int>(j)};
                break;
            }
        }
        if (devs[static_cast<size_t>(tp2_devs[0])].name == devs[static_cast<size_t>(tp2_devs[1])].name) break;
    }
    for (size_t i = 0; i < devs.size(); ++i) {
        const int di = static_cast<int>(i);
        if (di != tp2_devs[0] && di != tp2_devs[1] && devs[i].name != devs[static_cast<size_t>(tp2_devs[0])].name) {
            lead_helper_dev = di;
            break;
        }
    }

    // [2] Exact --repeatable parity: 1-GPU vs 2-GPU TP=2 vs 3-GPU (TP=2 + head_helper)
    std::printf("\n[2] Exact (--repeatable) parity: 1-GPU(gpu%d) vs TP=2(gpu%d,gpu%d)\n",
                tp2_devs[0], tp2_devs[0], tp2_devs[1]);
    const RunTrace ref_rep = run_backend_trace(gpu_ops, hy4_path, "", {tp2_devs[0]}, /*repeatable=*/true);
    const RunTrace tp2_rep = run_backend_trace(gpu_ops, hy4_path, "", tp2_devs, /*repeatable=*/true);
    std::printf("    TP=2 split_summary: %s\n", tp2_rep.info.split_summary.c_str());
    const bool have_homog_pair =
        (devs[static_cast<size_t>(tp2_devs[0])].name == devs[static_cast<size_t>(tp2_devs[1])].name);
    if (have_homog_pair) {
        check(tp2_rep.info.tp_degree == 2u, "2-GPU homogeneous hy4 selects TP=2");
    } else {
        check(tp2_rep.info.tp_degree == 2u ||
                  tp2_rep.info.split_summary.find("lead-helper") != std::string::npos,
              "2-GPU heterogeneous hy4 selects lead-helper or TP=2");
    }
    check(max_abs_diff(ref_rep.prefill_logits, tp2_rep.prefill_logits) < 1e-4,
          "repeatable TP=2 prefill logits max_abs < 1e-4 (got " +
              std::to_string(max_abs_diff(ref_rep.prefill_logits, tp2_rep.prefill_logits)) + ")");
    check(ref_rep.decode_tokens == tp2_rep.decode_tokens, "repeatable TP=2 8-step greedy decode exact match");
    check(max_abs_diff(ref_rep.last_decode_logits, tp2_rep.last_decode_logits) < 1e-4,
          "repeatable TP=2 decode logits max_abs < 1e-4");
    check(ref_rep.verify_argmax == tp2_rep.verify_argmax &&
              max_abs_diff(ref_rep.verify_logits, tp2_rep.verify_logits) < 1e-4,
          "repeatable TP=2 verify-window (logits_mode::all) exact match");

    // [3] Fast BF16 AllReduce parity (+ 3-GPU heterogeneous TP=2 + head_helper + DFly2.1 when available)
    std::printf("\n[3] Fast (BF16 AllReduce) parity: 1-GPU vs TP=2");
    if (lead_helper_dev >= 0) std::printf(" vs 3-GPU TP=2+helper(head=gpu%d) + DFly2.1", lead_helper_dev);
    std::printf("\n");

    const RunTrace ref_fast = run_backend_trace(gpu_ops, hy4_path, "", {tp2_devs[0]}, /*repeatable=*/false);
    const RunTrace tp2_fast = run_backend_trace(gpu_ops, hy4_path, "", tp2_devs, /*repeatable=*/false);
    check(cosine_sim(ref_fast.prefill_logits, tp2_fast.prefill_logits) > 0.9999,
          "fast TP=2 prefill logits cos > 0.9999 (got " +
              std::to_string(cosine_sim(ref_fast.prefill_logits, tp2_fast.prefill_logits)) + ")");
    check(ref_fast.decode_tokens == tp2_fast.decode_tokens, "fast TP=2 8-step greedy decode exact match");
    check(ref_fast.verify_argmax == tp2_fast.verify_argmax, "fast TP=2 verify-window argmax exact match");

    if (lead_helper_dev >= 0) {
        const std::vector<int> devs3 = {lead_helper_dev, tp2_devs[0], tp2_devs[1]};
        const RunTrace tp2h_rep = run_backend_trace(gpu_ops, hy4_path, "", devs3, /*repeatable=*/true);
        std::printf("    3-GPU TP=2+helper split_summary: %s\n", tp2h_rep.info.split_summary.c_str());
        check(tp2h_rep.info.tp_degree == 2u && tp2h_rep.binfo.gpus == 3,
              "3-GPU heterogeneous hy4 activates TP=2 + dedicated Lead head_helper (gpus=3)");
        check(max_abs_diff(ref_rep.prefill_logits, tp2h_rep.prefill_logits) < 1e-4 &&
                  ref_rep.decode_tokens == tp2h_rep.decode_tokens &&
                  ref_rep.verify_argmax == tp2h_rep.verify_argmax,
              "repeatable 3-GPU TP=2+helper matches 1-GPU bit-tightly (prefill + decode + verify)");

        const RunTrace tp2h_df = run_backend_trace(gpu_ops, hy4_path, dfly2_path, devs3, /*repeatable=*/false);
        check(tp2h_df.info.dfly2_active && !tp2h_df.info.head_tp && tp2h_df.binfo.mtp,
              "3-GPU TP=2+helper attaches DFly2.1 cleanly (dfly2_active=1, head_tp=0, mtp=1)");
        check(cosine_sim(ref_fast.prefill_logits, tp2h_df.prefill_logits) > 0.9999 &&
                  ref_fast.decode_tokens == tp2h_df.decode_tokens,
              "fast 3-GPU TP=2+helper+DFly2.1 matches 1-GPU prefill & greedy decode");

        test_dfly2_shadow_kv_streaming(gpu_ops, hy4_path, dfly2_path, devs3);
    }

    // [4] Phase 3C: 3-GPU homogeneous uneven-head TP=3 parity + DFly2 shadow KV streaming
    if (devs.size() >= 3u) {
        std::vector<int> tp3_devs;
        for (size_t i = 0; i < devs.size(); ++i) {
            if (devs[i].name == devs[static_cast<size_t>(tp2_devs[0])].name) {
                tp3_devs.push_back(static_cast<int>(i));
                if (tp3_devs.size() == 3u) break;
            }
        }
        if (tp3_devs.size() == 3u) {
            std::printf("\n[4] Uneven-head TP=3 parity: 1-GPU(gpu%d) vs TP=3(gpu%d,gpu%d,gpu%d)\n",
                        tp3_devs[0], tp3_devs[0], tp3_devs[1], tp3_devs[2]);
            const RunTrace tp3_rep = run_backend_trace(gpu_ops, hy4_path, "", tp3_devs, /*repeatable=*/true);
            std::printf("    TP=3 split_summary: %s\n", tp3_rep.info.split_summary.c_str());
            check(tp3_rep.info.tp_degree == 3u, "3-GPU homogeneous hy4 selects uneven-head TP=3");
            check(max_abs_diff(ref_rep.prefill_logits, tp3_rep.prefill_logits) < 1e-4,
                  "repeatable TP=3 prefill logits max_abs < 1e-4 (got " +
                      std::to_string(max_abs_diff(ref_rep.prefill_logits, tp3_rep.prefill_logits)) + ")");
            check(ref_rep.decode_tokens == tp3_rep.decode_tokens, "repeatable TP=3 8-step greedy decode exact match");
            check(ref_rep.verify_argmax == tp3_rep.verify_argmax &&
                      max_abs_diff(ref_rep.verify_logits, tp3_rep.verify_logits) < 1e-4,
                  "repeatable TP=3 verify-window (logits_mode::all) exact match");
            const RunTrace tp3_fast = run_backend_trace(gpu_ops, hy4_path, "", tp3_devs, /*repeatable=*/false);
            check(cosine_sim(ref_fast.prefill_logits, tp3_fast.prefill_logits) > 0.9999 &&
                      ref_fast.decode_tokens == tp3_fast.decode_tokens,
                  "fast TP=3 prefill & greedy decode match 1-GPU");
            test_dfly2_shadow_kv_streaming(gpu_ops, hy4_path, dfly2_path, tp3_devs);
        }
    }

    const uint64_t live = maya::e2e::gpu_model::global_live_allocs();
    check(live == 0u, "0 live GPU allocations after teardown (got " + std::to_string(live) + ")");

    std::printf("\n=== H40b summary: %s (%d failures) ===\n", g_fail == 0 ? "ALL PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
