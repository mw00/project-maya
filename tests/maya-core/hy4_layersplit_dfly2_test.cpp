// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// test_hy4_layersplit_dfly2.cpp - Mixed-GPU 3-stage heterogeneous pipeline layer-split
// DFly2.1 parity, window_keep/rollback, reset, and 0-leak verification (CPU-EMU + GPU).
//
// Mirrors a 3-GPU heterogeneous layer split (0-23 / 24-39 / 40-41 scaled to 6 layers:
// Stage 0 = [0, 2), Stage 1 = [2, 4), Stage 2 = [4, 6)) where DFly2.1 target layers
// span BOTH remote Stage 1 (layers 2, 3) AND local head Stage 2 (layer 5), plus
// lm_head_on_lead mode where Stage 0 holds the head with mixed local (layer 0) +
// remote (layers 3, 5) targets.

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/gpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#if defined(Q4_TEST_WITH_GPU)
#    include "src/backend/client.h"
#endif

#include <algorithm>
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
#include <unordered_map>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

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
    if (!ok) throw std::runtime_error("hy4_layersplit_dfly2_test: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x1227df12ull;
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
        if (ne.size() == 1u) {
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
        for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_i32(int32_t v) { put_u32(static_cast<uint32_t>(v)); }
    void put_u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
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
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void i32(const std::string &k, int32_t v) { put_str(k); put_u32(5); put_i32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void boolean(const std::string &k, bool v) { put_str(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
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
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    auto push_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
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

// 6-layer synthetic hy_v4_flash mirroring a 3-GPU heterogeneous layer split:
//   Stage 0: layers [0, 2)  (full MLA layer 0, SWA layer 1)
//   Stage 1: layers [2, 4)  (full MLA layers 2, 3)
//   Stage 2: layers [4, 6)  (SWA layer 4, full MLA layer 5)
void write_hy4_6layer_fixture(const std::string &path) {
    const uint32_t NL = 6, E = 64, V = 64, NFF = 128;
    const uint32_t QR = 32, KL = 32, KM = 24, VM = 16, R = 8, NOPE = KM - R, KR = KL + R;
    const uint32_t H = 4, N_SWA = 4, HC = 2;
    const std::vector<uint32_t> heads(NL, H);
    const std::vector<uint8_t> swa = {0, 1, 0, 0, 1, 0};
    const std::vector<uint8_t> ix  = {0, 0, 0, 0, 0, 0};

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", NL);
    kv.u32("hy_v4_flash.context_length", 256);
    kv.u32("hy_v4_flash.embedding_length", E);
    kv.u32("hy_v4_flash.vocab_size", V);
    kv.u32("hy_v4_flash.feed_forward_length", NFF);
    kv.u32("hy_v4_flash.nextn_predict_layers", 0);
    kv.u32("hy_v4_flash.leading_dense_block_count", NL);
    kv.u32("hy_v4_flash.expert_count", 4);
    kv.u32("hy_v4_flash.expert_used_count", 2);
    kv.u32("hy_v4_flash.expert_feed_forward_length", 32);
    kv.u32("hy_v4_flash.expert_shared_count", 1);
    kv.u32("hy_v4_flash.expert_latent_length", E);
    kv.f32("hy_v4_flash.expert_weights_scale", 1.0f);
    kv.boolean("hy_v4_flash.expert_weights_norm", true);
    kv.f32_array("hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f});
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
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 1e-4f);
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_F32));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_F32));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_fn.weight", {HC * E, HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_base.weight", {HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_scale.weight", {1}, q4::T_F32));

    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {HC * E, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {HC * E, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_attention_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_ffw_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QR}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KL}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_sinks.weight", {H}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_a.weight", {E, QR}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_b.weight", {QR, H * KM}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {E, KR}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_k_b.weight", {NOPE, KL, H}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_v_b.weight", {KL, VM, H}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_gate.weight", {E, H * VM}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_output.weight", {H * VM, E}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_gate.weight", {E, NFF}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_up.weight", {E, NFF}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_down.weight", {NFF, E}, q4::T_F32));
    }
    write_gguf_file(path, std::move(kv), ts);
}

void write_dfly2_fixture(const std::string &path, const std::vector<int32_t> &target_layers) {
    const uint32_t NL = static_cast<uint32_t>(target_layers.size());
    const uint32_t E = 64, V = 64, H = 4, QL = 32, KL = 32, KM = 24, VM = 16, R = 8, KR = KL + R;
    const uint32_t FF = 64, LC_INT = 32, LC_RANK = 16, SLOTS = 4;

    KvWriter kv;
    kv.str("general.type", "drafter");
    kv.str("general.architecture", "hy_v4_flash_dfly");
    kv.u32("hy_v4_flash_dfly.block_count", NL);
    kv.u32("hy_v4_flash_dfly.embedding_length", E);
    kv.u32("hy_v4_flash_dfly.feed_forward_length", FF);
    kv.u32("hy_v4_flash_dfly.attention.head_count", H);
    kv.u32("hy_v4_flash_dfly.attention.q_lora_rank", QL);
    kv.u32("hy_v4_flash_dfly.attention.kv_lora_rank", KL);
    kv.u32("hy_v4_flash_dfly.attention.key_length_mla", KM);
    kv.u32("hy_v4_flash_dfly.attention.value_length_mla", VM);
    kv.u32("hy_v4_flash_dfly.block_size", 4);
    kv.u32("hy_v4_flash_dfly.num_speculative_tokens", 4);
    kv.i32("hy_v4_flash_dfly.mask_token_id", 2);
    kv.f32("hy_v4_flash_dfly.rms_eps", 1e-5f);
    kv.str("hy_v4_flash_dfly.fusion_mode", "fuse012");
    kv.boolean("hy_v4_flash_dfly.logit_correction", true);
    kv.u32("hy_v4_flash_dfly.logit_correction_rank", LC_RANK);
    kv.u32("hy_v4_flash_dfly.logit_correction_slots", SLOTS);
    kv.boolean("hy_v4_flash_dfly.sample_from_anchor", true);
    kv.boolean("hy_v4_flash_dfly.has_own_lm_head", false);
    kv.boolean("hy_v4_flash_dfly.confidence_head", true);
    kv.boolean("hy_v4_flash_dfly.confidence_head_with_lc", true);
    kv.i32_array("hy_v4_flash_dfly.target_kv_layers", target_layers);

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

// Exact CPU-EMU Multi-Device q4_dev_ops supporting Hy4 trunk + DFly2.1 + 3-stage pipeline.
class CpuMultiDeviceOps final : public q4_dev_ops {
public:
    explicit CpuMultiDeviceOps(std::vector<q4_dev_info> infos) : infos_(std::move(infos)) {}
    ~CpuMultiDeviceOps() override = default;

    int n_devices() const override { return static_cast<int>(infos_.size()); }
    q4_dev_info info(int dev) const override { return infos_.at(static_cast<size_t>(dev)); }

    void *alloc(int dev, size_t bytes, q4_mem kind) override {
        std::lock_guard<std::mutex> lk(mu_);
        void *p = std::calloc(1, bytes == 0 ? 1 : bytes);
        if (!p) throw std::bad_alloc();
        allocs_[p] = {dev, kind};
        ++live_allocs;
        return p;
    }
    void release(int dev, void *p, q4_mem kind) override {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = allocs_.find(p);
        require(it != allocs_.end(), "CpuMultiDeviceOps: unknown or double-freed ptr");
        require(it->second.first == dev && it->second.second == kind, "CpuMultiDeviceOps: release dev/kind mismatch");
        allocs_.erase(it);
        std::free(p);
        --live_allocs;
    }
    void copy(const q4_launch &, void *dst, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }
    void copy_peer(int dst_dev, void *dst, int src_dev, const void *src, size_t n) override {
        require(dst_dev >= 0 && dst_dev < n_devices() && src_dev >= 0 && src_dev < n_devices(),
                "CpuMultiDeviceOps: copy_peer dev out of range");
        if (n > 0) std::memcpy(dst, src, n);
        std::lock_guard<std::mutex> lk(mu_);
        ++peer_copies;
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }
    int event_record(const q4_launch &l) override {
        std::lock_guard<std::mutex> lk(mu_);
        const int id = next_ev_++;
        live_events_[id] = l.dev;
        return id;
    }
    void event_wait(const q4_launch &, int ev) override {
        std::lock_guard<std::mutex> lk(mu_);
        require(live_events_.count(ev) > 0, "CpuMultiDeviceOps: event_wait on unknown/freed event");
    }
    bool event_done(int ev) override {
        std::lock_guard<std::mutex> lk(mu_);
        return live_events_.count(ev) > 0;
    }
    void event_free(int ev) override {
        std::lock_guard<std::mutex> lk(mu_);
        live_events_.erase(ev);
    }
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override { throw q4::error("graphs disabled in CpuMultiDeviceOps"); }
    int graph_end(const q4_launch &) override { return -1; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    void mm(const q4_launch &, const q4a_mm &a) override {
        std::vector<float> row_f(static_cast<size_t>(a.w.n_in));
        for (int32_t t = 0; t < a.T; ++t) {
            const float *x = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.ldx);
            float *y       = a.y + static_cast<size_t>(t) * static_cast<size_t>(a.ldy);
            for (int32_t o = 0; o < a.w.n_out; ++o) {
                const uint8_t *rp = a.w.data + static_cast<size_t>(o) * a.w.row_bytes;
                const float *wrow = nullptr;
                if (a.w.type == q4::T_F32) {
                    wrow = reinterpret_cast<const float *>(rp);
                } else {
                    q4::dequantize_row(a.w.type, rp, row_f.data(), static_cast<int64_t>(a.w.n_in));
                    wrow = row_f.data();
                }
                double acc = 0.0;
                for (int32_t i = 0; i < a.w.n_in; ++i) {
                    acc += static_cast<double>(wrow[i]) * static_cast<double>(x[i]);
                }
                float val = static_cast<float>(acc * static_cast<double>(a.w.scale));
                if (a.epi == q4_epi_scale) val *= a.alpha;
                y[o] = val;
            }
        }
    }

    void elem(const q4_launch &, const q4a_elem &a) override {
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *pa = a.a ? (a.a + static_cast<size_t>(r) * static_cast<size_t>(a.lda)) : nullptr;
            const float *pb = a.b ? (a.b + static_cast<size_t>(r) * static_cast<size_t>(a.ldb)) : nullptr;
            float *py       = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            for (int32_t i = 0; i < a.n; ++i) {
                switch (a.op) {
                case q4_elem_copy:        py[i] = pa[i]; break;
                case q4_elem_scale:       py[i] = pa[i] * a.alpha; break;
                case q4_elem_add:         py[i] = pa[i] + pb[i]; break;
                case q4_elem_mul:         py[i] = pa[i] * pb[i]; break;
                case q4_elem_silu:        py[i] = pa[i] / (1.0f + std::exp(-pa[i])); break;
                case q4_elem_sigmoid:     py[i] = 1.0f / (1.0f + std::exp(-pa[i])); break;
                case q4_elem_mul_sigmoid: py[i] = pa[i] * (1.0f / (1.0f + std::exp(-pb[i]))); break;
                case q4_elem_swiglu: {
                    const float g = pa[i];
                    py[i] = (g / (1.0f + std::exp(-g))) * pb[i];
                    break;
                }
                default:
                    throw q4::error("CpuMultiDeviceOps: unsupported elem op");
                }
            }
        }
    }

    void hy4_ext(const q4_launch &, const q4a_hy4 &a) override {
        auto sigf = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
        auto rms_row = [](const float *src, const float *w, int32_t n, float eps, float *dst) {
            double ss = 0.0;
            for (int32_t i = 0; i < n; ++i) ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
            const float r = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
            for (int32_t i = 0; i < n; ++i) dst[i] = src[i] * r * (w ? w[i] : 1.0f);
        };
        auto rope_pair = [](float &x0, float &x1, float pos, int32_t pair_idx, int32_t n_rot, float log_base) {
            const float freq = std::exp((-2.0f * static_cast<float>(pair_idx) / static_cast<float>(n_rot)) * log_base);
            const float th = pos * freq;
            const float cs = std::cos(th), sn = std::sin(th);
            const float a0 = x0, a1 = x1;
            x0 = a0 * cs - a1 * sn;
            x1 = a0 * sn + a1 * cs;
        };

        const int32_t pos0 = a.d_pos ? a.d_pos[0] : a.pos0;
        switch (a.op) {
        case q4_hy4_hc_init: {
            for (int32_t t = 0; t < a.T; ++t) {
                const float *src = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.E);
                for (int32_t s = 0; s < a.HC; ++s) {
                    std::memcpy(a.out + (static_cast<size_t>(t) * a.HC + s) * a.E, src,
                                static_cast<size_t>(a.E) * sizeof(float));
                }
            }
            return;
        }
        case q4_hy4_hc_pre: {
            const int32_t HE = a.HC * a.E;
            std::vector<float> tmp(static_cast<size_t>(a.E));
            std::vector<float> pre(static_cast<size_t>(a.HC));
            for (int32_t t = 0; t < a.T; ++t) {
                const float *xt = a.x + static_cast<size_t>(t) * HE;
                double ss = 0.0;
                for (int32_t i = 0; i < HE; ++i) ss += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
                const float r_he = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(HE)) + a.eps);
                for (int32_t s = 0; s < a.HC; ++s) {
                    double d0 = 0.0, d1 = 0.0;
                    if (a.mode == 1) {
                        d0 = static_cast<double>(a.x2[static_cast<size_t>(t) * (2 * a.HC) + s]);
                        d1 = static_cast<double>(a.x2[static_cast<size_t>(t) * (2 * a.HC) + a.HC + s]);
                    } else {
                        const float *fn0 = a.x2 + static_cast<size_t>(s) * HE;
                        const float *fn1 = a.x2 + static_cast<size_t>(a.HC + s) * HE;
                        for (int32_t i = 0; i < HE; ++i) {
                            d0 += static_cast<double>(fn0[i]) * static_cast<double>(xt[i]);
                            d1 += static_cast<double>(fn1[i]) * static_cast<double>(xt[i]);
                        }
                    }
                    const float m0 = static_cast<float>(d0) * r_he;
                    const float m1 = static_cast<float>(d1) * r_he;
                    pre[static_cast<size_t>(s)] = sigf(m0 * a.x4[0] + a.x3[s]) + a.hc_eps;
                    a.out2[static_cast<size_t>(t) * a.HC + s] =
                        sigf(m1 * a.x4[1] + a.x3[a.HC + s]) * a.hc_mag + a.hc_eps;
                }
                std::fill(tmp.begin(), tmp.end(), 0.0f);
                for (int32_t s = 0; s < a.HC; ++s) {
                    const float ps = pre[static_cast<size_t>(s)];
                    const float *xs = xt + static_cast<size_t>(s) * a.E;
                    for (int32_t d = 0; d < a.E; ++d) tmp[static_cast<size_t>(d)] += ps * xs[d];
                }
                rms_row(tmp.data(), a.w, a.E, a.eps, a.out + static_cast<size_t>(t) * a.E);
            }
            return;
        }
        case q4_hy4_hc_post_norm: {
            const int32_t HE = a.HC * a.E;
            std::vector<float> yn(static_cast<size_t>(a.E));
            for (int32_t t = 0; t < a.T; ++t) {
                rms_row(a.x + static_cast<size_t>(t) * a.E, a.w, a.E, a.eps, yn.data());
                float *xt = a.out + static_cast<size_t>(t) * HE;
                for (int32_t s = 0; s < a.HC; ++s) {
                    const float ps = a.x2[static_cast<size_t>(t) * a.HC + s];
                    float *xs = xt + static_cast<size_t>(s) * a.E;
                    for (int32_t d = 0; d < a.E; ++d) xs[d] += ps * yn[static_cast<size_t>(d)];
                }
            }
            return;
        }
        case q4_hy4_hc_head: {
            const int32_t HE = a.HC * a.E;
            std::vector<float> tmp(static_cast<size_t>(a.E));
            for (int32_t t = 0; t < a.T; ++t) {
                const float *xt = a.x + static_cast<size_t>(t) * HE;
                double ss = 0.0;
                for (int32_t i = 0; i < HE; ++i) ss += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
                const float r_he = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(HE)) + a.eps);
                std::fill(tmp.begin(), tmp.end(), 0.0f);
                for (int32_t s = 0; s < a.HC; ++s) {
                    double d0 = 0.0;
                    if (a.mode == 1) {
                        d0 = static_cast<double>(a.x2[static_cast<size_t>(t) * a.HC + s]);
                    } else {
                        const float *fn0 = a.x2 + static_cast<size_t>(s) * HE;
                        for (int32_t i = 0; i < HE; ++i) d0 += static_cast<double>(fn0[i]) * static_cast<double>(xt[i]);
                    }
                    const float w_s = sigf(static_cast<float>(d0) * r_he * a.x4[0] + a.x3[s]) + a.hc_eps;
                    const float *xs = xt + static_cast<size_t>(s) * a.E;
                    for (int32_t d = 0; d < a.E; ++d) tmp[static_cast<size_t>(d)] += w_s * xs[d];
                }
                rms_row(tmp.data(), a.w, a.E, a.eps, a.out + static_cast<size_t>(t) * a.E);
            }
            return;
        }
        case q4_hy4_rms_norm: {
            for (int32_t t = 0; t < a.T; ++t) {
                rms_row(a.x + static_cast<size_t>(t) * a.E, a.w, a.E, a.eps, a.out + static_cast<size_t>(t) * a.E);
            }
            return;
        }
        case q4_hy4_accum_add: {
            const size_t n = static_cast<size_t>(a.T) * static_cast<size_t>(a.E);
            for (size_t i = 0; i < n; ++i) a.out[i] += a.routed_scale * a.x[i];
            return;
        }
        case q4_hy4_kv_store: {
            const int32_t KR = a.KL + a.ROT;
            std::vector<float> row(static_cast<size_t>(KR));
            for (int32_t t = 0; t < a.T; ++t) {
                const float *src = a.x + static_cast<size_t>(t) * KR;
                rms_row(src, a.w, a.KL, a.eps, row.data());
                for (int32_t p = 0; p < a.ROT / 2; ++p) {
                    float v0 = src[a.KL + 2 * p], v1 = src[a.KL + 2 * p + 1];
                    rope_pair(v0, v1, static_cast<float>(pos0 + t), p, a.ROT, a.rope_log_base);
                    row[static_cast<size_t>(a.KL + 2 * p)]     = v0;
                    row[static_cast<size_t>(a.KL + 2 * p + 1)] = v1;
                }
                const uint32_t pos = static_cast<uint32_t>(pos0 + t);
                if (a.kv_fmt == 0) {
                    std::memcpy(a.state + static_cast<size_t>(pos) * KR, row.data(),
                                static_cast<size_t>(KR) * sizeof(float));
                } else {
                    const maya_kv_format fmt = (a.kv_fmt == 1) ? MAYA_KV_F16 : MAYA_KV_FP8;
                    const size_t rb = maya::kv::GpuStore::elem_bytes_for(fmt, static_cast<uint32_t>(KR));
                    uint8_t *dst = reinterpret_cast<uint8_t *>(a.state) + static_cast<size_t>(pos) * rb;
                    maya::kv::GpuStore::encode_row_host(fmt, static_cast<uint32_t>(KR), row.data(), dst);
                }
            }
            return;
        }
        case q4_hy4_head_mm: {
            std::vector<float> wrow(static_cast<size_t>(a.w_g.n_in));
            for (int32_t t = 0; t < a.T; ++t) {
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *xh = a.x + (static_cast<size_t>(t) * a.H + h) * a.ldx_h;
                    float *yh       = a.out + (static_cast<size_t>(t) * a.H + h) * a.ldy_h;
                    const uint8_t *wh = a.w_g.data + static_cast<size_t>(h) * a.w_g.expert_stride;
                    for (int32_t o = 0; o < a.w_g.n_out; ++o) {
                        const uint8_t *rp = wh + static_cast<size_t>(o) * a.w_g.row_bytes;
                        const float *wf = nullptr;
                        if (a.w_g.type == q4::T_F32) {
                            wf = reinterpret_cast<const float *>(rp);
                        } else {
                            q4::dequantize_row(a.w_g.type, rp, wrow.data(), static_cast<int64_t>(a.w_g.n_in));
                            wf = wrow.data();
                        }
                        double acc = 0.0;
                        for (int32_t i = 0; i < a.w_g.n_in; ++i) {
                            acc += static_cast<double>(wf[i]) * static_cast<double>(xh[i]);
                        }
                        yh[o] = static_cast<float>(acc);
                    }
                }
            }
            return;
        }
        case q4_hy4_rope_split_q: {
            const int32_t KR   = a.KL + a.ROT;
            const int32_t NOPE = a.KM - a.ROT;
            for (int32_t t = 0; t < a.T; ++t) {
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *qh = a.x + (static_cast<size_t>(t) * a.H + h) * a.KM;
                    float *qch      = a.out + (static_cast<size_t>(t) * a.H + h) * KR;
                    for (int32_t p = 0; p < a.ROT / 2; ++p) {
                        float v0 = qh[NOPE + 2 * p], v1 = qh[NOPE + 2 * p + 1];
                        rope_pair(v0, v1, static_cast<float>(pos0 + t), p, a.ROT, a.rope_log_base);
                        qch[a.KL + 2 * p]     = v0;
                        qch[a.KL + 2 * p + 1] = v1;
                    }
                }
            }
            return;
        }
        case q4_hy4_mla_attn: {
            const int32_t KR = a.KL + a.ROT;
            std::vector<float> kdec(static_cast<size_t>(KR));
            const maya_kv_format fmt = (a.kv_fmt == 0) ? MAYA_KV_F32 : ((a.kv_fmt == 1) ? MAYA_KV_F16 : MAYA_KV_FP8);
            const size_t rb = maya::kv::GpuStore::elem_bytes_for(fmt, static_cast<uint32_t>(KR));
            auto attend_j = [&](const float *qh, float *oh, int32_t j, bool &has_m, float &m, float &denom) {
                const float *kr = nullptr;
                if (a.kv_fmt == 0) {
                    kr = a.state + static_cast<size_t>(j) * KR;
                } else {
                    const uint8_t *src = reinterpret_cast<const uint8_t *>(a.state) + static_cast<size_t>(j) * rb;
                    maya::kv::GpuStore::decode_row_host(fmt, static_cast<uint32_t>(KR), src, kdec.data());
                    kr = kdec.data();
                }
                double dot = 0.0;
                for (int32_t i = 0; i < KR; ++i) dot += static_cast<double>(qh[i]) * static_cast<double>(kr[i]);
                const float score = static_cast<float>(dot) * a.attn_scale;
                float alpha = 1.0f, wj = 0.0f;
                if (!has_m) {
                    m = score; denom = 1.0f; alpha = 0.0f; wj = 1.0f; has_m = true;
                } else if (score > m) {
                    alpha = std::exp(m - score);
                    denom = denom * alpha + 1.0f;
                    m = score;
                    wj = 1.0f;
                } else {
                    wj = std::exp(score - m);
                    denom += wj;
                }
                for (int32_t i = 0; i < a.KL; ++i) oh[i] = oh[i] * alpha + wj * kr[i];
            };
            for (int32_t t = 0; t < a.T; ++t) {
                const int32_t pos    = pos0 + t;
                const int32_t swa_lo = (a.N_SWA > 0 && pos + 1 > a.N_SWA) ? (pos + 1 - a.N_SWA) : 0;
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *qh = a.x + (static_cast<size_t>(t) * a.H + h) * KR;
                    float *oh       = a.out + (static_cast<size_t>(t) * a.H + h) * a.KL;
                    bool has_m      = (a.w != nullptr);
                    float m         = has_m ? a.w[h] : -std::numeric_limits<float>::infinity();
                    float denom     = has_m ? 1.0f : 0.0f;
                    std::fill(oh, oh + a.KL, 0.0f);
                    if (a.mode == 1 && a.sel_idx != nullptr && a.sel_nk != nullptr) {
                        const int32_t nk = a.sel_nk[t];
                        const int32_t *idx = a.sel_idx + static_cast<size_t>(t) * static_cast<size_t>(a.ldk);
                        for (int32_t k = 0; k < nk; ++k) {
                            attend_j(qh, oh, idx[k], has_m, m, denom);
                        }
                    } else {
                        for (int32_t j = swa_lo; j <= pos; ++j) {
                            attend_j(qh, oh, j, has_m, m, denom);
                        }
                    }
                    const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                    for (int32_t i = 0; i < a.KL; ++i) oh[i] *= inv_d;
                }
            }
            return;
        }
        case q4_hy4_sigmoid_mul: {
            const size_t n = static_cast<size_t>(a.T) * static_cast<size_t>(a.E);
            for (size_t i = 0; i < n; ++i) a.out[i] *= sigf(a.x[i]);
            return;
        }
        case q4_hy4_swiglu_clamp: {
            const size_t n = static_cast<size_t>(a.T) * static_cast<size_t>(a.E);
            for (size_t i = 0; i < n; ++i) {
                float gv = a.x[i], uv = a.x2[i];
                if (a.clamp_limit > 0.0f) {
                    gv = std::min(gv, a.clamp_limit);
                    uv = std::max(-a.clamp_limit, std::min(a.clamp_limit, uv));
                }
                a.out[i] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
            return;
        }
        default:
            throw q4::error("CpuMultiDeviceOps: unsupported hy4_ext op " + std::to_string(a.op));
        }
    }

    bool argmax_rows(const q4_launch &, const float *logits_dev, int32_t rows, int32_t cols,
                     void *, int32_t *out_dev) override {
        for (int32_t r = 0; r < rows; ++r) {
            const float *row = logits_dev + static_cast<size_t>(r) * static_cast<size_t>(cols);
            int32_t best = 0;
            float mx = row[0];
            for (int32_t c = 1; c < cols; ++c) {
                if (row[c] > mx) {
                    mx = row[c];
                    best = c;
                }
            }
            out_dev[r] = best;
        }
        return true;
    }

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
    void ds4_ext(const q4_launch &, const q4a_ds4 &) override {}
    void ik2_ext(const q4_launch &, const q4a_ik2 &) override {}
    void selftest(const q4_launch &, const q4a_selftest &) override {}

    int64_t live_allocs = 0;
    uint64_t peer_copies = 0;
    size_t live_event_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return live_events_.size();
    }

private:
    std::vector<q4_dev_info> infos_;
    mutable std::mutex mu_;
    std::unordered_map<void *, std::pair<int, q4_mem>> allocs_;
    std::unordered_map<int, int> live_events_;
    int next_ev_ = 1;
};

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return 1e9;
    double ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        ma = std::max(ma, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return ma;
}

uint32_t greedy_argmax(const std::vector<float> &v) {
    require(!v.empty(), "empty logits");
    uint32_t best = 0;
    float mx = v[0];
    for (uint32_t i = 1; i < static_cast<uint32_t>(v.size()); ++i) {
        if (v[i] > mx) {
            mx = v[i];
            best = i;
        }
    }
    return best;
}

struct DraftOut {
    int32_t n = 0;
    std::vector<int32_t> toks;
    std::vector<float> probs;
};

// Run 1-GPU vs 3-stage heterogeneous pipeline layer-split parity + window_keep + reset.
void run_3stage_suite(q4_dev_ops &ops, const std::vector<int> &stage_devs, const std::string &model_path,
                      const std::string &dfly_path, const std::vector<int32_t> &remote_targets,
                      bool lm_head_on_lead, bool attach_before_roles, const std::string &label) {
    std::printf("\n[%s] lm_head_on_lead=%d attach_before_roles=%d\n",
                label.c_str(), lm_head_on_lead ? 1 : 0, attach_before_roles ? 1 : 0);

    auto src   = maya::loader::gguf_source::open(model_path);
    auto files = maya::loader::make_model_files(*src);
    static const auto reg = maya::loader::builtin_registry({});
    maya_file_view view{};
    view.struct_size  = sizeof view;
    view.format       = "gguf";
    view.architecture = src->architecture().c_str();
    auto mod  = reg.select(view);
    auto inst = maya::loader::create(mod, nullptr, &files->files);
    auto geom = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, "bind hy4");

    // 1-GPU unsplit reference with DFly2.1 attached
    auto ref = std::make_unique<maya::e2e::gpu_model>(
        mod, inst.get(), *src, binder, files->files.n_layer, geom, ops, stage_devs[0], /*repeatable=*/true);
    ref->attach_dfly2(dfly_path);
    ref->set_dfly2_active(true, false);

    // 3 heterogeneous stages: [0, 2) / [2, 4) / [4, 6)
    const uint32_t begins[3] = {0u, 2u, 4u};
    const uint32_t ends[3]   = {2u, 4u, 6u};
    const size_t head_idx    = lm_head_on_lead ? 0u : 2u;

    std::vector<std::unique_ptr<maya::e2e::gpu_model>> stages;
    std::vector<maya::e2e::gpu_model *> raw_stages;
    for (size_t s = 0; s < 3u; ++s) {
        auto st = std::make_unique<maya::e2e::gpu_model>(
            mod, inst.get(), *src, binder, files->files.n_layer, geom, ops, stage_devs[s], /*repeatable=*/true);
        const bool is_first = (s == 0u);
        const bool is_last  = (s == 2u);
        const bool holds_h  = (s == head_idx);
        if (attach_before_roles && holds_h) {
            st->attach_dfly2(dfly_path);
            st->set_dfly2_active(true, false);
        }
        st->set_stage_roles(begins[s], ends[s], is_first, is_last, holds_h);
        if (!attach_before_roles && holds_h) {
            st->attach_dfly2(dfly_path);
            st->set_dfly2_active(true, false);
        }
        raw_stages.push_back(st.get());
        stages.push_back(std::move(st));
    }

    auto stream_remote_taps = [&](uint32_t pos0, uint32_t cnt) {
        for (size_t s = 0; s < 3u; ++s) {
            if (s == head_idx) continue;
            (void)stages[head_idx]->hy4_stream_dfly2_taps_from(*stages[s], stage_devs[s], pos0, cnt);
        }
    };

    auto step_3stage = [&](const std::vector<uint32_t> &toks, std::vector<float> &logits_out) {
        const uint32_t pos0 = stages[0]->position();
        maya::e2e::multi_stage_exec_options eopt{};
        eopt.ping_pong_min_tokens = 64u;
        eopt.lm_head_on_lead      = lm_head_on_lead;
        eopt.sync_yoco_kv         = true;
        maya::e2e::run_multistage_step(ops, raw_stages, stage_devs, toks.data(),
                                       static_cast<uint32_t>(toks.size()), false, true, nullptr, &logits_out, eopt);
        stream_remote_taps(pos0, static_cast<uint32_t>(toks.size()));
    };

    auto draft_of = [](maya::e2e::gpu_model &m, uint32_t anchor) -> DraftOut {
        DraftOut d;
        d.n = m.draft_mtp(anchor, 4, 0.0f, d.toks, d.probs);
        return d;
    };

    // 1. Prefill T=5
    const std::vector<uint32_t> prompt = {3u, 11u, 19u, 27u, 35u};
    std::vector<float> ref_log, s3_log;
    ref_log = ref->forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
    step_3stage(prompt, s3_log);
    check(max_abs_diff(ref_log, s3_log) < 1e-5, label + ": prefill logits max_abs < 1e-5");

    // 2. Greedy decode 3 steps + DFly2.1 draft parity at each step
    uint32_t tok = greedy_argmax(ref_log);
    check(tok == greedy_argmax(s3_log), label + ": prefill greedy argmax exact match");
    for (int step = 0; step < 3; ++step) {
        const DraftOut rd = draft_of(*ref, tok);
        const DraftOut sd = draft_of(*stages[head_idx], tok);
        check(rd.n > 0 && rd.n == sd.n && rd.toks == sd.toks && max_abs_diff(rd.probs, sd.probs) < 1e-5,
              label + ": step " + std::to_string(step) + " DFly2.1 draft bit-exact parity (n=" +
                  std::to_string(sd.n) + ")");
        std::vector<uint32_t> one = {tok};
        ref_log = ref->forward(one.data(), 1u);
        step_3stage(one, s3_log);
        check(max_abs_diff(ref_log, s3_log) < 1e-5 && greedy_argmax(ref_log) == greedy_argmax(s3_log),
              label + ": decode step " + std::to_string(step) + " logits & argmax exact");
        tok = greedy_argmax(ref_log);
    }

    // Verify remote shadow KV rows were actually streamed for every remote target layer
    const uint32_t cur_pos = stages[head_idx]->position();
    check(stages[head_idx]->hy4_dfly2_shadow_rows() > 0u, label + ": hy4_dfly2_shadow_rows > 0");
    for (int32_t rt : remote_targets) {
        const uint32_t clen = stages[head_idx]->hy4_dfly2_shadow_committed_len(rt);
        check(clen == cur_pos,
              label + ": remote target layer " + std::to_string(rt) + " shadow len == " + std::to_string(cur_pos) +
                  " (got " + std::to_string(clen) + ")");
    }

    // 3. Verify-window (run_stage_prefill_all) + window_keep rollback + re-draft parity (last-stage-head mode)
    if (!lm_head_on_lead) {
        const std::vector<uint32_t> ver_toks = {tok, (tok + 1u) % 64u, (tok + 2u) % 64u, (tok + 3u) % 64u};
        const uint32_t pos0 = stages[0]->position();
        std::vector<float> ref_all, s3_all;
        std::vector<int32_t> ref_am, s3_am;
        ref->forward_all(ver_toks.data(), static_cast<uint32_t>(ver_toks.size()), /*record_window=*/true,
                         &ref_all, &ref_am);

        for (auto &st : stages) st->prepare_stage_step(ver_toks.data(), static_cast<uint32_t>(ver_toks.size()));
        for (size_t s = 0; s < 3u; ++s) {
            if (s > 0u) {
                ops.copy_peer(stage_devs[s], stages[s]->stage_stream_ptr(),
                              stage_devs[s - 1u], stages[s - 1u]->stage_stream_ptr(),
                              ver_toks.size() * stages[s]->stage_stream_row_bytes());
            }
            const bool is_last = (s == 2u);
            stages[s]->run_stage_prefill_all(ver_toks.data(), static_cast<uint32_t>(ver_toks.size()),
                                             /*record_window=*/true,
                                             is_last ? &s3_all : nullptr, is_last ? &s3_am : nullptr);
        }
        stream_remote_taps(pos0, static_cast<uint32_t>(ver_toks.size()));
        check(ref_am == s3_am && max_abs_diff(ref_all, s3_all) < 1e-5,
              label + ": verify-window (run_stage_prefill_all) exact match");

        // Roll back 2 tokens via window_keep
        const uint32_t keep_pos = pos0 + 2u;
        ref->window_keep(keep_pos);
        for (auto &st : stages) st->window_keep(keep_pos);
        for (int32_t rt : remote_targets) {
            const uint32_t clen = stages[head_idx]->hy4_dfly2_shadow_committed_len(rt);
            check(clen == keep_pos,
                  label + ": after window_keep(" + std::to_string(keep_pos) + ") remote layer " +
                      std::to_string(rt) + " shadow len == keep_pos (got " + std::to_string(clen) + ")");
        }
        const uint32_t keep_anchor = static_cast<uint32_t>(ref_am[1]);
        const DraftOut rd_rb = draft_of(*ref, keep_anchor);
        const DraftOut sd_rb = draft_of(*stages[head_idx], keep_anchor);
        check(rd_rb.n > 0 && rd_rb.n == sd_rb.n && rd_rb.toks == sd_rb.toks &&
                  max_abs_diff(rd_rb.probs, sd_rb.probs) < 1e-5,
              label + ": post-window_keep DFly2.1 draft bit-exact parity");
    }

    // 4. Reset + second sequence parity
    ref->reset();
    for (auto &st : stages) st->reset();
    for (int32_t rt : remote_targets) {
        check(stages[head_idx]->hy4_dfly2_shadow_committed_len(rt) == 0u,
              label + ": after reset() remote layer " + std::to_string(rt) + " shadow len == 0");
    }
    const std::vector<uint32_t> prompt2 = {7u, 13u, 29u};
    ref_log = ref->forward(prompt2.data(), static_cast<uint32_t>(prompt2.size()));
    step_3stage(prompt2, s3_log);
    const uint32_t tok2 = greedy_argmax(ref_log);
    const DraftOut rd2  = draft_of(*ref, tok2);
    const DraftOut sd2  = draft_of(*stages[head_idx], tok2);
    check(max_abs_diff(ref_log, s3_log) < 1e-5 && rd2.n > 0 && rd2.n == sd2.n && rd2.toks == sd2.toks &&
              max_abs_diff(rd2.probs, sd2.probs) < 1e-5,
          label + ": post-reset second sequence prefill & DFly2.1 draft bit-exact parity");
}

}  // namespace

int main() {
    std::printf("=== test_hy4_layersplit_dfly2 (3-stage heterogeneous pipeline DFly2.1) ===\n");
    try {
        ScopedTempDir tmp("hy4_ls_dfly2");
        const std::string model_path = tmp.file("hy4_6layer.gguf");
        const std::string dfly_last  = tmp.file("dfly21_last_head.dfly2");
        const std::string dfly_lead  = tmp.file("dfly21_lead_head.dfly2");
        write_hy4_6layer_fixture(model_path);
        // Targets {2, 3, 5}: layers 2,3 on Stage 1 (remote), layer 5 on Stage 2 (local head stage)
        write_dfly2_fixture(dfly_last, {2, 3, 5});
        // Targets {0, 3, 5}: layer 0 on Stage 0 (local head stage), layer 3 on Stage 1, layer 5 on Stage 2
        write_dfly2_fixture(dfly_lead, {0, 3, 5});

        // CPU-EMU 3 heterogeneous virtual devices (24 GiB + 16 GiB + 11 GiB)
        {
            std::vector<q4_dev_info> infos(3);
            infos[0].name = "EMU-24GB"; infos[0].mem_total = 24ull << 30; infos[0].mem_free = 23ull << 30;
            infos[1].name = "EMU-16GB"; infos[1].mem_total = 16ull << 30; infos[1].mem_free = 15ull << 30;
            infos[2].name = "EMU-11GB"; infos[2].mem_total = 11ull << 30; infos[2].mem_free = 10ull << 30;
            CpuMultiDeviceOps emu_ops(infos);
            const std::vector<int> devs = {0, 1, 2};

            run_3stage_suite(emu_ops, devs, model_path, dfly_last, {2, 3},
                             /*lm_head_on_lead=*/false, /*attach_before_roles=*/false, "CPU-EMU 3-stage head=stage2");
            run_3stage_suite(emu_ops, devs, model_path, dfly_last, {2, 3},
                             /*lm_head_on_lead=*/false, /*attach_before_roles=*/true, "CPU-EMU 3-stage attach-before-roles");
            run_3stage_suite(emu_ops, devs, model_path, dfly_lead, {3, 5},
                             /*lm_head_on_lead=*/true, /*attach_before_roles=*/false, "CPU-EMU 3-stage lm_head_on_lead");

            check(emu_ops.live_allocs == 0,
                  "CPU-EMU live_allocs == 0 (got " + std::to_string(emu_ops.live_allocs) + ")");
            check(emu_ops.live_event_count() == 0u,
                  "CPU-EMU live_events == 0 (got " + std::to_string(emu_ops.live_event_count()) + ")");
        }

#if defined(Q4_TEST_WITH_GPU)
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (gpu_ops) {
            const auto probed = q4::probe_backend(gpu_ops);
            const int ndev = static_cast<int>(probed.size());
            if (ndev >= 1) {
                std::vector<int> phys_devs;
                for (int i = 0; i < std::min(ndev, 3); ++i) phys_devs.push_back(i);
                q4::gpu_backend_options gopt{};
                gopt.devices    = phys_devs;
                gopt.repeatable = true;
                auto ops = q4::open_backend(gpu_ops, gopt);
                const int n_open = ops->n_devices();
                const std::vector<int> sdevs = {0, (n_open >= 2 ? 1 : 0), (n_open >= 3 ? 2 : (n_open >= 2 ? 1 : 0))};
                run_3stage_suite(*ops, sdevs, model_path, dfly_last, {2, 3},
                                 /*lm_head_on_lead=*/false, /*attach_before_roles=*/false,
                                 "LIVE-GPU 3-stage head=stage2");
                run_3stage_suite(*ops, sdevs, model_path, dfly_lead, {3, 5},
                                 /*lm_head_on_lead=*/true, /*attach_before_roles=*/false,
                                 "LIVE-GPU 3-stage lm_head_on_lead");
            } else {
                std::printf("\n[LIVE-GPU] 0 CUDA/HIP devices visible on this host; CPU-EMU suite verified above.\n");
            }
        }
#endif

        const uint64_t live = maya::e2e::gpu_model::global_live_allocs();
        check(live == 0u, "global_live_allocs() == 0 (got " + std::to_string(live) + ")");
    } catch (const std::exception &e) {
        std::printf("  EXCEPTION: %s\n", e.what());
        return 1;
    }

    std::printf("\n=== test_hy4_layersplit_dfly2: %s (%d failures) ===\n", g_fail == 0 ? "ALL PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
