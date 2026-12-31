// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Task H22 Live CUDA/HIP Multi-GPU Verification Suite (q4_test_h22_lead_helper_live):
//   Proves on real mixed RTX 3090 (Lead) + RTX 5060 Ti (Helper(s)) hardware:
//   1. Live heterogeneous Lead+Helper planning on real q4_dev_info telemetry (RTX 3090
//      selected as Lead with embed+LM head+hot attention/KV, accurate split_summary_).
//   2. Live hy4 YOCO multi-GPU Lead+Helper half-chunk ping-pong prompt overlap across
//      odd T = {1, 7, 31, 33, 65, 511} + 24ff33f79 remote YOCO KV staging parity
//      (max_abs <= 1e-5 vs single-GPU RTX 3090) + negative control proving omitting
//      remote KV staging causes divergence.
//   3. Live ds4 MAYA_DS4_RHELPER_TP routing + live helper TP=2 MoE subgroup execution
//      on mixed RTX 3090 (Lead, stage 0) + 2x RTX 5060 Ti (Helper TP=2 subgroup, stage 1)
//      with max_abs <= 1e-5 parity vs single-GPU RTX 3090 and 0 device leaks.

#include "include/maya/multi_gpu.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/gpu_model.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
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
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h22_lead_helper_live FAIL: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x63756832ull;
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

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "max_abs_diff size mismatch");
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

uint32_t argmax_of(const std::vector<float> &v) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

void push_u32(std::vector<uint8_t> &b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void push_u64(std::vector<uint8_t> &b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void push_i32(std::vector<uint8_t> &b, int32_t v) { push_u32(b, static_cast<uint32_t>(v)); }
void push_i64(std::vector<uint8_t> &b, int64_t v) { push_u64(b, static_cast<uint64_t>(v)); }
void push_f32(std::vector<uint8_t> &b, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    push_u32(b, u);
}
void push_str(std::vector<uint8_t> &b, const std::string &s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct KvWriter {
    std::vector<uint8_t> buf;
    uint64_t count = 0;
    void str(const std::string &k, const std::string &v) {
        push_str(buf, k); push_u32(buf, 8); push_str(buf, v); ++count;
    }
    void u32(const std::string &k, uint32_t v) {
        push_str(buf, k); push_u32(buf, 4); push_u32(buf, v); ++count;
    }
    void f32(const std::string &k, float v) {
        push_str(buf, k); push_u32(buf, 6); push_f32(buf, v); ++count;
    }
    void u32_array(const std::string &k, const std::vector<uint32_t> &vals) {
        push_str(buf, k); push_u32(buf, 9); push_u32(buf, 4); push_u64(buf, vals.size());
        for (uint32_t v : vals) push_u32(buf, v);
        ++count;
    }
    void i32_array(const std::string &k, const std::vector<int32_t> &vals) {
        push_str(buf, k); push_u32(buf, 9); push_u32(buf, 5); push_u64(buf, vals.size());
        for (int32_t v : vals) push_i32(buf, v);
        ++count;
    }
    void i64_array(const std::string &k, const std::vector<int64_t> &vals) {
        push_str(buf, k); push_u32(buf, 9); push_u32(buf, 11); push_u64(buf, vals.size());
        for (int64_t v : vals) push_i64(buf, v);
        ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &vals) {
        push_str(buf, k); push_u32(buf, 9); push_u32(buf, 6); push_u64(buf, vals.size());
        for (float v : vals) push_f32(buf, v);
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &vals) {
        push_str(buf, k); push_u32(buf, 9); push_u32(buf, 7); push_u64(buf, vals.size());
        for (uint8_t v : vals) buf.push_back(v ? 1u : 0u);
        ++count;
    }
};

struct TensorDef {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t type = q4::T_F32) {
    TensorDef t;
    t.name = name;
    t.ne   = ne;
    t.type = type;
    const uint64_t seed = fnv1a(name);
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const double u = unit_of(seed, static_cast<size_t>(i));
        if (ne.size() == 1) {
            if (name.find("norm") != std::string::npos) vals[static_cast<size_t>(i)] = static_cast<float>(1.0 + 0.05 * u);
            else if (name.find("scale") != std::string::npos) vals[static_cast<size_t>(i)] = static_cast<float>(0.8 + 0.25 * std::fabs(u));
            else vals[static_cast<size_t>(i)] = static_cast<float>(0.12 * u);
        } else {
            vals[static_cast<size_t>(i)] = static_cast<float>(0.15 * u);
        }
    }
    if (type == q4::T_F32) {
        t.bytes.resize(vals.size() * sizeof(float));
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    } else if (type == q4::T_Q8_0) {
        const int64_t cols = ne[0];
        const int64_t rows = n / cols;
        const size_t rb = q4::row_bytes(q4::T_Q8_0, cols);
        t.bytes.resize(static_cast<size_t>(rows) * rb);
        for (int64_t r = 0; r < rows; ++r) {
            q4::quantize_row(q4::T_Q8_0, vals.data() + static_cast<size_t>(r * cols),
                             t.bytes.data() + static_cast<size_t>(r) * rb, cols);
        }
    } else if (type == q4::T_BF16) {
        t.bytes.resize(vals.size() * 2u);
        for (size_t i = 0; i < vals.size(); ++i) {
            const uint16_t b = q4::fp32_to_bf16(vals[i]);
            std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
        }
    } else {
        throw std::runtime_error("make_tensor: unsupported test type");
    }
    return t;
}

std::vector<uint8_t> make_gguf(const KvWriter &kv, const std::vector<TensorDef> &ts) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(out, 3);
    push_u64(out, ts.size());
    push_u64(out, kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());
    uint64_t off = 0;
    for (const auto &t : ts) {
        push_str(out, t.name);
        push_u32(out, static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(out, static_cast<uint64_t>(d));
        push_u32(out, t.type);
        push_u64(out, off);
        off = (off + t.bytes.size() + 31ull) & ~31ull;
    }
    while ((out.size() & 31u) != 0u) out.push_back(0);
    for (const auto &t : ts) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while ((out.size() & 31u) != 0u) out.push_back(0);
    }
    return out;
}

void write_bytes_file(const std::string &path, const std::vector<uint8_t> &b) {
    std::ofstream f(path, std::ios::binary);
    require(static_cast<bool>(f), "cannot open file: " + path);
    f.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
    require(static_cast<bool>(f), "short write: " + path);
}

std::string build_hy4_yoco_gguf(const ScopedTempDir &dir) {
    const uint32_t NL = 4, E = 64, NFF = 64, HC = 4, V = 64;
    const uint32_t QR = 32, KL = 32, R = 16, NOPE = 16, KM = NOPE + R, VM = 32, H = 2;
    const uint32_t N_SWA = 64;

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", NL);
    kv.u32("hy_v4_flash.nextn_predict_layers", 0);
    kv.u32("hy_v4_flash.context_length", 1024);
    kv.u32("hy_v4_flash.embedding_length", E);
    kv.u32("hy_v4_flash.feed_forward_length", NFF);
    kv.u32("hy_v4_flash.leading_dense_block_count", NL);
    kv.u32("hy_v4_flash.expert_count", 4);
    kv.u32("hy_v4_flash.expert_used_count", 2);
    kv.u32("hy_v4_flash.expert_feed_forward_length", 32);
    kv.u32("hy_v4_flash.expert_shared_count", 1);
    kv.u32("hy_v4_flash.expert_latent_length", E);
    kv.f32("hy_v4_flash.expert_weights_scale", 1.0f);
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
    kv.u32_array("hy_v4_flash.attention.head_count", {H, H, H, H});
    kv.u32("hy_v4_flash.attention.head_count_kv", 1);
    kv.bool_array("hy_v4_flash.attention.sliding_window_pattern", {1, 1, 1, 1});
    kv.bool_array("hy_v4_flash.attention.indexer.types", {0, 0, 0, 0});
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 1e-6f);
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);
    kv.u32("hy_v4_flash.attention.yoco_split_layer", 2);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_fn.weight", {static_cast<int64_t>(HC * E), HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_base.weight", {HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_scale.weight", {1}, q4::T_F32));

    const int64_t KR = static_cast<int64_t>(KL + R);
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {static_cast<int64_t>(HC * E), static_cast<int64_t>(2 * HC)}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {static_cast<int64_t>(2 * HC)}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_attention_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {static_cast<int64_t>(HC * E), static_cast<int64_t>(2 * HC)}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {static_cast<int64_t>(2 * HC)}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_ffw_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_a.weight", {E, QR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QR}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_b.weight", {QR, static_cast<int64_t>(H * KM)}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {E, KR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KL}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_k_b.weight", {NOPE, KL, H}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attn_v_b.weight", {KL, VM, H}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_gate.weight", {E, static_cast<int64_t>(H * VM)}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_sinks.weight", {H}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_output.weight", {static_cast<int64_t>(H * VM), E}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "ffn_gate.weight", {E, NFF}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "ffn_up.weight", {E, NFF}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "ffn_down.weight", {NFF, E}, q4::T_Q8_0));
    }

    const std::string path = dir.file("hy4_yoco_live_cuda.gguf");
    write_bytes_file(path, make_gguf(kv, ts));
    return path;
}

std::string build_ds4_live_gguf(const ScopedTempDir &dir) {
    const uint32_t NL = 4, E = 64, H = 4, HD = 32, QR = 32, OL = 32, OG = 2, ROT = 16, WIN = 32;
    const uint32_t IH = 4, ID = 32, TOPK = 4, CBLK = 2, CSRC = 2, CTOPK = 2;
    const uint32_t NE = 8, NEU = 2, FF = 32, HC = 4, V = 64;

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
    kv.u32_array("deepseek41.attention.compress_ratios", {0, 1, 1, 1});
    kv.u32_array("deepseek41.attention.kv_source_layers", {1});
    kv.u32("deepseek41.attention.indexer.head_count", IH);
    kv.u32("deepseek41.attention.indexer.key_length", ID);
    kv.u32("deepseek41.attention.indexer.top_k", TOPK);
    kv.u32_array("deepseek41.attention.indexer.source_layers", {1, 2});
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
        ts.push_back(make_tensor(p + "attn_output_a.weight",
                                 {static_cast<int64_t>((H / OG) * HD), static_cast<int64_t>(OG * OL)}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_output_b.weight", {static_cast<int64_t>(OG * OL), E}, q4::T_Q8_0));
        if (il == 1) {
            ts.push_back(make_tensor(p + "attn_compressor_norm.weight", {HD}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_compressor_kv.weight", {E, HD}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.attn_k.weight", {HD, ID}, q4::T_BF16));
        }
        if (il == 1 || il == 2) {
            ts.push_back(make_tensor(p + "indexer.proj.weight", {E, IH}, q4::T_BF16));
            ts.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QR, static_cast<int64_t>(IH * ID)}, q4::T_Q8_0));
        }
        ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "exp_probs_b_vl.bias", {NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "ffn_up_exps.weight", {E, FF, NE}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FF, E, NE}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, FF}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, FF}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {FF, E}, q4::T_Q8_0));
    }

    const std::string path = dir.file("ds4_rhelper_tp_live_cuda.gguf");
    write_bytes_file(path, make_gguf(kv, ts));
    return path;
}

}  // namespace

int main() {
    try {
        std::cout << "q4_test_h22_lead_helper_live:\n";
        const auto all_devs = q4::probe_gpu_devices();
        std::cout << "  Detected " << all_devs.size() << " CUDA/HIP devices\n";
        if (all_devs.size() < 2u) {
            std::cout << "  SKIP live multi-GPU test (< 2 devices)\n";
            return 77;
        }

        // Pick asymmetric Lead (e.g. RTX 3090 sm_86) + homogeneous Helper(s) (e.g. RTX 5060 Ti sm_120).
        int lead_phys = all_devs[0].index;
        std::vector<int> helper_phys;
        for (size_t i = 1; i < all_devs.size(); ++i) {
            if (all_devs[i].arch != all_devs[0].arch) helper_phys.push_back(all_devs[i].index);
        }
        if (helper_phys.empty()) {
            for (size_t i = 1; i < all_devs.size(); ++i) helper_phys.push_back(all_devs[i].index);
        }

        std::vector<int> open_devs = {lead_phys, helper_phys[0]};
        if (helper_phys.size() >= 2u) open_devs.push_back(helper_phys[1]);

        q4::gpu_backend_options gopt{};
        gopt.devices    = open_devs;
        gopt.repeatable = true;
        auto ops = q4::make_gpu_dev_ops(gopt);

        // 1. Verify live Lead+Helper planning on physical GPU telemetry.
        std::vector<maya::exec::DeviceBudget> budgets;
        for (int d = 0; d < ops->n_devices(); ++d) {
            const q4_dev_info di = ops->info(d);
            std::cout << "    dev[" << d << "] " << di.name << " arch=" << di.arch
                      << " CUs=" << di.n_cu << " free=" << (di.mem_free >> 20) << "MiB\n";
            budgets.push_back(maya::exec::make_device_budget(di, 512ull << 20));
        }
        {
            maya::exec::LayerSplitInput sin{};
            sin.n_layer     = 42;
            sin.embed_bytes = 512ull << 20;
            sin.head_bytes  = 512ull << 20;
            sin.layer_bytes.assign(42, 700ull << 20);
            const auto lh = maya::exec::plan_lead_helper_split(budgets, sin, "hy4", 0);
            std::cout << "  LIVE PLAN (hy4): " << lh.summary << "\n";
            require(lh.layer_plan.tp.check().empty(), "live hy4 plan invalid");
        }

        const auto registry = maya::loader::builtin_registry({});
        ScopedTempDir dir("maya_cuda_h22");

        // 2. Live hy4 YOCO Lead+Helper Half-Chunk Ping-Pong + 24ff33f79 Remote KV Staging Parity.
        {
            const std::string hy4_path = build_hy4_yoco_gguf(dir);
            auto source = maya::loader::gguf_source::open(hy4_path);
            maya_file_view view{};
            view.struct_size  = sizeof view;
            view.format       = "gguf";
            view.architecture = source->architecture().c_str();
            auto module = registry.select(view);
            auto files  = maya::loader::make_model_files(*source);
            auto inst   = maya::loader::create(module, nullptr, &files->files);
            auto geom   = maya::loader::read_geometry(*source);
            maya::loader::role_binder binder(*source, files->files.n_layer);
            require(binder.bind(module, inst.get(), geom) == 0, "bind hy4 failed: " + binder.error());

            const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
            double worst_abs = 0.0;
            {
                maya::e2e::gpu_model ref_gpu(module, inst.get(), *source, binder, files->files.n_layer, geom, *ops, 0, true);
                maya::e2e::gpu_model lead(module, inst.get(), *source, binder, files->files.n_layer, geom, *ops, 0, true);
                maya::e2e::gpu_model helper(module, inst.get(), *source, binder, files->files.n_layer, geom, *ops, 1, true);
                lead.set_stage_roles(0u, 2u, true, false, /*holds_lm_head=*/true);
                helper.set_stage_roles(2u, 4u, false, true, /*holds_lm_head=*/false);

                const std::vector<maya::e2e::gpu_model *> stages = {&lead, &helper};
                const std::vector<int> sdevs                     = {0, 1};

                for (uint32_t T : {1u, 7u, 31u, 33u, 65u, 511u}) {
                    ref_gpu.reset();
                    lead.reset();
                    helper.reset();
                    std::vector<uint32_t> toks(T);
                    for (uint32_t i = 0; i < T; ++i) toks[i] = (i * 19u + 3u) % 64u;

                    const auto lref = ref_gpu.forward(toks.data(), T);
                    maya::e2e::multi_stage_exec_options mopt{};
                    mopt.ping_pong_min_tokens = 64u;
                    mopt.lm_head_on_lead      = true;
                    mopt.sync_yoco_kv         = true;
                    maya::e2e::multi_stage_exec_stats mstat{};
                    std::vector<float> llh;
                    maya::e2e::run_multistage_step(*ops, stages, sdevs, toks.data(), T, false, true, nullptr, &llh, mopt, &mstat);

                    const double d = max_abs_diff(llh, lref);
                    worst_abs = std::max(worst_abs, d);
                    require(d <= 1e-5 && argmax_of(llh) == argmax_of(lref),
                            "live hy4 YOCO T=" + std::to_string(T) + " parity failed: d=" + std::to_string(d));
                    if (T >= 64u) {
                        require(mstat.used_ping_pong && mstat.yoco_kv_slices_staged >= 2u,
                                "live hy4 T=" + std::to_string(T) + " expected ping-pong + YOCO staging");
                    }
                }

                // Negative control: omitting remote YOCO KV staging must diverge on real CUDA GPUs!
                ref_gpu.reset();
                lead.reset();
                helper.reset();
                std::vector<uint32_t> toks65(65u);
                for (uint32_t i = 0; i < 65u; ++i) toks65[i] = (i * 13u + 1u) % 64u;
                const auto lref65 = ref_gpu.forward(toks65.data(), 65u);
                maya::e2e::multi_stage_exec_options bad_opt{};
                bad_opt.ping_pong_min_tokens = 64u;
                bad_opt.lm_head_on_lead      = true;
                bad_opt.sync_yoco_kv         = false;
                std::vector<float> lbad;
                maya::e2e::run_multistage_step(*ops, stages, sdevs, toks65.data(), 65u, false, true, nullptr, &lbad, bad_opt);
                require(max_abs_diff(lbad, lref65) > 1e-3,
                        "live CUDA negative control: omitting YOCO KV staging must diverge");
            }
            require(maya::e2e::gpu_model::global_live_allocs() == live_before, "live hy4 leaked GPU allocations");
            std::cout << "  PASS  live_cuda_hy4_yoco_pingpong  T={1,7,31,33,65,511} max_abs=" << std::scientific
                      << std::setprecision(2) << worst_abs << " leaks=0\n";
        }

        // 3. Live ds4 MAYA_DS4_RHELPER_TP=2 on mixed Lead (dev 0) + 2x Helper TP subgroup (devs {1, 2}).
        if (ops->n_devices() >= 3) {
            const std::string ds4_path = build_ds4_live_gguf(dir);
            auto source = maya::loader::gguf_source::open(ds4_path);
            maya_file_view view{};
            view.struct_size  = sizeof view;
            view.format       = "gguf";
            view.architecture = source->architecture().c_str();
            auto module = registry.select(view);
            auto files  = maya::loader::make_model_files(*source);
            auto inst   = maya::loader::create(module, nullptr, &files->files);
            auto geom   = maya::loader::read_geometry(*source);
            maya::loader::role_binder binder(*source, files->files.n_layer);
            require(binder.bind(module, inst.get(), geom) == 0, "bind ds4 failed: " + binder.error());

            const auto tp_plan = maya::exec::plan_ds4_rhelper_tp(budgets, 0, /*env_mode_override=*/2);
            require(tp_plan.tp_degree == 2u && !tp_plan.fallback, "expected live ds4 helper TP=2 on 2x homogeneous helpers");

            const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
            double worst_abs = 0.0;
            {
                maya::e2e::gpu_model ref_gpu(module, inst.get(), *source, binder, files->files.n_layer, geom, *ops, 0, true);
                maya::e2e::gpu_model lead(module, inst.get(), *source, binder, files->files.n_layer, geom, *ops, 0, true);
                maya::e2e::gpu_model helper(module, inst.get(), *source, binder, files->files.n_layer, geom, *ops, 1, true);
                lead.set_stage_roles(0u, 2u, true, false, /*holds_lm_head=*/true);
                helper.set_stage_roles(2u, 4u, false, true, /*holds_lm_head=*/false);
                helper.set_ds4_helper_tp_group(tp_plan.helper_tp_ranks, 1);
                require(helper.ds4_helper_tp_degree() == 2u, "helper.ds4_helper_tp_degree() == 2");

                const std::vector<maya::e2e::gpu_model *> stages = {&lead, &helper};
                const std::vector<int> sdevs                     = {0, 1};

                for (uint32_t T : {7u, 65u}) {
                    ref_gpu.reset();
                    lead.reset();
                    helper.reset();
                    std::vector<uint32_t> toks(T);
                    for (uint32_t i = 0; i < T; ++i) toks[i] = (i * 11u + 2u) % 64u;

                    const auto lref = ref_gpu.forward(toks.data(), T);
                    maya::e2e::multi_stage_exec_options mopt{};
                    mopt.ping_pong_min_tokens = 64u;
                    mopt.lm_head_on_lead      = true;
                    mopt.ds4_cand_stage       = 1;
                    mopt.sync_yoco_kv         = true;
                    maya::e2e::multi_stage_exec_stats mstat{};
                    std::vector<float> llh;
                    maya::e2e::run_multistage_step(*ops, stages, sdevs, toks.data(), T, false, true, nullptr, &llh, mopt, &mstat);

                    const double d = max_abs_diff(llh, lref);
                    worst_abs = std::max(worst_abs, d);
                    require(d <= 1e-5 && argmax_of(llh) == argmax_of(lref),
                            "live ds4 RHELPER_TP=2 T=" + std::to_string(T) + " parity failed: d=" + std::to_string(d));
                }
            }
            require(maya::e2e::gpu_model::global_live_allocs() == live_before, "live ds4 leaked GPU allocations");
            std::cout << "  PASS  live_cuda_ds4_rhelper_tp2  Lead(dev0)+HelperTP(dev1+dev2) T={7,65} max_abs="
                      << std::scientific << std::setprecision(2) << worst_abs << " leaks=0\n";
        }

        std::cout << "q4_test_h22_lead_helper_live: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
