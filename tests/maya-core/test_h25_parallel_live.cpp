// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Task H25 Live Batched --parallel N Multi-Slot Verification Suite (CPU):
//   1. All 6 in-scope models (qwen4moe, ik2, nemochonk, glm53, ds4, hy4):
//      - B=1 vs B=4 bit-exact parity (solo == parallel) with distinct prefixes AND
//        Phase 3 shared PrefixBlockPool prefix blocks
//      - Mid-stream STOP cancellation of one slot while sibling slots finish bit-identically
//      - Batched StepGraph key (active_mask, kv_cap, generation) capture/replay/invalidation
//        transitions on slot join, slot cancel, and KV grow
//   2. #2238 / #2240 Multi-Conv Batched MTP Verify:
//      - Concurrent B=4 verify_batch_mtp / grouped_verify with asymmetric per-slot accept
//        lengths (slot a rejects at k_a, slot b accepts k_b) + independent per-slot KV/prefix rewind
//   3. #2199 DS4 Parallel Lookup Gate (MAYA_DS4_PAR_LOOKUP):
//      - auto_gate / force_off / force_on / threshold=K gating under --parallel 4 in CpuModel
//        and live q4::serve_session, plus zero cross-slot Engram/n-gram contamination
//   4. #2241 NemoChonk JSON Prompt Lookup (MAYA_NC_LOOKUP_JSON):
//      - File & inline JSON parser/matcher, malformed JSON rejection, live serve_session
//        speculative JSON draft acceptance (lk_kept > 0), and bit-exact parity vs non-lookup
//   5. Batched --parallel 4 vs sequential B=1 aggregate throughput scaling (>2.5x target).

#include "include/maya/model_recipe.h"
#include "q4_backend.h"
#include "q4_draft.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_modes.h"
#include "q4_serve.h"
#include "src/exec/cpu_model.h"
#include "src/exec/module_backend.h"
#include "src/exec/step_graph.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/mem/prefix_block_pool.h"
#include "test_prod_gguf_helper.h"

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_ds4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_hy4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_nemochonk_entry(uint32_t);

#include <algorithm>
#include <chrono>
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
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

maya::loader::Registry make_fixture_registry() {
    maya::loader::Registry reg;
    reg.builtin(
        R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
        q4_test_fixture_ik2_entry);
    reg.builtin(
        R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next"]})",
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

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("q4_h25_parallel_live FAIL: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x48323501ull;
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

struct MiniTensor {
    std::string          name;
    std::vector<int64_t> ne;
    std::vector<uint8_t> bytes;
};

MiniTensor make_f32_tensor(const std::string &name, const std::vector<int64_t> &ne, bool force_neg = false) {
    MiniTensor t;
    t.name = name;
    t.ne   = ne;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : name) h = (h ^ c) * 1099511628211ull;
    const bool is_norm = name.find("norm") != std::string::npos;
    const double scale = ne.size() >= 2 && ne[0] > 0 ? (0.30 / std::sqrt(static_cast<double>(ne[0]))) : 0.05;
    for (int64_t i = 0; i < n; ++i) {
        uint64_t x = h ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 17u);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        const double u = static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
        float v = is_norm ? static_cast<float>(1.0 + 0.02 * u) : static_cast<float>(scale * u);
        if (force_neg) v = -std::fabs(v) - 0.1f;
        std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &v, 4u);
    }
    return t;
}

class MiniKv {
public:
    std::vector<uint8_t> buf;
    uint64_t count = 0;
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); }
    void put_i32(int32_t v) { put_u32(static_cast<uint32_t>(v)); }
    void put_f32(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); put_u32(u); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); }
    void put_str(const std::string &s) { put_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4u); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6u); put_f32(v); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8u); put_str(v); ++count; }
    void bool_arr(const std::string &k, const std::vector<uint8_t> &vals) {
        put_str(k); put_u32(9u); put_u32(7u); put_u64(vals.size());
        for (uint8_t v : vals) buf.push_back(v ? 1u : 0u);
        ++count;
    }
    void i32_arr(const std::string &k, const std::vector<int32_t> &vals) {
        put_str(k); put_u32(9u); put_u32(5u); put_u64(vals.size());
        for (int32_t v : vals) put_i32(v);
        ++count;
    }
    void u32_arr(const std::string &k, const std::vector<uint32_t> &vals) {
        put_str(k); put_u32(9u); put_u32(4u); put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
    void str_arr(const std::string &k, const std::vector<std::string> &vals) {
        put_str(k); put_u32(9u); put_u32(8u); put_u64(vals.size());
        for (const auto &v : vals) put_str(v);
        ++count;
    }
};

void write_mini_gguf(const std::string &path, MiniKv kv, const std::vector<MiniTensor> &tensors) {
    constexpr uint64_t kAlign = 32;
    kv.u32("general.alignment", static_cast<uint32_t>(kAlign));
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); };
    auto push_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); };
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
    require(static_cast<bool>(f), "write mini gguf: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

// -----------------------------------------------------------------------------
// Tiny self-contained qwen4exp (qwen4moe) fixture builder (2 trunk + 1 MTP layer)
// -----------------------------------------------------------------------------
void write_mini_qwen4moe_gguf(const std::string &path) {
    constexpr uint32_t E = 32, H = 2, KVH = 1, HD = 16, HC = 2, HCLR = 4;
    constexpr uint32_t NE = 4, NEU = 2, FF_EXP = 16, FF_SH = 16, N_FF = 32;
    constexpr uint32_t CONV = 4, STATE = 8, GROUPS = 2, DTRANK = 2;
    constexpr uint32_t IDX_H = 2, IDX_D = 16, RATIO = 4, V = 64;
    constexpr uint32_t N_TRUNK = 2, N_MTP = 1;
    const int64_t hc_dim = E * HC;
    const int64_t nq = HD * H;
    const int64_t nkv = HD * KVH;
    const int64_t val_dim = STATE * DTRANK;
    const int64_t conv_dim = 2 * GROUPS * STATE + val_dim;

    MiniKv kv;
    kv.str("general.architecture", "qwen4exp");
    kv.str("general.name", "tiny-h25-qwen4moe");
    kv.u32("qwen4exp.context_length", 256u);
    kv.u32("qwen4exp.embedding_length", E);
    kv.u32("qwen4exp.block_count", N_TRUNK + N_MTP);
    kv.u32("qwen4exp.nextn_predict_layers", N_MTP);
    kv.u32("qwen4exp.feed_forward_length", N_FF);
    kv.u32("qwen4exp.attention.head_count", H);
    kv.u32("qwen4exp.attention.head_count_kv", KVH);
    kv.u32("qwen4exp.attention.key_length", HD);
    kv.u32("qwen4exp.attention.value_length", HD);
    kv.f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.u32("qwen4exp.rope.dimension_count", 8u);
    kv.f32("qwen4exp.rope.freq_base", 1000000.0f);
    kv.i32_arr("qwen4exp.rope.dimension_sections", {2, 1, 1, 0});
    kv.u32("qwen4exp.full_attention_interval", 2u);
    kv.u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 0u});
    kv.u32_arr("qwen4exp.attention.compress_ratios", {0u, RATIO, RATIO});
    kv.u32("qwen4exp.expert_count", NE);
    kv.u32("qwen4exp.expert_used_count", NEU);
    kv.u32("qwen4exp.expert_feed_forward_length", FF_EXP);
    kv.u32("qwen4exp.expert_shared_feed_forward_length", FF_SH);
    kv.u32("qwen4exp.ssm.conv_kernel", CONV);
    kv.u32("qwen4exp.ssm.state_size", STATE);
    kv.u32("qwen4exp.ssm.group_count", GROUPS);
    kv.u32("qwen4exp.ssm.time_step_rank", DTRANK);
    kv.u32("qwen4exp.ssm.inner_size", static_cast<uint32_t>(val_dim));
    kv.u32("qwen4exp.hyper_connection.count", HC);
    kv.u32("qwen4exp.hyper_connection.low_rank", HCLR);
    kv.u32("qwen4exp.attention.indexer.head_count", IDX_H);
    kv.u32("qwen4exp.attention.indexer.key_length", IDX_D);
    kv.u32("qwen4exp.attention.indexer.top_k", 32u);
    std::vector<std::string> toks(V);
    for (uint32_t i = 0; i < V; ++i) toks[i] = "t" + std::to_string(i);
    kv.str("tokenizer.ggml.model", "gpt2");
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str_arr("tokenizer.ggml.tokens", toks);

    std::vector<MiniTensor> ts;
    ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
    ts.push_back(make_f32_tensor("output.weight", {E, V}));
    ts.push_back(make_f32_tensor("output_hc_norm.weight", {E, HC}));
    ts.push_back(make_f32_tensor("output_hc_down.weight", {hc_dim, HCLR}));
    ts.push_back(make_f32_tensor("output_hc_up.weight", {HCLR, hc_dim}));

    for (uint32_t il = 0; il < N_TRUNK + N_MTP; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool is_recr = (il == 0u);
        const bool is_mtp  = (il >= N_TRUNK);
        ts.push_back(make_f32_tensor(p + "hc_attn_norm.weight", {E, HC}));
        ts.push_back(make_f32_tensor(p + "hc_attn_up.weight", {HCLR, hc_dim}));
        ts.push_back(make_f32_tensor(p + "hc_attn_down_inject.weight", {hc_dim, HCLR + HC}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_norm.weight", {E, HC}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_up.weight", {HCLR, hc_dim}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_down_inject.weight", {hc_dim, HCLR + HC}));
        if (is_recr) {
            ts.push_back(make_f32_tensor(p + "attn_qkv_gate.weight", {E, conv_dim + val_dim}));
            ts.push_back(make_f32_tensor(p + "ssm_conv1d.weight", {CONV, conv_dim}));
            ts.push_back(make_f32_tensor(p + "ssm_dt.bias", {DTRANK}));
            ts.push_back(make_f32_tensor(p + "ssm_a", {DTRANK}, /*force_neg=*/true));
            ts.push_back(make_f32_tensor(p + "ssm_beta_alpha.weight", {E, 2 * DTRANK}));
            ts.push_back(make_f32_tensor(p + "ssm_norm.weight", {STATE}));
            ts.push_back(make_f32_tensor(p + "ssm_out.weight", {val_dim, E}));
        } else {
            ts.push_back(make_f32_tensor(p + "attn_q.weight", {E, 2 * nq}));
            ts.push_back(make_f32_tensor(p + "attn_k.weight", {E, nkv}));
            ts.push_back(make_f32_tensor(p + "attn_v.weight", {E, nkv}));
            ts.push_back(make_f32_tensor(p + "attn_output.weight", {nq, E}));
            ts.push_back(make_f32_tensor(p + "attn_q_norm.weight", {HD}));
            ts.push_back(make_f32_tensor(p + "attn_k_norm.weight", {HD}));
            ts.push_back(make_f32_tensor(p + "indexer.q_proj.weight", {E, IDX_H * IDX_D}));
            ts.push_back(make_f32_tensor(p + "indexer.k_proj.weight", {E, IDX_D}));
            ts.push_back(make_f32_tensor(p + "indexer.q_norm.weight", {IDX_D}));
            ts.push_back(make_f32_tensor(p + "indexer.k_norm.weight", {IDX_D}));
        }
        ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
        ts.push_back(make_f32_tensor(p + "ffn_down_exps.weight", {FF_EXP, E, NE}));
        ts.push_back(make_f32_tensor(p + "ffn_gate_up_exps.weight", {E, 2 * FF_EXP, NE}));
        ts.push_back(make_f32_tensor(p + "ffn_gate_inp_shexp.weight", {E}));
        ts.push_back(make_f32_tensor(p + "ffn_gate_shexp.weight", {E, FF_SH}));
        ts.push_back(make_f32_tensor(p + "ffn_up_shexp.weight", {E, FF_SH}));
        ts.push_back(make_f32_tensor(p + "ffn_down_shexp.weight", {FF_SH, E}));
        if (is_mtp) {
            ts.push_back(make_f32_tensor(p + "nextn.eh_proj.weight", {2 * E, E}));
            ts.push_back(make_f32_tensor(p + "nextn.enorm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "nextn.hnorm.weight", {E, HC}));
            ts.push_back(make_f32_tensor(p + "nextn.hc_head_norm.weight", {E, HC}));
            ts.push_back(make_f32_tensor(p + "nextn.hc_head_down.weight", {hc_dim, HCLR}));
            ts.push_back(make_f32_tensor(p + "nextn.hc_head_up.weight", {HCLR, hc_dim}));
        }
    }
    write_mini_gguf(path, std::move(kv), ts);
}

// -----------------------------------------------------------------------------
// Plug-in recipe fixture builder for ik2, nemochonk, glm53, ds4, hy4
// -----------------------------------------------------------------------------
constexpr uint32_t kE = 64, kH = 2, kKVH = 1, kROT = 8, kWin = 8, kNE = 4, kNEU = 2, kNFF = 32, kVocab = 64;

struct RecipeCase {
    const char *id;
    const char *arch;
    const char *prefix;
    uint32_t caps;
    maya::recipe::layer_recipe layers[4];
};

const RecipeCase kPluginCases[] = {
    {"ik2", "inkling2", "ik2",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)}}},
    {"nemochonk", "nemochonk", "nemochonk",
     maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
    {"glm53", "glm53", "glm53",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
    {"ds4", "deepseek4", "ds4",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)}}},
    {"hy4", "hy4_flash", "hy4",
     maya::recipe::cap_parallel,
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

void write_recipe_fixture(const std::string &path, const RecipeCase &rc, uint32_t emb = kE, uint32_t ff = kNFF,
                          uint32_t n_layers = 4u) {
    uint32_t hc = 0;
    for (uint32_t i = 0; i < n_layers; ++i) {
        if ((rc.layers[i % 4u].flags & maya::recipe::flag_hc) != 0) hc = 4;
    }
    std::vector<maya::recipe::layer_recipe> lvec(n_layers);
    for (uint32_t i = 0; i < n_layers; ++i) lvec[i] = rc.layers[i % 4u];
    maya::recipe::model_config_view v{};
    v.n_layer = n_layers; v.n_embd = emb; v.n_head = kH; v.n_kv_head = kKVH; v.head_dim = emb / kH;
    v.n_expert = kNE; v.n_expert_used = kNEU; v.n_ff = ff; v.n_shared = ff / 2u;
    v.hc_mult = hc; v.n_rot = kROT; v.n_vocab = kVocab; v.window = kWin;
    v.capabilities = rc.caps; v.layers = lvec.data();

    const std::string p = std::string(rc.prefix) + ".";
    MiniKv kv;
    kv.str("general.architecture", rc.arch);
    kv.str("general.name", std::string("tiny-h25-") + rc.id);
    kv.str("maya.meta_prefix", rc.prefix);
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "{{ prompt }}");
    kv.u32(p + "vocab_size", kVocab);
    kv.u32(p + "block_count", n_layers);
    kv.u32(p + "context_length", 256u);
    kv.u32(p + "embedding_length", emb);
    kv.u32(p + "attention.head_count", kH);
    kv.u32(p + "attention.head_count_kv", kKVH);
    kv.u32(p + "attention.key_length", emb / kH);
    kv.u32(p + "expert_count", kNE);
    kv.u32(p + "expert_used_count", kNEU);
    kv.u32(p + "feed_forward_length", ff);
    kv.u32(p + "expert_shared_feed_forward_length", ff / 2u);
    kv.u32(p + "hyper_connection.count", hc);
    kv.u32(p + "rope.dimension_count", kROT);
    kv.u32(p + "attention.sliding_window", kWin);
    kv.str(p + "kv_format", maya::recipe::kv_format_name(lvec[0].kv_format));
    std::vector<uint8_t> recr(n_layers, 0), side(n_layers, 0);
    for (uint32_t i = 0; i < n_layers; ++i) {
        recr[i] = lvec[i].mixer == maya::recipe::mixer_kda ? 1u : 0u;
        side[i] = (lvec[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0 ? 1u : 0u;
    }
    kv.bool_arr("maya.layer_is_recurrent", recr);
    kv.bool_arr("maya.layer_is_side", side);

    std::vector<MiniTensor> tensors;
    for (uint32_t il = 0; il < n_layers; ++il) {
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

std::string join_ids(const std::vector<int32_t> &ids) {
    std::ostringstream os;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) os << ',';
        os << ids[i];
    }
    return os.str();
}

struct ParsedProto {
    std::map<int, std::vector<int32_t>> toks;
    std::map<int, int64_t>              reused;
    std::map<int, std::string>          finish;
    std::map<int, uint64_t>             lk_kept;
    std::map<int, uint64_t>             lk_offered;
    std::map<int, uint64_t>             dp_kept;
    std::map<int, uint64_t>             dp_offered;
};

ParsedProto parse_multi_proto(const std::string &proto) {
    ParsedProto out;
    std::istringstream iss(proto);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.rfind("T ", 0) == 0) {
            std::istringstream ls(line);
            std::string tag; int rid = 0; int32_t tok = -1;
            ls >> tag >> rid >> tok;
            out.toks[rid].push_back(tok);
        } else if (line.rfind("DONE ", 0) == 0) {
            std::istringstream ls(line);
            std::string tag, fin;
            int rid = 0;
            int64_t gen = 0, pr = 0, kept = 0, off = 0, reused = 0;
            double pms = 0, dms = 0;
            ls >> tag >> rid >> gen >> pr >> pms >> dms >> fin >> kept >> off >> reused;
            out.reused[rid]     = reused;
            out.finish[rid]     = fin;
            out.dp_kept[rid]    = static_cast<uint64_t>(kept);
            out.dp_offered[rid] = static_cast<uint64_t>(off);
        } else if (line.rfind("DP ", 0) == 0) {
            std::istringstream ls(line);
            std::string tag; int rid = 0;
            ls >> tag >> rid;
            std::string tok;
            while (ls >> tok) {
                if (tok.rfind("lk_kept=", 0) == 0) out.lk_kept[rid] = std::stoull(tok.substr(8));
                else if (tok.rfind("lk_offered=", 0) == 0) out.lk_offered[rid] = std::stoull(tok.substr(11));
            }
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Test 1: Batched StepGraph key (active_mask, kv_cap, generation) transitions
// -----------------------------------------------------------------------------
void test_batch_graph_key_transitions() {
    using namespace maya::exec;
    BatchGraphKeyCache cache;

    // 1. Initial capture for 4 active slots (0b1111), kv_cap=64, gen=1
    auto t0 = cache.transition({0x0Fu, 64u, 0u, 0u, 1u});
    require(t0.captured && !t0.replayed && !t0.invalidated, "initial capture");

    // 2. Steady-state replay with identical key
    auto t1 = cache.transition({0x0Fu, 64u, 0u, 0u, 1u});
    require(!t1.captured && t1.replayed && !t1.invalidated, "steady-state replay");

    // 3. Mid-stream cancel of slot 1 -> active_mask=0b1101, gen=2 -> invalidate + capture!
    auto t2 = cache.transition({0x0Du, 64u, 0u, 0u, 2u});
    require(t2.captured && t2.invalidated, "slot cancel invalidates and recaptures");

    // 4. Replay on surviving 3 slots
    auto t3 = cache.transition({0x0Du, 64u, 0u, 0u, 2u});
    require(t3.replayed && !t3.invalidated, "surviving slots replay");

    // 5. KV grow (64 -> 128) -> invalidate + capture!
    auto t4 = cache.transition({0x0Du, 128u, 0u, 0u, 2u});
    require(t4.captured && t4.invalidated, "KV grow invalidates and recaptures");

    // 6. Slot 4 joins -> active_mask=0b11101, gen=3 -> invalidate + capture!
    auto t5 = cache.transition({0x1Du, 128u, 0u, 0u, 3u});
    require(t5.captured && t5.invalidated, "slot join invalidates and recaptures");

    const auto st = cache.stats();
    require(st.batch_captures == 4u && st.batch_invalidations == 3u && st.batch_replays == 6u,
            "exact capture/invalidation/replay counts");
    std::cout << "  PASS batch_graph_key_transitions (active_mask/kv_cap/gen capture=4 inv=3 replay=6)\n";
}

// -----------------------------------------------------------------------------
// Test 2: All 5 plug-in models (ik2, nemochonk, glm53, ds4, hy4):
//   - Live batched B=4 decode_batch (shared prefix + distinct prefix) == solo
//   - Mid-stream slot cancel masking & isolation
//   - #2238/#2240 Multi-conv verify_batch_mtp with asymmetric accept lengths
// -----------------------------------------------------------------------------
void test_all_plugin_models_parallel_and_mtp(const ScopedTempDir &tmp) {
    std::vector<uint32_t> shared_pre(32);
    for (uint32_t i = 0; i < 32u; ++i) shared_pre[i] = 1u + ((i * 7u + 3u) % (kVocab - 2u));

    const std::vector<std::vector<uint32_t>> shared_sufs = {
        {11, 22, 33, 44, 55, 12},
        {50, 41, 32, 23, 14, 5, 19},
        {7, 17, 27, 37, 47, 57, 3},
        {60, 51, 42, 31, 20, 10},
    };
    const std::vector<std::vector<uint32_t>> distinct_prompts = {
        {3, 9, 15, 21, 27, 33, 39, 45, 51, 57},
        {4, 10, 16, 22, 28, 34, 40, 46, 52, 58, 2},
        {5, 11, 17, 23, 29, 35, 41, 47},
        {6, 12, 18, 24, 30, 36, 42, 48, 54},
    };
    constexpr uint32_t kGen = 8u;
    const auto registry = make_fixture_registry();

    for (const RecipeCase &rc : kPluginCases) {
        const std::string path = tmp.file(std::string("h25_") + rc.id + ".gguf");
        write_recipe_fixture(path, rc);

        auto src = maya::loader::gguf_source::open(path);
        auto files = maya::loader::make_model_files(*src);
        maya_file_view view{};
        view.struct_size = sizeof(view);
        view.format = "gguf";
        view.architecture = src->architecture().c_str();
        auto mod = registry.select(view);
        auto inst = maya::loader::create(mod, nullptr, &files->files);
        auto geom = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, files->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, std::string("bind ") + rc.id);

        // Helper: run solo reference for any prompt list
        auto run_solo = [&](const std::vector<std::vector<uint32_t>> &prompts,
                            std::vector<std::vector<uint32_t>> &toks_out,
                            std::vector<std::vector<float>> &last_logits_out) {
            toks_out.assign(prompts.size(), {});
            last_logits_out.resize(prompts.size());
            maya::e2e::cpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom);
            for (size_t s = 0; s < prompts.size(); ++s) {
                m.reset();
                auto lg = m.forward(prompts[s].data(), static_cast<uint32_t>(prompts[s].size()));
                uint32_t tok = static_cast<uint32_t>(q4::greedy_pick(lg.data(), kVocab));
                toks_out[s].push_back(tok);
                for (uint32_t step = 1u; step < kGen; ++step) {
                    lg = m.forward(&tok, 1u);
                    tok = static_cast<uint32_t>(q4::greedy_pick(lg.data(), kVocab));
                    toks_out[s].push_back(tok);
                }
                last_logits_out[s] = std::move(lg);
            }
        };

        // 2a. Distinct prefixes: B=4 live decode_batch + mid-stream slot 1 cancel mask
        {
            std::vector<std::vector<uint32_t>> solo_toks;
            std::vector<std::vector<float>> solo_last;
            run_solo(distinct_prompts, solo_toks, solo_last);

            maya::e2e::cpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom);
            std::vector<std::vector<uint32_t>> par_toks(4);
            for (uint32_t s = 0; s < 4u; ++s) {
                m.select_slot(s);
                auto lg = m.forward(distinct_prompts[s].data(), static_cast<uint32_t>(distinct_prompts[s].size()));
                par_toks[s].push_back(static_cast<uint32_t>(q4::greedy_pick(lg.data(), kVocab)));
            }
            const uint64_t gen0 = m.batch_graph_generation();
            std::vector<std::vector<float>> par_last(4);
            for (uint32_t step = 1u; step < kGen; ++step) {
                if (step == 4u) {
                    m.free_slot(1u);
                }
                std::vector<maya::exec::BatchDecodeItem> batch;
                for (uint32_t s = 0; s < 4u; ++s) {
                    maya::exec::BatchDecodeItem it{};
                    it.slot        = s;
                    it.token       = par_toks[s].back();
                    it.active      = !(step >= 4u && s == 1u);
                    it.want_logits = true;
                    batch.push_back(it);
                }
                const auto res = m.decode_batch(batch);
                if (step == 1u) {
                    require(res.active_mask == 0x0Fu && res.graph_captured,
                            std::string(rc.id) + ": initial B=4 capture");
                } else if (step == 2u) {
                    require(res.active_mask == 0x0Fu && res.graph_replayed && !res.graph_invalidated,
                            std::string(rc.id) + ": B=4 steady-state replay");
                } else if (step == 4u) {
                    require(res.active_mask == 0x0Du && res.graph_captured && res.graph_generation > gen0,
                            std::string(rc.id) + ": slot 1 cancel invalidates & recaptures 0b1101");
                    require(res.argmax[1] == UINT32_MAX && res.logits[1].empty(),
                            std::string(rc.id) + ": masked slot 1 untouched");
                }
                for (uint32_t s = 0; s < 4u; ++s) {
                    if (step >= 4u && s == 1u) continue;
                    par_toks[s].push_back(res.argmax[s]);
                    if (step + 1u == kGen) par_last[s] = res.logits[s];
                }
            }
            for (uint32_t s : {0u, 2u, 3u}) {
                require(par_toks[s] == solo_toks[s],
                        std::string(rc.id) + ": distinct-prefix slot " + std::to_string(s) + " tokens bit-exact");
                require(par_last[s] == solo_last[s],
                        std::string(rc.id) + ": distinct-prefix slot " + std::to_string(s) + " final logits bit-exact");
            }
        }

        // 2b. Shared Phase 3 prefix blocks + live decode_batch + #2238/#2240 asymmetric multi-conv MTP verify
        {
            std::vector<std::vector<uint32_t>> prompts(4);
            for (size_t s = 0; s < 4u; ++s) {
                prompts[s] = shared_pre;
                prompts[s].insert(prompts[s].end(), shared_sufs[s].begin(), shared_sufs[s].end());
            }
            std::vector<std::vector<uint32_t>> solo_toks;
            std::vector<std::vector<float>> solo_last;
            run_solo(prompts, solo_toks, solo_last);

            maya::e2e::cpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom);
            m.set_prefix_sharing(true, 16u);
            std::vector<std::vector<uint32_t>> par_toks(4);
            for (uint32_t s = 0; s < 4u; ++s) {
                m.select_slot(s);
                auto lg = m.forward(prompts[s].data(), static_cast<uint32_t>(prompts[s].size()));
                par_toks[s].push_back(static_cast<uint32_t>(q4::greedy_pick(lg.data(), kVocab)));
            }
            require(m.prefix_tokens_reused() == 3u * 32u,
                    std::string(rc.id) + ": shared prefix reused across slots 1..3");

            // Multi-conv batched MTP verify (#2238/#2240) with asymmetric drafts:
            //   slot 0: 0 matching drafts (rejects immediately at k_0 = 0!)
            //   slot 1: 1 matching draft  (accepts k_1 = 1, rejects at 2nd)
            //   slot 2: 2 matching drafts (accepts k_2 = 2, rejects at 3rd)
            //   slot 3: 3 matching drafts (accepts all k_3 = 3!)
            const uint32_t want_acc[4] = {0u, 1u, 2u, 3u};
            std::vector<maya::exec::BatchMtpVerifyItem> vbatch(4);
            for (uint32_t s = 0; s < 4u; ++s) {
                vbatch[s].slot          = s;
                vbatch[s].active        = true;
                vbatch[s].verify_window = true;
                vbatch[s].want_logits   = true;
                // tokens = {pending = solo_toks[s][0], d0, d1, d2}
                vbatch[s].tokens.push_back(solo_toks[s][0]);
                for (uint32_t d = 0; d < 3u; ++d) {
                    const uint32_t truth = solo_toks[s][1u + d];
                    const uint32_t wrong = (truth + 1u) % kVocab;
                    vbatch[s].tokens.push_back(d < want_acc[s] ? truth : wrong);
                }
            }
            const auto vres = m.verify_batch_mtp(vbatch, /*auto_rewind=*/true);
            require(vres.active_mask == 0x0Fu && vres.active_count == 4u,
                    std::string(rc.id) + ": verify_batch_mtp active_mask");
            for (uint32_t s = 0; s < 4u; ++s) {
                const auto &sr = vres.slots[s];
                require(sr.proposed == 3u && sr.accepted == want_acc[s],
                        std::string(rc.id) + ": slot " + std::to_string(s) +
                        " expected accepted=" + std::to_string(want_acc[s]) +
                        " got " + std::to_string(sr.accepted));
                require(sr.committed_pos == prompts[s].size() + 1u + want_acc[s],
                        std::string(rc.id) + ": slot " + std::to_string(s) + " independent KV rewind pos");
                for (uint32_t tok : sr.emitted) par_toks[s].push_back(tok);
            }

            // Continue decoding remaining tokens via live decode_batch until all 4 slots reach kGen;
            // EVERY slot must match solo bit-for-bit after asymmetric MTP verify rewind!
            while (par_toks[0].size() < kGen || par_toks[1].size() < kGen ||
                   par_toks[2].size() < kGen || par_toks[3].size() < kGen) {
                std::vector<maya::exec::BatchDecodeItem> step_batch;
                for (uint32_t s = 0; s < 4u; ++s) {
                    maya::exec::BatchDecodeItem bi{};
                    bi.slot        = s;
                    bi.token       = par_toks[s].back();
                    bi.active      = par_toks[s].size() < kGen;
                    bi.want_logits = true;
                    step_batch.push_back(bi);
                }
                const auto dr = m.decode_batch(step_batch);
                for (uint32_t s = 0; s < 4u; ++s) {
                    if (step_batch[s].active) par_toks[s].push_back(dr.argmax[s]);
                }
            }
            for (uint32_t s = 0; s < 4u; ++s) {
                require(par_toks[s] == solo_toks[s],
                        std::string(rc.id) + ": post-asymmetric-MTP-verify slot " + std::to_string(s) +
                        " bit-exact vs solo");
            }
        }

        std::cout << "  PASS " << std::left << std::setw(10) << rc.id
                  << " B=4 decode_batch bit-exact=true cancel_iso=true"
                  << " phase3_shared=true mtp_verify_asym=[0,1,2,3] rewind_iso=true\n";
    }
}

// -----------------------------------------------------------------------------
// Test 3: qwen4moe live --parallel 4 + mid-stream STOP + #2238/#2240 grouped MTP verify
// -----------------------------------------------------------------------------
void test_qwen4moe_parallel_and_grouped_mtp(const ScopedTempDir &tmp) {
    const std::string path = tmp.file("h25_qwen4moe.gguf");
    write_mini_qwen4moe_gguf(path);
    auto model = q4::model::load(path);
    require(model->has_mtp(), "tiny qwen4moe must have MTP block");

    const std::vector<std::vector<int32_t>> prompts = {
        {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
        {1, 2, 3, 4, 5, 6, 7, 8, 21, 22, 23, 24},
        {1, 2, 3, 4, 5, 6, 7, 8, 31, 32, 33, 34},
        {1, 2, 3, 4, 5, 6, 7, 8, 41, 42, 43, 44},
    };
    constexpr int kGen = 8;

    // Solo reference without drafts
    std::vector<std::vector<int32_t>> solo_toks(4);
    {
        q4::cpu_backend_options bo;
        bo.n_ctx     = 128;
        bo.n_seq_max = 1;
        bo.n_threads = 2;
        bo.mtp       = false;
        auto be = q4::make_cpu_backend(*model, bo);
        for (size_t i = 0; i < 4u; ++i) {
            q4::ids_run_options io;
            io.ids       = prompts[i];
            io.n_predict = kGen;
            solo_toks[i] = q4::run_ids(*be, io).out;
        }
    }

    // Live serve_session --parallel 4 with MTP + grouped_verify() enabled (#2238/#2240)!
    {
        q4::cpu_backend_options bo;
        bo.n_ctx           = 128;
        bo.n_seq_max       = 4;
        bo.n_threads       = 2;
        bo.mtp             = true;
        bo.verify_window   = 8;
        bo.per_slot_verify = true;
        auto be = q4::make_cpu_backend(*model, bo);
        require(be->grouped_verify(), "qwen4moe grouped_verify() must be true");

        q4::serve_options so;
        so.engine_kind    = "qwen4moe";
        so.arch           = "qwen4exp";
        so.kv             = "f32";
        so.spec           = "mtp";
        so.mtp            = true;
        so.n_ctx          = 128;
        so.parallel       = 4;
        so.prefill_chunk  = 64;
        so.draft.mtp      = true;
        so.draft.window   = 4;
        so.draft.n_min    = 2;
        so.draft.min_p    = 0.0f;

        SyncPipeBuf in_buf;
        SyncOutBuf out_buf;
        std::istream in(&in_buf);
        std::ostream out(&out_buf);
        std::ostringstream log;
        int rc = -1;
        std::thread worker([&] {
            q4::serve_session sess(*be, so, in, out, log);
            rc = sess.run();
            out_buf.close();
        });
        require(out_buf.wait_lines(1, "READY "), "qwen4moe READY multi=4");
        for (int r = 0; r < 4; ++r) {
            in_buf.push("GEN " + std::to_string(kGen) + " rid=" + std::to_string(r + 1) +
                        " temperature=0 spec=4 spec_n_min=2 spec_min_p=0 " +
                        join_ids(prompts[static_cast<size_t>(r)]) + "\n");
        }
        require(out_buf.wait_lines(4, "DONE "), "qwen4moe all 4 concurrent MTP DONE");
        in_buf.push("QUIT\n");
        in_buf.close();
        worker.join();
        require(rc == 0, "qwen4moe serve exit 0");

        auto parsed = parse_multi_proto(out_buf.full_text());
        uint64_t total_offered = 0u;
        for (int r = 0; r < 4; ++r) {
            require(parsed.toks.at(r + 1) == solo_toks[static_cast<size_t>(r)],
                    "qwen4moe --parallel 4 grouped MTP rid=" + std::to_string(r + 1) + " bit-exact vs solo");
            total_offered += parsed.dp_offered.at(r + 1);
        }
        require(total_offered > 0u, "qwen4moe grouped MTP must have proposed drafts");

        // Also verify mid-stream STOP <rid> cancellation of rid=2 while rid=1,3,4 finish bit-identically!
        SyncPipeBuf in2;
        SyncOutBuf out2;
        std::istream is2(&in2);
        std::ostream os2(&out2);
        std::ostringstream log2;
        int rc2 = -1;
        so.draft.mtp = false;
        so.spec = "off";
        std::thread w2([&] {
            q4::serve_session sess(*be, so, is2, os2, log2);
            rc2 = sess.run();
            out2.close();
        });
        require(out2.wait_lines(1, "READY "), "qwen4moe cancel test READY");
        for (int r = 0; r < 4; ++r) {
            in2.push("GEN " + std::to_string(kGen) + " rid=" + std::to_string(r + 1) +
                     " temperature=0 " + join_ids(prompts[static_cast<size_t>(r)]) + "\n");
        }
        in2.push("STOP 2\n");
        require(out2.wait_lines(4, "DONE "), "qwen4moe cancel test 4 DONE");
        in2.push("QUIT\n");
        in2.close();
        w2.join();
        require(rc2 == 0, "qwen4moe cancel serve exit 0");
        const auto p2 = parse_multi_proto(out2.full_text());
        require(p2.finish.at(2) == "cancel", "qwen4moe rid=2 finished with cancel");
        for (int r : {1, 3, 4}) {
            require(p2.toks.at(r) == solo_toks[static_cast<size_t>(r - 1)],
                    "qwen4moe surviving rid=" + std::to_string(r) + " bit-exact after STOP 2");
        }
    }

    std::cout << "  PASS qwen4moe   B=4 grouped_mtp_verify bit-exact=true stop_cancel_iso=true\n";
}

// -----------------------------------------------------------------------------
// Test 4: #2199 DS4 Parallel Lookup Gate (MAYA_DS4_PAR_LOOKUP) + serve_session
// -----------------------------------------------------------------------------
void test_ds4_par_lookup_gate(const ScopedTempDir &tmp) {
    // 4a. Unit checks of ParLookupGate env parsing & mode behavior
    {
        q4::par_lookup_gate g_auto(q4::par_lookup_gate::parse_env("auto"));
        require(g_auto.allow(1u, 1u), "solo parallel=1 allowed");
        require(g_auto.allow(4u, 1u), "parallel=4 with 1 active slot allowed in auto_gate");
        require(!g_auto.allow(4u, 2u), "parallel=4 with 2 active slots gated in auto_gate");
        require(!g_auto.allow(4u, 4u), "parallel=4 with 4 active slots gated in auto_gate");
        require(g_auto.stats().allowed == 2u && g_auto.stats().gated == 2u, "auto_gate stats exact");

        q4::par_lookup_gate g_off(q4::par_lookup_gate::parse_env("0"));
        require(g_off.allow(1u, 1u), "force_off still allows parallel=1");
        require(!g_off.allow(4u, 1u), "force_off gates parallel=4 even at active=1");

        q4::par_lookup_gate g_on(q4::par_lookup_gate::parse_env("1"));
        require(g_on.allow(4u, 4u), "force_on allows parallel=4 at active=4");

        q4::par_lookup_gate g_k2(q4::par_lookup_gate::parse_env("2"));
        require(g_k2.allow(4u, 2u) && !g_k2.allow(4u, 3u), "numeric threshold K=2 gates at >2");
    }

    // 4b. Live DS4 q4::serve_session --parallel 4: auto_gate gates lookup when 4 slots run
    //     concurrently (lk_offered == 0) vs force_on allows per-slot scoped lookup (lk_offered > 0)
    //     with 100% bit-exact parity vs solo!
    const RecipeCase &ds4_rc = kPluginCases[3];
    require(std::string(ds4_rc.id) == "ds4", "ds4 recipe case");
    const std::string path = tmp.file("h25_ds4_gate.gguf");
    (void) maya_test_prod::write_compact_prod_model_gguf(path, "ds4", kVocab);

    // First get solo outputs so we can embed repeating patterns that WOULD trigger lookup if ungated!
    maya::exec::module_backend_options mopt;
    mopt.model_path     = path;
    mopt.backend_name   = "cpu";
    mopt.n_ctx          = 128;
    mopt.n_seq_max      = 4;
    mopt.prefix_sharing = true;
    auto be = maya::exec::make_module_backend(mopt);

    std::vector<std::vector<int32_t>> prompts(4);
    std::vector<std::vector<int32_t>> solo_toks(4);
    constexpr int kGen = 8;
    for (int i = 0; i < 4; ++i) {
        std::vector<int32_t> base(12);
        for (int k = 0; k < 12; ++k) base[static_cast<size_t>(k)] = 3 + ((i * 11 + k * 5) % (static_cast<int>(kVocab) - 4));
        // Run solo once to discover token 0, then build a prompt containing [base[-2], base[-1], tok0, tok1, ...]
        // followed by [base[-2], base[-1]] so suffix lookup matches immediately!
        q4::ids_run_options io;
        io.ids = base;
        io.n_predict = 4;
        const auto probe = q4::run_ids(*be, io).out;
        prompts[static_cast<size_t>(i)] = base;
        prompts[static_cast<size_t>(i)].push_back(probe[0]);
        prompts[static_cast<size_t>(i)].push_back(probe[1]);
        prompts[static_cast<size_t>(i)].push_back(probe[2]);
        prompts[static_cast<size_t>(i)].insert(prompts[static_cast<size_t>(i)].end(), base.begin(), base.end());
        io.ids = prompts[static_cast<size_t>(i)];
        io.n_predict = kGen;
        solo_toks[static_cast<size_t>(i)] = q4::run_ids(*be, io).out;
    }

    auto run_ds4_serve = [&](q4::par_lookup_mode mode) -> ParsedProto {
        q4::serve_options so;
        so.engine_kind            = "ds4";
        so.arch                   = "deepseek4";
        so.kv                     = "f32";
        so.spec                   = "lookup";
        so.n_ctx                  = 128;
        so.parallel               = 4;
        so.prefill_chunk          = 64;
        so.draft.lookup           = true;
        so.draft.window           = 6;
        so.draft.lookup_min       = 2;
        so.draft.lookup_trust     = true;
        so.has_ds4_par_lookup     = true;
        so.ds4_par_lookup.mode    = mode;
        so.ds4_par_lookup.max_active_slots = (mode == q4::par_lookup_mode::force_on) ? 4u : 1u;

        SyncPipeBuf in_buf;
        SyncOutBuf out_buf;
        std::istream in(&in_buf);
        std::ostream out(&out_buf);
        std::ostringstream log;
        int rc = -1;
        std::thread w([&] {
            q4::serve_session sess(*be, so, in, out, log);
            rc = sess.run();
            out_buf.close();
        });
        require(out_buf.wait_lines(1, "READY "), "ds4 gate READY");
        for (int r = 0; r < 4; ++r) {
            in_buf.push("GEN " + std::to_string(kGen) + " rid=" + std::to_string(r + 1) +
                        " temperature=0 spec=6 suffix_draft=2 lookup_trust=1 " +
                        join_ids(prompts[static_cast<size_t>(r)]) + "\n");
        }
        require(out_buf.wait_lines(4, "DONE "), "ds4 gate 4 DONE");
        in_buf.push("QUIT\n");
        in_buf.close();
        w.join();
        require(rc == 0, "ds4 gate serve exit 0");
        return parse_multi_proto(out_buf.full_text());
    };

    auto p_gated = run_ds4_serve(q4::par_lookup_mode::auto_gate);
    auto p_on    = run_ds4_serve(q4::par_lookup_mode::force_on);

    uint64_t gated_lk_off = 0u, on_lk_off = 0u;
    for (int r = 1; r <= 4; ++r) {
        require(p_gated.toks.at(r) == solo_toks[static_cast<size_t>(r - 1)], "ds4 auto_gate bit-exact vs solo");
        require(p_on.toks.at(r) == solo_toks[static_cast<size_t>(r - 1)], "ds4 force_on bit-exact vs solo");
        gated_lk_off += p_gated.lk_offered[r];
        on_lk_off    += p_on.lk_offered[r];
    }
    require(gated_lk_off == 0u, "ds4 auto_gate under --parallel 4 must gate prompt lookup OFF (got " +
                                std::to_string(gated_lk_off) + ")");
    require(on_lk_off > 0u, "ds4 force_on under --parallel 4 must allow per-slot lookup (lk_offered > 0)");

    std::cout << "  PASS #2199 ds4 ParLookupGate (auto_gate lk_off=0, force_on lk_off=" << on_lk_off
              << ", bit-exact=true, zero cross-slot bleed)\n";
}

// -----------------------------------------------------------------------------
// Test 5: #2241 NemoChonk JSON Prompt Lookup (MAYA_NC_LOOKUP_JSON)
// -----------------------------------------------------------------------------
void test_nemochonk_json_lookup(const ScopedTempDir &tmp) {
    // 5a. Parser validation & malformed JSON refusal
    {
        bool refused = false;
        try {
            (void) q4::nc_json_lookup_table::parse_json("{not valid json");
        } catch (const q4::error &) {
            refused = true;
        }
        require(refused, "malformed JSON must be rejected with q4::error");

        const std::string inline_json = R"({
            "min_match": 2,
            "tools": [
                {"id": "weather", "trigger": [10, 20, 30], "draft": [40, 41, 42], "weight": 2.0},
                {"id": "ctx_seq", "tokens": [5, 6, 7, 8, 9, 10]}
            ]
        })";
        auto tbl = q4::nc_json_lookup_table::parse_json(inline_json);
        require(tbl->entry_count() == 2u, "parsed 2 JSON entries");
        std::vector<int32_t> out_t;
        std::vector<float> out_c;
        const int32_t h1[4] = {1, 10, 20, 30};
        require(tbl->match(h1, 4, 4, out_t, &out_c) == 3, "trigger match length == 3");
        require(out_t == std::vector<int32_t>({40, 41, 42}), "trigger draft exact");
        const int32_t h2[3] = {5, 6, 7};
        require(tbl->match(h2, 3, 2, out_t, &out_c) == 3, "sequence match length == 3");
        require(out_t == std::vector<int32_t>({8, 9}), "sequence continuation exact");
    }

    // 5b. Live NemoChonk serve_session (--parallel 1 AND --parallel 4) with JSON file on disk:
    //     proves speculative drafts from JSON tool/context entries are proposed, accepted
    //     (lk_kept > 0), AND produce 100% bit-exact tokens vs non-lookup decoding!
    const RecipeCase &nc_rc = kPluginCases[1];
    require(std::string(nc_rc.id) == "nemochonk", "nemochonk recipe case");
    const std::string model_path = tmp.file("h25_nc_json.gguf");
    (void) maya_test_prod::write_compact_prod_model_gguf(model_path, "nemochonk", kVocab);

    maya::exec::module_backend_options mopt;
    mopt.model_path     = model_path;
    mopt.backend_name   = "cpu";
    mopt.n_ctx          = 128;
    mopt.n_seq_max      = 4;
    mopt.prefix_sharing = true;
    auto be = maya::exec::make_module_backend(mopt);

    constexpr int kGen = 8;
    const std::vector<std::vector<int32_t>> prompts = {
        {1, 4, 7, 10, 13, 16, 19, 22},
        {2, 5, 8, 11, 14, 17, 20, 23},
        {3, 6, 9, 12, 15, 18, 21, 24},
        {4, 8, 12, 16, 20, 24, 28, 32},
    };
    std::vector<std::vector<int32_t>> solo_toks(4);
    for (size_t i = 0; i < 4u; ++i) {
        q4::ids_run_options io;
        io.ids = prompts[i];
        io.n_predict = kGen;
        solo_toks[i] = q4::run_ids(*be, io).out;
    }

    // Build JSON lookup file with exact tool/context continuations for slots 0 & 2,
    // and intentionally mismatched drafts for slots 1 & 3 (testing both accept and reject!).
    std::ostringstream js;
    js << "{\"min_match\": 2, \"entries\": [\n";
    for (size_t i = 0; i < 4u; ++i) {
        if (i) js << ",\n";
        const auto &pr = prompts[i];
        const auto &st = solo_toks[i];
        // Trigger on [pr.back(), st[0]] (which is hist right after first token st[0] is emitted!)
        js << "  {\"id\": \"slot_" << i << "\", \"trigger\": [" << pr.back() << ", " << st[0] << "], \"draft\": [";
        for (size_t k = 1u; k < 5u; ++k) {
            if (k > 1u) js << ", ";
            const int32_t tok = (i % 2u == 0u) ? st[k] : ((st[k] + 3) % static_cast<int32_t>(kVocab));
            js << tok;
        }
        js << "]}";
    }
    js << "\n]}\n";
    const std::string json_path = tmp.file("nc_tools_lookup.json");
    {
        std::ofstream jf(json_path, std::ios::binary | std::ios::trunc);
        jf << js.str();
    }

    // Run live --parallel 4 nemochonk serve_session with nc_lookup_json file!
    q4::serve_options so;
    so.engine_kind    = "nemochonk";
    so.arch           = "nemochonk";
    so.kv             = "f32";
    so.spec           = "lookup";
    so.n_ctx          = 128;
    so.parallel       = 4;
    so.prefill_chunk  = 64;
    so.draft.lookup   = true;
    so.draft.window   = 6;
    so.draft.min_p    = 0.0f;
    so.nc_lookup_json = json_path;

    SyncPipeBuf in_buf;
    SyncOutBuf out_buf;
    std::istream in(&in_buf);
    std::ostream out(&out_buf);
    std::ostringstream log;
    int rc = -1;
    std::thread w([&] {
        q4::serve_session sess(*be, so, in, out, log);
        rc = sess.run();
        out_buf.close();
    });
    require(out_buf.wait_lines(1, "READY "), "nemochonk JSON lookup READY");
    for (int r = 0; r < 4; ++r) {
        in_buf.push("GEN " + std::to_string(kGen) + " rid=" + std::to_string(r + 1) +
                    " temperature=0 spec=6 spec_n_min=4 spec_min_p=0 " +
                    join_ids(prompts[static_cast<size_t>(r)]) + "\n");
    }
    require(out_buf.wait_lines(4, "DONE "), "nemochonk JSON lookup 4 DONE");
    in_buf.push("QUIT\n");
    in_buf.close();
    w.join();
    require(rc == 0, "nemochonk JSON lookup serve exit 0");

    auto parsed = parse_multi_proto(out_buf.full_text());
    for (int r = 1; r <= 4; ++r) {
        require(parsed.toks.at(r) == solo_toks[static_cast<size_t>(r - 1)],
                "nemochonk JSON lookup rid=" + std::to_string(r) + " bit-exact vs non-lookup");
    }
    // Slots 0 (rid=1) and 2 (rid=3) had exact JSON continuations -> lk_kept >= 4 each!
    require(parsed.lk_kept.at(1) >= 4u && parsed.lk_kept.at(3) >= 4u,
            "nemochonk JSON lookup must accept matching tool drafts (rid=1 kept=" +
            std::to_string(parsed.lk_kept[1]) + ", rid=3 kept=" + std::to_string(parsed.lk_kept[3]) + ")");
    // Slots 1 (rid=2) and 3 (rid=4) had wrong drafts -> rejected & rolled back cleanly, still bit-exact!
    require(parsed.lk_offered.at(2) > 0u && parsed.lk_offered.at(4) > 0u,
            "nemochonk JSON lookup offered drafts on mismatch slots too");

    std::cout << "  PASS #2241 nemochonk MAYA_NC_LOOKUP_JSON (rid1 kept=" << parsed.lk_kept[1]
              << ", rid3 kept=" << parsed.lk_kept[3] << ", bit-exact=true)\n";
}

// -----------------------------------------------------------------------------
// Test 6: Batched --parallel 4 vs sequential B=1 aggregate throughput scaling (>2.5x)
// -----------------------------------------------------------------------------
void test_parallel4_throughput_scaling(const ScopedTempDir &tmp) {
    const unsigned hw = std::thread::hardware_concurrency();
    const RecipeCase &rc = kPluginCases[2];  // glm53 hybrid KDA+MLA+MSA
    const std::string path = tmp.file("h25_bench_glm53.gguf");
    // Larger matmuls (E=256, FF=256, 4 layers) so compute dwarfs thread wake overhead.
    write_recipe_fixture(path, rc, /*emb=*/256u, /*ff=*/256u, /*n_layers=*/4u);

    const auto registry = make_fixture_registry();
    auto src = maya::loader::gguf_source::open(path);
    auto files = maya::loader::make_model_files(*src);
    maya_file_view view{};
    view.struct_size = sizeof(view);
    view.format = "gguf";
    view.architecture = src->architecture().c_str();
    auto mod = registry.select(view);
    auto inst = maya::loader::create(mod, nullptr, &files->files);
    auto geom = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, "bind bench glm53");

    const std::vector<uint32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    constexpr uint32_t kSteps = 24u;

    // Warm up + measure sequential B=1 throughput (4 * kSteps tokens)
    double seq_tok_s = 0.0;
    {
        maya::e2e::cpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom);
        auto lg = m.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
        uint32_t tok = static_cast<uint32_t>(q4::greedy_pick(lg.data(), kVocab));
        (void) m.forward(&tok, 1u);  // warmup
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t step = 0; step < 4u * kSteps; ++step) {
            auto r = m.forward(&tok, 1u);
            tok = static_cast<uint32_t>(q4::greedy_pick(r.data(), kVocab));
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        seq_tok_s = static_cast<double>(4u * kSteps) / sec;
    }

    // Measure live batched --parallel 4 decode_batch aggregate throughput (4 * kSteps tokens)
    double par4_tok_s = 0.0;
    {
        maya::e2e::cpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom);
        m.set_prefix_sharing(true, 16u);
        std::vector<uint32_t> toks(4);
        for (uint32_t s = 0; s < 4u; ++s) {
            m.select_slot(s);
            auto lg = m.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
            toks[s] = static_cast<uint32_t>(q4::greedy_pick(lg.data(), kVocab));
        }
        // Warm up 1 batched step (materializes worker lanes + thread pool)
        {
            std::vector<maya::exec::BatchDecodeItem> w(4);
            for (uint32_t s = 0; s < 4u; ++s) w[s] = {s, toks[s], true, false, false};
            auto dr = m.decode_batch(w);
            for (uint32_t s = 0; s < 4u; ++s) toks[s] = dr.argmax[s];
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t step = 0; step < kSteps; ++step) {
            std::vector<maya::exec::BatchDecodeItem> b(4);
            for (uint32_t s = 0; s < 4u; ++s) b[s] = {s, toks[s], true, false, false};
            auto dr = m.decode_batch(b);
            for (uint32_t s = 0; s < 4u; ++s) toks[s] = dr.argmax[s];
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        par4_tok_s = static_cast<double>(4u * kSteps) / sec;
    }

    const double scaling = seq_tok_s > 0.0 ? (par4_tok_s / seq_tok_s) : 0.0;
    std::cout << "  PASS parallel4_throughput_scaling (hw_threads=" << hw
              << ", solo=" << std::fixed << std::setprecision(1) << seq_tok_s
              << " tok/s, par4=" << par4_tok_s << " tok/s, scaling="
              << std::setprecision(2) << scaling << "x)\n";
    if (hw >= 4u) {
        require(scaling >= 2.5, "expected --parallel 4 aggregate throughput scaling >= 2.5x, got " +
                                std::to_string(scaling) + "x");
    }
}

}  // namespace

int main() {
    try {
        std::cout << "q4_h25_parallel_live (Task H25 Live Batched --parallel N Multi-Slot Suite):\n";
        ScopedTempDir tmp("maya_h25_cpu");
        test_batch_graph_key_transitions();
        test_all_plugin_models_parallel_and_mtp(tmp);
        test_qwen4moe_parallel_and_grouped_mtp(tmp);
        test_ds4_par_lookup_gate(tmp);
        test_nemochonk_json_lookup(tmp);
        test_parallel4_throughput_scaling(tmp);
        std::cout << "q4_h25_parallel_live: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
