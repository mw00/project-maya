// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Task H25 Live GPU Batched --parallel N Multi-Slot Verification Suite (CUDA/HIP):
//   1. Live GPU batched B=1..4 decode_batch across real/recipe plug-in models
//      (ik2, nemochonk, glm53, ds4, hy4) with Phase 3 shared PrefixBlockPool
//      blocks, bit-exact solo == parallel parity, and mid-stream slot cancel isolation
//   2. Live batched CUDA/HIP StepGraph capture/replay/invalidation keyed by
//      (active_mask, kv_cap, generation) on slot join/cancel/KV grow
//   3. #2238/#2240 GPU multi-conv batched MTP verify (verify_batch_mtp) with
//      asymmetric per-slot accept lengths and independent per-slot KV/prefix rewind
//   4. #2199 DS4 ParLookupGate + #2241 NemoChonk MAYA_NC_LOOKUP_JSON on GPU
//   5. 0 device allocation leaks verified via gpu_model::global_live_allocs().

#include "include/maya/model_recipe.h"
#include "q4_dev.h"
#include "q4_draft.h"
#include "q4_gguf.h"
#include "q4_modes.h"
#include "q4_serve.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/exec/step_graph.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("q4_test_h25_parallel_live FAIL: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x48323599ull;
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
    const double scale = ne.size() >= 2 && ne[0] > 0 ? (0.30 / std::sqrt(static_cast<double>(ne[0]))) : 0.05;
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
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); }
    void put_str(const std::string &s) { put_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4u); put_u32(v); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8u); put_str(v); ++count; }
    void bool_arr(const std::string &k, const std::vector<uint8_t> &vals) {
        put_str(k); put_u32(9u); put_u32(7u); put_u64(vals.size());
        for (uint8_t v : vals) buf.push_back(v ? 1u : 0u);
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
    require(static_cast<bool>(f), "write mini gguf");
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

void write_recipe_fixture(const std::string &path, const RecipeCase &rc) {
    uint32_t hc = 0;
    for (int i = 0; i < 4; ++i) {
        if ((rc.layers[i].flags & maya::recipe::flag_hc) != 0) hc = 4;
    }
    maya::recipe::model_config_view v{};
    v.n_layer = 4; v.n_embd = kE; v.n_head = kH; v.n_kv_head = kKVH; v.head_dim = kHD;
    v.n_expert = kNE; v.n_expert_used = kNEU; v.n_ff = kNFF; v.n_shared = kNS;
    v.hc_mult = hc; v.n_rot = kROT; v.n_vocab = kVocab; v.window = kWin;
    v.capabilities = rc.caps; v.layers = rc.layers;

    const std::string p = std::string(rc.prefix) + ".";
    MiniKv kv;
    kv.str("general.architecture", rc.arch);
    kv.str("general.name", std::string("tiny-h25-gpu-") + rc.id);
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
    for (uint32_t il = 0; il < 4; ++il) {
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

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    ScopedTempDir tmp("maya_h25_gpu_d" + std::to_string(dev_idx));
    const auto registry = maya::loader::builtin_registry({});

    // 1. Live GPU StepGraph batched capture/replay/invalidation micro-test
    {
        q4::gpu_backend_options opt{};
        opt.devices    = {dev_idx};
        opt.repeatable = false;
        auto ops       = q4::open_backend(gpu_ops, opt);
        q4_launch launch{};
        launch.dev   = 0;
        launch.queue = q4_queue_compute;

        constexpr uint32_t kV = 64u;
        constexpr uint32_t kB = 4u;
        void *d_log = ops->alloc(0, kB * kV * sizeof(float), q4_mem::device);
        std::vector<float> h_log(kB * kV, 0.0f);
        for (uint32_t b = 0; b < kB; ++b) {
            h_log[b * kV + (10u + b * 7u)] = 9.0f;
        }
        ops->copy(launch, d_log, h_log.data(), h_log.size() * sizeof(float));
        ops->sync(launch);

        maya::exec::StepGraph sg;
        sg.init(*ops, 0, kV, /*enabled=*/true);
        const uint32_t toks[4] = {1, 2, 3, 4};
        const uint32_t pos[4]  = {16, 17, 18, 19};
        std::vector<uint32_t> arg;

        const maya::exec::BatchStepGraphKey k1{0x0Fu, 64u, 0u, 0u, 1u};
        const auto tr1 = sg.run_batch_argmax(
            launch, toks, pos, 4u, k1, true,
            [&](const int32_t *, const int32_t *, uint32_t n, bool with_argmax) {
                if (with_argmax) sg.emit_batch_argmax(launch, static_cast<const float *>(d_log), n);
            },
            arg);
        require(arg.size() == 4u && arg[0] == 10u && arg[1] == 17u && arg[2] == 24u && arg[3] == 31u,
                "GPU StepGraph batched argmax exact");

        const auto tr2 = sg.run_batch_argmax(
            launch, toks, pos, 4u, k1, true,
            [&](const int32_t *, const int32_t *, uint32_t n, bool with_argmax) {
                if (with_argmax) sg.emit_batch_argmax(launch, static_cast<const float *>(d_log), n);
            },
            arg);

        // Slot cancel -> active_mask 0b1101, gen=2 -> invalidates & recaptures!
        const maya::exec::BatchStepGraphKey k2{0x0Du, 64u, 0u, 0u, 2u};
        const auto tr3 = sg.run_batch_argmax(
            launch, toks, pos, 3u, k2, true,
            [&](const int32_t *, const int32_t *, uint32_t n, bool with_argmax) {
                if (with_argmax) sg.emit_batch_argmax(launch, static_cast<const float *>(d_log), n);
            },
            arg);
        if (sg.enabled()) {
            require(tr1.captured && tr2.replayed && tr3.invalidated && tr3.captured,
                    "GPU StepGraph batched capture/replay/invalidation lifecycle");
        }
        sg.release();
        ops->release(0, d_log, q4_mem::device);
        std::cout << "  PASS dev[" << dev_idx << "] GPU StepGraph batched capture/replay/invalidation\n";
    }

    // 2. All 5 plug-in models on GPU: B=4 decode_batch (Phase 3 shared prefix) +
    //    mid-stream slot cancel + #2238/#2240 asymmetric verify_batch_mtp + #2199/#2241
    std::vector<uint32_t> shared_pre(32);
    for (uint32_t i = 0; i < 32u; ++i) shared_pre[i] = 1u + ((i * 7u + 3u) % (kVocab - 2u));
    const std::vector<std::vector<uint32_t>> sufs = {
        {11, 22, 33, 44, 55, 12},
        {50, 41, 32, 23, 14, 5},
        {7, 17, 27, 37, 47, 57},
        {60, 51, 42, 31, 20, 10},
    };
    constexpr uint32_t kGen = 7u;

    for (const RecipeCase &rc : kCases) {
        const std::string path = tmp.file(std::string("h25_gpu_") + rc.id + ".gguf");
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
        require(binder.bind(mod, inst.get(), geom) == 0, std::string("bind GPU ") + rc.id);

        std::vector<std::vector<uint32_t>> prompts(4);
        for (size_t s = 0; s < 4u; ++s) {
            prompts[s] = shared_pre;
            prompts[s].insert(prompts[s].end(), sufs[s].begin(), sufs[s].end());
        }

        // Solo GPU reference
        std::vector<std::vector<uint32_t>> solo_toks(4);
        {
            maya::e2e::gpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom, gpu_ops, dev_idx, true);
            for (size_t s = 0; s < 4u; ++s) {
                m.reset();
                auto lg = m.forward(prompts[s].data(), static_cast<uint32_t>(prompts[s].size()));
                uint32_t tok = static_cast<uint32_t>(q4::greedy_pick(lg.data(), kVocab));
                solo_toks[s].push_back(tok);
                for (uint32_t step = 1u; step < kGen; ++step) {
                    lg = m.forward(&tok, 1u);
                    tok = static_cast<uint32_t>(q4::greedy_pick(lg.data(), kVocab));
                    solo_toks[s].push_back(tok);
                }
            }
        }

        // Parallel B=4 GPU with Phase 3 shared prefix + asymmetric verify_batch_mtp + mid-stream cancel
        {
            maya::e2e::gpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom, gpu_ops, dev_idx, true);
            m.set_prefix_sharing(true, 16u);
            if (std::string(rc.id) == "ds4") {
                m.set_par_lookup_gate(q4::par_lookup_gate::parse_env("auto"));
                require(m.par_lookup_allowed(4u, 1u) && !m.par_lookup_allowed(4u, 4u),
                        "GPU ds4 ParLookupGate auto_gate");
            }
            if (std::string(rc.id) == "nemochonk") {
                m.load_nc_lookup_json(R"([{"trigger":[10,20],"draft":[30,31]}])");
                require(m.nc_lookup_json_entries() == 1u, "GPU nemochonk JSON lookup loaded");
                std::vector<int32_t> mt;
                const int32_t h[2] = {10, 20};
                require(m.match_nc_lookup_json(h, 2, 2, mt) == 2 && mt == std::vector<int32_t>({30, 31}),
                        "GPU nemochonk JSON lookup match");
            }

            std::vector<std::vector<uint32_t>> par_toks(4);
            for (uint32_t s = 0; s < 4u; ++s) {
                m.select_slot(s);
                auto lg = m.forward(prompts[s].data(), static_cast<uint32_t>(prompts[s].size()));
                par_toks[s].push_back(static_cast<uint32_t>(q4::greedy_pick(lg.data(), kVocab)));
            }

            // Asymmetric multi-conv MTP verify (#2238/#2240): accepted = [0, 1, 2, 3]
            const uint32_t want_acc[4] = {0u, 1u, 2u, 3u};
            std::vector<maya::exec::BatchMtpVerifyItem> vbatch(4);
            for (uint32_t s = 0; s < 4u; ++s) {
                vbatch[s].slot          = s;
                vbatch[s].active        = true;
                vbatch[s].verify_window = true;
                vbatch[s].want_logits   = true;
                vbatch[s].tokens.push_back(solo_toks[s][0]);
                for (uint32_t d = 0; d < 3u; ++d) {
                    const uint32_t truth = solo_toks[s][1u + d];
                    vbatch[s].tokens.push_back(d < want_acc[s] ? truth : ((truth + 1u) % kVocab));
                }
            }
            const auto vres = m.verify_batch_mtp(vbatch, /*auto_rewind=*/true);
            for (uint32_t s = 0; s < 4u; ++s) {
                require(vres.slots[s].accepted == want_acc[s],
                        std::string("GPU ") + rc.id + " slot " + std::to_string(s) + " accepted mismatch");
                for (uint32_t tok : vres.slots[s].emitted) par_toks[s].push_back(tok);
            }

            // Cancel slot 1 mid-stream, finish slots 0, 2, 3 via decode_batch
            m.free_slot(1u);
            while (par_toks[0].size() < kGen || par_toks[2].size() < kGen || par_toks[3].size() < kGen) {
                std::vector<maya::exec::BatchDecodeItem> b(4);
                for (uint32_t s = 0; s < 4u; ++s) {
                    b[s].slot        = s;
                    b[s].token       = par_toks[s].back();
                    b[s].active      = (s != 1u) && (par_toks[s].size() < kGen);
                    b[s].want_logits = true;
                }
                const auto dr = m.decode_batch(b);
                for (uint32_t s = 0; s < 4u; ++s) {
                    if (b[s].active) par_toks[s].push_back(dr.argmax[s]);
                }
            }
            for (uint32_t s : {0u, 2u, 3u}) {
                require(par_toks[s] == solo_toks[s],
                        std::string("GPU ") + rc.id + " slot " + std::to_string(s) + " bit-exact vs solo");
            }
        }
        std::cout << "  PASS dev[" << dev_idx << "] GPU " << std::left << std::setw(10) << rc.id
                  << " B=4 decode_batch + verify_batch_mtp + cancel_iso bit-exact=true\n";
    }

    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "leaked GPU device allocations");
}

}  // namespace

int main() {
    try {
        std::cout << "q4_test_h25_parallel_live (Task H25 Live GPU Batched --parallel N Suite):\n";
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
        for (size_t d = 0; d < devs.size(); ++d) {
            run_on_device(gpu_ops, static_cast<int>(d));
        }
        std::cout << "q4_test_h25_parallel_live: ALL PASSED (leaks=0)\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
