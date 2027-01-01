// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h42c3_ds4_2xtp4_numa_tc_test.cpp - Clean-room tests for H42c3:
//   1. Generalized 2x TP4 + Lead GPU 0 & TP=4 group planning for ds4 (multi_gpu_plan).
//   2. Live 4-GPU ds4 EXL3 TP=4 forward parity (--repeatable FP64 AllReduce exact vs 1-GPU
//      and fast P2P BF16 AllReduce cos > 0.9999 + exact greedy match) + multi-stage
//      Lead(TP=1) + Helper(TP=2) live execution with lm_head_on_lead.
//   3. NUMA-pinned CpuRamExpertLane EXL3 execution + hot-expert VRAM cache hybrid parity +
//      reversible DS4_TP_BORROW lend/reclaim cycle (0 leaks).
//   4. Batched T=32, 64 Tensor-Core sparse+window prompt attention (D=128/256/512) and
//      Tensor-Core EXL3 trellis prefill GEMM parity vs FP64 reference.

#include "cpu/q4_cpu_exl3.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4g_exl3_fast.h"
#include "gpu/q4g_tp_allreduce.h"
#include "q4_exl3_load.h"
#include "q4_gguf.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/gpu_model.h"
#include "src/exec/ik2_gpustore_box.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/exec/state_codec.h"
#include "src/exec/state_tx_guards.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

struct q4g_ds4_dispatch_counts {
    uint64_t sparse_attn_tc        = 0u;
    uint64_t sparse_attn_scalar    = 0u;
    uint64_t index_score_fast_dp4a = 0u;
    uint64_t index_score_fast_f32  = 0u;
    uint64_t index_score_generic   = 0u;
    uint64_t cand_blocks_radix     = 0u;
    uint64_t cand_blocks_generic   = 0u;
};
q4g_ds4_dispatch_counts q4g_ds4_get_dispatch_counts();

namespace maya::e2e {
namespace ds4_coord_detail {
struct Ds4ArSiteRecord {
    uint32_t layer       = 0u;
    uint8_t  is_ffn      = 0u;
    uint8_t  forced_fp64 = 0u;
};
}  // namespace ds4_coord_detail
struct Ds4TestDebugCounters {
    uint64_t grouped_pf_launches           = 0u;
    uint64_t grouped_pf_streamed           = 0u;
    uint64_t grouped_pf_resident_fallbacks = 0u;
    uint32_t grouped_pf_min_chunk          = 0u;
    uint32_t grouped_pf_max_chunk          = 0u;
    std::vector<uint32_t> grouped_pf_input_sizes;
    uint64_t exl3_cpu_evals                = 0u;
    uint64_t forced_fp64_ar_calls          = 0u;
    uint64_t bf16_ar_calls                 = 0u;
    std::vector<ds4_coord_detail::Ds4ArSiteRecord> ar_sites;
};
struct Ds4TestTpPlanSnapshot {
    uint32_t             tp_rank = 0u;
    std::vector<uint8_t> proposed;
    std::vector<uint8_t> agreed;
    std::vector<uint8_t> installed;
};
std::vector<uint8_t> ds4_installed_gguf_tp_modes_for_test(const gpu_model *m);
std::vector<Ds4TestTpPlanSnapshot> ds4_last_group_tp_plan_for_test();
Ds4TestDebugCounters ds4_debug_counters_for_test(const gpu_model *m);
}  // namespace maya::e2e

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("H42c3 FAIL: " + msg);
}

struct ScopedEnvVar {
    std::string key;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnvVar(const char *k, const char *val) : key(k) {
        if (const char *cur = std::getenv(k)) {
            had_prev = true;
            prev_val = cur;
        }
        set_raw(val);
    }
    ~ScopedEnvVar() {
        if (had_prev) set_raw(prev_val.c_str());
        else set_raw(nullptr);
    }
    void set_raw(const char *val) const {
#ifdef _WIN32
        _putenv_s(key.c_str(), val ? val : "");
#else
        if (val != nullptr) setenv(key.c_str(), val, 1);
        else unsetenv(key.c_str());
#endif
    }
};

struct xorshift32 {
    uint32_t s = 0x42c31234u;
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next() & 0x00ffffffu) / static_cast<float>(0x01000000u);
        return lo + (hi - lo) * u;
    }
};

uint16_t f32_to_f16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint16_t>(s | 0x7e00u);
    if (a >= 0x477ff000u) return static_cast<uint16_t>(s | 0x7c00u);
    if (a < 0x38800000u) {
        float af = 0.0f;
        std::memcpy(&af, &a, 4);
        const uint32_t q = static_cast<uint32_t>(std::nearbyint(af * 16777216.0f));
        return static_cast<uint16_t>(s | q);
    }
    const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
    return static_cast<uint16_t>(s | (r >> 13));
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

uint32_t argmax_vec(const std::vector<float> &v) {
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

// ---- Test 1: 2x TP4 + Lead GPU 0 & TP=4 Group Planning --------------------

void test_2xtp4_group_planning() {
    using namespace maya::exec;

    // 1a. 9-GPU heterogeneous rig: GPU 0 (24 GiB) + GPUs 1..8 (16 GiB).
    std::vector<DeviceBudget> rig9(9);
    rig9[0] = DeviceBudget{0, 21ull << 30, 936.0 * 3.0, 936.0, false, 82, "sm_86", "GPU-24G"};
    for (int d = 1; d < 9; ++d) {
        rig9[static_cast<size_t>(d)] =
            DeviceBudget{d, 14ull << 30, 448.0 * 2.4, 448.0, false, 36, "sm_120", "GPU-16G"};
    }
    TopologyInput tin9{};
    tin9.module_id              = "ds4";
    tin9.architecture           = "deepseek41";
    tin9.layer_in.n_layer       = 40u;
    tin9.layer_in.embed_bytes   = 1300ull << 20;
    tin9.layer_in.head_bytes    = 500ull << 20;
    tin9.layer_in.layer_bytes.assign(40u, 6000ull << 20);
    tin9.n_head                 = 64u;
    tin9.n_kv_head              = 1u;
    tin9.n_expert               = 384u;
    tin9.n_vocab                = 129280u;
    tin9.expert_bytes_per_layer = 5800ull << 20;
    tin9.dense_bytes_total      = 3500ull << 20;
    tin9.has_shared_experts     = true;
    tin9.allow_lm_head_on_lead  = true;

    const MultiGpuPlan p9 = plan_multi_gpu_topology(rig9, tin9);
    require(p9.tp_stage_groups.size() == 3u, "9-GPU ds4 must form 3 stage groups (Lead + 2x TP4)");
    require(p9.tp_stage_groups[0].ranks == std::vector<int>({0}), "Stage 0 must be Lead GPU 0");
    require(p9.tp_stage_groups[1].ranks == std::vector<int>({1, 2, 3, 4}), "Stage 1 must be TP4-A (GPUs 1..4)");
    require(p9.tp_stage_groups[2].ranks == std::vector<int>({5, 6, 7, 8}), "Stage 2 must be TP4-B (GPUs 5..8)");
    require(p9.tp_stage_groups[0].holds_head, "Lead GPU 0 must hold LM head when VRAM permits");
    require(!p9.tp_stage_groups[1].holds_head && !p9.tp_stage_groups[2].holds_head, "Only Lead holds head");
    require(p9.tp_stage_groups[0].layer_begin == 0u &&
            p9.tp_stage_groups[0].layer_end == p9.tp_stage_groups[1].layer_begin &&
            p9.tp_stage_groups[1].layer_end == p9.tp_stage_groups[2].layer_begin &&
            p9.tp_stage_groups[2].layer_end == 40u,
            "Stage layer ranges must partition [0..40) contiguously");
    require(p9.tp_stage_groups[0].layer_end >= 4u && p9.tp_stage_groups[0].layer_end <= 10u,
            "Lead layer count should match ~15% VRAM share");

    // 1b. 4 homogeneous GPUs (CUDA_VISIBLE_DEVICES=1,2,3,4) -> 1x TP4.
    std::vector<DeviceBudget> rig4(4);
    for (int d = 0; d < 4; ++d) {
        rig4[static_cast<size_t>(d)] =
            DeviceBudget{d + 1, 14ull << 30, 448.0 * 2.4, 448.0, false, 36, "sm_120", "GPU-16G"};
    }
    const MultiGpuPlan p4 = plan_multi_gpu_topology(rig4, tin9);
    require(p4.topology == MultiGpuTopology::TensorParallel, "4 homogeneous GPUs must select TensorParallel");
    require(p4.tp_stage_groups.size() == 1u && p4.tp_stage_groups[0].ranks.size() == 4u,
            "4 homogeneous GPUs must form 1x TP4");
    require(p4.tp_stage_groups[0].layer_begin == 0u && p4.tp_stage_groups[0].layer_end == 40u,
            "1x TP4 owns all 40 layers");

    // 1c. 8 homogeneous GPUs with 240 GiB DS4 -> 2x TP4.
    std::vector<DeviceBudget> rig8(8);
    for (int d = 0; d < 8; ++d) {
        rig8[static_cast<size_t>(d)] =
            DeviceBudget{d + 1, 14ull << 30, 448.0 * 2.4, 448.0, false, 36, "sm_120", "GPU-16G"};
    }
    const MultiGpuPlan p8 = plan_multi_gpu_topology(rig8, tin9);
    require(p8.tp_stage_groups.size() == 2u, "8 homogeneous GPUs on 240 GiB ds4 must form 2x TP4");
    require(p8.tp_stage_groups[0].ranks == std::vector<int>({0, 1, 2, 3}) &&
            p8.tp_stage_groups[1].ranks == std::vector<int>({4, 5, 6, 7}),
            "2x TP4 rank partitioning");

    // 1d. Fail-closed checks: explicit pipeline mode & manual --layer-split disable TP groups.
    TopologyInput tin_pipe = tin9;
    tin_pipe.preferred_mode = "pipeline";
    const MultiGpuPlan pp = plan_multi_gpu_topology(rig9, tin_pipe);
    require(pp.topology == MultiGpuTopology::Pipeline && pp.tp_stage_groups.empty(),
            "explicit pipeline must fail closed to Pipeline without TP groups");

    std::cout << "[PASS] Test 1: 2x TP4 + Lead GPU 0, 1x TP4, 2x TP4(8-GPU), and fail-closed planning ("
              << p9.summary << ")\n";
}

// ---- Synthetic Multi-Shard HF Safetensors EXL3 DS4 Builder (TP4-sharded) --

struct shard_builder {
    struct rec {
        std::string          name;
        std::string          dtype;
        std::vector<int64_t> shape;
        uint64_t             off0 = 0;
        uint64_t             off1 = 0;
    };
    std::vector<rec>     recs;
    std::vector<uint8_t> payload;

    void add(const std::string &name, const std::string &dtype, const std::vector<int64_t> &shape, const void *src,
             size_t nbytes) {
        const size_t pad = (8u - (payload.size() & 7u)) & 7u;
        payload.resize(payload.size() + pad, 0u);
        rec r{};
        r.name  = name;
        r.dtype = dtype;
        r.shape = shape;
        r.off0  = payload.size();
        if (nbytes > 0u) {
            const size_t pos = payload.size();
            payload.resize(pos + nbytes);
            std::memcpy(payload.data() + pos, src, nbytes);
        }
        r.off1 = payload.size();
        recs.push_back(std::move(r));
    }

    void write(const fs::path &path) const {
        std::ostringstream hdr;
        hdr << "{";
        for (size_t i = 0; i < recs.size(); ++i) {
            if (i > 0u) hdr << ",";
            const auto &r = recs[i];
            hdr << "\"" << r.name << "\":{\"dtype\":\"" << r.dtype << "\",\"shape\":[";
            for (size_t d = 0; d < r.shape.size(); ++d) {
                if (d > 0u) hdr << ",";
                hdr << r.shape[d];
            }
            hdr << "],\"data_offsets\":[" << r.off0 << "," << r.off1 << "]}";
        }
        hdr << "}";
        std::string hs = hdr.str();
        while ((hs.size() & 7u) != 0u) hs.push_back(' ');
        const uint64_t hlen = hs.size();
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        require(os.good(), "failed to open shard: " + path.string());
        os.write(reinterpret_cast<const char *>(&hlen), 8);
        os.write(hs.data(), static_cast<std::streamsize>(hs.size()));
        if (!payload.empty()) {
            os.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
        require(os.good(), "failed to write shard: " + path.string());
    }
};

void build_synthetic_ds4_exl3_tp4_dir(const fs::path &dir, bool mixed_codebooks = false, uint32_t ne_override = 8u) {
    fs::create_directories(dir);
    xorshift32 rng{0x42c3beefu};

    // Geometry cleanly divisible by TP=4 (H=8 -> 2/rank, OG=4 -> 1/rank, FF=512 -> 128/rank, NE=ne_override).
    const uint32_t NL = 4u, E = 128u, V = 256u, H = 8u, HD = 128u, QR = 128u;
    const uint32_t OG = 4u, OL = 128u, OA_PER = (H / OG) * HD, OA_TOT = OG * OL;
    const uint32_t IH = 2u, ID = 128u, NE = ne_override, FF = 512u, HC = 4u;

    {
        std::ofstream cf(dir / "config.json", std::ios::trunc);
        cf << "{\n"
              "  \"architectures\": [\"DeepseekV41ForCausalLM\"],\n"
              "  \"model_type\": \"deepseek_v41\",\n"
              "  \"quantization_config\": {\n"
              "    \"quant_method\": \"exl3\",\n"
              "    \"codebook\": \"mul1\",\n"
              "    \"head_bits\": 6,\n"
              "    \"avg_bits\": 3.5\n"
              "  },\n"
              "  \"text_config\": {\n"
              "    \"model_type\": \"deepseek_v41_text\",\n"
              "    \"vocab_size\": " << V << ",\n"
              "    \"hidden_size\": " << E << ",\n"
              "    \"moe_intermediate_size\": " << FF << ",\n"
              "    \"num_hidden_layers\": " << NL << ",\n"
              "    \"num_attention_heads\": " << H << ",\n"
              "    \"num_key_value_heads\": 1,\n"
              "    \"head_dim\": " << HD << ",\n"
              "    \"qk_rope_head_dim\": 64,\n"
              "    \"q_lora_rank\": " << QR << ",\n"
              "    \"o_lora_rank\": " << OL << ",\n"
              "    \"o_groups\": " << OG << ",\n"
              "    \"swiglu_limit\": 10.0,\n"
              "    \"rms_norm_eps\": 1e-6,\n"
              "    \"rope_theta\": 10000,\n"
              "    \"compress_rope_theta\": 160000,\n"
              "    \"n_routed_experts\": " << NE << ",\n"
              "    \"num_experts_per_tok\": 2,\n"
              "    \"routed_scaling_factor\": 1.5,\n"
              "    \"sliding_window\": 16,\n"
              "    \"compress_ratios\": [0, 2, 2, 1],\n"
              "    \"kv_source_layer_ids\": [1, 3],\n"
              "    \"index_source_layer_ids\": [1, 3],\n"
              "    \"index_n_heads\": " << IH << ",\n"
              "    \"index_head_dim\": " << ID << ",\n"
              "    \"index_topk\": 8,\n"
              "    \"candidate_block_size\": 4,\n"
              "    \"candidate_source_layer_id\": 1,\n"
              "    \"candidate_topk_blocks\": 4,\n"
              "    \"hc_mult\": " << HC << ",\n"
              "    \"hc_sinkhorn_iters\": 10,\n"
              "    \"hc_eps\": 1e-6,\n"
              "    \"max_position_embeddings\": 2048\n"
              "  }\n"
              "}\n";
    }

    shard_builder sh0, sh1;
    std::vector<std::pair<std::string, std::string>> wmap;
    auto add_bf16 = [&](shard_builder &sb, const std::string &fn, const std::string &name,
                        const std::vector<int64_t> &shape, float lo, float hi) {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> buf(n);
        for (size_t i = 0; i < n; ++i) buf[i] = f32_to_bf16(rng.uniform(lo, hi));
        sb.add(name, "BF16", shape, buf.data(), buf.size() * sizeof(uint16_t));
        wmap.emplace_back(name, fn);
    };
    auto add_f32 = [&](shard_builder &sb, const std::string &fn, const std::string &name,
                       const std::vector<int64_t> &shape, const std::vector<float> &vals) {
        sb.add(name, "F32", shape, vals.data(), vals.size() * sizeof(float));
        wmap.emplace_back(name, fn);
    };
    auto add_exl3 = [&](shard_builder &sb, const std::string &fn, const std::string &base, uint32_t k, uint32_t n,
                        uint32_t k2, float sc_amp, uint8_t cb = q4::EXL3_CB_MUL1) {
        const size_t n_u16 = static_cast<size_t>(k / 16u) * (n / 16u) * (8u * k2);
        std::vector<uint16_t> tr(n_u16);
        for (size_t i = 0; i < n_u16; ++i) tr[i] = static_cast<uint16_t>(rng.next() & 0xffffu);
        std::vector<uint16_t> suh(k), svh(n);
        for (uint32_t i = 0; i < k; ++i) suh[i] = f32_to_f16_rn(rng.uniform(-sc_amp, sc_amp));
        for (uint32_t i = 0; i < n; ++i) svh[i] = f32_to_f16_rn(rng.uniform(-sc_amp, sc_amp));
        const uint8_t marker = 1u;
        sb.add(base + ".trellis", "I16", {static_cast<int64_t>(k / 16u), static_cast<int64_t>(n / 16u),
                                          static_cast<int64_t>(8u * k2)},
               tr.data(), tr.size() * sizeof(uint16_t));
        sb.add(base + ".suh", "F16", {static_cast<int64_t>(k)}, suh.data(), suh.size() * sizeof(uint16_t));
        sb.add(base + ".svh", "F16", {static_cast<int64_t>(n)}, svh.data(), svh.size() * sizeof(uint16_t));
        wmap.emplace_back(base + ".trellis", fn);
        wmap.emplace_back(base + ".suh", fn);
        wmap.emplace_back(base + ".svh", fn);
        if (cb == q4::EXL3_CB_MUL1) {
            sb.add(base + ".mul1", "U8", {1}, &marker, 1);
            wmap.emplace_back(base + ".mul1", fn);
        } else if (cb == q4::EXL3_CB_MCG) {
            sb.add(base + ".mcg", "U8", {1}, &marker, 1);
            wmap.emplace_back(base + ".mcg", fn);
        }
        // cb == EXL3_CB_3INST has no marker tensor (loader defaults to EXL3_CB_3INST).
    };

    const std::string f0 = "model-00001-of-00002.safetensors";
    const std::string f1 = "model-00002-of-00002.safetensors";
    add_bf16(sh0, f0, "embed.weight", {static_cast<int64_t>(V), static_cast<int64_t>(E)}, -0.2f, 0.2f);
    add_bf16(sh1, f1, "norm.weight", {static_cast<int64_t>(E)}, 0.8f, 1.2f);
    add_exl3(sh1, f1, "head", E, V, 12u, 0.15f);

    for (uint32_t il = 0; il < NL; ++il) {
        shard_builder &sb     = (il < 2u) ? sh0 : sh1;
        const std::string &fn = (il < 2u) ? f0 : f1;
        const std::string lp  = "layers." + std::to_string(il) + ".";

        add_bf16(sb, fn, lp + "attn_norm.weight", {static_cast<int64_t>(E)}, 0.8f, 1.2f);
        add_bf16(sb, fn, lp + "ffn_norm.weight", {static_cast<int64_t>(E)}, 0.8f, 1.2f);
        const uint32_t nmix = HC * HC + 2u * HC;
        add_bf16(sb, fn, lp + "hc_attn_fn", {static_cast<int64_t>(nmix), static_cast<int64_t>(HC * E)}, -0.05f, 0.05f);
        add_f32(sb, fn, lp + "hc_attn_base", {static_cast<int64_t>(nmix)}, std::vector<float>(nmix, 0.05f));
        add_f32(sb, fn, lp + "hc_attn_scale", {3}, {0.1f, 0.1f, 0.1f});
        add_bf16(sb, fn, lp + "hc_ffn_fn", {static_cast<int64_t>(nmix), static_cast<int64_t>(HC * E)}, -0.05f, 0.05f);
        add_f32(sb, fn, lp + "hc_ffn_base", {static_cast<int64_t>(nmix)}, std::vector<float>(nmix, 0.05f));
        add_f32(sb, fn, lp + "hc_ffn_scale", {3}, {0.1f, 0.1f, 0.1f});

        add_exl3(sb, fn, lp + "attn.wq_a", E, QR, 8u, 0.12f);
        add_bf16(sb, fn, lp + "attn.q_norm.weight", {static_cast<int64_t>(QR)}, 0.8f, 1.2f);
        add_exl3(sb, fn, lp + "attn.wq_b", QR, H * HD, 8u, 0.10f);
        add_exl3(sb, fn, lp + "attn.wkv", E, HD, 8u, 0.12f);
        add_bf16(sb, fn, lp + "attn.kv_norm.weight", {static_cast<int64_t>(HD)}, 0.8f, 1.2f);
        add_f32(sb, fn, lp + "attn.attn_sink", {static_cast<int64_t>(H)}, std::vector<float>(H, 0.1f));

        for (uint32_t gi = 0; gi < OG; ++gi) {
            add_exl3(sb, fn, lp + "attn.wo_a.slice." + std::to_string(gi), OA_PER, OL, 8u, 0.10f);
        }
        add_exl3(sb, fn, lp + "attn.wo_b", OA_TOT, E, 8u, 0.10f);

        if (il == 1u || il == 3u) {
            add_bf16(sb, fn, lp + "attn.compressor.norm.weight", {static_cast<int64_t>(HD)}, 0.8f, 1.2f);
            add_exl3(sb, fn, lp + "attn.compressor.wgate", E, HD, 8u, 0.12f);
            add_exl3(sb, fn, lp + "attn.compressor.wkv", E, HD, 8u, 0.12f);
            add_bf16(sb, fn, lp + "attn.indexer.k_norm.weight", {static_cast<int64_t>(ID)}, 0.8f, 1.2f);
            add_bf16(sb, fn, lp + "attn.indexer.weights_proj.weight",
                     {static_cast<int64_t>(IH), static_cast<int64_t>(E)}, -0.1f, 0.1f);
            add_bf16(sb, fn, lp + "attn.indexer.wk.weight", {static_cast<int64_t>(ID), static_cast<int64_t>(HD)},
                     -0.1f, 0.1f);
            add_exl3(sb, fn, lp + "attn.indexer.wq_b", QR, IH * ID, 8u, 0.10f);
        }

        add_bf16(sb, fn, lp + "ffn.gate.weight", {static_cast<int64_t>(NE), static_cast<int64_t>(E)}, -0.2f, 0.2f);
        add_f32(sb, fn, lp + "ffn.gate.bias", {static_cast<int64_t>(NE)}, std::vector<float>(NE, 0.0f));
        add_exl3(sb, fn, lp + "ffn.shared_experts.w1", E, FF, 7u, 0.10f);
        add_exl3(sb, fn, lp + "ffn.shared_experts.w3", E, FF, 7u, 0.10f);
        add_exl3(sb, fn, lp + "ffn.shared_experts.w2", FF, E, 7u, 0.10f);

        for (uint32_t e = 0; e < NE; ++e) {
            const std::string ep = lp + "ffn.experts." + std::to_string(e) + ".";
            uint8_t cb1 = q4::EXL3_CB_MUL1;
            uint8_t cb3 = q4::EXL3_CB_MUL1;
            uint8_t cb2 = q4::EXL3_CB_MUL1;
            uint32_t k2e = 7u;
            if (mixed_codebooks) {
                if (e == 0u) { cb1 = q4::EXL3_CB_MUL1; cb3 = q4::EXL3_CB_3INST; cb2 = q4::EXL3_CB_MCG; }
                else if (e == 1u) { cb1 = q4::EXL3_CB_3INST; cb3 = q4::EXL3_CB_3INST; cb2 = q4::EXL3_CB_3INST; }
                else if (e == 2u) { cb1 = q4::EXL3_CB_MCG; cb3 = q4::EXL3_CB_MUL1; cb2 = q4::EXL3_CB_3INST; k2e = 10u; }
                else if (e == 3u) { cb1 = q4::EXL3_CB_3INST; cb3 = q4::EXL3_CB_MCG; cb2 = q4::EXL3_CB_MUL1; }
            }
            add_exl3(sb, fn, ep + "w1", E, FF, k2e, 0.10f, cb1);
            add_exl3(sb, fn, ep + "w3", E, FF, k2e, 0.10f, cb3);
            add_exl3(sb, fn, ep + "w2", FF, E, k2e, 0.10f, cb2);
        }
    }

    sh0.write(dir / f0);
    sh1.write(dir / f1);

    std::ofstream idxf(dir / "model.safetensors.index.json", std::ios::trunc);
    idxf << "{\"metadata\":{\"total_size\":0},\"weight_map\":{";
    for (size_t i = 0; i < wmap.size(); ++i) {
        if (i > 0u) idxf << ",";
        idxf << "\"" << wmap[i].first << "\":\"" << wmap[i].second << "\"";
    }
    idxf << "}}\n";
}

// ---- Test 2 & 3: Live 4-GPU TP=4 + Multi-Group + NUMA + DS4_TP_BORROW -----

void test_live_ds4_tp4_numa_and_borrow(const maya_backend_ops_v1 *ops_tbl, int n_dev) {
    require(n_dev >= 4, "H42c3 requires >= 4 visible CUDA GPUs (use CUDA_VISIBLE_DEVICES=1,2,3,4)");

    const fs::path tmp_dir = fs::temp_directory_path() / "maya_h42c3_ds4_exl3_tp4";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    build_synthetic_ds4_exl3_tp4_dir(tmp_dir);

    const std::vector<int32_t> prompt_i32 = {
        1, 5, 9, 17, 23, 31, 42, 55, 63, 71, 88, 95, 101, 112, 127, 134,
        145, 152, 160, 171, 183, 194, 200, 211, 222, 233, 240, 245, 12, 24, 36, 48};
    const std::vector<uint32_t> prompt_u32(prompt_i32.begin(), prompt_i32.end());

    auto run_be = [&](q4::backend &be, const std::vector<int32_t> &pf_toks,
                      std::vector<float> &pf_logits,
                      std::vector<uint32_t> &dec_toks,
                      std::vector<std::vector<float>> &dec_logits) {
        const int32_t seq = be.seq_new();
        pf_logits.assign(256u, 0.0f);
        q4::seq_input in{};
        in.n      = static_cast<int64_t>(pf_toks.size());
        in.tokens = pf_toks.data();
        q4::append_options ao{};
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = &pf_logits;
        be.append(seq, in, ao);

        uint32_t tok = argmax_vec(pf_logits);
        dec_toks.clear();
        dec_logits.clear();
        for (int s = 0; s < 4; ++s) {
            std::vector<float> lg(256u, 0.0f);
            int32_t t_i32 = static_cast<int32_t>(tok);
            q4::seq_input sin{};
            sin.n      = 1;
            sin.tokens = &t_i32;
            q4::append_options sao{};
            sao.logits     = q4::logits_mode::last;
            sao.logits_out = &lg;
            be.append(seq, sin, sao);
            tok = argmax_vec(lg);
            dec_toks.push_back(tok);
            dec_logits.push_back(std::move(lg));
        }
        be.seq_free(seq);
    };

#ifdef Q4_WITH_HIP
static constexpr const char *kGpuBackendName = "hip";
#else
static constexpr const char *kGpuBackendName = "cuda";
#endif

    // 2a. 1-GPU repeatable reference.
    std::vector<float> ref_pf;
    std::vector<uint32_t> ref_dec_toks;
    std::vector<std::vector<float>> ref_dec_logits;
    {
        maya::exec::module_backend_options opt{};
        opt.model_path   = tmp_dir.string();
        opt.backend_name = kGpuBackendName;
        opt.gpu_ops      = ops_tbl;
        opt.device_index = 0;
        opt.repeatable   = true;
        auto be = maya::exec::make_module_backend(opt);
        run_be(*be, prompt_i32, ref_pf, ref_dec_toks, ref_dec_logits);
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "1-GPU ref leaked device memory");

    // Pick 4 homogeneous GPUs (same name & VRAM) when available on mixed-GPU rigs; fallback to {0, 1, 2, 3}.
    std::vector<int> tp4_devs = {0, 1, 2, 3};
    {
        const auto probed = q4::probe_backend(ops_tbl);
        for (size_t i = 0; i < probed.size(); ++i) {
            std::vector<int> group;
            for (size_t j = i; j < probed.size(); ++j) {
                if (probed[j].name == probed[i].name && probed[j].mem_total == probed[i].mem_total) {
                    group.push_back(static_cast<int>(j));
                    if (group.size() == 4u) break;
                }
            }
            if (group.size() == 4u) {
                tp4_devs = std::move(group);
                break;
            }
        }
    }

    // 2b. Live 4-GPU TP=4 repeatable (FP64 AllReduce exact parity vs 1-GPU!).
    {
        maya::exec::module_backend_options opt{};
        opt.model_path   = tmp_dir.string();
        opt.backend_name = kGpuBackendName;
        opt.gpu_ops      = ops_tbl;
        opt.devices      = tp4_devs;
        opt.repeatable   = true;
        maya::exec::loaded_module_info info{};
        auto be = maya::exec::make_module_backend(opt, &info);
        require(info.tp_live_allreduce && info.tp_degree == 4u,
                "4-GPU ds4 EXL3 must enable live TP=4 (got mode=" + info.execution_mode + ")");

        std::vector<float> pf;
        std::vector<uint32_t> dt;
        std::vector<std::vector<float>> dl;
        run_be(*be, prompt_i32, pf, dt, dl);

        const double pf_cos = cosine_sim(ref_pf.data(), pf.data(), pf.size());
        float pf_max = 0.0f;
        for (size_t i = 0; i < pf.size(); ++i) pf_max = std::max(pf_max, std::fabs(ref_pf[i] - pf[i]));
        require(pf_cos > 0.99999 && pf_max < 2e-3f && argmax_vec(pf) == argmax_vec(ref_pf),
                "4-GPU TP4 repeatable prefill mismatch cos=" + std::to_string(pf_cos) +
                    " max=" + std::to_string(pf_max));

        for (size_t s = 0; s < 4u; ++s) {
            const double dc = cosine_sim(ref_dec_logits[s].data(), dl[s].data(), dl[s].size());
            require(dc > 0.99999 && dt[s] == ref_dec_toks[s],
                    "4-GPU TP4 repeatable decode mismatch step=" + std::to_string(s) + " cos=" + std::to_string(dc));
        }
        std::cout << "[PASS] Test 2a: Live 4-GPU TP=4 repeatable parity (pf_cos=" << pf_cos
                  << ", pf_max=" << pf_max << ", 4/4 greedy exact, transport=" << info.tp_transport << ")\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "4-GPU TP4 repeatable leaked device memory");

    // 2c. Live 4-GPU TP=4 fast mode (P2P BF16 AllReduce + TC prompt attention + TC EXL3 GEMM).
    {
        maya::exec::module_backend_options opt{};
        opt.model_path   = tmp_dir.string();
        opt.backend_name = kGpuBackendName;
        opt.gpu_ops      = ops_tbl;
        opt.devices      = tp4_devs;
        opt.repeatable   = false;
        maya::exec::loaded_module_info info{};
        auto be = maya::exec::make_module_backend(opt, &info);
        require(info.tp_live_allreduce && info.tp_degree == 4u, "4-GPU TP4 fast must be live TP=4");

        std::vector<float> pf;
        std::vector<uint32_t> dt;
        std::vector<std::vector<float>> dl;
        run_be(*be, prompt_i32, pf, dt, dl);

        const double pf_cos = cosine_sim(ref_pf.data(), pf.data(), pf.size());
        require(pf_cos > 0.9999 && argmax_vec(pf) == argmax_vec(ref_pf),
                "4-GPU TP4 fast BF16+TC prefill mismatch cos=" + std::to_string(pf_cos));

        for (size_t s = 0; s < 4u; ++s) {
            const double dc = cosine_sim(ref_dec_logits[s].data(), dl[s].data(), dl[s].size());
            require(dc > 0.9999 && dt[s] == ref_dec_toks[s],
                    "4-GPU TP4 fast BF16 decode mismatch step=" + std::to_string(s) + " cos=" + std::to_string(dc));
        }
        std::cout << "[PASS] Test 2b: Live 4-GPU TP=4 fast P2P BF16 + TC attention parity (pf_cos=" << pf_cos
                  << ", 4/4 greedy exact, transport=" << info.tp_transport << ")\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "4-GPU TP4 fast leaked device memory");

    // 2d. Multi-Group Lead(GPU 0, TP=1, head) -> Helper(TP=2 on GPUs 1,2) + Hybrid VRAM/NUMA-CPU + DS4_TP_BORROW!
    {
        auto src = maya::loader::gguf_source::open(tmp_dir.string());
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size  = sizeof(view);
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        const auto mod = reg.select(view);
        auto mfiles = maya::loader::make_model_files(*src);
        auto inst   = maya::loader::create(mod, nullptr, &mfiles->files);
        auto geom   = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, mfiles->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "binder.bind failed: " + binder.error());

        q4::gpu_backend_options gopt{};
        gopt.devices    = {0, 1, 2};
        gopt.repeatable = false;
        auto ops = q4::open_backend(ops_tbl, gopt);

        // Stage 0: Lead GPU 0 (layers 0..2, holds LM head); Stage 1: TP2 on GPUs 1,2 (layers 2..4).
        auto m_lead = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, binder, 4u, geom, *ops, 0, false);
        auto m_tp0  = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, binder, 4u, geom, *ops, 1, false);
        auto m_tp1  = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, binder, 4u, geom, *ops, 2, false);

        m_lead->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/false, /*holds_head=*/true);
        // Tight VRAM hot-expert cap (4 slots out of 16 stage experts!) -> forces hybrid VRAM + NUMA CPU lane!
        m_lead->set_ds4_exl3_vram_slots_cap(4u);
        m_tp0->set_ds4_exl3_vram_slots_cap(4u);
        m_tp1->set_ds4_exl3_vram_slots_cap(4u);

        maya::exec::MultiGpuAllReduce comm(*ops, {1, 2}, /*root_rank=*/0, /*repeatable=*/false, 65536u);
        for (uint32_t r = 0; r < 2u; ++r) {
            maya::e2e::gpu_model *mr = (r == 0u) ? m_tp0.get() : m_tp1.get();
            maya::e2e::gpu_model::tp_rank_config rcfg{};
            rcfg.tp_degree                = 2u;
            rcfg.tp_rank                  = r;
            rcfg.tp_devices               = {1, 2};
            rcfg.homogeneous              = true;
            rcfg.replicate_shared_experts = true;
            rcfg.transport                = maya::exec::tp_allreduce_transport_name(comm.effective_transport());
            mr->configure_tp(rcfg);
            mr->set_stage_roles(2u, 4u, /*is_first=*/false, /*is_last=*/true, /*holds_head=*/false);
        }

        std::vector<maya::e2e::ds4_tp_stage_exec> stages(2);
        stages[0].ranks       = {m_lead.get()};
        stages[0].devs        = {0};
        stages[0].layer_begin = 0u;
        stages[0].layer_end   = 2u;
        stages[0].holds_head  = true;

        stages[1].ranks       = {m_tp0.get(), m_tp1.get()};
        stages[1].devs        = {1, 2};
        stages[1].comm        = &comm;
        stages[1].layer_begin = 2u;
        stages[1].layer_end   = 4u;
        stages[1].holds_head  = false;

        std::vector<float> mg_pf;
        maya::e2e::run_ds4_multigroup_tp_step(*ops, stages, prompt_u32.data(), static_cast<uint32_t>(prompt_u32.size()),
                                              false, false, true, nullptr, &mg_pf);
        const double pf_cos = cosine_sim(ref_pf.data(), mg_pf.data(), mg_pf.size());
        require(pf_cos > 0.9999 && argmax_vec(mg_pf) == argmax_vec(ref_pf),
                "Multi-group Lead+TP2 hybrid VRAM+NUMA-CPU prefill mismatch cos=" + std::to_string(pf_cos));

        // Explicit DS4_TP_BORROW lend -> verify borrowed > 0 -> decode reclaims 100%!
        const uint64_t lent_explicit = m_tp0->ds4_tp_borrow_for_prompt(1ull << 20);
        require(lent_explicit > 0u && m_tp0->ds4_tp_borrowed_bytes() == lent_explicit,
                "DS4_TP_BORROW must lend idle expert cache slots");

        uint32_t tok = argmax_vec(mg_pf);
        for (int s = 0; s < 4; ++s) {
            std::vector<float> lg;
            maya::e2e::run_ds4_multigroup_tp_step(*ops, stages, &tok, 1u, false, false, true, nullptr, &lg);
            const double dc = cosine_sim(ref_dec_logits[static_cast<size_t>(s)].data(), lg.data(), lg.size());
            tok = argmax_vec(lg);
            require(dc > 0.9999 && tok == ref_dec_toks[static_cast<size_t>(s)],
                    "Multi-group Lead+TP2 decode mismatch step=" + std::to_string(s) + " cos=" + std::to_string(dc));
        }

        const auto st_lead = m_lead->stats();
        const auto st_tp0  = m_tp0->stats();
        require(st_lead.ds4_exl3_exp_vram_hits > 0u && st_lead.ds4_exl3_exp_cpu_evals > 0u,
                "Lead stage must exercise BOTH hot VRAM cache and NUMA CPU RAM lane");
        require(st_tp0.ds4_exl3_exp_vram_hits > 0u && st_tp0.ds4_exl3_exp_cpu_evals > 0u,
                "TP2 stage must exercise BOTH hot VRAM cache and NUMA CPU RAM lane");
        require(st_tp0.ds4_tp_borrow_lends > 0u && st_tp0.ds4_tp_borrow_reclaims > 0u &&
                st_tp0.ds4_tp_borrow_peak_bytes > 0u && st_tp0.ds4_tp_borrow_lent_bytes == 0u,
                "DS4_TP_BORROW must lend during prompt and atomically reclaim 100% before decode");
        require(st_tp0.ds4_cpu_numa_nodes >= 1, "NUMA node discovery must report >= 1 node");
        require(st_lead.graph_captures > 0u && st_lead.graph_replays > 0u,
                "Lead stage must capture and replay per-layer CUDA graphs on T=1 decode");
        require(st_tp0.graph_captures > 0u && st_tp0.graph_replays > 0u,
                "TP2 stage must capture and replay per-layer CUDA graphs on T=1 decode");

        std::cout << "[PASS] Test 3: Multi-group Lead(TP1,head)+TP2 + Hybrid VRAM/NUMA-CPU ("
                  << "vram_hits=" << st_tp0.ds4_exl3_exp_vram_hits
                  << ", cpu_evals=" << st_tp0.ds4_exl3_exp_cpu_evals
                  << ", numa_nodes=" << st_tp0.ds4_cpu_numa_nodes
                  << ", pinned_workers=" << st_tp0.ds4_cpu_pinned_workers
                  << ", graphs=" << st_tp0.graph_captures << "/" << st_tp0.graph_replays
                  << ") + DS4_TP_BORROW (lends=" << st_tp0.ds4_tp_borrow_lends
                  << ", reclaims=" << st_tp0.ds4_tp_borrow_reclaims
                  << ", lent_now=" << st_tp0.ds4_tp_borrow_lent_bytes
                  << ", pf_cos=" << pf_cos << ")\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Multi-group hybrid test leaked device memory");

    fs::remove_all(tmp_dir, ec);
}

// ---- Test 4: Batched T=32,64 TC Prompt Attention & TC EXL3 Prefill GEMM ---

void test_tc_prefill_attention_and_exl3(const maya_backend_ops_v1 *ops_tbl) {
    // 4a. Batched T=32, 64 Tensor-Core EXL3 trellis prefill GEMM vs FP64 CPU reference.
    {
        maya::exl3::q4g_exl3_fast_check();
        xorshift32 rng{0x42c37777u};
        const uint32_t K = 256u, N = 256u;
        for (uint32_t k2 : {6u, 7u, 8u, 12u}) {
            const uint8_t cb = q4::EXL3_CB_MUL1;
            const size_t tr_b = static_cast<size_t>(K / 16u) * (N / 16u) * (4u * k2) * sizeof(uint32_t);
            std::vector<uint8_t> trellis(tr_b);
            for (size_t i = 0; i < tr_b; i += 4u) {
                const uint32_t v = rng.next();
                std::memcpy(trellis.data() + i, &v, 4u);
            }
            std::vector<uint16_t> suh(K), svh(N);
            for (uint32_t i = 0; i < K; ++i) suh[i] = f32_to_f16_rn(rng.uniform(-0.4f, 0.4f));
            for (uint32_t i = 0; i < N; ++i) svh[i] = f32_to_f16_rn(rng.uniform(-0.25f, 0.25f));

            void *d_tr  = maya::exl3::h6_dev_alloc(0, tr_b);
            void *d_suh = maya::exl3::h6_dev_alloc(0, K * sizeof(uint16_t));
            void *d_svh = maya::exl3::h6_dev_alloc(0, N * sizeof(uint16_t));
            maya::exl3::h6_h2d(0, d_tr, trellis.data(), tr_b);
            maya::exl3::h6_h2d(0, d_suh, suh.data(), K * sizeof(uint16_t));
            maya::exl3::h6_h2d(0, d_svh, svh.data(), N * sizeof(uint16_t));

            for (uint32_t T : {1u, 4u, 5u, 6u, 7u, 8u, 16u, 24u, 32u, 64u}) {
                std::vector<float> x(static_cast<size_t>(T) * K);
                for (float &v : x) v = rng.uniform(-1.0f, 1.0f);
                std::vector<float> y_cpu(static_cast<size_t>(T) * N, 0.0f);
                maya::exl3::trellis_gemm_f32(trellis.data(), suh.data(), svh.data(), K, N, k2, cb,
                                             x.data(), K, y_cpu.data(), N, T);

                void *d_x    = maya::exl3::h6_dev_alloc(0, x.size() * sizeof(float));
                void *d_xrot = maya::exl3::h6_dev_alloc(0, x.size() * sizeof(float));
                void *d_yrot = maya::exl3::h6_dev_alloc(0, y_cpu.size() * sizeof(float));
                void *d_y    = maya::exl3::h6_dev_alloc(0, y_cpu.size() * sizeof(float));
                maya::exl3::h6_h2d(0, d_x, x.data(), x.size() * sizeof(float));

                maya::exl3::gpu_trellis_had128(0, nullptr, static_cast<const float *>(d_x), K,
                                               static_cast<const uint16_t *>(d_suh), static_cast<float *>(d_xrot), K,
                                               T, K, 0u, 1.0f);
                maya::exl3::gpu_trellis_mm(0, nullptr, static_cast<const uint8_t *>(d_tr),
                                           static_cast<const float *>(d_xrot), static_cast<float *>(d_yrot),
                                           T, K, N, k2, cb);
                maya::exl3::gpu_trellis_had128(0, nullptr, static_cast<const float *>(d_yrot), N,
                                               static_cast<const uint16_t *>(d_svh), static_cast<float *>(d_y), N,
                                               T, N, 1u, 1.0f);
                maya::exl3::h6_dev_sync(0);

                std::vector<float> y_gpu(y_cpu.size(), 0.0f);
                maya::exl3::h6_d2h(0, y_gpu.data(), d_y, y_gpu.size() * sizeof(float));

                float max_abs = 0.0f;
                for (size_t i = 0; i < y_cpu.size(); ++i) max_abs = std::max(max_abs, std::fabs(y_cpu[i] - y_gpu[i]));
                const double cos = cosine_sim(y_cpu.data(), y_gpu.data(), y_cpu.size());
                require(cos > 0.99999 && max_abs < 2e-3f,
                        "TC EXL3 trellis parity failed k2=" + std::to_string(k2) + " T=" + std::to_string(T) +
                            " cos=" + std::to_string(cos) + " max_abs=" + std::to_string(max_abs));

                maya::exl3::h6_dev_free(0, d_x);
                maya::exl3::h6_dev_free(0, d_xrot);
                maya::exl3::h6_dev_free(0, d_yrot);
                maya::exl3::h6_dev_free(0, d_y);
            }
            maya::exl3::h6_dev_free(0, d_tr);
            maya::exl3::h6_dev_free(0, d_suh);
            maya::exl3::h6_dev_free(0, d_svh);
        }

        // 4a2. RC5: Direct gpu_trellis_mm TC16 parity vs independent scalar FP64 reference for
        //      T = 4, 5, 6, 7 (k2 = 6, 8, cb = 2) on a non-square DS4-like shape (K=256, N=640).
        {
            const uint32_t K2 = 256u, N2 = 640u;
            const uint32_t K_tiles = K2 / 16u, N_tiles = N2 / 16u;
            const uint8_t  cb = 2u;  // EXL3_CB_MUL1
            double min_cos = 1.0;
            for (uint32_t k2 : {6u, 8u}) {
                const uint32_t W = k2 << 2;
                const size_t n_u32 = static_cast<size_t>(K_tiles) * N_tiles * W;
                std::vector<uint32_t> tr_u32(n_u32);
                for (uint32_t &w : tr_u32) w = rng.next();

                // Decode full [K2, N2] weight matrix in FP64 directly from trellis words.
                std::vector<double> w_fp64(static_cast<size_t>(K2) * N2, 0.0);
                for (uint32_t ks = 0u; ks < K_tiles; ++ks) {
                    for (uint32_t tc = 0u; tc < N_tiles; ++tc) {
                        const uint32_t *tile = tr_u32.data() + (static_cast<size_t>(ks) * N_tiles + tc) * W;
                        for (uint32_t p = 0u; p < 256u; ++p) {
                            const uint32_t lane = p >> 3;
                            const uint32_t j    = p & 7u;
                            const uint32_t r_in = ((lane & 3u) << 1) + (j & 1u) + (((j >> 1) & 1u) << 3);
                            const uint32_t c_in = (lane >> 2) + ((j >> 2) << 3);
                            const uint32_t b1   = (((p + 1u) * k2) >> 1) + (k2 << 7);
                            const uint32_t raw1 = (b1 - 1u) >> 5;
                            const uint32_t raw0 = (b1 - 16u) >> 5;
                            const uint32_t i1   = (raw1 >= W) ? (raw1 - W) : raw1;
                            const uint32_t i0   = (raw0 >= W) ? (raw0 - W) : raw0;
                            const uint32_t sh   = ((raw1 + 1u) << 5) - b1;
                            const uint64_t m    = (static_cast<uint64_t>(tile[i0]) << 32) | tile[i1];
                            const uint32_t st   = static_cast<uint32_t>((m >> sh) & 0xffffu);
                            const double   wv   = static_cast<double>(maya::exl3::trellis_decode_state(st, cb));
                            w_fp64[static_cast<size_t>(ks * 16u + r_in) * N2 + (tc * 16u + c_in)] = wv;
                        }
                    }
                }

                const size_t tr_b = tr_u32.size() * sizeof(uint32_t);
                void *d_tr = maya::exl3::h6_dev_alloc(0, tr_b);
                maya::exl3::h6_h2d(0, d_tr, tr_u32.data(), tr_b);

                for (uint32_t T : {4u, 5u, 6u, 7u}) {
                    std::vector<float> x_rot(static_cast<size_t>(T) * K2);
                    for (float &v : x_rot) v = rng.uniform(-1.0f, 1.0f);

                    std::vector<float> y_ref(static_cast<size_t>(T) * N2, 0.0f);
                    for (uint32_t t = 0u; t < T; ++t) {
                        for (uint32_t n = 0u; n < N2; ++n) {
                            double acc = 0.0;
                            for (uint32_t k = 0u; k < K2; ++k) {
                                acc += static_cast<double>(x_rot[static_cast<size_t>(t) * K2 + k]) *
                                       w_fp64[static_cast<size_t>(k) * N2 + n];
                            }
                            y_ref[static_cast<size_t>(t) * N2 + n] = static_cast<float>(acc);
                        }
                    }

                    void *d_x = maya::exl3::h6_dev_alloc(0, x_rot.size() * sizeof(float));
                    void *d_y = maya::exl3::h6_dev_alloc(0, y_ref.size() * sizeof(float));
                    maya::exl3::h6_h2d(0, d_x, x_rot.data(), x_rot.size() * sizeof(float));

                    maya::exl3::gpu_trellis_mm(0, nullptr, static_cast<const uint8_t *>(d_tr),
                                               static_cast<const float *>(d_x), static_cast<float *>(d_y),
                                               T, K2, N2, k2, cb);
                    maya::exl3::h6_dev_sync(0);

                    std::vector<float> y_gpu(y_ref.size(), 0.0f);
                    maya::exl3::h6_d2h(0, y_gpu.data(), d_y, y_gpu.size() * sizeof(float));

                    for (size_t i = 0u; i < y_gpu.size(); ++i) {
                        require(std::isfinite(y_gpu[i]),
                                "RC5 TC16 non-finite output k2=" + std::to_string(k2) + " T=" + std::to_string(T));
                    }
                    const double cos = cosine_sim(y_ref.data(), y_gpu.data(), y_ref.size());
                    min_cos = std::min(min_cos, cos);
                    require(std::isfinite(cos) && cos >= 0.99995,
                            "RC5 TC16 gpu_trellis_mm FP64 parity failed k2=" + std::to_string(k2) +
                                " T=" + std::to_string(T) + " cos=" + std::to_string(cos));

                    maya::exl3::h6_dev_free(0, d_x);
                    maya::exl3::h6_dev_free(0, d_y);
                }
                maya::exl3::h6_dev_free(0, d_tr);
            }
            std::cout << "[PASS] Test 4a2: RC5 TC16 gpu_trellis_mm T=4,5,6,7 (k2=6,8, cb=2, 256x640) vs FP64 ref "
                         "(min_cos=" << min_cos << ")\n";
        }
    }

    // 4c. H42c3b: Fused grouped T=1 MoE EXL3 kernel (gpu_trellis_moe_t1) + TC16 (T=8,16,24) +
    //     NT=512 3-shuffle GEMV + NUMA AVX-512 4-tc/2-tc CPU parity & microbenchmark!
    {
        xorshift32 rng{0x42c3b001u};
        const uint32_t E = 256u, FF = 128u, N_EXP = 5u;
        const float swiglu_lim = 10.0f;
        const uint32_t k2 = 7u;
        const uint8_t  cb = q4::EXL3_CB_MUL1;
        const size_t tr_up_b = static_cast<size_t>(E / 16u) * (FF / 16u) * (4u * k2) * sizeof(uint32_t);
        const size_t tr_dn_b = static_cast<size_t>(FF / 16u) * (E / 16u) * (4u * k2) * sizeof(uint32_t);

        std::vector<float> h_x(E);
        for (float &v : h_x) v = rng.uniform(-0.8f, 0.8f);
        std::vector<float> h_init(E);
        for (float &v : h_init) v = rng.uniform(-0.2f, 0.2f);

        struct ExpBuf {
            std::vector<uint8_t>  w1, w3, w2;
            std::vector<uint16_t> su1, sv1, su3, sv3, su2, sv2;
            void *d_w1 = nullptr, *d_su1 = nullptr, *d_sv1 = nullptr;
            void *d_w3 = nullptr, *d_su3 = nullptr, *d_sv3 = nullptr;
            void *d_w2 = nullptr, *d_su2 = nullptr, *d_sv2 = nullptr;
            float wt = 1.0f;
        };
        std::vector<ExpBuf> exps(N_EXP);
        std::vector<maya::exec::Exl3CpuExpertTask> cpu_tasks(N_EXP);
        maya::exl3::Exl3MoeT1Batch mb{};
        mb.n_exp      = N_EXP;
        mb.E          = E;
        mb.FF         = FF;
        mb.swiglu_lim = swiglu_lim;
        mb.add_to_out = true;

        auto fill_rand = [&](std::vector<uint8_t> &v) {
            for (size_t i = 0; i < v.size(); i += 4u) {
                const uint32_t r = rng.next();
                std::memcpy(v.data() + i, &r, 4u);
            }
        };
        auto fill_sc = [&](std::vector<uint16_t> &v, float lo, float hi) {
            for (uint16_t &s : v) s = f32_to_f16_rn(rng.uniform(lo, hi));
        };

        for (uint32_t e = 0; e < N_EXP; ++e) {
            auto &eb = exps[e];
            eb.w1.resize(tr_up_b); eb.w3.resize(tr_up_b); eb.w2.resize(tr_dn_b);
            eb.su1.resize(E); eb.sv1.resize(FF); eb.su3.resize(E); eb.sv3.resize(FF); eb.su2.resize(FF); eb.sv2.resize(E);
            fill_rand(eb.w1); fill_rand(eb.w3); fill_rand(eb.w2);
            fill_sc(eb.su1, -0.3f, 0.3f); fill_sc(eb.sv1, -0.25f, 0.25f);
            fill_sc(eb.su3, -0.3f, 0.3f); fill_sc(eb.sv3, -0.25f, 0.25f);
            fill_sc(eb.su2, -0.3f, 0.3f); fill_sc(eb.sv2, -0.25f, 0.25f);
            eb.wt = (e == 0u) ? 1.0f : rng.uniform(0.1f, 0.6f);

            eb.d_w1  = maya::exl3::h6_dev_alloc(0, tr_up_b); maya::exl3::h6_h2d(0, eb.d_w1,  eb.w1.data(),  tr_up_b);
            eb.d_su1 = maya::exl3::h6_dev_alloc(0, E * 2u);  maya::exl3::h6_h2d(0, eb.d_su1, eb.su1.data(), E * 2u);
            eb.d_sv1 = maya::exl3::h6_dev_alloc(0, FF * 2u); maya::exl3::h6_h2d(0, eb.d_sv1, eb.sv1.data(), FF * 2u);
            eb.d_w3  = maya::exl3::h6_dev_alloc(0, tr_up_b); maya::exl3::h6_h2d(0, eb.d_w3,  eb.w3.data(),  tr_up_b);
            eb.d_su3 = maya::exl3::h6_dev_alloc(0, E * 2u);  maya::exl3::h6_h2d(0, eb.d_su3, eb.su3.data(), E * 2u);
            eb.d_sv3 = maya::exl3::h6_dev_alloc(0, FF * 2u); maya::exl3::h6_h2d(0, eb.d_sv3, eb.sv3.data(), FF * 2u);
            eb.d_w2  = maya::exl3::h6_dev_alloc(0, tr_dn_b); maya::exl3::h6_h2d(0, eb.d_w2,  eb.w2.data(),  tr_dn_b);
            eb.d_su2 = maya::exl3::h6_dev_alloc(0, FF * 2u); maya::exl3::h6_h2d(0, eb.d_su2, eb.su2.data(), FF * 2u);
            eb.d_sv2 = maya::exl3::h6_dev_alloc(0, E * 2u);  maya::exl3::h6_h2d(0, eb.d_sv2, eb.sv2.data(), E * 2u);

            auto &sl = mb.slots[e];
            sl.w1_trellis = static_cast<const uint8_t *>(eb.d_w1);
            sl.w1_suh     = static_cast<const uint16_t *>(eb.d_su1);
            sl.w1_svh     = static_cast<const uint16_t *>(eb.d_sv1);
            sl.w3_trellis = static_cast<const uint8_t *>(eb.d_w3);
            sl.w3_suh     = static_cast<const uint16_t *>(eb.d_su3);
            sl.w3_svh     = static_cast<const uint16_t *>(eb.d_sv3);
            sl.w2_trellis = static_cast<const uint8_t *>(eb.d_w2);
            sl.w2_suh     = static_cast<const uint16_t *>(eb.d_su2);
            sl.w2_svh     = static_cast<const uint16_t *>(eb.d_sv2);
            sl.k2_1 = sl.k2_3 = sl.k2_2 = k2;
            sl.cb_1 = sl.cb_3 = sl.cb_2 = cb;
            sl.weight   = eb.wt;

            cpu_tasks[e].expert_id = e;
            cpu_tasks[e].w1 = {eb.w1.data(), eb.su1.data(), eb.sv1.data(), E, FF, k2, cb};
            cpu_tasks[e].w3 = {eb.w3.data(), eb.su3.data(), eb.sv3.data(), E, FF, k2, cb};
            cpu_tasks[e].w2 = {eb.w2.data(), eb.su2.data(), eb.sv2.data(), FF, E, k2, cb};
            cpu_tasks[e].token_weights = {{0u, eb.wt}};
        }

        void *d_x       = maya::exl3::h6_dev_alloc(0, E * sizeof(float));
        void *d_xrot_gu = maya::exl3::h6_dev_alloc(0, 2u * N_EXP * E * sizeof(float));
        void *d_yrot_gu = maya::exl3::h6_dev_alloc(0, 2u * N_EXP * FF * sizeof(float));
        void *d_xrot_dn = maya::exl3::h6_dev_alloc(0, N_EXP * FF * sizeof(float));
        void *d_yrot_dn = maya::exl3::h6_dev_alloc(0, N_EXP * E * sizeof(float));
        void *d_y_out   = maya::exl3::h6_dev_alloc(0, E * sizeof(float));
        maya::exl3::h6_h2d(0, d_x, h_x.data(), E * sizeof(float));
        maya::exl3::h6_h2d(0, d_y_out, h_init.data(), E * sizeof(float));

        mb.d_x       = static_cast<const float *>(d_x);
        mb.d_xrot_gu = static_cast<float *>(d_xrot_gu);
        mb.d_yrot_gu = static_cast<float *>(d_yrot_gu);
        mb.d_xrot_dn = static_cast<float *>(d_xrot_dn);
        mb.d_yrot_dn = static_cast<float *>(d_yrot_dn);
        mb.d_y_out   = static_cast<float *>(d_y_out);

        maya::exl3::gpu_trellis_moe_t1(0, nullptr, mb);
        maya::exl3::h6_dev_sync(0);

        std::vector<float> y_gpu(E, 0.0f);
        maya::exl3::h6_d2h(0, y_gpu.data(), d_y_out, E * sizeof(float));

        std::vector<float> y_cpu = h_init;
        maya::exec::CpuRamExpertLane cpu_lane(0, /*numa_pin=*/true);
        cpu_lane.eval_exl3_trellis_experts(cpu_tasks, h_x.data(), 1u, E, FF, swiglu_lim, y_cpu.data());

        float max_abs = 0.0f;
        for (uint32_t i = 0; i < E; ++i) max_abs = std::max(max_abs, std::fabs(y_cpu[i] - y_gpu[i]));
        const double cos = cosine_sim(y_cpu.data(), y_gpu.data(), E);
        require(cos > 0.99999 && max_abs < 2e-3f,
                "Fused grouped T=1 MoE EXL3 parity failed cos=" + std::to_string(cos) +
                    " max_abs=" + std::to_string(max_abs));

        // Multi-token grouped CPU expert batching parity (TM=1, 2, 4, 7 mixed across T=9 tokens)
        // verified against per-token single-token CPU reference.
        {
            const uint32_t T_mt = 9u;
            std::vector<float> h_x_mt(static_cast<size_t>(T_mt) * E);
            for (float &v : h_x_mt) v = rng.uniform(-0.7f, 0.7f);
            std::vector<maya::exec::Exl3CpuExpertTask> mt_tasks(N_EXP);
            for (uint32_t e = 0; e < N_EXP; ++e) {
                mt_tasks[e].expert_id = e;
                mt_tasks[e].w1 = cpu_tasks[e].w1;
                mt_tasks[e].w3 = cpu_tasks[e].w3;
                mt_tasks[e].w2 = cpu_tasks[e].w2;
            }
            // Assign varying multiplicities per expert: e0=7 tokens, e1=4, e2=2, e3=1, e4=5.
            const uint32_t counts[5] = {7u, 4u, 2u, 1u, 5u};
            for (uint32_t e = 0; e < N_EXP; ++e) {
                for (uint32_t j = 0; j < counts[e]; ++j) {
                    mt_tasks[e].token_weights.push_back({(e + j) % T_mt, rng.uniform(0.1f, 0.5f)});
                }
            }
            std::vector<float> y_mt_batched(static_cast<size_t>(T_mt) * E, 0.0f);
            cpu_lane.eval_exl3_trellis_experts(mt_tasks, h_x_mt.data(), T_mt, E, FF, swiglu_lim, y_mt_batched.data());

            std::vector<float> y_mt_ref(static_cast<size_t>(T_mt) * E, 0.0f);
            for (uint32_t t = 0; t < T_mt; ++t) {
                std::vector<maya::exec::Exl3CpuExpertTask> single_tasks;
                for (uint32_t e = 0; e < N_EXP; ++e) {
                    for (const auto &tw : mt_tasks[e].token_weights) {
                        if (tw.first == t) {
                            maya::exec::Exl3CpuExpertTask st = mt_tasks[e];
                            st.token_weights = {{0u, tw.second}};
                            single_tasks.push_back(std::move(st));
                        }
                    }
                }
                if (!single_tasks.empty()) {
                    cpu_lane.eval_exl3_trellis_experts(single_tasks, h_x_mt.data() + static_cast<size_t>(t) * E, 1u, E,
                                                       FF, swiglu_lim, y_mt_ref.data() + static_cast<size_t>(t) * E);
                }
            }
            float mt_max = 0.0f;
            for (size_t i = 0; i < y_mt_ref.size(); ++i) mt_max = std::max(mt_max, std::fabs(y_mt_ref[i] - y_mt_batched[i]));
            const double mt_cos = cosine_sim(y_mt_ref.data(), y_mt_batched.data(), y_mt_ref.size());
            require(mt_cos > 0.99999 && mt_max < 2e-3f,
                    "Multi-token grouped CPU EXL3 parity failed cos=" + std::to_string(mt_cos) +
                        " max_abs=" + std::to_string(mt_max));
        }

        // Cleanup grouped MoE test buffers.
        maya::exl3::h6_dev_free(0, d_x);
        maya::exl3::h6_dev_free(0, d_xrot_gu);
        maya::exl3::h6_dev_free(0, d_yrot_gu);
        maya::exl3::h6_dev_free(0, d_xrot_dn);
        maya::exl3::h6_dev_free(0, d_yrot_dn);
        maya::exl3::h6_dev_free(0, d_y_out);
        for (auto &eb : exps) {
            maya::exl3::h6_dev_free(0, eb.d_w1);  maya::exl3::h6_dev_free(0, eb.d_su1); maya::exl3::h6_dev_free(0, eb.d_sv1);
            maya::exl3::h6_dev_free(0, eb.d_w3);  maya::exl3::h6_dev_free(0, eb.d_su3); maya::exl3::h6_dev_free(0, eb.d_sv3);
            maya::exl3::h6_dev_free(0, eb.d_w2);  maya::exl3::h6_dev_free(0, eb.d_su2); maya::exl3::h6_dev_free(0, eb.d_sv2);
        }

        // Microbenchmark real DS4 TP4 shape (K=5120, N=640, k2=7) on GPU + full expert (5120x2304, k2=7) on NUMA CPU!
        const uint32_t BK = 5120u, BN = 640u, BFF = 2304u;
        const size_t b_tr_gpu = static_cast<size_t>(BK / 16u) * (BN / 16u) * (4u * k2) * sizeof(uint32_t);
        std::vector<uint8_t> btr(b_tr_gpu, 0x5Au);
        std::vector<float> bx(BK, 0.01f);
        void *d_btr = maya::exl3::h6_dev_alloc(0, b_tr_gpu);
        void *d_bx  = maya::exl3::h6_dev_alloc(0, BK * sizeof(float));
        void *d_by  = maya::exl3::h6_dev_alloc(0, BN * sizeof(float));
        maya::exl3::h6_h2d(0, d_btr, btr.data(), b_tr_gpu);
        maya::exl3::h6_h2d(0, d_bx, bx.data(), BK * sizeof(float));
        for (int w = 0; w < 10; ++w) {
            maya::exl3::gpu_trellis_mm(0, nullptr, static_cast<const uint8_t *>(d_btr),
                                       static_cast<const float *>(d_bx), static_cast<float *>(d_by),
                                       1u, BK, BN, k2, cb);
        }
        maya::exl3::h6_dev_sync(0);
        const int g_iters = 200;
        const auto gt0 = std::chrono::steady_clock::now();
        for (int it = 0; it < g_iters; ++it) {
            maya::exl3::gpu_trellis_mm(0, nullptr, static_cast<const uint8_t *>(d_btr),
                                       static_cast<const float *>(d_bx), static_cast<float *>(d_by),
                                       1u, BK, BN, k2, cb);
        }
        maya::exl3::h6_dev_sync(0);
        const double g_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - gt0).count() / g_iters;
        const double g_gbps = (static_cast<double>(b_tr_gpu) / (g_us * 1e-6)) / 1e9;
        maya::exl3::h6_dev_free(0, d_btr);
        maya::exl3::h6_dev_free(0, d_bx);
        maya::exl3::h6_dev_free(0, d_by);

        // CPU full expert microbench (3 cold experts @ T=1, E=5120, FF=2304, k2=7 -> 3 * 15.48 MB).
        const size_t c_up_b = static_cast<size_t>(BK / 16u) * (BFF / 16u) * (4u * k2) * sizeof(uint32_t);
        const size_t c_dn_b = static_cast<size_t>(BFF / 16u) * (BK / 16u) * (4u * k2) * sizeof(uint32_t);
        std::vector<uint8_t> cw1(c_up_b, 0x3Cu), cw3(c_up_b, 0x5Au), cw2(c_dn_b, 0x69u);
        std::vector<uint16_t> csu_e(BK, f32_to_f16_rn(0.1f)), csu_f(BFF, f32_to_f16_rn(0.1f));
        std::vector<maya::exec::Exl3CpuExpertTask> bench_tasks(3u);
        for (uint32_t i = 0; i < 3u; ++i) {
            bench_tasks[i].expert_id = i;
            bench_tasks[i].w1 = {cw1.data(), csu_e.data(), csu_f.data(), BK, BFF, k2, cb};
            bench_tasks[i].w3 = {cw3.data(), csu_e.data(), csu_f.data(), BK, BFF, k2, cb};
            bench_tasks[i].w2 = {cw2.data(), csu_f.data(), csu_e.data(), BFF, BK, k2, cb};
            bench_tasks[i].token_weights = {{0u, 0.3f}};
        }
        std::vector<float> cx(BK, 0.05f), cy(BK, 0.0f);
        for (int w = 0; w < 3; ++w) cpu_lane.eval_exl3_trellis_experts(bench_tasks, cx.data(), 1u, BK, BFF, 10.0f, cy.data());
        const int c_iters = 10;
        const auto ct0 = std::chrono::steady_clock::now();
        for (int it = 0; it < c_iters; ++it) {
            cpu_lane.eval_exl3_trellis_experts(bench_tasks, cx.data(), 1u, BK, BFF, 10.0f, cy.data());
        }
        const double c_ms_per_exp =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ct0).count() / (c_iters * 3.0);

        std::cout << "[PASS] Test 4c: Fused grouped T=1 MoE EXL3 parity (cos=" << cos << ", max_abs=" << max_abs
                  << ") | GPU T=1 5120x640 k2=7: " << g_us << " us (" << g_gbps << " GB/s)"
                  << " | CPU NUMA 5120x2304 k2=7: " << c_ms_per_exp << " ms/exp\n";
    }

    // 4b. Batched T=32, 64 Tensor-Core ds4 sparse+window prompt attention (D=128, 256, 512) vs FP64 reference.
    {
        q4::gpu_backend_options gopt{};
        gopt.devices    = {0};
        gopt.repeatable = false;
        auto ops = q4::open_backend(ops_tbl, gopt);
        q4_launch launch{};
        launch.dev        = 0;
        launch.queue      = q4_queue_compute;
        launch.mode.fast  = 1;
        launch.mode.any_fast = 1;
        launch.mode.prompt_fast = 1;

        xorshift32 rng{0x42c39999u};
        for (int32_t D : {128, 256, 512}) {
            for (int32_t T : {32, 64}) {
                const int32_t H     = 16;
                const int32_t WIN   = 16;
                const int32_t RATIO = 2;
                const int32_t POS0  = 32;
                const int32_t KVCAP = 64;
                const int32_t TOPK  = 12;
                const float   scale = 1.0f / std::sqrt(static_cast<float>(D));

                std::vector<float> q(static_cast<size_t>(T) * H * D);
                std::vector<float> win_ext(static_cast<size_t>(WIN + T) * D);
                std::vector<float> ckv(static_cast<size_t>(KVCAP) * D);
                std::vector<float> sinks(static_cast<size_t>(H));
                std::vector<int32_t> topk(static_cast<size_t>(T) * TOPK);
                for (float &v : q) v = rng.uniform(-0.8f, 0.8f);
                for (float &v : win_ext) v = rng.uniform(-0.8f, 0.8f);
                for (float &v : ckv) v = rng.uniform(-0.8f, 0.8f);
                for (float &v : sinks) v = rng.uniform(-0.5f, 0.5f);
                for (int32_t t = 0; t < T; ++t) {
                    const int32_t clen = (POS0 + t + 1) / RATIO;
                    for (int32_t k = 0; k < TOPK; ++k) {
                        topk[static_cast<size_t>(t) * TOPK + k] = (clen > 0) ? ((t * 3 + k) % clen) : -1;
                    }
                }

                // Exact FP64 reference.
                std::vector<float> out_ref(static_cast<size_t>(T) * H * D, 0.0f);
                for (int32_t t = 0; t < T; ++t) {
                    const int32_t first = std::max(WIN - POS0, t + 1);
                    const int32_t n_win = WIN + t - first + 1;
                    const int32_t clen  = (POS0 + t + 1) / RATIO;
                    const int32_t n_sel = std::min(TOPK, clen);
                    const int32_t total = n_win + n_sel;
                    for (int32_t h = 0; h < H; ++h) {
                        const float *qr = q.data() + ((static_cast<size_t>(t) * H + h) * D);
                        std::vector<double> scores;
                        std::vector<const float *> rows;
                        scores.reserve(static_cast<size_t>(total + 1));
                        rows.reserve(static_cast<size_t>(total));
                        double mx = static_cast<double>(sinks[static_cast<size_t>(h)]);
                        for (int32_t j = 0; j < total; ++j) {
                            const float *kr = nullptr;
                            if (j < n_win) {
                                kr = win_ext.data() + static_cast<size_t>(first + j) * D;
                            } else {
                                const int32_t idx = topk[static_cast<size_t>(t) * TOPK + (j - n_win)];
                                if (idx < 0 || idx >= clen || idx >= KVCAP) continue;
                                kr = ckv.data() + static_cast<size_t>(idx) * D;
                            }
                            double dot = 0.0;
                            for (int32_t d = 0; d < D; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
                            const double sc = dot * static_cast<double>(scale);
                            if (sc > mx) mx = sc;
                            scores.push_back(sc);
                            rows.push_back(kr);
                        }
                        double lsum = std::exp(static_cast<double>(sinks[static_cast<size_t>(h)]) - mx);
                        std::vector<double> acc(static_cast<size_t>(D), 0.0);
                        for (size_t j = 0; j < rows.size(); ++j) {
                            const double p = std::exp(scores[j] - mx);
                            lsum += p;
                            for (int32_t d = 0; d < D; ++d) acc[static_cast<size_t>(d)] += p * static_cast<double>(rows[j][d]);
                        }
                        float *dst = out_ref.data() + ((static_cast<size_t>(t) * H + h) * D);
                        for (int32_t d = 0; d < D; ++d) dst[d] = static_cast<float>(acc[static_cast<size_t>(d)] / lsum);
                    }
                }

                void *d_q    = ops->alloc(0, q.size() * sizeof(float), q4_mem::device);
                void *d_win  = ops->alloc(0, win_ext.size() * sizeof(float), q4_mem::device);
                void *d_ckv  = ops->alloc(0, ckv.size() * sizeof(float), q4_mem::device);
                void *d_snk  = ops->alloc(0, sinks.size() * sizeof(float), q4_mem::device);
                void *d_topk = ops->alloc(0, topk.size() * sizeof(int32_t), q4_mem::device);
                void *d_out  = ops->alloc(0, out_ref.size() * sizeof(float), q4_mem::device);
                ops->copy(launch, d_q, q.data(), q.size() * sizeof(float));
                ops->copy(launch, d_win, win_ext.data(), win_ext.size() * sizeof(float));
                ops->copy(launch, d_ckv, ckv.data(), ckv.size() * sizeof(float));
                ops->copy(launch, d_snk, sinks.data(), sinks.size() * sizeof(float));
                ops->copy(launch, d_topk, topk.data(), topk.size() * sizeof(int32_t));

                q4a_ds4 sa{};
                sa.op          = q4_ds4_sparse_attn;
                sa.mode        = 1;  // Tensor-Core WMMA prompt attention path!
                sa.T           = T;
                sa.H           = H;
                sa.D           = D;
                sa.win         = WIN;
                sa.pos0        = POS0;
                sa.ratio       = RATIO;
                sa.top_k       = TOPK;
                sa.topk_stride = TOPK;
                sa.kv_cap      = KVCAP;
                sa.kv_fmt      = 0;
                sa.attn_scale  = scale;
                sa.x           = static_cast<const float *>(d_q);
                sa.x2          = static_cast<const float *>(d_win);
                sa.x3          = static_cast<const float *>(d_ckv);
                sa.w           = static_cast<const float *>(d_snk);
                sa.sel_in      = static_cast<const int32_t *>(d_topk);
                sa.out         = static_cast<float *>(d_out);
                ops->ds4_ext(launch, sa);
                ops->sync(launch);

                std::vector<float> out_gpu(out_ref.size(), 0.0f);
                ops->copy(launch, out_gpu.data(), d_out, out_gpu.size() * sizeof(float));
                ops->sync(launch);

                float max_abs = 0.0f;
                for (size_t i = 0; i < out_ref.size(); ++i) {
                    max_abs = std::max(max_abs, std::fabs(out_ref[i] - out_gpu[i]));
                }
                const double cos = cosine_sim(out_ref.data(), out_gpu.data(), out_ref.size());
                require(cos > 0.99995 && max_abs < 5e-3f,
                        "TC ds4_sparse_attn parity failed D=" + std::to_string(D) + " T=" + std::to_string(T) +
                            " cos=" + std::to_string(cos) + " max_abs=" + std::to_string(max_abs));

                ops->release(0, d_q, q4_mem::device);
                ops->release(0, d_win, q4_mem::device);
                ops->release(0, d_ckv, q4_mem::device);
                ops->release(0, d_snk, q4_mem::device);
                ops->release(0, d_topk, q4_mem::device);
                ops->release(0, d_out, q4_mem::device);
            }
        }
    }

    std::cout << "[PASS] Test 4: Batched T=32,64 TC EXL3 trellis GEMM (k2=6,7,8,12) & TC sparse+window attention "
                 "(D=128,256,512) vs FP64 reference\n";
}

// ---- Test 5 (Task 1): Grouped EXL3 p512 Prefill Parity & Speedup ----------

void test_grouped_exl3_p512_prefill(const maya_backend_ops_v1 *ops_tbl) {
    xorshift32 rng{0x5120cafeu};
    const uint32_t E = 256u, FF = 128u;
    const float swiglu_lim = 10.0f;
    maya::exec::CpuRamExpertLane cpu_lane(0, /*numa_pin=*/true);

    // 5a. Direct grouped EXL3 prefill across pure MUL1, pure MCG, pure 3INST, AND real T=512 mixed gate/up/down codebooks!
    struct CaseCfg {
        const char *name;
        uint32_t    T;
        uint32_t    N_EXP;
        uint32_t    k2_base;
        bool        mixed_cb;
        uint8_t     fixed_cb;
    };
    const CaseCfg cases[] = {
        {"T=32 W32+MUL1",   32u,  8u,  7u, false, q4::EXL3_CB_MUL1},
        {"T=32 W64+MCG",    32u,  8u, 12u, false, q4::EXL3_CB_MCG},
        {"T=512 W32+3INST", 512u, 16u, 7u, false, q4::EXL3_CB_3INST},
        {"T=512 MIXED-CB",  512u, 16u, 7u, true,  q4::EXL3_CB_MUL1},
    };

    for (const auto &cfg : cases) {
        const uint32_t T     = cfg.T;
        const uint32_t N_EXP = cfg.N_EXP;
        std::vector<float> h_x(static_cast<size_t>(T) * E);
        std::vector<float> h_init(static_cast<size_t>(T) * E);
        for (float &v : h_x) v = rng.uniform(-0.6f, 0.6f);
        for (float &v : h_init) v = rng.uniform(-0.2f, 0.2f);

        struct GExp {
            std::vector<uint8_t>  w1, w3, w2;
            std::vector<uint16_t> su1, sv1, su3, sv3, su2, sv2;
            void *d_w1 = nullptr, *d_su1 = nullptr, *d_sv1 = nullptr;
            void *d_w3 = nullptr, *d_su3 = nullptr, *d_sv3 = nullptr;
            void *d_w2 = nullptr, *d_su2 = nullptr, *d_sv2 = nullptr;
            uint32_t k2_1 = 7u, k2_3 = 7u, k2_2 = 7u;
            uint8_t  cb_1 = 2u, cb_3 = 2u, cb_2 = 2u;
            std::vector<std::pair<uint32_t, float>> pairs;
        };
        std::vector<GExp> exps(N_EXP);
        std::vector<maya::exec::Exl3CpuExpertTask> cpu_tasks(N_EXP);

        auto fill_rand = [&](std::vector<uint8_t> &v) {
            for (size_t i = 0; i < v.size(); i += 4u) {
                const uint32_t r = rng.next();
                std::memcpy(v.data() + i, &r, 4u);
            }
        };
        auto fill_sc = [&](std::vector<uint16_t> &v, float lo, float hi) {
            for (uint16_t &s : v) s = f32_to_f16_rn(rng.uniform(lo, hi));
        };

        const uint8_t cb_cycle[3] = {q4::EXL3_CB_3INST, q4::EXL3_CB_MCG, q4::EXL3_CB_MUL1};
        uint32_t M_tot = 0u;
        bool all_w32_gu = true, all_w32_dn = true, all_mul1_gu = true, all_mul1_dn = true;
        for (uint32_t e = 0; e < N_EXP; ++e) {
            auto &eb = exps[e];
            eb.k2_1 = eb.k2_3 = eb.k2_2 = cfg.k2_base;
            if (cfg.mixed_cb) {
                eb.cb_1 = cb_cycle[e % 3u];
                eb.cb_3 = cb_cycle[(e + 1u) % 3u];
                eb.cb_2 = cb_cycle[(e + 2u) % 3u];
                if ((e & 3u) == 3u) {
                    eb.k2_1 = 10u; eb.k2_3 = 10u; eb.k2_2 = 10u;
                }
            } else {
                eb.cb_1 = eb.cb_3 = eb.cb_2 = cfg.fixed_cb;
            }
            if (eb.k2_1 > 8u || eb.k2_3 > 8u) all_w32_gu = false;
            if (eb.k2_2 > 8u) all_w32_dn = false;
            if (eb.cb_1 != q4::EXL3_CB_MUL1 || eb.cb_3 != q4::EXL3_CB_MUL1) all_mul1_gu = false;
            if (eb.cb_2 != q4::EXL3_CB_MUL1) all_mul1_dn = false;

            const size_t tr1_b = static_cast<size_t>(E / 16u) * (FF / 16u) * (4u * eb.k2_1) * sizeof(uint32_t);
            const size_t tr3_b = static_cast<size_t>(E / 16u) * (FF / 16u) * (4u * eb.k2_3) * sizeof(uint32_t);
            const size_t tr2_b = static_cast<size_t>(FF / 16u) * (E / 16u) * (4u * eb.k2_2) * sizeof(uint32_t);
            eb.w1.resize(tr1_b); eb.w3.resize(tr3_b); eb.w2.resize(tr2_b);
            eb.su1.resize(E); eb.sv1.resize(FF); eb.su3.resize(E); eb.sv3.resize(FF);
            eb.su2.resize(FF); eb.sv2.resize(E);
            fill_rand(eb.w1); fill_rand(eb.w3); fill_rand(eb.w2);
            fill_sc(eb.su1, -0.25f, 0.25f); fill_sc(eb.sv1, -0.25f, 0.25f);
            fill_sc(eb.su3, -0.25f, 0.25f); fill_sc(eb.sv3, -0.25f, 0.25f);
            fill_sc(eb.su2, -0.25f, 0.25f); fill_sc(eb.sv2, -0.25f, 0.25f);

            eb.d_w1  = maya::exl3::h6_dev_alloc(0, tr1_b);   maya::exl3::h6_h2d(0, eb.d_w1,  eb.w1.data(),  tr1_b);
            eb.d_su1 = maya::exl3::h6_dev_alloc(0, E * 2u);  maya::exl3::h6_h2d(0, eb.d_su1, eb.su1.data(), E * 2u);
            eb.d_sv1 = maya::exl3::h6_dev_alloc(0, FF * 2u); maya::exl3::h6_h2d(0, eb.d_sv1, eb.sv1.data(), FF * 2u);
            eb.d_w3  = maya::exl3::h6_dev_alloc(0, tr3_b);   maya::exl3::h6_h2d(0, eb.d_w3,  eb.w3.data(),  tr3_b);
            eb.d_su3 = maya::exl3::h6_dev_alloc(0, E * 2u);  maya::exl3::h6_h2d(0, eb.d_su3, eb.su3.data(), E * 2u);
            eb.d_sv3 = maya::exl3::h6_dev_alloc(0, FF * 2u); maya::exl3::h6_h2d(0, eb.d_sv3, eb.sv3.data(), FF * 2u);
            eb.d_w2  = maya::exl3::h6_dev_alloc(0, tr2_b);   maya::exl3::h6_h2d(0, eb.d_w2,  eb.w2.data(),  tr2_b);
            eb.d_su2 = maya::exl3::h6_dev_alloc(0, FF * 2u); maya::exl3::h6_h2d(0, eb.d_su2, eb.su2.data(), FF * 2u);
            eb.d_sv2 = maya::exl3::h6_dev_alloc(0, E * 2u);  maya::exl3::h6_h2d(0, eb.d_sv2, eb.sv2.data(), E * 2u);

            const uint32_t m_cnt = (T == 512u) ? (1u + ((e * 17u + 13u) % 64u)) : (1u + ((e * 7u + 3u) % 25u));
            for (uint32_t j = 0; j < m_cnt; ++j) {
                eb.pairs.emplace_back((e * 19u + j * 7u) % T, rng.uniform(0.1f, 0.6f));
            }
            M_tot += m_cnt;
            cpu_tasks[e].expert_id     = e;
            cpu_tasks[e].w1            = {eb.w1.data(), eb.su1.data(), eb.sv1.data(), E, FF, eb.k2_1, eb.cb_1};
            cpu_tasks[e].w3            = {eb.w3.data(), eb.su3.data(), eb.sv3.data(), E, FF, eb.k2_3, eb.cb_3};
            cpu_tasks[e].w2            = {eb.w2.data(), eb.su2.data(), eb.sv2.data(), FF, E, eb.k2_2, eb.cb_2};
            cpu_tasks[e].token_weights = eb.pairs;
        }

        std::vector<maya::exl3::Exl3MoePrefillExpert> h_exps(N_EXP);
        std::vector<int32_t>  h_tok_idx(M_tot);
        std::vector<float>    h_tok_wt(M_tot);
        std::vector<int32_t>  h_row_exp(M_tot);
        std::vector<uint32_t> h_tile_map;
        std::vector<std::vector<uint32_t>> tok_acc(T);
        uint32_t cur = 0u;
        for (uint32_t e = 0; e < N_EXP; ++e) {
            auto &ex = h_exps[e];
            ex.w1_trellis = static_cast<const uint8_t *>(exps[e].d_w1);
            ex.w1_suh     = static_cast<const uint16_t *>(exps[e].d_su1);
            ex.w1_svh     = static_cast<const uint16_t *>(exps[e].d_sv1);
            ex.w3_trellis = static_cast<const uint8_t *>(exps[e].d_w3);
            ex.w3_suh     = static_cast<const uint16_t *>(exps[e].d_su3);
            ex.w3_svh     = static_cast<const uint16_t *>(exps[e].d_sv3);
            ex.w2_trellis = static_cast<const uint8_t *>(exps[e].d_w2);
            ex.w2_suh     = static_cast<const uint16_t *>(exps[e].d_su2);
            ex.w2_svh     = static_cast<const uint16_t *>(exps[e].d_sv2);
            ex.k2_1       = exps[e].k2_1;
            ex.k2_3       = exps[e].k2_3;
            ex.k2_2       = exps[e].k2_2;
            ex.cb_1       = exps[e].cb_1;
            ex.cb_3       = exps[e].cb_3;
            ex.cb_2       = exps[e].cb_2;
            ex.row_begin  = cur;
            ex.row_count  = static_cast<uint32_t>(exps[e].pairs.size());
            const uint32_t n_mt = (ex.row_count + 15u) / 16u;
            for (uint32_t mt = 0; mt < n_mt; ++mt) h_tile_map.push_back((e << 16u) | mt);
            for (const auto &pr : exps[e].pairs) {
                h_tok_idx[cur] = static_cast<int32_t>(pr.first);
                h_tok_wt[cur]  = pr.second;
                h_row_exp[cur] = static_cast<int32_t>(e);
                tok_acc[pr.first].push_back(cur);
                ++cur;
            }
        }
        std::vector<uint32_t> h_tok_off(T + 1u, 0u);
        std::vector<uint32_t> h_tok_rows;
        for (uint32_t t = 0; t < T; ++t) {
            h_tok_off[t] = static_cast<uint32_t>(h_tok_rows.size());
            for (uint32_t r : tok_acc[t]) h_tok_rows.push_back(r);
        }
        h_tok_off[T] = static_cast<uint32_t>(h_tok_rows.size());

        void *d_x       = maya::exl3::h6_dev_alloc(0, h_x.size() * sizeof(float));
        void *d_xrot_gu = maya::exl3::h6_dev_alloc(0, 2u * M_tot * E * sizeof(float));
        void *d_yrot_gu = maya::exl3::h6_dev_alloc(0, 2u * M_tot * FF * sizeof(float));
        void *d_xrot_dn = maya::exl3::h6_dev_alloc(0, M_tot * FF * sizeof(float));
        void *d_yrot_dn = maya::exl3::h6_dev_alloc(0, M_tot * E * sizeof(float));
        void *d_y_out   = maya::exl3::h6_dev_alloc(0, h_init.size() * sizeof(float));
        void *d_exps    = maya::exl3::h6_dev_alloc(0, h_exps.size() * sizeof(maya::exl3::Exl3MoePrefillExpert));
        void *d_tidx    = maya::exl3::h6_dev_alloc(0, h_tok_idx.size() * sizeof(int32_t));
        void *d_twt     = maya::exl3::h6_dev_alloc(0, h_tok_wt.size() * sizeof(float));
        void *d_rexp    = maya::exl3::h6_dev_alloc(0, h_row_exp.size() * sizeof(int32_t));
        void *d_tmap    = maya::exl3::h6_dev_alloc(0, h_tile_map.size() * sizeof(uint32_t));
        void *d_toff    = maya::exl3::h6_dev_alloc(0, h_tok_off.size() * sizeof(uint32_t));
        void *d_trows   = maya::exl3::h6_dev_alloc(0, h_tok_rows.size() * sizeof(uint32_t));

        maya::exl3::h6_h2d(0, d_x, h_x.data(), h_x.size() * sizeof(float));
        maya::exl3::h6_h2d(0, d_y_out, h_init.data(), h_init.size() * sizeof(float));
        maya::exl3::h6_h2d(0, d_exps, h_exps.data(), h_exps.size() * sizeof(maya::exl3::Exl3MoePrefillExpert));
        maya::exl3::h6_h2d(0, d_tidx, h_tok_idx.data(), h_tok_idx.size() * sizeof(int32_t));
        maya::exl3::h6_h2d(0, d_twt, h_tok_wt.data(), h_tok_wt.size() * sizeof(float));
        maya::exl3::h6_h2d(0, d_rexp, h_row_exp.data(), h_row_exp.size() * sizeof(int32_t));
        maya::exl3::h6_h2d(0, d_tmap, h_tile_map.data(), h_tile_map.size() * sizeof(uint32_t));
        maya::exl3::h6_h2d(0, d_toff, h_tok_off.data(), h_tok_off.size() * sizeof(uint32_t));
        maya::exl3::h6_h2d(0, d_trows, h_tok_rows.data(), h_tok_rows.size() * sizeof(uint32_t));

        maya::exl3::Exl3MoeGroupedPrefill gp{};
        gp.d_x         = static_cast<const float *>(d_x);
        gp.d_xrot_gu   = static_cast<float *>(d_xrot_gu);
        gp.d_yrot_gu   = static_cast<float *>(d_yrot_gu);
        gp.d_xrot_dn   = static_cast<float *>(d_xrot_dn);
        gp.d_yrot_dn   = static_cast<float *>(d_yrot_dn);
        gp.d_y_out     = static_cast<float *>(d_y_out);
        gp.d_experts   = static_cast<const maya::exl3::Exl3MoePrefillExpert *>(d_exps);
        gp.d_tok_idx   = static_cast<const int32_t *>(d_tidx);
        gp.d_tok_wt    = static_cast<const float *>(d_twt);
        gp.d_row_exp   = static_cast<const int32_t *>(d_rexp);
        gp.d_tile_map  = static_cast<const uint32_t *>(d_tmap);
        gp.d_tok_off   = static_cast<const uint32_t *>(d_toff);
        gp.d_tok_rows  = static_cast<const uint32_t *>(d_trows);
        gp.T           = T;
        gp.M_tot       = M_tot;
        gp.n_exp       = N_EXP;
        gp.n_m_tiles   = static_cast<uint32_t>(h_tile_map.size());
        gp.E           = E;
        gp.FF          = FF;
        gp.swiglu_lim  = swiglu_lim;
        gp.add_to_out  = true;
        gp.all_w32_gu  = all_w32_gu;
        gp.all_w32_dn  = all_w32_dn;
        gp.all_mul1_gu = all_mul1_gu;
        gp.all_mul1_dn = all_mul1_dn;
        gp.h_experts   = h_exps.data();
        gp.h_tok_off   = h_tok_off.data();
        gp.h_tile_map  = h_tile_map.data();
        gp.h_tok_idx   = h_tok_idx.data();
        gp.h_row_exp   = h_row_exp.data();
        gp.h_tok_rows  = h_tok_rows.data();

        maya::exl3::gpu_trellis_moe_grouped_prefill(0, nullptr, gp);
        maya::exl3::h6_dev_sync(0);

        std::vector<float> y_gpu(h_init.size(), 0.0f);
        maya::exl3::h6_d2h(0, y_gpu.data(), d_y_out, y_gpu.size() * sizeof(float));

        std::vector<float> y_cpu = h_init;
        cpu_lane.eval_exl3_trellis_experts(cpu_tasks, h_x.data(), T, E, FF, swiglu_lim, y_cpu.data());

        float max_abs = 0.0f;
        for (size_t i = 0; i < y_cpu.size(); ++i) max_abs = std::max(max_abs, std::fabs(y_cpu[i] - y_gpu[i]));
        const double cos = cosine_sim(y_cpu.data(), y_gpu.data(), y_cpu.size());
        require(cos > 0.99998 && max_abs < 6e-3f,
                std::string("Grouped EXL3 prefill parity failed [") + cfg.name +
                    "] cos=" + std::to_string(cos) + " max_abs=" + std::to_string(max_abs));

        // 5b (P1-3): Complete one-to-one tile cover, token ownership (tok_idx[tok_rows[k]] == t),
        // CSR endpoints 0..M_tot, W32 width check, AND replacing/duplicating a required tile (both
        // with host mirrors and device-only pointers) - verifying strict rejection & zero NaN leak!
        if (T == 32u && cfg.fixed_cb == q4::EXL3_CB_MUL1) {
            auto expect_reject = [&](const maya::exl3::Exl3MoeGroupedPrefill &bad_gp, const char *label) {
                bool threw = false;
                try {
                    maya::exl3::gpu_trellis_moe_grouped_prefill(0, nullptr, bad_gp);
                } catch (const std::invalid_argument &) {
                    threw = true;
                }
                require(threw, std::string("P1-3: expected invalid_argument for ") + label);
            };

            // (1) Non-monotone CSR tok_off.
            {
                std::vector<uint32_t> bad_host_off = h_tok_off;
                if (bad_host_off.size() >= 3u) {
                    bad_host_off[1] = std::min(M_tot, bad_host_off[2] + 1u);
                    if (bad_host_off[1] == bad_host_off[2]) {
                        bad_host_off[2] = (bad_host_off[1] > 0u) ? (bad_host_off[1] - 1u) : 0u;
                    }
                }
                auto gp_nm = gp;
                gp_nm.h_tok_off = bad_host_off.data();
                expect_reject(gp_nm, "non-monotone host tok_off");
            }
            // (2) CSR endpoints not 0..M_tot (tok_off[0] != 0 and tok_off[T] != M_tot).
            {
                std::vector<uint32_t> bad_start = h_tok_off;
                bad_start[0] = 1u;
                for (uint32_t t = 1u; t <= T; ++t) bad_start[t] = std::max(bad_start[t], 1u);
                auto gp_s0 = gp;
                gp_s0.h_tok_off = bad_start.data();
                expect_reject(gp_s0, "tok_off[0] != 0");

                std::vector<uint32_t> bad_end = h_tok_off;
                bad_end[T] = (M_tot > 0u) ? (M_tot - 1u) : 1u;
                for (uint32_t t = 0u; t < T; ++t) bad_end[t] = std::min(bad_end[t], bad_end[T]);
                auto gp_e0 = gp;
                gp_e0.h_tok_off = bad_end.data();
                expect_reject(gp_e0, "tok_off[T] != M_tot");

                std::vector<uint32_t> oob_end = h_tok_off;
                oob_end[T] = M_tot + 1u;
                auto gp_oob = gp;
                gp_oob.h_tok_off = oob_end.data();
                expect_reject(gp_oob, "tok_off[T] > M_tot");
            }
            // (3) W32 flag with k2 > 8 expert.
            {
                std::vector<maya::exl3::Exl3MoePrefillExpert> bad_w32 = h_exps;
                bad_w32[0].k2_1 = 12u;
                auto gp_w32 = gp;
                gp_w32.all_w32_gu = true;
                gp_w32.h_experts  = bad_w32.data();
                expect_reject(gp_w32, "W32 flag with k2>8");
            }
            // (4) Replacing a required tile with a duplicate of another valid tile (same n_m_tiles!).
            if (h_tile_map.size() >= 2u) {
                std::vector<uint32_t> repl_tmap = h_tile_map;
                repl_tmap[1] = repl_tmap[0];  // tile 1 missing, tile 0 duplicated!
                auto gp_repl = gp;
                gp_repl.h_tile_map = repl_tmap.data();
                expect_reject(gp_repl, "replacing a required tile with duplicate (host)");

                // Also verify device-only path (h_* == nullptr) rejects replaced tile and leaves d_y_out intact!
                maya::exl3::h6_h2d(0, d_y_out, h_init.data(), h_init.size() * sizeof(float));
                void *d_rt = maya::exl3::h6_dev_alloc(0, repl_tmap.size() * sizeof(uint32_t));
                maya::exl3::h6_h2d(0, d_rt, repl_tmap.data(), repl_tmap.size() * sizeof(uint32_t));
                auto gp_dev_repl = gp;
                gp_dev_repl.d_tile_map = static_cast<const uint32_t *>(d_rt);
                gp_dev_repl.h_experts  = nullptr;
                gp_dev_repl.h_tok_off  = nullptr;
                gp_dev_repl.h_tile_map = nullptr;
                gp_dev_repl.h_tok_idx  = nullptr;
                gp_dev_repl.h_row_exp  = nullptr;
                gp_dev_repl.h_tok_rows = nullptr;
                expect_reject(gp_dev_repl, "replacing a required tile with duplicate (device-only)");
                maya::exl3::h6_dev_free(0, d_rt);
            }
            // (5) Duplicating a required tile by appending an extra copy (n_m_tiles + 1).
            {
                std::vector<uint32_t> dup_tmap = h_tile_map;
                dup_tmap.push_back(h_tile_map[0]);
                auto gp_dup = gp;
                gp_dup.h_tile_map = dup_tmap.data();
                gp_dup.n_m_tiles  = static_cast<uint32_t>(dup_tmap.size());
                expect_reject(gp_dup, "duplicating a required tile");
            }
            // (6) Invalid token ownership: tok_idx[tok_rows[k]] != t.
            {
                std::vector<int32_t> bad_tidx = h_tok_idx;
                for (uint32_t t = 0u; t < T; ++t) {
                    if (h_tok_off[t] < h_tok_off[t + 1u]) {
                        const uint32_t m = h_tok_rows[h_tok_off[t]];
                        bad_tidx[m] = static_cast<int32_t>((t + 1u) % T);
                        break;
                    }
                }
                auto gp_own = gp;
                gp_own.h_tok_idx = bad_tidx.data();
                expect_reject(gp_own, "tok_idx[tok_rows[k]] != t ownership mismatch");
            }
        }

        maya::exl3::h6_dev_free(0, d_x);
        maya::exl3::h6_dev_free(0, d_xrot_gu);
        maya::exl3::h6_dev_free(0, d_yrot_gu);
        maya::exl3::h6_dev_free(0, d_xrot_dn);
        maya::exl3::h6_dev_free(0, d_yrot_dn);
        maya::exl3::h6_dev_free(0, d_y_out);
        maya::exl3::h6_dev_free(0, d_exps);
        maya::exl3::h6_dev_free(0, d_tidx);
        maya::exl3::h6_dev_free(0, d_twt);
        maya::exl3::h6_dev_free(0, d_rexp);
        maya::exl3::h6_dev_free(0, d_tmap);
        maya::exl3::h6_dev_free(0, d_toff);
        maya::exl3::h6_dev_free(0, d_trows);
        for (auto &eb : exps) {
            maya::exl3::h6_dev_free(0, eb.d_w1);  maya::exl3::h6_dev_free(0, eb.d_su1); maya::exl3::h6_dev_free(0, eb.d_sv1);
            maya::exl3::h6_dev_free(0, eb.d_w3);  maya::exl3::h6_dev_free(0, eb.d_su3); maya::exl3::h6_dev_free(0, eb.d_sv3);
            maya::exl3::h6_dev_free(0, eb.d_w2);  maya::exl3::h6_dev_free(0, eb.d_su2); maya::exl3::h6_dev_free(0, eb.d_sv2);
        }
    }

    // 5c (P0-7 + P1-4): Submit 512 tokens FOLLOWED BY 5 tail tokens on the SAME model instance,
    // recording input sizes, resident launches, cold transfers, and CPU evaluations independently!
    {
        const fs::path mix_dir = fs::temp_directory_path() / "maya_n2_ds4_exl3_p512_mixed";
        std::error_code ec;
        fs::remove_all(mix_dir, ec);
        build_synthetic_ds4_exl3_tp4_dir(mix_dir, /*mixed_codebooks=*/true);

        const uint32_t T_MAIN = 512u;
        const uint32_t T_TAIL = 5u;
        const uint32_t T_PF   = T_MAIN + T_TAIL;
        const uint32_t V_PF   = 256u;
        std::vector<uint32_t> p517(T_PF);
        for (uint32_t i = 0u; i < T_PF; ++i) p517[i] = (i * 37u + 11u) % V_PF;

        auto src = maya::loader::gguf_source::open(mix_dir.string());
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size  = sizeof(view);
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        const auto mod = reg.select(view);
        auto mfiles = maya::loader::make_model_files(*src);
        auto inst   = maya::loader::create(mod, nullptr, &mfiles->files);
        auto geom   = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, mfiles->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "Test 5c binder failed");

        struct PhaseMetrics {
            uint32_t input_tokens      = 0u;
            uint64_t resident_launches = 0u;
            uint64_t cold_transfers    = 0u;
            uint64_t cpu_evals         = 0u;
            std::vector<uint32_t> recorded_inputs;
        };
        auto run_512_then_5 = [&](bool grouped_pf, bool repeatable,
                                  PhaseMetrics &m512, PhaseMetrics &m5,
                                  std::vector<float> &lg512_out, std::vector<float> &lg5_out) {
            ScopedEnvVar gpf_env("MAYA_DS4_EXL3_GROUPED_PF", grouped_pf ? "1" : "0");
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = repeatable;
            auto ops = q4::open_backend(ops_tbl, gopt);
            maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, 4u, geom, *ops, 0, repeatable);
            // Cap VRAM expert slots to 12/32 (with CPU lane enabled) so resident experts take grouped TC
            // prefill, heavy cold experts take GPU streaming, and remaining cold experts take the NUMA CPU lane!
            gm.set_ds4_exl3_vram_slots_cap(12u);
            gm.preload_weights();
            gm.prepopulate_ds4_exl3_expert_cache();

            const auto d0 = maya::e2e::ds4_debug_counters_for_test(&gm);
            gm.forward_all(p517.data(), T_MAIN, /*record_window=*/false, &lg512_out, nullptr);
            const auto d1 = maya::e2e::ds4_debug_counters_for_test(&gm);
            m512.input_tokens      = T_MAIN;
            m512.resident_launches = d1.grouped_pf_launches - d0.grouped_pf_launches;
            m512.cold_transfers    = d1.grouped_pf_streamed - d0.grouped_pf_streamed;
            m512.cpu_evals         = d1.exl3_cpu_evals - d0.exl3_cpu_evals;
            if (!grouped_pf) {
                require((d1.grouped_pf_resident_fallbacks - d0.grouped_pf_resident_fallbacks) > 0u,
                        "P1-4: ungrouped mode must record resident fallbacks separately from cold transfers");
            } else {
                require((d1.grouped_pf_resident_fallbacks - d0.grouped_pf_resident_fallbacks) == 0u,
                        "P1-4: aligned grouped prefill must keep resident fallbacks at 0");
            }
            m512.recorded_inputs.assign(d1.grouped_pf_input_sizes.begin() + d0.grouped_pf_input_sizes.size(),
                                        d1.grouped_pf_input_sizes.end());

            // Submit the separate 5-token tail on the SAME model instance!
            gm.forward_all(p517.data() + T_MAIN, T_TAIL, /*record_window=*/false, &lg5_out, nullptr);
            const auto d2 = maya::e2e::ds4_debug_counters_for_test(&gm);
            m5.input_tokens      = T_TAIL;
            m5.resident_launches = d2.grouped_pf_launches - d1.grouped_pf_launches;
            m5.cold_transfers    = d2.grouped_pf_streamed - d1.grouped_pf_streamed;
            m5.cpu_evals         = d2.exl3_cpu_evals - d1.exl3_cpu_evals;
            m5.recorded_inputs.assign(d2.grouped_pf_input_sizes.begin() + d1.grouped_pf_input_sizes.size(),
                                      d2.grouped_pf_input_sizes.end());
        };

        double min_cos_512 = 1.0, min_cos_5 = 1.0;
        PhaseMetrics fast_512{}, fast_5{};
        for (bool rep : {false, true}) {
            PhaseMetrics g512{}, g5{}, r512{}, r5{};
            std::vector<float> lg_g512, lg_g5, lg_r512, lg_r5;
            run_512_then_5(/*grouped_pf=*/true, rep, g512, g5, lg_g512, lg_g5);
            run_512_then_5(/*grouped_pf=*/false, rep, r512, r5, lg_r512, lg_r5);
            require(lg_g512.size() == static_cast<size_t>(T_MAIN) * V_PF && lg_r512.size() == lg_g512.size(),
                    "P1-4: 512-token logits size mismatch");
            require(lg_g5.size() == static_cast<size_t>(T_TAIL) * V_PF && lg_r5.size() == lg_g5.size(),
                    "P1-4: 5-token tail logits size mismatch");
            require(g512.resident_launches > 0u && g512.cold_transfers > 0u && g512.cpu_evals > 0u,
                    "P1-4: 512-token submission must exercise resident grouped launches, cold transfers, and CPU evals");
            require(!g512.recorded_inputs.empty() &&
                        std::all_of(g512.recorded_inputs.begin(), g512.recorded_inputs.end(),
                                    [&](uint32_t v) { return v == T_MAIN; }),
                    "P1-4: 512-token submission must record input size == 512");
            require(g5.resident_launches > 0u && g5.cpu_evals > 0u,
                    "P1-4: 5-token tail submission must independently exercise resident grouped launches and CPU evals");
            require(!g5.recorded_inputs.empty() &&
                        std::all_of(g5.recorded_inputs.begin(), g5.recorded_inputs.end(),
                                    [&](uint32_t v) { return v == T_TAIL; }),
                    "P1-4: 5-token tail submission must record input size == 5");
            require(r512.resident_launches == 0u && r5.resident_launches == 0u,
                    "P1-4: GROUPED_PF=0 reference run must NOT invoke grouped kernel");
            if (!rep) { fast_512 = g512; fast_5 = g5; }

            auto check_tokens = [&](const std::vector<float> &ref, const std::vector<float> &got,
                                    uint32_t nt, const char *phase, double &min_c) {
                for (uint32_t t = 0u; t < nt; ++t) {
                    const float *r_t = ref.data() + static_cast<size_t>(t) * V_PF;
                    const float *g_t = got.data() + static_cast<size_t>(t) * V_PF;
                    const double c_t = cosine_sim(r_t, g_t, V_PF);
                    min_c = std::min(min_c, c_t);
                    uint32_t best_r = 0u, best_g = 0u;
                    for (uint32_t v = 1u; v < V_PF; ++v) {
                        if (r_t[v] > r_t[best_r]) best_r = v;
                        if (g_t[v] > g_t[best_g]) best_g = v;
                    }
                    require(std::isfinite(c_t) && c_t > 0.9999 && best_r == best_g,
                            std::string("P1-4: parity mismatch phase=") + phase +
                                " rep=" + std::to_string(rep ? 1 : 0) +
                                " tok=" + std::to_string(t) + " cos=" + std::to_string(c_t));
                }
            };
            check_tokens(lg_r512, lg_g512, T_MAIN, "512", min_cos_512);
            check_tokens(lg_r5, lg_g5, T_TAIL, "5-tail", min_cos_5);
        }
        fs::remove_all(mix_dir, ec);
        require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 5c leaked device memory");
        std::cout << "[PASS] Test 5: Grouped EXL3 MoE prefill (complete 1-to-1 tile cover + separate 512 then 5 tail: "
                     "p512[launches=" << fast_512.resident_launches << ", cold=" << fast_512.cold_transfers
                  << ", cpu=" << fast_512.cpu_evals << "] tail5[launches=" << fast_5.resident_launches
                  << ", cold=" << fast_5.cold_transfers << ", cpu=" << fast_5.cpu_evals
                  << "], min_cos 512=" << min_cos_512 << " tail5=" << min_cos_5 << ")\n";
    }
}

// ---- Test 6 (Tasks 2 & 3): D=576 Sparse-MLA TC (MLA_FP4) + dp4a idx_i8 + Radix cand_blocks ----

void test_ds4_d576_tc_dp4a_and_radix_cand(const maya_backend_ops_v1 *ops_tbl) {
    q4::gpu_backend_options gopt{};
    gopt.devices    = {0};
    gopt.repeatable = false;
    auto ops = q4::open_backend(ops_tbl, gopt);
    q4_launch launch{};
    launch.dev              = 0;
    launch.queue            = q4_queue_compute;
    launch.mode.fast        = 1;
    launch.mode.any_fast    = 1;
    launch.mode.prompt_fast = 1;

    xorshift32 rng{0x5760beefu};

    const q4_dev_info di0 = ops->info(0);
    const bool is_cuda_tc = (di0.backend == "cuda" && di0.cc >= 70);
    const bool is_gpu_hw  = (di0.backend == "cuda" || di0.backend == "hip");

    // 6a. D=576 sparse-MLA TC (kv_fmt=0, 1, 3, 4 MLA_FP4; rd=64; sel_packed=0 & 1; T=1 & T=8;
    //     non-multiple-of-16 edge tiles H=17/5, TOPK=19, WIN=5; negative/future/duplicate keys;
    //     wholly masked 16-key tile; short initial window POS0<WIN; absent sinks; backend-selection
    //     proof; poisoned output before every mode; and P1-2 sel_packed physical row bounds) vs FP64 ref.
    {
        const int32_t D = 576, RD = 64, KVCAP = 128;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const size_t fp4_rb = maya::kv::mla_fp4_cold_row_bytes(D - RD, RD);
        const size_t q8_rb  = maya::kv::idx_i8_row_bytes(D);

        struct AttnGeom {
            int32_t T;
            int32_t H;
            int32_t WIN;
            int32_t POS0;
            int32_t TOPK;
            int32_t RATIO;
            bool    test_packed_cap_bound;
            bool    inject_masked_and_dups;
            bool    absent_sinks;
        };
        const AttnGeom geoms[] = {
            {1, 64, 16, 64, 32, 2, false, false, false},
            {8, 64, 16, 64, 32, 2, false, true,  false},  // neg/future/dup keys + wholly masked 16-key TC tile!
            {5, 17,  5, 64, 19, 2, true,  false, false},  // edge tiles + P1-2 sel_packed kv_cap bound!
            {4,  5,  3, 64, 13, 2, false, false, true},   // sub-16 single-tile head count + absent sinks!
            {5, 32, 16,  0, 24, 2, false, true,  true},   // short initial window (POS0=0 < WIN=16) + absent sinks!
        };

        bool proved_tc_backend_distinct = false;
        for (const auto &g : geoms) {
            const int32_t T = g.T, H = g.H, WIN = g.WIN, POS0 = g.POS0, TOPK = g.TOPK, RATIO = g.RATIO;
            std::vector<float> q(static_cast<size_t>(T) * H * D);
            std::vector<float> win_ext(static_cast<size_t>(WIN + T) * D);
            std::vector<float> ckv_f32(static_cast<size_t>(KVCAP) * D);
            std::vector<float> sinks(static_cast<size_t>(H));
            std::vector<int32_t> topk(static_cast<size_t>(T) * TOPK);
            for (float &v : q) v = rng.uniform(-0.7f, 0.7f);
            for (float &v : win_ext) v = rng.uniform(-0.7f, 0.7f);
            for (float &v : ckv_f32) v = rng.uniform(-0.7f, 0.7f);
            // Boost tail dims [512..575] (k_pe warp-remainder!) so any drop fails catastrophically.
            for (int32_t r = 0; r < KVCAP; ++r) {
                for (int32_t d = 512; d < 576; ++d) {
                    ckv_f32[static_cast<size_t>(r) * D + d] = rng.uniform(-1.5f, 1.5f);
                }
            }
            for (float &v : sinks) v = rng.uniform(-0.3f, 0.3f);
            for (int32_t t = 0; t < T; ++t) {
                const int32_t clen = (POS0 + t + 1) / RATIO;
                for (int32_t k = 0; k < TOPK; ++k) {
                    topk[static_cast<size_t>(t) * TOPK + k] = (clen > 0) ? ((t * 5 + k) % clen) : -1;
                }
                if (g.inject_masked_and_dups && TOPK >= 24) {
                    if (t == 0) {
                        // Wholly masked 16-key TC tile (16 consecutive invalid keys: negative & future).
                        for (int32_t k = 0; k < 16; ++k) {
                            topk[static_cast<size_t>(t) * TOPK + k] = (k & 1) ? -1 : (clen + k);
                        }
                    } else if (t == 1) {
                        // Mix of negative (-1), exact future (clen), far future (clen + 7), and duplicate valid keys.
                        topk[static_cast<size_t>(t) * TOPK + 0] = -1;
                        topk[static_cast<size_t>(t) * TOPK + 1] = clen;
                        topk[static_cast<size_t>(t) * TOPK + 2] = clen + 7;
                        if (clen > 1) {
                            topk[static_cast<size_t>(t) * TOPK + 3] = 0;
                            topk[static_cast<size_t>(t) * TOPK + 4] = 0;  // duplicate logical key 0
                            topk[static_cast<size_t>(t) * TOPK + 5] = 1;
                            topk[static_cast<size_t>(t) * TOPK + 6] = 1;  // duplicate logical key 1
                        }
                    } else if (t == 2) {
                        // Every selected key masked out (only window + optional sink survive).
                        for (int32_t k = 0; k < TOPK; ++k) topk[static_cast<size_t>(t) * TOPK + k] = -1;
                    }
                }
            }

            std::vector<uint16_t> ckv_f16(ckv_f32.size());
            std::vector<uint8_t>  ckv_q8(static_cast<size_t>(KVCAP) * q8_rb, 0u);
            std::vector<uint8_t>  ckv_fp4(static_cast<size_t>(KVCAP) * fp4_rb, 0u);
            std::vector<float>    ckv_fp4_unfold(ckv_f32.size(), 0.0f);
            std::vector<float>    ckv_q8_unfold(ckv_f32.size(), 0.0f);
            for (size_t i = 0; i < ckv_f32.size(); ++i) ckv_f16[i] = f32_to_f16_rn(ckv_f32[i]);
            for (int32_t r = 0; r < KVCAP; ++r) {
                require(maya::kv::idx_i8_encode_row_host(D, ckv_f32.data() + static_cast<size_t>(r) * D,
                                                         ckv_q8.data() + static_cast<size_t>(r) * q8_rb) == 0,
                        "q8 encode failed");
                require(maya::kv::idx_i8_decode_row_host(D, ckv_q8.data() + static_cast<size_t>(r) * q8_rb,
                                                         ckv_q8_unfold.data() + static_cast<size_t>(r) * D) == 0,
                        "q8 decode failed");
                require(maya::kv::mla_fp4_pack_combined_row_host(D, RD, ckv_f32.data() + static_cast<size_t>(r) * D,
                                                                 ckv_fp4.data() + static_cast<size_t>(r) * fp4_rb) == 0,
                        "mla_fp4 pack failed");
                require(maya::kv::mla_fp4_unfold_combined_row_host(
                            D, RD, ckv_fp4.data() + static_cast<size_t>(r) * fp4_rb,
                            ckv_fp4_unfold.data() + static_cast<size_t>(r) * D) == 0,
                        "mla_fp4 unfold failed");
            }

            const std::vector<float> poison_buf(q.size(), std::numeric_limits<float>::quiet_NaN());
            void *d_q    = ops->alloc(0, q.size() * sizeof(float), q4_mem::device);
            void *d_win  = ops->alloc(0, win_ext.size() * sizeof(float), q4_mem::device);
            void *d_snk  = ops->alloc(0, sinks.size() * sizeof(float), q4_mem::device);
            void *d_topk = ops->alloc(0, topk.size() * sizeof(int32_t), q4_mem::device);
            void *d_out  = ops->alloc(0, q.size() * sizeof(float), q4_mem::device);
            ops->copy(launch, d_q, q.data(), q.size() * sizeof(float));
            ops->copy(launch, d_win, win_ext.data(), win_ext.size() * sizeof(float));
            ops->copy(launch, d_snk, sinks.data(), sinks.size() * sizeof(float));
            ops->copy(launch, d_topk, topk.data(), topk.size() * sizeof(int32_t));

            auto compute_ref = [&](const std::vector<float> &ref_kv, int32_t sel_packed, int32_t kv_cap_eff,
                                   bool use_sinks) {
                std::vector<float> out_ref(static_cast<size_t>(T) * H * D, 0.0f);
                for (int32_t t = 0; t < T; ++t) {
                    const int32_t first = std::max(WIN - POS0, t + 1);
                    const int32_t n_win = WIN + t - first + 1;
                    const int32_t clen  = (POS0 + t + 1) / RATIO;
                    const int32_t n_sel = std::min(TOPK, clen);
                    for (int32_t h = 0; h < H; ++h) {
                        const float *qr = q.data() + (static_cast<size_t>(t) * H + h) * D;
                        double mx = use_sinks ? static_cast<double>(sinks[h]) : -std::numeric_limits<double>::infinity();
                        std::vector<double> scs;
                        std::vector<const float *> rows;
                        for (int32_t j = 0; j < n_win + n_sel; ++j) {
                            const float *kr = nullptr;
                            if (j < n_win) {
                                kr = win_ext.data() + static_cast<size_t>(first + j) * D;
                            } else {
                                const int32_t sel_slot = j - n_win;
                                const int32_t idx = topk[static_cast<size_t>(t) * TOPK + sel_slot];
                                const int64_t row_i = (sel_packed != 0)
                                                          ? (static_cast<int64_t>(t) * TOPK + sel_slot)
                                                          : static_cast<int64_t>(idx);
                                if (idx < 0 || idx >= clen || row_i < 0 || row_i >= kv_cap_eff) continue;
                                kr = ref_kv.data() + static_cast<size_t>(idx) * D;
                            }
                            double dot = 0.0;
                            for (int32_t d = 0; d < D; ++d) dot += static_cast<double>(qr[d]) * kr[d];
                            const double sc = dot * scale;
                            if (sc > mx) mx = sc;
                            scs.push_back(sc);
                            rows.push_back(kr);
                        }
                        double lsum = use_sinks ? std::exp(static_cast<double>(sinks[h]) - mx) : 0.0;
                        std::vector<double> acc(D, 0.0);
                        for (size_t j = 0; j < rows.size(); ++j) {
                            const double p = std::exp(scs[j] - mx);
                            lsum += p;
                            for (int32_t d = 0; d < D; ++d) acc[d] += p * rows[j][d];
                        }
                        float *dst = out_ref.data() + (static_cast<size_t>(t) * H + h) * D;
                        const double inv_l = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
                        for (int32_t d = 0; d < D; ++d) dst[d] = static_cast<float>(acc[d] * inv_l);
                    }
                }
                return out_ref;
            };

            for (int32_t fmt : {0, 1, 3, 4}) {
                if (g.H != 64 && fmt != 0 && fmt != 4) continue;
                const std::vector<float> &ref_kv =
                    (fmt == 4) ? ckv_fp4_unfold : ((fmt == 3) ? ckv_q8_unfold : ckv_f32);

                for (int32_t sel_packed : {0, 1}) {
                    if (sel_packed == 1 && fmt != 4) continue;
                    const int32_t kv_cap_eff =
                        (sel_packed != 0) ? (g.test_packed_cap_bound ? (TOPK + 7) : (T * TOPK)) : KVCAP;
                    const bool use_sinks = !g.absent_sinks;
                    const std::vector<float> out_ref = compute_ref(ref_kv, sel_packed, kv_cap_eff, use_sinks);
                    size_t kv_bytes = 0;
                    std::vector<uint8_t> packed_fp4;
                    const void *src_kv = nullptr;
                    if (fmt == 0) { src_kv = ckv_f32.data(); kv_bytes = ckv_f32.size() * sizeof(float); }
                    else if (fmt == 1) { src_kv = ckv_f16.data(); kv_bytes = ckv_f16.size() * sizeof(uint16_t); }
                    else if (fmt == 3) { src_kv = ckv_q8.data(); kv_bytes = ckv_q8.size(); }
                    else if (sel_packed == 0) { src_kv = ckv_fp4.data(); kv_bytes = ckv_fp4.size(); }
                    else {
                        packed_fp4.assign(static_cast<size_t>(kv_cap_eff) * fp4_rb, 0u);
                        for (int32_t t = 0; t < T; ++t) {
                            const int32_t clen = (POS0 + t + 1) / RATIO;
                            const int32_t n_sel = std::min(TOPK, clen);
                            for (int32_t s = 0; s < n_sel; ++s) {
                                const int32_t row_i = t * TOPK + s;
                                const int32_t idx   = topk[static_cast<size_t>(row_i)];
                                if (idx >= 0 && idx < clen && row_i < kv_cap_eff) {
                                    std::memcpy(packed_fp4.data() + static_cast<size_t>(row_i) * fp4_rb,
                                                ckv_fp4.data() + static_cast<size_t>(idx) * fp4_rb, fp4_rb);
                                }
                            }
                        }
                        src_kv = packed_fp4.data();
                        kv_bytes = packed_fp4.size();
                    }
                    void *d_kv = ops->alloc(0, kv_bytes, q4_mem::device);
                    ops->copy(launch, d_kv, src_kv, kv_bytes);

                    for (int32_t mode : {0, 1}) {
                        // P1-5: Poison attention output with NaN BEFORE EVERY launch (mode 0 AND mode 1),
                        // and record the ACTUAL dispatched backend per case from q4g_ds4_ext!
                        ops->copy(launch, d_out, poison_buf.data(), poison_buf.size() * sizeof(float));
                        const auto dc_before = q4g_ds4_get_dispatch_counts();
                        q4a_ds4 sa{};
                        sa.op = q4_ds4_sparse_attn; sa.mode = mode; sa.T = T; sa.H = H; sa.D = D; sa.rd = RD;
                        sa.win = WIN; sa.pos0 = POS0; sa.ratio = RATIO; sa.top_k = TOPK; sa.topk_stride = TOPK;
                        sa.kv_cap = kv_cap_eff; sa.kv_fmt = fmt; sa.sel_packed = sel_packed; sa.attn_scale = scale;
                        sa.x = static_cast<const float *>(d_q); sa.x2 = static_cast<const float *>(d_win);
                        sa.x3 = static_cast<const float *>(d_kv);
                        sa.w  = use_sinks ? static_cast<const float *>(d_snk) : nullptr;
                        sa.sel_in = static_cast<const int32_t *>(d_topk); sa.out = static_cast<float *>(d_out);
                        ops->ds4_ext(launch, sa);
                        ops->sync(launch);
                        const auto dc_after = q4g_ds4_get_dispatch_counts();
                        const uint64_t d_tc     = dc_after.sparse_attn_tc - dc_before.sparse_attn_tc;
                        const uint64_t d_scalar = dc_after.sparse_attn_scalar - dc_before.sparse_attn_scalar;
                        require((d_tc + d_scalar) == 1u,
                                "P1-5: sparse_attn must dispatch exactly one declared backend");
                        if (mode == 0) {
                            require(d_scalar == 1u && d_tc == 0u,
                                    "P1-5: mode=0 must explicitly dispatch scalar sparse_attn backend");
                        } else if (is_cuda_tc && (T >= 4 || H >= 16)) {
                            require(d_tc == 1u && d_scalar == 0u,
                                    "P1-5: mode=1 eligible D=576 case on CUDA sm>=70 must dispatch TC backend");
                            proved_tc_backend_distinct = true;
                        } else if (d_tc == 1u) {
                            proved_tc_backend_distinct = true;
                        }

                        std::vector<float> out_gpu(out_ref.size(), 0.0f);
                        ops->copy(launch, out_gpu.data(), d_out, out_gpu.size() * sizeof(float));
                        ops->sync(launch);

                        float max_all = 0.0f, max_tail = 0.0f;
                        for (size_t i = 0; i < out_ref.size(); ++i) {
                            require(std::isfinite(out_gpu[i]),
                                    "D=576 sparse_attn left poisoned NaN at idx=" + std::to_string(i));
                            const float diff = std::fabs(out_ref[i] - out_gpu[i]);
                            max_all = std::max(max_all, diff);
                            if ((i % static_cast<size_t>(D)) >= 512u) max_tail = std::max(max_tail, diff);
                        }
                        const double cos = cosine_sim(out_ref.data(), out_gpu.data(), out_ref.size());
                        require(std::isfinite(cos) && cos > 0.9999 && max_all < 6e-3f && max_tail < 6e-3f,
                                "D=576 sparse_attn mismatch T=" + std::to_string(T) + " H=" + std::to_string(H) +
                                    " fmt=" + std::to_string(fmt) + " mode=" + std::to_string(mode) +
                                    " sp=" + std::to_string(sel_packed) + " cos=" + std::to_string(cos) +
                                    " max_tail=" + std::to_string(max_tail));
                        if (fmt == 0 && mode == 0 && g.H == 64 && g.T == 8) {
                            require(max_all < 1e-4f, "FP32 mode=0 must match FP64 ref tightly");
                        }
                    }
                    ops->release(0, d_kv, q4_mem::device);
                }
            }
            ops->release(0, d_q, q4_mem::device);
            ops->release(0, d_win, q4_mem::device);
            ops->release(0, d_snk, q4_mem::device);
            ops->release(0, d_topk, q4_mem::device);
            ops->release(0, d_out, q4_mem::device);
        }
        if (is_cuda_tc) {
            require(proved_tc_backend_distinct,
                    "P1-5: failed to prove mode=1 dispatched distinct WMMA FP16 TC path vs mode=0 FP32 path");
        }
    }

    // 6b. __dp4a idx_i8 (mode=2) vs exact idx_i8 (mode=0) + independent quantised CPU scoring reference!
    {
        const int32_t T = 1, IH = 32, ID = 128, NK = 16384;
        const size_t i8_rb = maya::kv::idx_i8_row_bytes(ID);
        std::vector<float> iq(static_cast<size_t>(IH) * ID), iw(IH);
        std::vector<uint8_t> ik_i8(static_cast<size_t>(NK) * i8_rb);
        std::vector<float> tmp_k(ID);
        for (float &v : iq) v = rng.uniform(-1.0f, 1.0f);
        for (float &v : iw) v = rng.uniform(0.1f, 0.5f);
        for (int32_t k = 0; k < NK; ++k) {
            for (int32_t d = 0; d < ID; ++d) tmp_k[d] = rng.uniform(-1.0f, 1.0f);
            maya::kv::idx_i8_encode_row_host(ID, tmp_k.data(), ik_i8.data() + static_cast<size_t>(k) * i8_rb);
        }

        // Independent CPU quantised scoring reference (matches symmetric int8 Q + int8 K __dp4a) AND exact FP32-Q ref.
        std::vector<int8_t> h_qi8(static_cast<size_t>(IH) * ID, 0);
        std::vector<float>  h_qs(static_cast<size_t>(IH), 0.0f);
        for (int32_t h = 0; h < IH; ++h) {
            float amax = 0.0f;
            for (int32_t d = 0; d < ID; ++d) amax = std::max(amax, std::fabs(iq[static_cast<size_t>(h) * ID + d]));
            const float qs  = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            h_qs[h] = qs;
            for (int32_t d = 0; d < ID; ++d) {
                const int qi = static_cast<int>(std::lrintf(iq[static_cast<size_t>(h) * ID + d] * inv));
                h_qi8[static_cast<size_t>(h) * ID + d] = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
            }
        }
        std::vector<float> ref_q_dp4a(NK, 0.0f), ref_f32_q(NK, 0.0f);
        for (int32_t k = 0; k < NK; ++k) {
            const uint8_t *row = ik_i8.data() + static_cast<size_t>(k) * i8_rb;
            std::vector<float> kd(ID);
            maya::kv::idx_i8_decode_row_host(ID, row, kd.data());
            uint16_t sf16 = static_cast<uint16_t>(row[ID]) | (static_cast<uint16_t>(row[ID + 1]) << 8);
            // Decode FP16 scale independently via std::ldexp.
            const int sgn = (sf16 >> 15) & 1;
            const int exp = (sf16 >> 10) & 31;
            const int man = sf16 & 1023;
            float ks = 0.0f;
            if (exp == 0) ks = std::ldexp(static_cast<float>(man), -24);
            else if (exp < 31) ks = std::ldexp(static_cast<float>(1024 + man), exp - 25);
            if (sgn) ks = -ks;

            double tot_dp4a = 0.0, tot_f32 = 0.0;
            for (int32_t h = 0; h < IH; ++h) {
                int32_t iacc = 0;
                double  facc = 0.0;
                for (int32_t d = 0; d < ID; ++d) {
                    iacc += static_cast<int32_t>(h_qi8[static_cast<size_t>(h) * ID + d]) *
                            static_cast<int32_t>(static_cast<int8_t>(row[d]));
                    facc += static_cast<double>(iq[static_cast<size_t>(h) * ID + d]) * static_cast<double>(kd[d]);
                }
                const double d_dp4a = static_cast<double>(iacc) * static_cast<double>(h_qs[h] * ks);
                if (d_dp4a > 0.0) tot_dp4a += d_dp4a * static_cast<double>(iw[h]);
                if (facc > 0.0) tot_f32 += facc * static_cast<double>(iw[h]);
            }
            ref_q_dp4a[k] = static_cast<float>(tot_dp4a);
            ref_f32_q[k]  = static_cast<float>(tot_f32);
        }

        void *d_iq = ops->alloc(0, iq.size() * sizeof(float), q4_mem::device);
        void *d_iw = ops->alloc(0, iw.size() * sizeof(float), q4_mem::device);
        void *d_ik = ops->alloc(0, ik_i8.size(), q4_mem::device);
        void *d_s0 = ops->alloc(0, static_cast<size_t>(NK) * sizeof(float), q4_mem::device);
        void *d_s2 = ops->alloc(0, static_cast<size_t>(NK) * sizeof(float), q4_mem::device);
        ops->copy(launch, d_iq, iq.data(), iq.size() * sizeof(float));
        ops->copy(launch, d_iw, iw.data(), iw.size() * sizeof(float));
        ops->copy(launch, d_ik, ik_i8.data(), ik_i8.size());

        q4a_ds4 isc{};
        isc.op = q4_ds4_index_score; isc.T = T; isc.IH = IH; isc.ID = ID; isc.n_keys = NK;
        isc.pos0 = NK - 1; isc.ratio = 1; isc.score_stride = NK; isc.kv_cap = NK; isc.kv_fmt = 3;
        isc.x = static_cast<const float *>(d_iq); isc.x2 = static_cast<const float *>(d_iw);
        isc.x3 = static_cast<const float *>(d_ik);
        const auto dc_ix0 = q4g_ds4_get_dispatch_counts();
        isc.mode = 0; isc.scores = static_cast<float *>(d_s0); ops->ds4_ext(launch, isc);
        const auto dc_ix1 = q4g_ds4_get_dispatch_counts();
        isc.mode = 2; isc.scores = static_cast<float *>(d_s2); ops->ds4_ext(launch, isc);
        const auto dc_ix2 = q4g_ds4_get_dispatch_counts();
        ops->sync(launch);
        if (is_gpu_hw) {
            require((dc_ix1.index_score_fast_f32 - dc_ix0.index_score_fast_f32) == 1u &&
                        (dc_ix1.index_score_fast_dp4a - dc_ix0.index_score_fast_dp4a) == 0u,
                    "P1-5: index_score mode=0 must explicitly dispatch fast_f32 backend");
            require((dc_ix2.index_score_fast_dp4a - dc_ix1.index_score_fast_dp4a) == 1u &&
                        (dc_ix2.index_score_fast_f32 - dc_ix1.index_score_fast_f32) == 0u,
                    "P1-5: index_score mode=2 must explicitly dispatch fast_dp4a backend");
        } else {
            require((dc_ix1.index_score_generic - dc_ix0.index_score_generic) == 1u &&
                        (dc_ix2.index_score_generic - dc_ix1.index_score_generic) == 1u,
                    "P1-5: non-CUDA/HIP backend must dispatch declared generic index_score fallback");
        }

        std::vector<float> s0(NK), s2(NK);
        ops->copy(launch, s0.data(), d_s0, s0.size() * sizeof(float));
        ops->copy(launch, s2.data(), d_s2, s2.size() * sizeof(float));
        ops->sync(launch);
        const double cos_dp4a     = cosine_sim(s0.data(), s2.data(), s0.size());
        const double cos_qref     = cosine_sim(ref_q_dp4a.data(), s2.data(), s2.size());
        const double cos_f32ref   = cosine_sim(ref_f32_q.data(), s0.data(), s0.size());
        float max_qref = 0.0f;
        for (int32_t k = 0; k < NK; ++k) {
            max_qref = std::max(max_qref, std::fabs(ref_q_dp4a[k] - s2[k]));
        }
        require(std::isfinite(cos_dp4a) && std::isfinite(cos_qref) && std::isfinite(cos_f32ref) &&
                    cos_dp4a > 0.9999 && cos_qref > 0.999999 && cos_f32ref > 0.999999 && max_qref < 5e-4f,
                "P1-5: dp4a idx_i8 parity vs independent quantised ref failed cos_qref=" + std::to_string(cos_qref) +
                    " max_qref=" + std::to_string(max_qref));

        // 6c. Radix cand_blocks (cand_topk=2048 on 468K keys = 58,500 blocks) bit-exact vs CPU ref
        //     with disjoint block ranges so strictly-above count is EXACTLY 2030 (2014 + 16),
        //     leaving EXACTLY 18 of 40 tied cutoff blocks (7.25f, lowest IDs) entering ranks [2030..2047]!
        const int32_t N468 = 468000, CBLK = 8, CTOPK = 2048;
        const int32_t NBLK = (N468 + CBLK - 1) / CBLK;
        std::vector<float> sc468(N468);
        for (int32_t i = 0; i < N468; ++i) {
            sc468[i] = (i % 17 == 0) ? 1.5f : rng.uniform(-2.0f, 4.0f);
        }
        // Strictly above cutoff: 2014 blocks in disjoint range [2000 .. 42260] + 16 blocks in [57500 .. 58250] = 2030!
        for (int32_t b = 0; b < 2014; ++b) {
            const int32_t blk_id = 2000 + b * 20;
            sc468[blk_id * CBLK + (b % CBLK)] = 10.0f + static_cast<float>(b % 100) * 0.05f;
        }
        for (int32_t p = 0; p < 16; ++p) {
            const int32_t blk_id = 57500 + p * 50;
            sc468[blk_id * CBLK] = 25.0f + static_cast<float>(p);
        }
        // Exact tied cutoff: 40 blocks in guaranteed-disjoint range [43000 .. 54700] all sharing EXACT max 7.25f!
        for (int32_t t_i = 0; t_i < 40; ++t_i) {
            const int32_t blk_id = 43000 + t_i * 300;
            for (int32_t off = 0; off < CBLK; ++off) sc468[blk_id * CBLK + off] = 7.25f;
        }

        std::vector<std::pair<float, int32_t>> bmax(NBLK);
        for (int32_t b = 0; b < NBLK; ++b) {
            float m = -1e38f;
            const int32_t e = std::min(N468, (b + 1) * CBLK);
            for (int32_t i = b * CBLK; i < e; ++i) m = std::max(m, sc468[i]);
            bmax[b] = {m, b};
        }
        std::partial_sort(bmax.begin(), bmax.begin() + CTOPK, bmax.end(), [](const auto &a, const auto &b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        int32_t n_above = 0, n_tied_in = 0;
        for (int32_t r = 0; r < CTOPK; ++r) {
            if (bmax[r].first > 7.25f) ++n_above;
            else if (bmax[r].first == 7.25f) ++n_tied_in;
        }
        require(n_above == 2030 && n_tied_in == 18,
                "P1-5: tie-band setup must have exactly 2030 strictly-above and 18 of 40 tied blocks entering (got " +
                    std::to_string(n_above) + "/" + std::to_string(n_tied_in) + ")");

        void *d_sc468 = ops->alloc(0, sc468.size() * sizeof(float), q4_mem::device);
        void *d_bm    = ops->alloc(0, static_cast<size_t>(NBLK) * sizeof(float), q4_mem::device);
        void *d_cand  = ops->alloc(0, static_cast<size_t>(CTOPK) * sizeof(int32_t), q4_mem::device);
        ops->copy(launch, d_sc468, sc468.data(), sc468.size() * sizeof(float));

        q4a_ds4 cb{};
        cb.op = q4_ds4_cand_blocks; cb.T = 1; cb.pos0 = N468 - 1; cb.ratio = 1;
        cb.cand_blk = CBLK; cb.cand_topk = CTOPK; cb.score_stride = N468; cb.cand_stride = CTOPK;
        cb.x = static_cast<const float *>(d_sc468); cb.out = static_cast<float *>(d_bm);
        cb.sel_out = static_cast<int32_t *>(d_cand);

        // Verify explicit radix backend dispatch AND verify ALL 2048 ordered IDs on EVERY single repetition!
        const std::vector<int32_t> cand_poison(CTOPK, -1);
        std::vector<int32_t> gpu_cand(CTOPK);
        double cb_tot_us = 0.0;
        for (int it = 0; it < 20; ++it) {
            ops->copy(launch, d_cand, cand_poison.data(), cand_poison.size() * sizeof(int32_t));
            const auto dc_cb0 = q4g_ds4_get_dispatch_counts();
            const auto t0 = std::chrono::steady_clock::now();
            ops->ds4_ext(launch, cb);
            ops->sync(launch);
            cb_tot_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            const auto dc_cb1 = q4g_ds4_get_dispatch_counts();
            if (is_gpu_hw) {
                require((dc_cb1.cand_blocks_radix - dc_cb0.cand_blocks_radix) == 1u,
                        "P1-5: cand_blocks must explicitly dispatch radix backend on repetition " + std::to_string(it));
            } else {
                require((dc_cb1.cand_blocks_generic - dc_cb0.cand_blocks_generic) == 1u,
                        "P1-5: cand_blocks must dispatch declared generic fallback on repetition " +
                            std::to_string(it));
            }
            ops->copy(launch, gpu_cand.data(), d_cand, gpu_cand.size() * sizeof(int32_t));
            ops->sync(launch);
            for (int32_t r = 0; r < CTOPK; ++r) {
                require(gpu_cand[r] == bmax[r].second,
                        "P1-5: Radix cand_blocks mismatch on rep=" + std::to_string(it) +
                            " rank=" + std::to_string(r) + " got=" + std::to_string(gpu_cand[r]) +
                            " exp=" + std::to_string(bmax[r].second));
            }
        }
        const double cb_us = cb_tot_us / 20.0;

        ops->release(0, d_iq, q4_mem::device);
        ops->release(0, d_iw, q4_mem::device);
        ops->release(0, d_ik, q4_mem::device);
        ops->release(0, d_s0, q4_mem::device);
        ops->release(0, d_s2, q4_mem::device);
        ops->release(0, d_sc468, q4_mem::device);
        ops->release(0, d_bm, q4_mem::device);
        ops->release(0, d_cand, q4_mem::device);

        std::cout << "[PASS] Test 6: D=576 sparse-MLA TC (F32/F16/Q8/MLA_FP4, tail dims 512..575 verified) + "
                     "dp4a idx_i8 (cos=" << cos_dp4a << ") + radix cand_blocks 2048/2048 BIT-EXACT on 468K ("
                  << cb_us << " us)\n";
    }
}

// ---- Synthetic DS4 GGUF Builder (for Tasks 4, 5, 6, 7 live E2E tests) -----

struct Ds4GgufWriter {
    struct Entry {
        std::string key;
        uint32_t    type = 0;
        std::vector<uint8_t> val;
    };
    struct Tensor {
        std::string name;
        std::vector<int64_t> ne;
        uint32_t type = q4::T_F32;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry>  kvs;
    std::vector<Tensor> tensors;

    static void push_u32(std::vector<uint8_t> &b, uint32_t v) {
        for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
    }
    static void push_u64(std::vector<uint8_t> &b, uint64_t v) {
        for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
    }
    static void push_str(std::vector<uint8_t> &b, const std::string &s) {
        push_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void str(const std::string &k, const std::string &v) {
        Entry e{k, static_cast<uint32_t>(q4::gv::str), {}};
        push_str(e.val, v);
        kvs.push_back(std::move(e));
    }
    void u32(const std::string &k, uint32_t v) {
        Entry e{k, static_cast<uint32_t>(q4::gv::u32), {}};
        push_u32(e.val, v);
        kvs.push_back(std::move(e));
    }
    void f32(const std::string &k, float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        Entry e{k, static_cast<uint32_t>(q4::gv::f32), {}};
        push_u32(e.val, u);
        kvs.push_back(std::move(e));
    }
    void u32_arr(const std::string &k, const std::vector<uint32_t> &vs) {
        Entry e{k, static_cast<uint32_t>(q4::gv::arr), {}};
        push_u32(e.val, static_cast<uint32_t>(q4::gv::u32));
        push_u64(e.val, vs.size());
        for (uint32_t v : vs) push_u32(e.val, v);
        kvs.push_back(std::move(e));
    }
    void bool_arr(const std::string &k, const std::vector<uint8_t> &vs) {
        Entry e{k, static_cast<uint32_t>(q4::gv::arr), {}};
        push_u32(e.val, static_cast<uint32_t>(q4::gv::boolean));
        push_u64(e.val, vs.size());
        for (uint8_t v : vs) e.val.push_back(v ? 1u : 0u);
        kvs.push_back(std::move(e));
    }
    void add_f32(const std::string &name, const std::vector<int64_t> &ne, xorshift32 &rng, bool is_norm = false) {
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        Tensor t{name, ne, q4::T_F32, std::vector<uint8_t>(static_cast<size_t>(n) * 4u)};
        const float sc = is_norm ? 0.05f : (0.25f / std::sqrt(static_cast<float>(ne[0])));
        for (int64_t i = 0; i < n; ++i) {
            const float v = is_norm ? (1.0f + rng.uniform(-sc, sc)) : rng.uniform(-sc, sc);
            std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &v, 4u);
        }
        tensors.push_back(std::move(t));
    }
    void write(const fs::path &path) const {
        std::vector<uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        push_u32(out, 3u);
        push_u64(out, tensors.size());
        push_u64(out, kvs.size());
        for (const auto &kv : kvs) {
            push_str(out, kv.key);
            push_u32(out, kv.type);
            out.insert(out.end(), kv.val.begin(), kv.val.end());
        }
        uint64_t off = 0u;
        for (const auto &t : tensors) {
            push_str(out, t.name);
            push_u32(out, static_cast<uint32_t>(t.ne.size()));
            for (int64_t d : t.ne) push_u64(out, static_cast<uint64_t>(d));
            push_u32(out, t.type);
            push_u64(out, off);
            off += (t.bytes.size() + 31u) & ~uint64_t(31u);
        }
        while ((out.size() & 31u) != 0u) out.push_back(0u);
        for (const auto &t : tensors) {
            out.insert(out.end(), t.bytes.begin(), t.bytes.end());
            while ((out.size() & 31u) != 0u) out.push_back(0u);
        }
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        require(os.good(), "failed to open GGUF: " + path.string());
        os.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
        require(os.good(), "failed to write GGUF: " + path.string());
    }
};

void build_synthetic_ds4_gguf_file(const fs::path &path, uint32_t KVR = 128u, uint32_t ROT = 64u,
                                   uint32_t H = 8u, uint32_t FF = 128u,
                                   uint32_t out_lora_rank = 0u, uint32_t out_group_count = 1u,
                                   const std::vector<float> &exp_bias_override = {},
                                   uint32_t compress_ratio = 1u) {
    xorshift32 rng{0x23341229u};
    const uint32_t NL = 4u, E = 64u, QR = 64u, IH = 4u, ID = 64u, NE = 4u, NEU = 2u, HC = 4u, V = 64u;
    Ds4GgufWriter w;
    w.str("general.architecture", "deepseek41");
    w.str("maya.meta_prefix", "deepseek41");
    w.u32("deepseek41.block_count", NL);
    w.u32("deepseek41.embedding_length", E);
    w.u32("deepseek41.attention.head_count", H);
    w.u32("deepseek41.attention.head_count_kv", 1u);
    w.u32("deepseek41.attention.key_length", KVR);
    w.u32("deepseek41.attention.q_lora_rank", QR);
    w.u32("deepseek41.attention.qk_head_dim", KVR);
    w.u32("deepseek41.attention.output_lora_rank", out_lora_rank);
    w.u32("deepseek41.attention.output_group_count", out_group_count);
    w.u32("deepseek41.attention.sliding_window", 8u);
    w.u32("deepseek41.attention.indexer.head_count", IH);
    w.u32("deepseek41.attention.indexer.key_length", ID);
    w.u32("deepseek41.attention.indexer.top_k", 8u);
    w.u32("deepseek41.attention.indexer.candidate_block_size", 4u);
    w.u32("deepseek41.attention.indexer.candidate_source_layer", 1u);
    w.u32_arr("deepseek41.attention.kv_source_layers", {1u, 3u});
    w.u32_arr("deepseek41.attention.indexer.source_layers", {1u, 3u});
    if (compress_ratio > 1u) {
        w.u32_arr("deepseek41.attention.compress_ratios", {0u, compress_ratio, compress_ratio, compress_ratio});
    }
    w.u32("deepseek41.rope.dimension_count", ROT);
    w.f32("deepseek41.rope.freq_base", 10000.0f);
    w.f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    w.u32("deepseek41.expert_count", NE);
    w.u32("deepseek41.expert_used_count", NEU);
    w.u32("deepseek41.expert_feed_forward_length", FF);
    w.f32("deepseek41.expert_weights_scale", 1.5f);
    w.u32("deepseek41.hyper_connection.count", HC);
    w.u32("deepseek41.hyper_connection.sinkhorn_iterations", 10u);
    w.u32("deepseek41.vocab_size", V);
    w.bool_arr("maya.layer_is_recurrent", std::vector<uint8_t>(NL, 0u));
    w.bool_arr("maya.layer_is_side", std::vector<uint8_t>(NL, 0u));

    const int64_t HC_OUT = static_cast<int64_t>(HC * HC + 2u * HC);
    w.add_f32("token_embd.weight", {E, V}, rng);
    w.add_f32("output_norm.weight", {E}, rng, true);
    w.add_f32("output.weight", {E, V}, rng);
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        w.add_f32(p + "attn_norm.weight", {E}, rng, true);
        w.add_f32(p + "ffn_norm.weight", {E}, rng, true);
        w.add_f32(p + "hc_attn_fn.weight", {static_cast<int64_t>(HC) * E, HC_OUT}, rng);
        w.add_f32(p + "hc_attn_base.weight", {HC_OUT}, rng);
        w.add_f32(p + "hc_attn_scale.weight", {3}, rng);
        w.add_f32(p + "hc_ffn_fn.weight", {static_cast<int64_t>(HC) * E, HC_OUT}, rng);
        w.add_f32(p + "hc_ffn_base.weight", {HC_OUT}, rng);
        w.add_f32(p + "hc_ffn_scale.weight", {3}, rng);
        w.add_f32(p + "attn_q_a.weight", {E, QR}, rng);
        w.add_f32(p + "attn_q_a_norm.weight", {QR}, rng, true);
        w.add_f32(p + "attn_q_b.weight", {QR, static_cast<int64_t>(H) * KVR}, rng);
        w.add_f32(p + "attn_kv.weight", {E, KVR}, rng);
        w.add_f32(p + "attn_kv_a_norm.weight", {KVR}, rng, true);
        w.add_f32(p + "attn_sinks.weight", {H}, rng);
        if (out_lora_rank > 0u) {
            const uint32_t per = (H / std::max<uint32_t>(1u, out_group_count)) * KVR;
            w.add_f32(p + "attn_output_a.weight", {static_cast<int64_t>(per), static_cast<int64_t>(out_group_count * out_lora_rank)}, rng);
            w.add_f32(p + "attn_output_b.weight", {static_cast<int64_t>(out_group_count * out_lora_rank), E}, rng);
        } else {
            w.add_f32(p + "attn_output.weight", {static_cast<int64_t>(H) * KVR, E}, rng);
        }
        if (il == 1u || il == 3u) {
            w.add_f32(p + "attn_compressor_norm.weight", {KVR}, rng, true);
            w.add_f32(p + "attn_compressor_gate.weight", {E, KVR}, rng);
            w.add_f32(p + "attn_compressor_kv.weight", {E, KVR}, rng);
            w.add_f32(p + "indexer.k_norm.weight", {ID}, rng, true);
            w.add_f32(p + "indexer.proj.weight", {E, IH}, rng);
            w.add_f32(p + "indexer.attn_k.weight", {KVR, ID}, rng);
            w.add_f32(p + "indexer.attn_q_b.weight", {QR, static_cast<int64_t>(IH) * ID}, rng);
        }
        w.add_f32(p + "ffn_gate_inp.weight", {E, NE}, rng);
        if (exp_bias_override.size() == NE) {
            Ds4GgufWriter::Tensor bt{p + "exp_probs_b.bias", {NE}, q4::T_F32,
                                     std::vector<uint8_t>(static_cast<size_t>(NE) * 4u)};
            std::memcpy(bt.bytes.data(), exp_bias_override.data(), bt.bytes.size());
            w.tensors.push_back(std::move(bt));
        } else {
            w.add_f32(p + "exp_probs_b.bias", {NE}, rng);
        }
        w.add_f32(p + "ffn_gate_exps.weight", {E, FF, NE}, rng);
        w.add_f32(p + "ffn_up_exps.weight", {E, FF, NE}, rng);
        w.add_f32(p + "ffn_down_exps.weight", {FF, E, NE}, rng);
        w.add_f32(p + "ffn_gate_shexp.weight", {E, FF}, rng);
        w.add_f32(p + "ffn_up_shexp.weight", {E, FF}, rng);
        w.add_f32(p + "ffn_down_shexp.weight", {FF, E}, rng);
    }
    w.write(path);
}

// ---- Test 7 (Tasks 4 & 5): T>1 mla_fp4_pager + >=64K Auto-Select ----------

void test_mla_fp4_pager_t_gt_1_and_auto_64k(const maya_backend_ops_v1 *ops_tbl, int n_dev) {
    const fs::path gguf_path = fs::temp_directory_path() / "maya_n2_ds4_gguf_test.gguf";
    const fs::path bad_gguf  = fs::temp_directory_path() / "maya_n2_ds4_bad_mla_fp4.gguf";
    const fs::path cold_dir  = fs::temp_directory_path() / "maya_n2_mla_fp4_cold";
    std::error_code ec;
    fs::remove(gguf_path, ec);
    fs::remove(bad_gguf, ec);
    fs::remove_all(cold_dir, ec);
    fs::create_directories(cold_dir);
    build_synthetic_ds4_gguf_file(gguf_path, /*KVR=*/576u, /*ROT=*/64u, /*H=*/8u, /*FF=*/128u);
    build_synthetic_ds4_gguf_file(bad_gguf, /*KVR=*/80u, /*ROT=*/24u, /*H=*/8u, /*FF=*/128u);  // (80-24)=56 not %16

    struct Ds4Bundle {
        std::shared_ptr<maya::loader::gguf_source> src;
        std::unique_ptr<maya::loader::model_files_storage> mfiles;
        std::shared_ptr<maya_arch>                 inst;
        std::unique_ptr<maya::loader::role_binder> binder;
        std::unique_ptr<q4_dev_ops>                ops;
        std::unique_ptr<maya::e2e::gpu_model>      gm;
        ~Ds4Bundle() {
            gm.reset();
            ops.reset();
            binder.reset();
            inst.reset();
            mfiles.reset();
            src.reset();
        }
    };
    auto open_ds4 = [&](const fs::path &p, bool repeatable) -> std::unique_ptr<Ds4Bundle> {
        auto b = std::make_unique<Ds4Bundle>();
        b->src = maya::loader::gguf_source::open(p.string());
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size  = sizeof(view);
        view.format       = "gguf";
        view.architecture = b->src->architecture().c_str();
        const auto mod = reg.select(view);
        b->mfiles = maya::loader::make_model_files(*b->src);
        b->inst   = maya::loader::create(mod, nullptr, &b->mfiles->files);
        auto geom = maya::loader::read_geometry(*b->src);
        b->binder = std::make_unique<maya::loader::role_binder>(*b->src, b->mfiles->files.n_layer);
        require(b->binder->bind(mod, b->inst.get(), geom) == 0, "binder failed");
        q4::gpu_backend_options gopt{};
        gopt.devices    = {0};
        gopt.repeatable = repeatable;
        b->ops = q4::open_backend(ops_tbl, gopt);
        b->gm  = std::make_unique<maya::e2e::gpu_model>(mod, b->inst.get(), *b->src, *b->binder, 4u, geom, *b->ops, 0,
                                                        repeatable);
        return b;
    };

    // 7a. T > 1 mla_fp4_pager batched reload parity vs un-spilled MLA_FP4 reference!
    //     Read reload counts BEFORE T=1 decode (P1-7) to prove T=8 batched path itself reloaded!
    {
        const std::vector<uint32_t> chunk1 = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31};
        const std::vector<uint32_t> chunk2 = {2, 4, 6, 8, 10, 12, 14, 16};
        std::vector<float> ref_lg, cold_lg, ref_dec, cold_dec;
        uint64_t pages_spilled_t8 = 0, pages_reloaded_c1 = 0, pages_reloaded_t8 = 0, pages_reloaded_t1 = 0;

        {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);
            b->gm->set_indexer_quant(true);
            (void)b->gm->forward(chunk1.data(), static_cast<uint32_t>(chunk1.size()));
            ref_lg = b->gm->forward(chunk2.data(), static_cast<uint32_t>(chunk2.size()));
            const uint32_t t1 = argmax_vec(ref_lg);
            ref_dec = b->gm->forward(&t1, 1u);
        }
        {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);
            b->gm->set_indexer_quant(true);
            b->gm->set_kv_cold_spill_dir(cold_dir.string(), 1ull << 20);
            (void)b->gm->forward(chunk1.data(), static_cast<uint32_t>(chunk1.size()));
            // Sample reload baseline AFTER chunk1 so chunk2's T=8 reload delta is measured directly!
            const auto st_c1  = b->gm->stats();
            pages_reloaded_c1 = st_c1.mla_fp4_cold_pages_reloaded;
            cold_lg = b->gm->forward(chunk2.data(), static_cast<uint32_t>(chunk2.size()));
            // Read stats BEFORE 1-token decode to prove T=8 batched continuation actually reloaded cold pages!
            const auto st_t8  = b->gm->stats();
            pages_spilled_t8  = st_t8.mla_fp4_cold_pages_spilled;
            pages_reloaded_t8 = st_t8.mla_fp4_cold_pages_reloaded;
            const uint32_t t1 = argmax_vec(cold_lg);
            cold_dec = b->gm->forward(&t1, 1u);
            const auto st_t1  = b->gm->stats();
            pages_reloaded_t1 = st_t1.mla_fp4_cold_pages_reloaded;
        }
        const uint64_t reloaded_delta_t8 = pages_reloaded_t8 - pages_reloaded_c1;
        const double cos_t8 = cosine_sim(ref_lg.data(), cold_lg.data(), ref_lg.size());
        const double cos_t1 = cosine_sim(ref_dec.data(), cold_dec.data(), ref_dec.size());
        require(pages_spilled_t8 > 0u && reloaded_delta_t8 > 0u && pages_reloaded_t1 > pages_reloaded_t8,
                "mla_fp4_pager must spill & reload during chunk2 (T=8) BEFORE T=1 decode (spilled_t8=" +
                    std::to_string(pages_spilled_t8) + " reloaded_c1=" + std::to_string(pages_reloaded_c1) +
                    " reloaded_t8=" + std::to_string(pages_reloaded_t8) +
                    " reloaded_t1=" + std::to_string(pages_reloaded_t1) + ")");
        require(cos_t8 > 0.9999 && argmax_vec(ref_lg) == argmax_vec(cold_lg) &&
                    cos_t1 > 0.9999 && argmax_vec(ref_dec) == argmax_vec(cold_dec),
                "T>1 mla_fp4_pager parity mismatch cos_t8=" + std::to_string(cos_t8) +
                    " cos_t1=" + std::to_string(cos_t1));
        std::cout << "[PASS] Test 7a: T>1 mla_fp4_pager batched reload parity (spilled_t8=" << pages_spilled_t8
                  << ", reloaded_delta_t8=" << reloaded_delta_t8 << ", reloaded_t1=" << pages_reloaded_t1
                  << ", cos_t8=" << cos_t8 << ", cos_t1=" << cos_t1 << ")\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 7a leaked device memory");

    // 7a-cold (Additional P0): Disjoint equal-length A/B history replacement with active cold pager!
    //   Session A (4 tokens) vs Session B (4 tokens) - block 0 (rows 0..3) is spilled by B, then A replaces B
    //   via (1) full load_state, (2) copy_slot, and (3) shared-prefix slot resume, followed by BOTH 1-token
    //   and batched T=2 continuations! Cold pager MUST serve A's rows 0..3, NEVER B's stale cold block 0!
    {
        const std::vector<uint32_t> sess_a = {1u, 3u, 5u, 7u};
        const std::vector<uint32_t> sess_b = {40u, 42u, 44u, 46u};
        const std::vector<uint32_t> cont1  = {9u};
        const std::vector<uint32_t> cont2  = {9u, 11u};

        std::vector<uint8_t> snap_a;
        std::vector<float> ref_a_t1, ref_a_t2, ref_b_t1, ref_b_t2;
        {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);
            b->gm->set_indexer_quant(true);
            (void)b->gm->forward(sess_a.data(), 4u);
            b->gm->save_state(snap_a);
            ref_a_t1 = b->gm->forward(cont1.data(), 1u);
        }
        {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);
            b->gm->set_indexer_quant(true);
            (void)b->gm->forward(sess_a.data(), 4u);
            ref_a_t2 = b->gm->forward(cont2.data(), 2u);
        }
        {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);
            b->gm->set_indexer_quant(true);
            (void)b->gm->forward(sess_b.data(), 4u);
            ref_b_t1 = b->gm->forward(cont1.data(), 1u);
        }
        {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);
            b->gm->set_indexer_quant(true);
            (void)b->gm->forward(sess_b.data(), 4u);
            ref_b_t2 = b->gm->forward(cont2.data(), 2u);
        }
        // Confirm A and B continuations are genuinely distinct so stale cold block 0 from B would be detected!
        float ab_diff1 = 0.0f, ab_diff2 = 0.0f;
        for (size_t i = 0u; i < ref_a_t1.size(); ++i) {
            ab_diff1 = std::max(ab_diff1, std::fabs(ref_a_t1[i] - ref_b_t1[i]));
            ab_diff2 = std::max(ab_diff2, std::fabs(ref_a_t2[i] - ref_b_t2[i]));
        }
        require(ab_diff1 > 1e-3f && ab_diff2 > 1e-3f,
                "Additional P0 setup: disjoint A/B sessions must produce distinct continuation logits");

        auto verify_logits_match_a = [&](const std::vector<float> &got, const std::vector<float> &ref_a,
                                         const std::vector<float> &ref_b, const char *label) {
            const double cos_a = cosine_sim(ref_a.data(), got.data(), ref_a.size());
            float max_a = 0.0f, max_b = 0.0f;
            for (size_t i = 0u; i < ref_a.size(); ++i) {
                max_a = std::max(max_a, std::fabs(ref_a[i] - got[i]));
                max_b = std::max(max_b, std::fabs(ref_b[i] - got[i]));
            }
            require(cos_a > 0.9999 && max_a < 2e-3f && max_a < max_b * 0.25f &&
                        argmax_vec(got) == argmax_vec(ref_a),
                    std::string("Additional P0 cold-pager leak [") + label + "] cos_a=" + std::to_string(cos_a) +
                        " max_a=" + std::to_string(max_a) + " max_b=" + std::to_string(max_b));
        };

        // (1) Full restore (load_state): B spills block 0 -> load_state(A) -> T=1 and T=2 continuations.
        for (int cont_mode = 0; cont_mode < 2; ++cont_mode) {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);
            b->gm->set_indexer_quant(true);
            b->gm->set_kv_cold_spill_dir(cold_dir.string(), 1ull << 20);
            (void)b->gm->forward(sess_b.data(), 4u);
            require(b->gm->stats().mla_fp4_cold_pages_spilled > 0u,
                    "Additional P0(load_state): session B must spill block 0");
            b->gm->load_state(snap_a.data(), snap_a.size());
            const uint64_t rel_before = b->gm->stats().mla_fp4_cold_pages_reloaded;
            const auto got = (cont_mode == 0) ? b->gm->forward(cont1.data(), 1u)
                                              : b->gm->forward(cont2.data(), 2u);
            const uint64_t rel_delta = b->gm->stats().mla_fp4_cold_pages_reloaded - rel_before;
            require(rel_delta > 0u,
                    "P1-7(load_state): continuation must record positive cold-pager reload delta");
            verify_logits_match_a(got, cont_mode == 0 ? ref_a_t1 : ref_a_t2,
                                  cont_mode == 0 ? ref_b_t1 : ref_b_t2,
                                  cont_mode == 0 ? "load_state/T=1" : "load_state/T=2");
        }

        // (2) copy_slot: slot 0 has A, slot 1 has B (spilled block 0) -> copy_slot(0, 1) -> T=1 & T=2 on slot 1.
        for (int cont_mode = 0; cont_mode < 2; ++cont_mode) {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);
            b->gm->set_indexer_quant(true);
            b->gm->set_kv_cold_spill_dir(cold_dir.string(), 1ull << 20);
            (void)b->gm->forward(sess_a.data(), 4u);
            b->gm->select_slot(1u);
            (void)b->gm->forward(sess_b.data(), 4u);
            require(b->gm->stats().mla_fp4_cold_pages_spilled > 0u,
                    "Additional P0(copy_slot): slot 1 session B must spill block 0");
            b->gm->copy_slot(0u, 1u);
            const uint64_t rel_before = b->gm->stats().mla_fp4_cold_pages_reloaded;
            const auto got = (cont_mode == 0) ? b->gm->forward(cont1.data(), 1u)
                                              : b->gm->forward(cont2.data(), 2u);
            const uint64_t rel_delta = b->gm->stats().mla_fp4_cold_pages_reloaded - rel_before;
            require(rel_delta > 0u,
                    "P1-7(copy_slot): continuation must record positive cold-pager reload delta");
            verify_logits_match_a(got, cont_mode == 0 ? ref_a_t1 : ref_a_t2,
                                  cont_mode == 0 ? ref_b_t1 : ref_b_t2,
                                  cont_mode == 0 ? "copy_slot/T=1" : "copy_slot/T=2");
        }

        // (3) Shared-prefix slot resume: slot 0 = A (4 tok), slot 1 = B (4 tok, overwrites shared cold block 0),
        //     switch back to slot 0 -> T=1 & T=2 continuations must serve A, never B!
        for (int cont_mode = 0; cont_mode < 2; ++cont_mode) {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);
            b->gm->set_indexer_quant(true);
            b->gm->set_kv_cold_spill_dir(cold_dir.string(), 1ull << 20);
            b->gm->set_prefix_sharing(true, 4u);
            (void)b->gm->forward(sess_a.data(), 4u);
            b->gm->select_slot(1u);
            (void)b->gm->forward(sess_b.data(), 4u);
            require(b->gm->stats().mla_fp4_cold_pages_spilled > 0u,
                    "Additional P0(prefix): slot 1 session B must spill block 0");
            b->gm->select_slot(0u);
            const uint64_t rel_before = b->gm->stats().mla_fp4_cold_pages_reloaded;
            const auto got = (cont_mode == 0) ? b->gm->forward(cont1.data(), 1u)
                                              : b->gm->forward(cont2.data(), 2u);
            const uint64_t rel_delta = b->gm->stats().mla_fp4_cold_pages_reloaded - rel_before;
            require(rel_delta > 0u,
                    "P1-7(prefix): resumed slot 0 continuation must record positive cold-pager reload delta");
            verify_logits_match_a(got, cont_mode == 0 ? ref_a_t1 : ref_a_t2,
                                  cont_mode == 0 ? ref_b_t1 : ref_b_t2,
                                  cont_mode == 0 ? "prefix_resume/T=1" : "prefix_resume/T=2");
        }
        std::cout << "[PASS] Test 7a-cold: Additional P0 disjoint equal-length A/B cold-pager isolation across "
                     "load_state, copy_slot, and shared-prefix resume (T=1 & T=2)\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 7a-cold leaked device memory");

    // 7b. Auto-select MLA_FP4 + idx_i8 for >=64K ctx on <=24 GiB GPU + explicit override + fail-closed.
    {
        const auto probed = q4::probe_backend(ops_tbl);
        const bool is_small_gpu = (!probed.empty() && probed[0].mem_total <= (24ULL << 30) + (256ULL << 20));
        const uint32_t tok1 = 1u;
        if (is_small_gpu) {
            // Auto-select triggers when kv_resident >= 65536 and no explicit override.
            {
                auto b = open_ds4(gguf_path, /*repeatable=*/false);
                b->gm->set_kv_resident(65536u);
                (void)b->gm->forward(&tok1, 1u);
                require(b->gm->kv_format() == MAYA_KV_MLA_FP4 && b->gm->indexer_quant(),
                        "Auto-select >=64K on <=24 GiB GPU must select MLA_FP4 + idx_i8");
            }
            // Explicit user override (F32 + idx_quant=false) MUST be preserved!
            {
                auto b = open_ds4(gguf_path, /*repeatable=*/false);
                b->gm->set_kv_format(MAYA_KV_F32);
                b->gm->set_indexer_quant(false);
                b->gm->set_kv_resident(65536u);
                (void)b->gm->forward(&tok1, 1u);
                require(b->gm->kv_format() == MAYA_KV_F32 && !b->gm->indexer_quant(),
                        "Explicit user KV/indexer override must be preserved at >=64K");
            }
            // --repeatable MUST stay F32 + unquantized indexer!
            {
                auto b = open_ds4(gguf_path, /*repeatable=*/true);
                b->gm->set_kv_resident(65536u);
                (void)b->gm->forward(&tok1, 1u);
                require(b->gm->kv_format() == MAYA_KV_F32 && !b->gm->indexer_quant(),
                        "--repeatable must never auto-quantize KV/indexer");
            }
        }
        // Fail-closed on invalid MLA_FP4 latent geometry ((HD - ROT) % 16 != 0).
        {
            auto b = open_ds4(bad_gguf, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);
            bool threw = false;
            try {
                (void)b->gm->forward(&tok1, 1u);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            require(threw, "Invalid MLA_FP4 geometry must fail closed with runtime_error");
        }
        std::cout << "[PASS] Test 7b: >=64K auto-select MLA_FP4+idx_i8 (small_gpu=" << (is_small_gpu ? 1 : 0)
                  << "), explicit override preservation, --repeatable guard, and fail-closed geometry\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 7b leaked device memory");

    // 7c (P0-1): Restore 65,534 / 65,535 / 65,536 snapshots (including promoted 65,536-token MLA_FP4
    //            snapshot restored into a fresh automatic F32 model!), resumed decoding, reject absent/
    //            zero-length slices when rows > 0, and restore previous active slot on copy_slot exception!
    {
        const auto probed = q4::probe_backend(ops_tbl);
        const bool is_small_gpu = (!probed.empty() && probed[0].mem_total <= (24ULL << 30) + (256ULL << 20));
        const uint32_t t_init[2] = {1u, 3u};
        std::vector<uint8_t> snap2;
        {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            (void)b->gm->forward(t_init, 2u);
            b->gm->save_state(snap2);
        }
        maya::exec::StateReader r(snap2.data(), snap2.size());
        const uint32_t magic = r.u32();
        const uint32_t ver   = r.u32();
        const std::string mid = r.str();
        const uint32_t var   = r.u32();
        const uint32_t nl_h  = r.u32();
        const uint32_t sb_h  = r.u32();
        const uint32_t se_h  = r.u32();
        const uint32_t ne_h  = r.u32();
        const uint32_t nv_h  = r.u32();
        const uint32_t kf_h  = r.u32();
        (void)r.u32();  // old position=2
        const uint64_t st_h  = r.u64();
        const size_t fixed_off = r.offset();
        // Skip n_hh(4) + n_dc(4) + 2*4 bytes of ds4_ctoks to get layer+src fixed tail!
        const uint32_t snap2_nhh = r.u32();
        for (uint32_t i = 0u; i < snap2_nhh; ++i) (void)r.u32();
        const uint32_t snap2_ndc = r.u32();
        for (uint32_t i = 0u; i < snap2_ndc; ++i) (void)r.i32();
        const size_t fixed_after_ctoks = r.offset();
        const size_t ckv2_b = 2u * 576u * sizeof(float);
        const size_t ik2_b  = 2u * 64u * sizeof(float);
        const size_t snap2_core_end = [&]() -> size_t {
            if (snap2.size() < 12u) return snap2.size();
            uint32_t n_taps = 0u;
            std::memcpy(&n_taps, snap2.data() + snap2.size() - 4u, 4u);
            if (n_taps == 0u) {
                const size_t max_hist = (snap2.size() - 12u) / 8u;
                for (size_t n_hist = 0u; n_hist <= max_hist; ++n_hist) {
                    const size_t off = snap2.size() - 12u - 8u * n_hist;
                    uint32_t tag = 0u, cnt = 0u;
                    std::memcpy(&tag, snap2.data() + off, 4u);
                    std::memcpy(&cnt, snap2.data() + off + 4u, 4u);
                    if (tag == maya::exec::kFullMetaTag && cnt == static_cast<uint32_t>(n_hist) && off >= 9u) {
                        uint32_t ds4m = 0u;
                        std::memcpy(&ds4m, snap2.data() + off - 9u, 4u);
                        if (ds4m == 0x4D345344u) return off;
                    }
                }
            }
            return snap2.size();
        }();
        const size_t meta_trailer_bytes = 9u;  // kDs4StateMetaMagic(4) + ver(4) + flags(1)
        const size_t tail_bytes = 4u + 4u + 2u * (8u + ckv2_b + 8u + ik2_b) + meta_trailer_bytes;
        require(snap2_core_end > fixed_after_ctoks + tail_bytes, "Unexpected DS4 Q4RS layout");
        const size_t fixed_end = snap2_core_end - tail_bytes;

        auto make_f32_snap = [&](uint32_t pos_target, bool zero_ckv = false, bool zero_ik = false,
                                 bool short_ckv = false, bool with_meta = true,
                                 int32_t ctoks_len_override = -1) -> std::vector<uint8_t> {
            const size_t ckv_b = zero_ckv ? 0u : (short_ckv ? 512u : (static_cast<size_t>(pos_target) * 576u * sizeof(float)));
            const size_t ik_b  = zero_ik ? 0u : (static_cast<size_t>(pos_target) * 64u * sizeof(float));
            const uint32_t ctoks_n = (ctoks_len_override >= 0) ? static_cast<uint32_t>(ctoks_len_override) : pos_target;
            std::vector<uint8_t> out;
            out.reserve(fixed_end + static_cast<size_t>(ctoks_n) * 4u + 64u + 2u * (16u + ckv_b + ik_b) +
                        (with_meta ? ((static_cast<size_t>(pos_target) + 1u) * 8u + 32u) : 0u));
            maya::exec::StateWriter w(out);
            maya::exec::StateHeader nh{};
            nh.magic = magic; nh.version = ver; nh.module_id = mid; nh.variant = var;
            nh.n_layer = nl_h; nh.stage_begin = sb_h; nh.stage_end = se_h; nh.n_embd = ne_h;
            nh.n_vocab = nv_h; nh.kv_format = kf_h; nh.position = pos_target; nh.steps = st_h;
            maya::exec::write_state_header(w, nh);
            w.u32(0u);  // hy4_token_hist
            w.u32(ctoks_n);
            for (uint32_t i = 0u; i < ctoks_n; ++i) w.i32(static_cast<int32_t>(i & 63u));
            w.raw(snap2.data() + fixed_after_ctoks, fixed_end - fixed_after_ctoks);
            w.u32(nl_h);
            w.u32(2u);
            std::vector<uint8_t> z_ckv(ckv_b, 0u);
            std::vector<uint8_t> z_ik(ik_b, 0u);
            for (int si = 0; si < 2; ++si) {
                w.bytes(z_ckv.data(), z_ckv.size());
                w.bytes(z_ik.data(), z_ik.size());
            }
            if (with_meta) {
                w.u32(0x4D345344u);  // "DS4M"
                w.u32(1u);
                w.u8(0u);  // indexer_quant = false
                // Emit valid Q4SM prefix-history trailer matching real save_state() writers so
                // verify-window recording (Test 7c(f)(B2)) passes require_known_history_for_record().
                w.u32(maya::exec::kFullMetaTag);
                w.u32(pos_target + 1u);
                uint64_t hh = maya::exec::kPrefixHistoryInit;
                w.u64(hh);
                for (uint32_t i = 0u; i < pos_target; ++i) {
                    hh = maya::exec::compute_prefix_history_step(hh, i & 63u, 0u);
                    w.u64(hh);
                }
                w.u32(0u);  // GPU tap count
            }
            return out;
        };
        (void) fixed_off;

        const uint32_t dec_tok = 5u;
        // (a) 65,534 F32 restore + resumed decode -> position 65,535 stays F32!
        {
            auto snap65534 = make_f32_snap(65534u);
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->load_state(snap65534.data(), snap65534.size());
            require(b->gm->kv_format() == MAYA_KV_F32 && b->gm->position() == 65534u,
                    "P0-1: 65,534-token F32 restore mismatch");
            const auto lg = b->gm->forward(&dec_tok, 1u);
            require(!lg.empty() && std::isfinite(lg[0]) && b->gm->position() == 65535u &&
                        b->gm->kv_format() == MAYA_KV_F32,
                    "P0-1: resumed decode from 65,534 -> 65,535 must stay F32");
        }
        // (b) 65,535 F32 restore -> stays F32 -> resumed decode to 65,536 -> promotes to MLA_FP4 on <=24 GiB GPU
        //     -> save promoted 65,536-token MLA_FP4 snapshot -> restore into FRESH automatic F32 model + decode!
        {
            auto snap65535 = make_f32_snap(65535u);
            std::vector<uint8_t> snap65536_fp4;
            {
                auto b = open_ds4(gguf_path, /*repeatable=*/false);
                b->gm->load_state(snap65535.data(), snap65535.size());
                require(b->gm->kv_format() == MAYA_KV_F32 && b->gm->position() == 65535u,
                        "P0-1: 65,535-token F32 snapshot must restore in F32 without MLA_FP4 overrun");
                const auto lg = b->gm->forward(&dec_tok, 1u);
                require(!lg.empty() && std::isfinite(lg[0]) && b->gm->position() == 65536u,
                        "P0-1: resumed decode from 65,535 -> 65,536 failed");
                if (is_small_gpu) {
                    require(b->gm->kv_format() == MAYA_KV_MLA_FP4 && b->gm->indexer_quant(),
                            "P0-1: 65,535 -> 65,536 decode on <=24 GiB GPU must promote to MLA_FP4 + idx_i8");
                    b->gm->save_state(snap65536_fp4);
                }
            }
            if (is_small_gpu) {
                // Fresh automatic F32 model MUST accept the valid promoted 65,536-token MLA_FP4 snapshot & resume!
                auto b_fresh = open_ds4(gguf_path, /*repeatable=*/false);
                require(b_fresh->gm->kv_format() == MAYA_KV_F32, "fresh model starts in automatic F32");
                b_fresh->gm->load_state(snap65536_fp4.data(), snap65536_fp4.size());
                require(b_fresh->gm->kv_format() == MAYA_KV_MLA_FP4 && b_fresh->gm->position() == 65536u,
                        "P0-1: fresh automatic F32 model must adopt & restore valid 65,536-token MLA_FP4 snapshot");
                const auto lg_next = b_fresh->gm->forward(&dec_tok, 1u);
                require(!lg_next.empty() && std::isfinite(lg_next[0]) && b_fresh->gm->position() == 65537u,
                        "P0-1: resumed decode from restored 65,536-token MLA_FP4 snapshot failed");
            }
        }
        // (c) Negative checks: truncated ckv, zero-length/absent ckv, zero-length/absent ik, wrong ds4_ctoks length,
        //     legacy blob compatibility, AND E: failed load_state must leave prior KV/rings/logits 100% intact!
        {
            // Legacy blob without versioned DS4 metadata trailer MUST still restore cleanly (backwards compatibility, A).
            auto snap_legacy = make_f32_snap(4u, false, false, false, /*with_meta=*/false);
            auto b_leg = open_ds4(gguf_path, /*repeatable=*/false);
            b_leg->gm->load_state(snap_legacy.data(), snap_legacy.size());
            require(b_leg->gm->position() == 4u && b_leg->gm->kv_format() == MAYA_KV_F32,
                    "A: legacy DS4 snapshot without metadata trailer must still restore cleanly");
        }
        {
            // Reference continuation after t_init so we can prove failed load_state leaves device state untouched (E).
            std::vector<float> ref_after_init;
            {
                auto b_ref = open_ds4(gguf_path, /*repeatable=*/false);
                (void)b_ref->gm->forward(t_init, 2u);
                ref_after_init = b_ref->gm->forward(&dec_tok, 1u);
            }
            for (int bad_kind = 0; bad_kind < 4; ++bad_kind) {
                auto snap_bad = make_f32_snap(4u, /*zero_ckv=*/(bad_kind == 1), /*zero_ik=*/(bad_kind == 2),
                                              /*short_ckv=*/(bad_kind == 0), /*with_meta=*/true,
                                              /*ctoks_len_override=*/(bad_kind == 3 ? 2 : -1));
                auto b = open_ds4(gguf_path, /*repeatable=*/false);
                (void)b->gm->forward(t_init, 2u);
                bool threw = false;
                try {
                    b->gm->load_state(snap_bad.data(), snap_bad.size());
                } catch (const std::runtime_error &) {
                    threw = true;
                }
                require(threw && b->gm->position() == 2u && b->gm->kv_format() == MAYA_KV_F32,
                        "P0-1/E: invalid DS4 snapshot kind=" + std::to_string(bad_kind) +
                            " must throw without mutating existing position/format");
                const auto cont_lg = b->gm->forward(&dec_tok, 1u);
                const double c_keep = cosine_sim(ref_after_init.data(), cont_lg.data(), ref_after_init.size());
                require(std::isfinite(c_keep) && c_keep > 0.999999 &&
                            argmax_vec(cont_lg) == argmax_vec(ref_after_init),
                        "E: failed load_state must leave prior KV/index/rings completely untouched (cos=" +
                            std::to_string(c_keep) + ")");
            }
        }
        // (d) P0-1: Fixed DS4 Q4RF slice validation (wrong ds4_ctoks length & wrong window ring length)
        //     AND unused set_prefix_sharing(true, 16) on a fresh model must still allow adopting MLA_FP4!
        {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            (void)b->gm->forward(t_init, 2u);
            std::vector<uint8_t> rf;
            b->gm->save_fixed_state(rf);
            // Corrupt ds4_ctoks length in Q4RF from 2 -> 1 (header says position=2).
            maya::exec::StateReader rr(rf.data(), rf.size());
            (void)rr.u32(); (void)rr.u32(); (void)rr.str();
            for (int k = 0; k < 7; ++k) (void)rr.u32();
            (void)rr.u32(); (void)rr.u64();
            const size_t nhh_off = rr.offset();
            (void)rr.u32();  // n_hh == 0
            const size_t ndc_off = rr.offset();
            std::vector<uint8_t> rf_bad_ctoks;
            rf_bad_ctoks.insert(rf_bad_ctoks.end(), rf.begin(), rf.begin() + static_cast<ptrdiff_t>(ndc_off));
            maya::exec::StateWriter wb(rf_bad_ctoks);
            wb.u32(1u); wb.i32(1);  // only 1 token instead of 2!
            rf_bad_ctoks.insert(rf_bad_ctoks.end(), rf.begin() + static_cast<ptrdiff_t>(ndc_off + 4u + 8u), rf.end());
            bool threw_rf = false;
            try { b->gm->restore_fixed_state(rf_bad_ctoks.data(), rf_bad_ctoks.size()); }
            catch (const std::runtime_error &) { threw_rf = true; }
            require(threw_rf, "P0-1: Q4RF with wrong ds4_ctoks length must be rejected");
            (void) nhh_off;
        }
        // (e) A (Persisted versioned indexer mode): early save at pos=4 with resident=65536 (MLA_FP4 + idx_i8)
        //     restored into fresh automatic model WITHOUT setting kv_resident MUST preserve idx_i8,
        //     AND fresh model with UNUSED set_prefix_sharing(true, 16) must also adopt MLA_FP4 + idx_i8 (P0-1)!
        if (is_small_gpu) {
            const uint32_t early4[4] = {1u, 3u, 5u, 7u};
            std::vector<uint8_t> snap_early_i8;
            std::vector<float>   ref_early_next;
            {
                auto b = open_ds4(gguf_path, /*repeatable=*/false);
                b->gm->set_kv_resident(65536u);
                (void)b->gm->forward(early4, 4u);
                require(b->gm->kv_format() == MAYA_KV_MLA_FP4 && b->gm->indexer_quant(),
                        "A setup: early resident=65536 run must select MLA_FP4 + idx_i8");
                b->gm->save_state(snap_early_i8);
                ref_early_next = b->gm->forward(&dec_tok, 1u);
            }
            for (bool with_unused_prefix : {false, true}) {
                auto b_res = open_ds4(gguf_path, /*repeatable=*/false);
                if (with_unused_prefix) b_res->gm->set_prefix_sharing(true, 16u);  // unused config, ZERO history!
                b_res->gm->load_state(snap_early_i8.data(), snap_early_i8.size());
                require(b_res->gm->kv_format() == MAYA_KV_MLA_FP4 && b_res->gm->indexer_quant() &&
                            b_res->gm->position() == 4u,
                        std::string("A/P0-1: fresh auto restore (unused_prefix=") +
                            (with_unused_prefix ? "1" : "0") + ") must preserve MLA_FP4 + idx_i8 at pos=4");
                const auto got_next = b_res->gm->forward(&dec_tok, 1u);
                const double c_e = cosine_sim(ref_early_next.data(), got_next.data(), ref_early_next.size());
                require(std::isfinite(c_e) && c_e > 0.99999 && argmax_vec(got_next) == argmax_vec(ref_early_next),
                        "A: early resident=65536 restored decode mismatch cos=" + std::to_string(c_e));
            }
        }
        // (f) B (First verification window & rollback across 65,534->65,536 & user restore points):
        if (is_small_gpu) {
            // (B1) Fresh solo preload_weights() + kv_resident=65536 -> first verify window -> keep-0 and keep-1!
            const uint32_t win4[4] = {2u, 4u, 6u, 8u};
            for (uint32_t keep_n : {0u, 1u}) {
                auto b = open_ds4(gguf_path, /*repeatable=*/false);
                b->gm->set_kv_resident(65536u);
                b->gm->preload_weights();
                std::vector<float> v_lg;
                b->gm->forward_all(win4, 4u, /*record_window=*/true, &v_lg, nullptr);
                b->gm->window_keep(keep_n);
                require(b->gm->position() == keep_n && b->gm->kv_format() == MAYA_KV_MLA_FP4 &&
                            b->gm->indexer_quant(),
                        "B1: fresh solo preload first verify window keep-" + std::to_string(keep_n) +
                            " must succeed cleanly in MLA_FP4+idx_i8");
                const auto next_lg = b->gm->forward(&dec_tok, 1u);
                require(!next_lg.empty() && std::isfinite(next_lg[0]) && b->gm->position() == keep_n + 1u,
                        "B1: post-keep decode failed");
            }
            // (B2) Existing F32 at 65,534 -> verify window crossing 65,536 -> keep-0 & keep-1 stay F32 and undo cleanly!
            auto snap65534_b = make_f32_snap(65534u);
            for (uint32_t keep_n : {0u, 1u}) {
                auto b = open_ds4(gguf_path, /*repeatable=*/false);
                b->gm->load_state(snap65534_b.data(), snap65534_b.size());
                std::vector<float> v_lg;
                b->gm->forward_all(win4, 4u, /*record_window=*/true, &v_lg, nullptr);
                b->gm->window_keep(65534u + keep_n);
                require(b->gm->position() == 65534u + keep_n && b->gm->kv_format() == MAYA_KV_F32 &&
                            !b->gm->indexer_quant(),
                        "B2: 65,534->65,538 verify window keep-" + std::to_string(keep_n) +
                            " must preserve F32 and undo cleanly");
            }
            // (B3) User Q4RF restore point at 65,534 -> forward crossing 65,536 -> restore_fixed_state undoes cleanly!
            {
                auto b = open_ds4(gguf_path, /*repeatable=*/false);
                b->gm->load_state(snap65534_b.data(), snap65534_b.size());
                std::vector<uint8_t> user_rp;
                b->gm->save_fixed_state(user_rp);
                (void)b->gm->forward(win4, 4u);  // crosses 65,536!
                require(b->gm->position() == 65538u && b->gm->kv_format() == MAYA_KV_F32,
                        "B3: active user restore point must defer lossy promotion across 65,536");
                b->gm->restore_fixed_state(user_rp.data(), user_rp.size());
                require(b->gm->position() == 65534u && b->gm->kv_format() == MAYA_KV_F32,
                        "B3: user restore point across 65,534->65,536 must restore cleanly");
            }
        }
        // (g) copy_slot exception safety: throwing inside copy_slot MUST restore previous active slot!
        {
            auto b = open_ds4(bad_gguf, /*repeatable=*/false);
            b->gm->set_kv_format(MAYA_KV_MLA_FP4);  // invalid MLA_FP4 geometry on bad_gguf -> load_state throws!
            b->gm->select_slot(2u);
            bool threw = false;
            try {
                b->gm->copy_slot(0u, 1u);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            require(threw && b->gm->active_slot() == 2u,
                    "P0-1: copy_slot exception must restore previous active slot 2 (got " +
                        std::to_string(b->gm->active_slot()) + ")");
        }
        // (h) P0-4 solo isolation: two solo models sharing the SAME gguf_source where one loads a valid
        //     snapshot and the other rejects a bad snapshot MUST NOT latch needs_reset on either solo model!
        {
            auto src_solo = maya::loader::gguf_source::open(gguf_path.string());
            const auto reg = maya::loader::builtin_registry({});
            maya_file_view view{};
            view.struct_size = sizeof(view); view.format = "gguf"; view.architecture = src_solo->architecture().c_str();
            const auto mod = reg.select(view);
            auto mf  = maya::loader::make_model_files(*src_solo);
            auto ins = maya::loader::create(mod, nullptr, &mf->files);
            auto gm  = maya::loader::read_geometry(*src_solo);
            maya::loader::role_binder bi(*src_solo, mf->files.n_layer);
            require(bi.bind(mod, ins.get(), gm) == 0, "P0-4 solo binder failed");
            q4::gpu_backend_options gopt{};
            gopt.devices = {0}; gopt.repeatable = false;
            auto ops = q4::open_backend(ops_tbl, gopt);

            maya::e2e::gpu_model solo_a(mod, ins.get(), *src_solo, bi, 4u, gm, *ops, 0, false);
            maya::e2e::gpu_model solo_b(mod, ins.get(), *src_solo, bi, 4u, gm, *ops, 0, false);
            const uint32_t p4[4] = {2u, 4u, 6u, 8u};
            (void)solo_a.forward(p4, 4u);
            std::vector<uint8_t> valid_snap;
            solo_a.save_state(valid_snap);
            (void)solo_b.forward(p4, 4u);

            // Solo A loads valid snapshot cleanly; Solo B rejects a truncated/corrupt snapshot!
            solo_a.load_state(valid_snap.data(), valid_snap.size());
            std::vector<uint8_t> bad_snap(valid_snap.begin(), valid_snap.begin() + valid_snap.size() / 2u);
            bool solo_b_threw = false;
            try {
                solo_b.load_state(bad_snap.data(), bad_snap.size());
            } catch (const std::runtime_error &) {
                solo_b_threw = true;
            }
            require(solo_b_threw, "P0-4: solo_b must reject truncated snapshot");

            // Neither solo_a nor solo_b may be latched with needs_reset! Both continue decoding cleanly!
            const uint32_t next_tok = 10u;
            const auto lg_a = solo_a.forward(&next_tok, 1u);
            const auto lg_b = solo_b.forward(&next_tok, 1u);
            require(!lg_a.empty() && std::isfinite(lg_a[0]) && !lg_b.empty() && std::isfinite(lg_b[0]),
                    "P0-4: solo model rejecting bad snapshot must NOT latch peer solo model on same gguf_source");
            const double c_solo = cosine_sim(lg_a.data(), lg_b.data(), lg_a.size());
            require(std::isfinite(c_solo) && c_solo > 0.99999 && argmax_vec(lg_a) == argmax_vec(lg_b),
                    "P0-4: same-source solo models must remain isolated and produce matching logits");
        }
        std::cout << "[PASS] Test 7c: P0-1+P0-4+A+B+E 65,534/65,535/65,536 restore + persisted idx_i8 + legacy compat + "
                     "first verify window & 65,534->65,536 rollback + user restore point + solo isolation\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 7c leaked device memory");

    // 7d (P0-2): Cross-stage peer KV sync in BOTH directions (F32 -> MLA_FP4+idx_i8 AND MLA_FP4+idx_i8 -> F32),
    //            across TWO real GPUs when available, verifying decoded ckv & ik values, eager preload_weights()
    //            KV format agreement, and 32-bit pos+count overflow rejection!
    {
        const int cons_dev = (n_dev >= 2) ? 1 : 0;
        auto src_sh = maya::loader::gguf_source::open(gguf_path.string());
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size = sizeof(view); view.format = "gguf"; view.architecture = src_sh->architecture().c_str();
        const auto mod = reg.select(view);
        auto mfiles = maya::loader::make_model_files(*src_sh);
        auto inst   = maya::loader::create(mod, nullptr, &mfiles->files);
        auto geom   = maya::loader::read_geometry(*src_sh);
        maya::loader::role_binder binder(*src_sh, mfiles->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "Test 7d binder failed");

        q4::gpu_backend_options gopt{};
        gopt.devices    = (n_dev >= 2) ? std::vector<int>({0, 1}) : std::vector<int>({0});
        gopt.repeatable = false;
        auto ops = q4::open_backend(ops_tbl, gopt);

        const std::vector<uint32_t> ptoks = {1u, 3u, 5u, 7u};
        const uint32_t N_TOK = static_cast<uint32_t>(ptoks.size());

        // Helper to extract decoded FP32 ckv[rows, 576] and ik[rows, 64] for src 0 from a stage's Q4RS snapshot.
        auto extract_src0_decoded = [](const maya::e2e::gpu_model &gm, maya_kv_format fmt, uint32_t rows,
                                       std::vector<float> &ckv_out, std::vector<float> &ik_out) {
            std::vector<uint8_t> snap;
            gm.save_state(snap);
            const size_t ckv_rb = (fmt == MAYA_KV_MLA_FP4)
                                      ? maya::kv::mla_fp4_cold_row_bytes(576u - 64u, 64u)
                                      : (576u * sizeof(float));
            const size_t ckv_b = static_cast<size_t>(rows) * ckv_rb;
            const size_t ik_b  = static_cast<size_t>(rows) * 64u * sizeof(float);
            // Tail of DS4 Q4RS (ns=2; src 0 has rows, src 1 has 0 rows on stage 0 or rows on stage 1):
            // Walk from fixed header using StateReader? Easiest: check last 2 slices of src 0 from the tail!
            // For stage 0 (lo=0, hi=2): src 0 has (ckv_b, ik_b), src 1 has (0, 0).
            // For stage 1 (lo=2, hi=4): src 0 has (ckv_b, ik_b), src 1 has (ckv_b, ik_b).
            const size_t s1_b = gm.stage_holds_head() ? (8u + ckv_b + 8u + ik_b) : (8u + 0u + 8u + 0u);
            size_t snap_core_end = snap.size();
            if (snap.size() >= 12u) {
                uint32_t n_taps = 0u;
                std::memcpy(&n_taps, snap.data() + snap.size() - 4u, 4u);
                if (n_taps == 0u) {
                    const size_t max_hist = (snap.size() - 12u) / 8u;
                    for (size_t n_hist = 0u; n_hist <= max_hist; ++n_hist) {
                        const size_t off = snap.size() - 12u - 8u * n_hist;
                        uint32_t tag = 0u, cnt = 0u;
                        std::memcpy(&tag, snap.data() + off, 4u);
                        std::memcpy(&cnt, snap.data() + off + 4u, 4u);
                        if (tag == maya::exec::kFullMetaTag && cnt == static_cast<uint32_t>(n_hist) && off >= 9u) {
                            uint32_t ds4m = 0u;
                            std::memcpy(&ds4m, snap.data() + off - 9u, 4u);
                            if (ds4m == 0x4D345344u) {
                                snap_core_end = off;
                                break;
                            }
                        }
                    }
                }
            }
            const size_t meta_trailer_b = 9u;  // kDs4StateMetaMagic(4) + ver(4) + flags(1)
            const size_t s0_off = snap_core_end - meta_trailer_b - s1_b - (8u + ckv_b + 8u + ik_b);
            maya::exec::StateReader sr(snap.data() + s0_off, 8u + ckv_b + 8u + ik_b);
            size_t cn = 0u, in_n = 0u;
            const uint8_t *cp = sr.slice(cn);
            const uint8_t *ip = sr.slice(in_n);
            require(cn == ckv_b && in_n == ik_b, "Test 7d: unexpected snapshot slice sizes");
            ckv_out.assign(static_cast<size_t>(rows) * 576u, 0.0f);
            for (uint32_t r = 0u; r < rows; ++r) {
                if (fmt == MAYA_KV_MLA_FP4) {
                    require(maya::kv::mla_fp4_unfold_combined_row_host(
                                576u, 64u, cp + static_cast<size_t>(r) * ckv_rb,
                                ckv_out.data() + static_cast<size_t>(r) * 576u) == 0,
                            "Test 7d: unfold ckv failed");
                } else {
                    std::memcpy(ckv_out.data() + static_cast<size_t>(r) * 576u,
                                cp + static_cast<size_t>(r) * ckv_rb, ckv_rb);
                }
            }
            ik_out.assign(static_cast<size_t>(rows) * 64u, 0.0f);
            std::memcpy(ik_out.data(), ip, ik_b);
        };

        // Test BOTH conversion directions across dev 0 -> cons_dev (dev 1 on multi-GPU!).
        for (int dir = 0; dir < 2; ++dir) {
            const maya_kv_format p_fmt = (dir == 0) ? MAYA_KV_F32 : MAYA_KV_MLA_FP4;
            const bool           p_ikq = (dir == 0) ? false : true;
            const maya_kv_format c_fmt = (dir == 0) ? MAYA_KV_MLA_FP4 : MAYA_KV_F32;
            const bool           c_ikq = (dir == 0) ? true : false;

            maya::e2e::gpu_model prod(mod, inst.get(), *src_sh, binder, 4u, geom, *ops, 0, false);
            maya::e2e::gpu_model cons(mod, inst.get(), *src_sh, binder, 4u, geom, *ops, cons_dev, false);
            prod.set_kv_format(p_fmt); prod.set_indexer_quant(p_ikq);
            prod.set_stage_roles(0u, 2u, true, false, false);
            cons.set_kv_format(c_fmt); cons.set_indexer_quant(c_ikq);
            cons.set_stage_roles(2u, 4u, false, true, true);

            prod.prepare_stage_step(ptoks.data(), N_TOK);
            cons.prepare_stage_step(ptoks.data(), N_TOK);
            prod.run_stage_prefill(ptoks.data(), N_TOK, nullptr);

            uint64_t sl_cnt = 0u;
            const uint64_t nb = cons.stage_remote_yoco_kv_from(prod, 0, 0u, N_TOK, &sl_cnt);
            require(sl_cnt == 2u && nb > 0u,
                    "P0-2: cross-format peer KV sync dir=" + std::to_string(dir) + " must transfer ckv + ik");

            // Advance consumer stage so save_state dumps all N_TOK rows for decoded value comparison!
            cons.run_stage_prefill(ptoks.data(), N_TOK, nullptr);
            std::vector<float> prod_ckv, prod_ik, cons_ckv, cons_ik;
            extract_src0_decoded(prod, p_fmt, N_TOK, prod_ckv, prod_ik);
            extract_src0_decoded(cons, c_fmt, N_TOK, cons_ckv, cons_ik);
            const double ckv_cos = cosine_sim(prod_ckv.data(), cons_ckv.data(), prod_ckv.size());
            const double ik_cos  = cosine_sim(prod_ik.data(), cons_ik.data(), prod_ik.size());
            require(ckv_cos > 0.985 && ik_cos > 0.999,
                    "P0-2: decoded peer KV mismatch dir=" + std::to_string(dir) +
                        " ckv_cos=" + std::to_string(ckv_cos) + " ik_cos=" + std::to_string(ik_cos));

            // Verify 32-bit pos_start + count overflow is rejected cleanly!
            if (dir == 0) {
                bool threw_ovf = false;
                try {
                    (void)cons.stage_remote_yoco_kv_from(prod, 0, UINT32_MAX - 1u, 4u, nullptr);
                } catch (const std::runtime_error &) {
                    threw_ovf = true;
                }
                require(threw_ovf, "P0-2: 32-bit pos_start + count overflow must throw");
            }
        }

        // Verify eager preload_weights() does NOT block multi-stage KV format agreement at >=64K,
        // AND test full split-stage continuation (prefill + decode with hidden/pre-norm forwarding via
        // run_multistage_step) against solo reference, plus multi-stage partial load failure needs_reset (P0-2 + E)!
        {
            const auto probed = q4::probe_backend(ops_tbl);
            const bool is_small_gpu = (!probed.empty() && probed[0].mem_total <= (24ULL << 30) + (256ULL << 20));
            const uint32_t cont_tok = 9u;
            std::vector<float> solo_pf, solo_dec;
            {
                auto b_solo = open_ds4(gguf_path, /*repeatable=*/false);
                b_solo->gm->set_kv_resident(65536u);
                solo_pf  = b_solo->gm->forward(ptoks.data(), N_TOK);
                solo_dec = b_solo->gm->forward(&cont_tok, 1u);
            }
            maya::e2e::gpu_model st0(mod, inst.get(), *src_sh, binder, 4u, geom, *ops, 0, false);
            maya::e2e::gpu_model st1(mod, inst.get(), *src_sh, binder, 4u, geom, *ops, cons_dev, false);
            st0.set_stage_roles(0u, 2u, true, false, false);
            st1.set_stage_roles(2u, 4u, false, true, true);
            st0.set_kv_resident(65536u);
            st1.set_kv_resident(65536u);
            // Eager preload BEFORE first multistage step (mirrors module_backend.cpp!):
            st0.preload_weights();
            st1.preload_weights();
            std::vector<float> lg_ms_pf, lg_ms_dec;
            maya::e2e::multi_stage_exec_options ms_opt{};
            maya::e2e::run_multistage_step(*ops, {&st0, &st1}, {0, cons_dev}, ptoks.data(), N_TOK,
                                           false, true, nullptr, &lg_ms_pf, ms_opt);
            if (is_small_gpu) {
                require(st0.kv_format() == MAYA_KV_MLA_FP4 && st1.kv_format() == MAYA_KV_MLA_FP4 &&
                            st0.indexer_quant() && st1.indexer_quant(),
                        "P0-2: eager preload_weights() must not block >=64K multi-stage MLA_FP4+idx_i8 agreement");
            }
            // Full split-stage decode continuation with hidden/pre-norm forwarding!
            maya::e2e::run_multistage_step(*ops, {&st0, &st1}, {0, cons_dev}, &cont_tok, 1u,
                                           false, true, nullptr, &lg_ms_dec, ms_opt);
            const double pf_c  = cosine_sim(solo_pf.data(), lg_ms_pf.data(), solo_pf.size());
            const double dec_c = cosine_sim(solo_dec.data(), lg_ms_dec.data(), solo_dec.size());
            require(std::isfinite(pf_c) && pf_c > 0.999 && argmax_vec(lg_ms_pf) == argmax_vec(solo_pf) &&
                        std::isfinite(dec_c) && dec_c > 0.999 && argmax_vec(lg_ms_dec) == argmax_vec(solo_dec),
                    "P0-2: full split-stage continuation parity mismatch pf_cos=" + std::to_string(pf_c) +
                        " dec_cos=" + std::to_string(dec_c));

            // E: Multi-stage partial load failure (stage 0 succeeds, stage 1 fails) must mark group needs_reset
            //    so subsequent execution refuses to run half-loaded state until reset()!
            std::vector<uint8_t> s0_bytes, s1_bytes;
            st0.save_state(s0_bytes);
            st1.save_state(s1_bytes);
            st0.load_state(s0_bytes.data(), s0_bytes.size());
            std::vector<uint8_t> bad_s1 = s1_bytes;
            bad_s1.resize(bad_s1.size() - 4u);  // truncate!
            bool s1_threw = false;
            try { st1.load_state(bad_s1.data(), bad_s1.size()); }
            catch (const std::runtime_error &) { s1_threw = true; }
            require(s1_threw, "E: truncated stage 1 load_state must throw");
            bool blocked_after_partial = false;
            try {
                std::vector<float> dummy;
                maya::e2e::run_multistage_step(*ops, {&st0, &st1}, {0, cons_dev}, &cont_tok, 1u,
                                               false, true, nullptr, &dummy, ms_opt);
            } catch (const std::runtime_error &e) {
                blocked_after_partial = (std::string(e.what()).find("requires reset") != std::string::npos);
            }
            require(blocked_after_partial,
                    "E: partial multi-stage load failure must latch group needs_reset until reset()");
            st0.reset();
            st1.reset();
            std::vector<float> after_reset_lg;
            maya::e2e::run_multistage_step(*ops, {&st0, &st1}, {0, cons_dev}, ptoks.data(), N_TOK,
                                           false, true, nullptr, &after_reset_lg, ms_opt);
            require(std::isfinite(after_reset_lg[0]), "E: group must execute cleanly after reset()");
        }
        // P0-2: Empty-range (ng == 0) compression ratio mismatch rejection!
        {
            const fs::path r4_gguf = fs::temp_directory_path() / "maya_n2_ds4_ratio4_p02.gguf";
            fs::remove(r4_gguf, ec);
            build_synthetic_ds4_gguf_file(r4_gguf, /*KVR=*/576u, /*ROT=*/64u, /*H=*/8u, /*FF=*/128u, 0u, 1u, {}, 4u);
            auto src_r4 = maya::loader::gguf_source::open(r4_gguf.string());
            auto mf_r4  = maya::loader::make_model_files(*src_r4);
            auto in_r4  = maya::loader::create(mod, nullptr, &mf_r4->files);
            auto gm_r4  = maya::loader::read_geometry(*src_r4);
            maya::loader::role_binder bi_r4(*src_r4, mf_r4->files.n_layer);
            require(bi_r4.bind(mod, in_r4.get(), gm_r4) == 0, "Test 7d ratio4 binder failed");
            maya::e2e::gpu_model prod_r4(mod, in_r4.get(), *src_r4, bi_r4, 4u, gm_r4, *ops, 0, false);
            maya::e2e::gpu_model cons_r1(mod, inst.get(), *src_sh, binder, 4u, geom, *ops, cons_dev, false);
            prod_r4.set_stage_roles(0u, 2u, true, false, false);
            cons_r1.set_stage_roles(2u, 4u, false, true, true);
            bool threw_empty_ratio = false;
            try {
                // pos_start=0, count=2 on ratio=4 produces ng=0 empty range - MUST STILL reject ratio 4 vs 1!
                (void)cons_r1.stage_remote_yoco_kv_from(prod_r4, 0, 0u, 2u, nullptr);
            } catch (const std::runtime_error &e) {
                threw_empty_ratio = (std::string(e.what()).find("compression ratio mismatch") != std::string::npos);
            }
            require(threw_empty_ratio, "P0-2: empty-range (ng==0) peer KV sync must still reject compression ratio mismatch");
            fs::remove(r4_gguf, ec);
        }
        std::cout << "[PASS] Test 7d: P0-2 bidirectional peer KV sync (F32<->MLA_FP4+idx_i8 across dev 0->"
                  << cons_dev << ", decoded values verified, eager preload agreement + overflow guard)\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 7d leaked device memory");

    // 7e (P0-3): Prefix sharing parked suffix stability AND non-sharing mode parked F32 slot lock!
    {
        // (1) Shared-prefix mode round-trip stability.
        {
            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            b->gm->set_prefix_sharing(true, 16u);
            std::vector<uint32_t> p20(20u);
            for (uint32_t i = 0u; i < 20u; ++i) p20[i] = 1u + (i % 60u);
            const auto lg0 = b->gm->forward(p20.data(), static_cast<uint32_t>(p20.size()));
            const uint32_t next0 = argmax_vec(lg0);
            b->gm->select_slot(1u);
            (void)b->gm->forward(p20.data(), 18u);
            b->gm->select_slot(0u);
            require(b->gm->kv_format() == MAYA_KV_F32 && b->gm->position() == 20u,
                    "P0-3: prefix-shared slot restore must preserve format and position");
            const auto lg0_next = b->gm->forward(&next0, 1u);
            require(!lg0_next.empty() && std::isfinite(lg0_next[0]), "P0-3: post-restore decode failed");
        }
        // (2) Non-sharing mode: populate Slot 0 in F32, switch to empty Slot 1, advance Slot 1 across 65,536 ->
        //     parked Slot 0's configured F32 stores MUST prevent kv_fmt_ promotion so Slot 0 saves & restores cleanly!
        {
            const uint32_t t_init[2] = {1u, 3u};
            std::vector<uint8_t> snap2;
            {
                auto b = open_ds4(gguf_path, /*repeatable=*/false);
                (void)b->gm->forward(t_init, 2u);
                b->gm->save_state(snap2);
            }
            // Build a 65,535-token F32 snapshot to load into Slot 1 while Slot 0 is parked in F32.
            maya::exec::StateReader r(snap2.data(), snap2.size());
            const uint32_t magic = r.u32(), ver = r.u32();
            const std::string mid = r.str();
            const uint32_t var = r.u32(), nl_h = r.u32(), sb_h = r.u32(), se_h = r.u32(), ne_h = r.u32(),
                           nv_h = r.u32(), kf_h = r.u32();
            (void)r.u32();
            const uint64_t st_h = r.u64();
            const uint32_t nhh  = r.u32();
            for (uint32_t i = 0u; i < nhh; ++i) (void)r.u32();
            const uint32_t ndc  = r.u32();
            for (uint32_t i = 0u; i < ndc; ++i) (void)r.i32();
            const size_t fixed_after_ctoks = r.offset();
            const size_t snap2_core_end = [&]() -> size_t {
                if (snap2.size() < 12u) return snap2.size();
                uint32_t n_taps = 0u;
                std::memcpy(&n_taps, snap2.data() + snap2.size() - 4u, 4u);
                if (n_taps == 0u) {
                    const size_t max_hist = (snap2.size() - 12u) / 8u;
                    for (size_t n_hist = 0u; n_hist <= max_hist; ++n_hist) {
                        const size_t off = snap2.size() - 12u - 8u * n_hist;
                        uint32_t tag = 0u, cnt = 0u;
                        std::memcpy(&tag, snap2.data() + off, 4u);
                        std::memcpy(&cnt, snap2.data() + off + 4u, 4u);
                        if (tag == maya::exec::kFullMetaTag && cnt == static_cast<uint32_t>(n_hist) && off >= 9u) {
                            uint32_t ds4m = 0u;
                            std::memcpy(&ds4m, snap2.data() + off - 9u, 4u);
                            if (ds4m == 0x4D345344u) return off;
                        }
                    }
                }
                return snap2.size();
            }();
            const size_t tail_bytes = 4u + 4u + 2u * (8u + 2u * 576u * 4u + 8u + 2u * 64u * 4u) + 9u;
            const size_t fixed_end = snap2_core_end - tail_bytes;
            std::vector<uint8_t> snap65535;
            {
                maya::exec::StateWriter w(snap65535);
                maya::exec::StateHeader nh{};
                nh.magic = magic; nh.version = ver; nh.module_id = mid; nh.variant = var;
                nh.n_layer = nl_h; nh.stage_begin = sb_h; nh.stage_end = se_h; nh.n_embd = ne_h;
                nh.n_vocab = nv_h; nh.kv_format = kf_h; nh.position = 65535u; nh.steps = st_h;
                maya::exec::write_state_header(w, nh);
                w.u32(0u);
                w.u32(65535u);
                for (uint32_t i = 0u; i < 65535u; ++i) w.i32(static_cast<int32_t>(i & 63u));
                w.raw(snap2.data() + fixed_after_ctoks, fixed_end - fixed_after_ctoks);
                w.u32(nl_h); w.u32(2u);
                std::vector<uint8_t> zc(65535u * 576u * 4u, 0u), zi(65535u * 64u * 4u, 0u);
                for (int si = 0; si < 2; ++si) { w.bytes(zc.data(), zc.size()); w.bytes(zi.data(), zi.size()); }
                w.u32(0x4D345344u); w.u32(1u); w.u8(0u);
            }

            auto b = open_ds4(gguf_path, /*repeatable=*/false);
            (void)b->gm->forward(t_init, 2u);  // Slot 0 configured in F32
            b->gm->select_slot(1u);            // Switch to empty Slot 1 in non-sharing mode!
            b->gm->load_state(snap65535.data(), snap65535.size());
            const uint32_t tok = 7u;
            (void)b->gm->forward(&tok, 1u);    // Cross 65,536 on Slot 1 while Slot 0 is parked in F32!
            require(b->gm->kv_format() == MAYA_KV_F32,
                    "P0-3: non-sharing mode parked F32 slot must block promotion on another slot");
            b->gm->select_slot(0u);
            std::vector<uint8_t> snap_slot0;
            b->gm->save_state(snap_slot0);
            auto b_check = open_ds4(gguf_path, /*repeatable=*/false);
            b_check->gm->load_state(snap_slot0.data(), snap_slot0.size());
            require(b_check->gm->position() == 2u && b_check->gm->kv_format() == MAYA_KV_F32,
                    "P0-3: parked slot 0 snapshot must save & restore cleanly in F32");
        }
        std::cout << "[PASS] Test 7e: P0-3 shared-prefix parked suffix + non-sharing parked F32 slot lock\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 7e leaked device memory");

    fs::remove(gguf_path, ec);
    fs::remove(bad_gguf, ec);
    fs::remove_all(cold_dir, ec);
}

// ---- Test 8 (Tasks 6 & 7): Live 2-GPU DS4 GGUF TP=2 + #2334 468K 10/10 Exact Recall ----

void test_ds4_gguf_tp2_and_468k_recall_2334(const maya_backend_ops_v1 *ops_tbl, int n_dev) {
    require(n_dev >= 2, "Test 8 requires >= 2 visible CUDA GPUs (use CUDA_VISIBLE_DEVICES=2,3)");

#ifdef Q4_WITH_HIP
    static constexpr const char *kGpuBackendName = "hip";
#else
    static constexpr const char *kGpuBackendName = "cuda";
#endif

    // 8a. Live 2-GPU DS4 GGUF TP=2 parity (--repeatable exact + fast with ExactFp64 pre-indexer AR).
    const fs::path gguf_path = fs::temp_directory_path() / "maya_n2_ds4_gguf_tp2.gguf";
    std::error_code ec;
    fs::remove(gguf_path, ec);
    build_synthetic_ds4_gguf_file(gguf_path, /*KVR=*/128u, /*ROT=*/64u, /*H=*/8u, /*FF=*/128u);

    const std::vector<int32_t> prompt = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46};
    auto run_be = [&](q4::backend &be, std::vector<float> &pf_lg, std::vector<uint32_t> &dt,
                      std::vector<std::vector<float>> &dl) {
        const int32_t seq = be.seq_new();
        pf_lg.assign(64u, 0.0f);
        q4::seq_input in{};
        in.n      = static_cast<int64_t>(prompt.size());
        in.tokens = prompt.data();
        q4::append_options ao{};
        ao.logits = q4::logits_mode::last; ao.logits_out = &pf_lg;
        be.append(seq, in, ao);
        uint32_t tok = argmax_vec(pf_lg);
        dt.clear(); dl.clear();
        for (int s = 0; s < 4; ++s) {
            std::vector<float> lg(64u, 0.0f);
            int32_t ti = static_cast<int32_t>(tok);
            q4::seq_input sin{};
            sin.n      = 1;
            sin.tokens = &ti;
            q4::append_options sao{};
            sao.logits = q4::logits_mode::last; sao.logits_out = &lg;
            be.append(seq, sin, sao);
            tok = argmax_vec(lg);
            dt.push_back(tok);
            dl.push_back(std::move(lg));
        }
        be.seq_free(seq);
    };

    std::vector<float> ref_pf, ref_fast_pf;
    std::vector<uint32_t> ref_dt, ref_fast_dt;
    std::vector<std::vector<float>> ref_dl, ref_fast_dl;
    {
        maya::exec::module_backend_options opt{};
        opt.model_path = gguf_path.string(); opt.backend_name = kGpuBackendName;
        opt.gpu_ops = ops_tbl; opt.device_index = 0; opt.repeatable = true;
        auto be = maya::exec::make_module_backend(opt);
        run_be(*be, ref_pf, ref_dt, ref_dl);
    }
    {
        maya::exec::module_backend_options opt{};
        opt.model_path = gguf_path.string(); opt.backend_name = kGpuBackendName;
        opt.gpu_ops = ops_tbl; opt.device_index = 0; opt.repeatable = false;
        auto be = maya::exec::make_module_backend(opt);
        run_be(*be, ref_fast_pf, ref_fast_dt, ref_fast_dl);
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 8a 1-GPU ref leaked");

    // Verify ds4_tp_can_shard(2) and ds4_tp_can_shard(8) are UNLOCKED for GGUF!
    {
        auto src = maya::loader::gguf_source::open(gguf_path.string());
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size = sizeof(view); view.format = "gguf"; view.architecture = src->architecture().c_str();
        const auto mod = reg.select(view);
        auto mfiles = maya::loader::make_model_files(*src);
        auto inst   = maya::loader::create(mod, nullptr, &mfiles->files);
        auto geom   = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, mfiles->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "binder failed");
        q4::gpu_backend_options gopt{};
        gopt.devices = {0}; gopt.repeatable = true;
        auto ops = q4::open_backend(ops_tbl, gopt);
        maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, 4u, geom, *ops, 0, true);
        require(gm.ds4_tp_can_shard(2u) && gm.ds4_tp_can_shard(4u) && gm.ds4_tp_can_shard(8u),
                "GGUF DS4 must unlock TP=2, TP=4, and TP=8 sharding");
    }

    // P0-6 negative test: one-group factored GGUF output (out_lora_rank > 0, out_group_count == 1) MUST decline TP sharding!
    {
        const fs::path g1_path = fs::temp_directory_path() / "maya_n2_ds4_gguf_g1_factored.gguf";
        fs::remove(g1_path, ec);
        build_synthetic_ds4_gguf_file(g1_path, /*KVR=*/128u, /*ROT=*/64u, /*H=*/8u, /*FF=*/128u,
                                      /*out_lora_rank=*/32u, /*out_group_count=*/1u);
        auto src = maya::loader::gguf_source::open(g1_path.string());
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size = sizeof(view); view.format = "gguf"; view.architecture = src->architecture().c_str();
        const auto mod = reg.select(view);
        auto mfiles = maya::loader::make_model_files(*src);
        auto inst   = maya::loader::create(mod, nullptr, &mfiles->files);
        auto geom   = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, mfiles->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "g1 binder failed");
        q4::gpu_backend_options gopt{};
        gopt.devices = {0}; gopt.repeatable = true;
        auto ops = q4::open_backend(ops_tbl, gopt);
        maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, 4u, geom, *ops, 0, true);
        require(!gm.ds4_tp_can_shard(2u) && !gm.ds4_tp_can_shard(4u) && !gm.ds4_tp_can_shard(8u),
                "P0-6: one-group factored GGUF output (out_group_count==1) must decline TP sharding");
        fs::remove(g1_path, ec);
        std::cout << "[PASS] Test 8a-neg: P0-6 one-group factored GGUF output declines TP sharding\n";
    }

    // Exercise FFN-sliced TP=2 (mode_i=0..2) and EP-sharded ExpertPool TP=2 (mode_i=3..4: GPU fast + repeatable
    // with masked -1 remote experts, P0-4 & P0-5).
    for (int mode_i = 0; mode_i < 5; ++mode_i) {
        const bool rep      = (mode_i == 0 || mode_i == 3);
        const bool force_ep = (mode_i >= 3);
        std::unique_ptr<ScopedEnvVar> ep_env;
        if (force_ep) ep_env = std::make_unique<ScopedEnvVar>("MAYA_DS4_GGUF_TP_FORCE_EP", "1");

        maya::exec::module_backend_options opt{};
        opt.model_path = gguf_path.string(); opt.backend_name = kGpuBackendName;
        opt.gpu_ops = ops_tbl; opt.devices = {0, 1}; opt.repeatable = rep;
        if (mode_i == 1) opt.tp_allreduce_mode = "fp64";
        maya::exec::loaded_module_info info{};
        auto be = maya::exec::make_module_backend(opt, &info);
        require(info.tp_live_allreduce && info.tp_degree == 2u,
                "2-GPU DS4 GGUF must enable live TP=2 (got mode=" + info.execution_mode + ")");
        std::vector<float> pf;
        std::vector<uint32_t> dt;
        std::vector<std::vector<float>> dl;
        run_be(*be, pf, dt, dl);
        const auto &base_pf = rep ? ref_pf : ref_fast_pf;
        const auto &base_dt = rep ? ref_dt : ref_fast_dt;
        const auto &base_dl = rep ? ref_dl : ref_fast_dl;
        const double pf_cos = cosine_sim(base_pf.data(), pf.data(), pf.size());
        double min_dc = 1.0;
        for (size_t s = 0; s < 4u; ++s) {
            const double dc = cosine_sim(base_dl[s].data(), dl[s].data(), dl[s].size());
            min_dc = std::min(min_dc, dc);
            if (rep) {
                require(dc > 0.99999 && dt[s] == base_dt[s],
                        "2-GPU DS4 GGUF TP=2 repeatable decode mismatch mode=" + std::to_string(mode_i) +
                            " step=" + std::to_string(s) + " cos=" + std::to_string(dc));
            } else {
                require(dc > 0.995 && dt[s] == base_dt[s],
                        "2-GPU DS4 GGUF TP=2 fast decode mismatch mode=" + std::to_string(mode_i) +
                            " step=" + std::to_string(s) + " cos=" + std::to_string(dc));
            }
        }
        require(pf_cos > (rep ? 0.99999 : 0.999) && argmax_vec(pf) == argmax_vec(base_pf),
                "2-GPU DS4 GGUF TP=2 prefill mismatch mode=" + std::to_string(mode_i) +
                    " cos=" + std::to_string(pf_cos));
        const char *mlabel = (mode_i == 0) ? "repeatable"
                           : (mode_i == 1) ? "fast+fp64-ar"
                           : (mode_i == 2) ? "fast+ExactFp64-pre-ix"
                           : (mode_i == 3) ? "EP-masked-repeatable"
                                           : "EP-masked-fast";
        std::cout << "[PASS] Test 8a[" << mode_i << "]: Live 2-GPU DS4 GGUF TP=2 (" << mlabel
                  << ", pf_cos=" << pf_cos << ", min_dec_cos=" << min_dc
                  << ", 4/4 greedy exact, transport=" << info.tp_transport << ")\n";
    }

    // Test 8a[5] (P0-4 + P0-5 + P1-6): Deterministic fit control (using live mem_total, never hardcoded 16 GiB!),
    // installed per-layer partition mode verification, eager preload_weights() & module_backend loader opposite
    // proposals, warm mismatch rejection, empty rank in EP mode, and observed CpuRamExpertLane execution!
    {
        const auto probed_devs = q4::probe_backend(ops_tbl);
        require(probed_devs.size() >= 2u, "Test 8a[5] requires >= 2 visible devices");
        const uint64_t small_res  = 64ULL << 20;
        const uint64_t force_ep_r = std::max<uint64_t>(probed_devs[1].mem_total, 64ULL << 30);

        auto src = maya::loader::gguf_source::open(gguf_path.string());
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size = sizeof(view); view.format = "gguf"; view.architecture = src->architecture().c_str();
        const auto mod = reg.select(view);
        auto mfiles = maya::loader::make_model_files(*src);
        auto inst   = maya::loader::create(mod, nullptr, &mfiles->files);
        auto geom   = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, mfiles->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "hetero-ep binder failed");

        const std::vector<uint32_t> p_u32(prompt.begin(), prompt.end());

        // (a) Direct step + eager preload_weights() with opposite per-rank proposals (small_res vs force_ep_r)
        //     in BOTH repeatable=true (forcing observed CpuRamExpertLane!) AND repeatable=false (fast),
        //     plus verify installed per-layer modes match {0,0,0,0} on BOTH ranks!
        uint64_t observed_cpu_ram_evals = 0u;
        for (int variant = 0; variant < 2; ++variant) {
            const bool rep           = (variant == 0);
            const bool eager_preload = (variant == 1);
            // Variant 0 (rep=true) verifies P1 B-05 deterministic GPU mapped-RAM fallback on masked EP slots.
            // Variant 1 (rep=false, eager_preload=true) forces MAYA_Q4_CPU_RAM_LANE=1 to exercise observed
            // CpuRamExpertLane execution on masked EP slots!
            std::optional<ScopedEnvVar> force_cpu_lane;
            if (!rep) {
                force_cpu_lane.emplace("MAYA_Q4_CPU_RAM_LANE", "1");
            }
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0, 1};
            gopt.repeatable = rep;
            auto ops = q4::open_backend(ops_tbl, gopt);

            maya::e2e::gpu_model gm0(mod, inst.get(), *src, binder, 4u, geom, *ops, 0, rep);
            maya::e2e::gpu_model gm1(mod, inst.get(), *src, binder, 4u, geom, *ops, 1, rep);
            gm0.set_vram_reserve(small_res);
            gm1.set_vram_reserve(force_ep_r);  // Deterministic EP + RAM-tier on ANY GPU VRAM size!
            gm1.set_device_memory_budget(256ULL << 20);  // Allow dense/KV/scratch under N5 ledger while reserve forces RAM-tier EP!
            for (int r = 0; r < 2; ++r) {
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree                = 2u;
                rcfg.tp_rank                  = static_cast<uint32_t>(r);
                rcfg.tp_devices               = {0, 1};
                rcfg.homogeneous              = true;
                rcfg.replicate_shared_experts = true;
                rcfg.head_tp                  = false;
                (r == 0 ? gm0 : gm1).configure_tp(rcfg);
                (r == 0 ? gm0 : gm1).set_stage_roles(0u, 4u, true, true, r == 0);
            }
            if (eager_preload) {
                // Eagerly preload each rank independently BEFORE run_ds4_multigroup_tp_step (P0-4)!
                gm0.preload_weights();
                gm1.preload_weights();
                const auto m0 = maya::e2e::ds4_installed_gguf_tp_modes_for_test(&gm0);
                const auto m1 = maya::e2e::ds4_installed_gguf_tp_modes_for_test(&gm1);
                require(m0 == std::vector<uint8_t>({0u, 0u, 0u, 0u}) && m1 == m0,
                        "P0-4: eager preload_weights() must agree on EP {0,0,0,0} across ranks before upload");
            }
            maya::exec::MultiGpuAllReduce comm(*ops, {0, 1}, /*root_rank=*/0, rep);
            std::vector<maya::e2e::ds4_tp_stage_exec> stages(1);
            stages[0].ranks       = {&gm0, &gm1};
            stages[0].devs        = {0, 1};
            stages[0].layer_begin = 0u;
            stages[0].layer_end   = 4u;
            stages[0].holds_head  = true;
            stages[0].comm        = &comm;

            std::vector<float> pf;
            maya::e2e::run_ds4_multigroup_tp_step(*ops, stages, p_u32.data(), static_cast<uint32_t>(p_u32.size()),
                                                  false, false, true, nullptr, &pf, nullptr, false);
            const auto m0 = maya::e2e::ds4_installed_gguf_tp_modes_for_test(&gm0);
            const auto m1 = maya::e2e::ds4_installed_gguf_tp_modes_for_test(&gm1);
            require(m0 == std::vector<uint8_t>({0u, 0u, 0u, 0u}) && m1 == m0,
                    "P1-6: installed per-layer partition modes must both be {0,0,0,0}");

            const auto &base_pf = rep ? ref_pf : ref_fast_pf;
            const auto &base_dt = rep ? ref_dt : ref_fast_dt;
            const auto &base_dl = rep ? ref_dl : ref_fast_dl;
            const double pf_cos = cosine_sim(base_pf.data(), pf.data(), pf.size());
            require(pf_cos > (rep ? 0.99999 : 0.999) && argmax_vec(pf) == argmax_vec(base_pf),
                    "Test 8a[5] hetero-VRAM EP+CpuRamLane prefill mismatch cos=" + std::to_string(pf_cos));
            uint32_t tok = argmax_vec(pf);
            for (size_t s = 0u; s < 4u; ++s) {
                std::vector<float> lg;
                maya::e2e::run_ds4_multigroup_tp_step(*ops, stages, &tok, 1u,
                                                      false, false, true, nullptr, &lg, nullptr, false);
                const double dc = cosine_sim(base_dl[s].data(), lg.data(), lg.size());
                tok = argmax_vec(lg);
                require(dc > (rep ? 0.99999 : 0.995) && tok == base_dt[s],
                        "Test 8a[5] hetero-VRAM EP+CpuRamLane decode mismatch step=" + std::to_string(s) +
                            " cos=" + std::to_string(dc));
            }
            const auto st1 = gm1.stats();
            if (rep) {
                require(st1.expert_ram_slots > 0u && st1.expert_cpu_ram_evals == 0u,
                        "P1 B-05: Rank 1 repeatable mode must use deterministic GPU mapped-RAM (ram_slots=" +
                            std::to_string(st1.expert_ram_slots) + " cpu_evals=" +
                            std::to_string(st1.expert_cpu_ram_evals) + ")");
            } else {
                observed_cpu_ram_evals = st1.expert_cpu_ram_evals;
                require(st1.expert_ram_slots > 0u && st1.expert_cpu_ram_evals > 0u,
                        "P1-6: Rank 1 with full-VRAM reserve and MAYA_Q4_CPU_RAM_LANE=1 must execute observed "
                        "CpuRamExpertLane evals (ram_slots=" +
                            std::to_string(st1.expert_ram_slots) + " cpu_evals=" +
                            std::to_string(st1.expert_cpu_ram_evals) + ")");
            }
        }

        // (b) Eager module_backend loader with deterministic per-rank budgets (P0-4 + P1-6)!
        //     Target mem_free0 - vram_reserve0 ~ 1980 MiB (188 MiB above 1792 MiB -> Rank 0 proposes {1,1,1,1})
        //     and   mem_free1 - vram_reserve1 ~ 1680 MiB (112 MiB below 1792 MiB -> Rank 1 proposes {0,0,0,0}),
        //     with homogeneous usable ratio ~ 1168 / 1468 = 79.6% >= 70% so module_backend activates live TP=2!
        //     After join, inspect proposals AND installed modes explicitly!
        uint64_t live_free0 = probed_devs[0].mem_free;
        uint64_t live_free1 = probed_devs[1].mem_free;
        {
            q4::gpu_backend_options gopt_q{};
            gopt_q.devices = {0, 1}; gopt_q.repeatable = false;
            auto ops_q = q4::open_backend(ops_tbl, gopt_q);
            live_free0 = ops_q->info(0).mem_free;
            live_free1 = ops_q->info(1).mem_free;
        }
        const uint64_t mod_fit_r =
            (live_free0 > (1880ULL << 20)) ? (live_free0 - (1880ULL << 20)) : small_res;
        const uint64_t mod_ep_r =
            (live_free1 > (1750ULL << 20)) ? (live_free1 - (1750ULL << 20)) : force_ep_r;
        {
            ScopedEnvVar cov_ext("MAYA_NC_RESERVE_COVERS_EXTERNAL", "0");
            maya::exec::module_backend_options opt{};
            opt.model_path     = gguf_path.string();
            opt.backend_name   = kGpuBackendName;
            opt.gpu_ops        = ops_tbl;
            opt.devices        = {0, 1};
            opt.vram_reserves  = {mod_fit_r, mod_ep_r};
            opt.multi_gpu_mode = "tp";
            opt.repeatable     = false;
            maya::exec::loaded_module_info info{};
            auto be = maya::exec::make_module_backend(opt, &info);
            require(info.tp_live_allreduce && info.tp_degree == 2u,
                    "P0-4: module_backend eager loader opposite-reserve TP=2 failed to activate TP=2 (mode=" +
                        info.execution_mode + ", summary=" + info.split_summary + ")");
            std::vector<float> pf;
            std::vector<uint32_t> dt;
            std::vector<std::vector<float>> dl;
            run_be(*be, pf, dt, dl);
            // P1-6: Explicitly inspect proposals, agreed plan, and installed modes after parallel upload join!
            const auto plan_snaps = maya::e2e::ds4_last_group_tp_plan_for_test();
            require(plan_snaps.size() == 2u,
                    "P1-6: expected 2 rank plan snapshots from module_backend TP=2 group");
            const std::vector<uint8_t> all_sliced = {1u, 1u, 1u, 1u};
            const std::vector<uint8_t> all_ep     = {0u, 0u, 0u, 0u};
            require(plan_snaps[0].proposed == all_sliced && plan_snaps[1].proposed == all_ep,
                    "P1-6: module_backend opposite budgets must make rank 0 propose {1,1,1,1} and rank 1 propose {0,0,0,0}");
            require(plan_snaps[0].agreed == all_ep && plan_snaps[1].agreed == all_ep &&
                        plan_snaps[0].installed == all_ep && plan_snaps[1].installed == all_ep,
                    "P1-6: module_backend opposite budgets must agree & install {0,0,0,0} on BOTH ranks after join");
            const double pf_cos = cosine_sim(ref_fast_pf.data(), pf.data(), pf.size());
            require(pf_cos > 0.999 && argmax_vec(pf) == argmax_vec(ref_fast_pf),
                    "P0-4: module_backend opposite-reserve prefill mismatch cos=" + std::to_string(pf_cos));
            for (size_t s = 0u; s < 4u; ++s) {
                const double dc = cosine_sim(ref_fast_dl[s].data(), dl[s].data(), dl[s].size());
                require(dc > 0.995 && dt[s] == ref_fast_dt[s],
                        "P0-4: module_backend opposite-reserve decode mismatch step=" + std::to_string(s));
            }
        }

        // (c) P0-4 same-source multi-group isolation: TWO live TP groups sharing the EXACT SAME gguf_source
        //     and devices {0, 1} with OPPOSITE budgets (Group A fits FFN-sliced {1,1,1,1}, Group B has tight
        //     rank 1 -> agrees EP {0,0,0,0}), PLUS warm-rank installed mismatch rejection!
        {
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0, 1};
            gopt.repeatable = false;
            auto ops = q4::open_backend(ops_tbl, gopt);

            // Group A: both small reserve -> agree & install FFN-sliced {1,1,1,1}
            maya::e2e::gpu_model ga0(mod, inst.get(), *src, binder, 4u, geom, *ops, 0, false);
            maya::e2e::gpu_model ga1(mod, inst.get(), *src, binder, 4u, geom, *ops, 1, false);
            ga0.set_vram_reserve(small_res);
            ga1.set_vram_reserve(small_res);
            for (int r = 0; r < 2; ++r) {
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree = 2u; rcfg.tp_rank = static_cast<uint32_t>(r); rcfg.tp_devices = {0, 1};
                rcfg.homogeneous = true; rcfg.replicate_shared_experts = true;
                (r == 0 ? ga0 : ga1).configure_tp(rcfg);
                (r == 0 ? ga0 : ga1).set_stage_roles(0u, 4u, true, true, r == 0);
            }
            // Group B on the EXACT SAME gguf_source (*src) + SAME devices {0, 1} with OPPOSITE budgets!
            maya::e2e::gpu_model gb0(mod, inst.get(), *src, binder, 4u, geom, *ops, 0, false);
            maya::e2e::gpu_model gb1(mod, inst.get(), *src, binder, 4u, geom, *ops, 1, false);
            gb0.set_vram_reserve(small_res);
            gb1.set_vram_reserve(force_ep_r);  // Tight rank 1 -> Group B must agree on EP {0,0,0,0}!
            gb1.set_device_memory_budget(256ULL << 20);
            for (int r = 0; r < 2; ++r) {
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree = 2u; rcfg.tp_rank = static_cast<uint32_t>(r); rcfg.tp_devices = {0, 1};
                rcfg.homogeneous = true; rcfg.replicate_shared_experts = true;
                (r == 0 ? gb0 : gb1).configure_tp(rcfg);
                (r == 0 ? gb0 : gb1).set_stage_roles(0u, 4u, true, true, r == 0);
            }

            maya::exec::MultiGpuAllReduce commA(*ops, {0, 1}, /*root_rank=*/0, false);
            std::vector<maya::e2e::ds4_tp_stage_exec> stA(1);
            stA[0].ranks = {&ga0, &ga1}; stA[0].devs = {0, 1};
            stA[0].layer_begin = 0u; stA[0].layer_end = 4u; stA[0].holds_head = true; stA[0].comm = &commA;

            maya::exec::MultiGpuAllReduce commB(*ops, {0, 1}, /*root_rank=*/0, false);
            std::vector<maya::e2e::ds4_tp_stage_exec> stB(1);
            stB[0].ranks = {&gb0, &gb1}; stB[0].devs = {0, 1};
            stB[0].layer_begin = 0u; stB[0].layer_end = 4u; stB[0].holds_head = true; stB[0].comm = &commB;

            std::vector<float> pfA, pfB;
            maya::e2e::run_ds4_multigroup_tp_step(*ops, stA, p_u32.data(), static_cast<uint32_t>(p_u32.size()),
                                                  false, false, true, nullptr, &pfA, nullptr, false);
            maya::e2e::run_ds4_multigroup_tp_step(*ops, stB, p_u32.data(), static_cast<uint32_t>(p_u32.size()),
                                                  false, false, true, nullptr, &pfB, nullptr, false);

            require(maya::e2e::ds4_installed_gguf_tp_modes_for_test(&ga0) == std::vector<uint8_t>({1u, 1u, 1u, 1u}) &&
                        maya::e2e::ds4_installed_gguf_tp_modes_for_test(&ga1) == std::vector<uint8_t>({1u, 1u, 1u, 1u}),
                    "P0-4: Group A on shared gguf_source + {0,1} must install FFN-sliced {1,1,1,1}");
            require(maya::e2e::ds4_installed_gguf_tp_modes_for_test(&gb0) == std::vector<uint8_t>({0u, 0u, 0u, 0u}) &&
                        maya::e2e::ds4_installed_gguf_tp_modes_for_test(&gb1) == std::vector<uint8_t>({0u, 0u, 0u, 0u}),
                    "P0-4: Group B on SAME gguf_source + {0,1} with opposite budget must install EP {0,0,0,0}");
            const double cA = cosine_sim(ref_fast_pf.data(), pfA.data(), pfA.size());
            const double cB = cosine_sim(ref_fast_pf.data(), pfB.data(), pfB.size());
            require(cA > 0.999 && argmax_vec(pfA) == argmax_vec(ref_fast_pf) &&
                        cB > 0.999 && argmax_vec(pfB) == argmax_vec(ref_fast_pf),
                    "P0-4: simultaneous same-source TP groups with opposite budgets must both match ref");

            // Pairing warm FFN-sliced ga0 with warm EP gb1 MUST throw instead of summing incompatible slices!
            maya::exec::MultiGpuAllReduce comm(*ops, {0, 1}, /*root_rank=*/0, false);
            std::vector<maya::e2e::ds4_tp_stage_exec> bad_stages(1);
            bad_stages[0].ranks = {&ga0, &gb1};
            bad_stages[0].devs  = {0, 1};
            bad_stages[0].layer_begin = 0u; bad_stages[0].layer_end = 4u; bad_stages[0].holds_head = true;
            bad_stages[0].comm = &comm;
            bool threw_mismatch = false;
            std::string mismatch_msg;
            try {
                std::vector<float> dummy_lg;
                maya::e2e::run_ds4_multigroup_tp_step(*ops, bad_stages, p_u32.data(), 4u,
                                                      false, false, true, nullptr, &dummy_lg, nullptr, false);
            } catch (const std::runtime_error &e) {
                mismatch_msg   = e.what();
                threw_mismatch = (mismatch_msg.find("disagree on installed per-layer GGUF MoE partition mode") !=
                                  std::string::npos);
            }
            require(threw_mismatch,
                    "P0-4/P1-6: mismatched installed per-layer GGUF TP modes across warm ranks must throw exact "
                    "partition-mismatch error (got: " + mismatch_msg + ")");
        }

        // (d) Empty rank in EP mode (P1-6): router bias routes 100% of tokens to even experts {0, 2},
        //     leaving Rank 1 (odd experts {1, 3}) with ZERO local routed experts on every single token,
        //     tested both with GPU-resident EP and with RAM-tier CpuRamExpertLane on Rank 1!
        {
            const fs::path empty_rank_gguf = fs::temp_directory_path() / "maya_n2_ds4_gguf_empty_rank.gguf";
            fs::remove(empty_rank_gguf, ec);
            build_synthetic_ds4_gguf_file(empty_rank_gguf, /*KVR=*/128u, /*ROT=*/64u, /*H=*/8u, /*FF=*/128u,
                                          0u, 1u, {100.0f, -100.0f, 100.0f, -100.0f});
            std::vector<float> er_ref_pf;
            std::vector<uint32_t> er_ref_dt;
            std::vector<std::vector<float>> er_ref_dl;
            {
                maya::exec::module_backend_options opt{};
                opt.model_path = empty_rank_gguf.string(); opt.backend_name = kGpuBackendName;
                opt.gpu_ops = ops_tbl; opt.device_index = 0; opt.repeatable = true;
                auto be = maya::exec::make_module_backend(opt);
                run_be(*be, er_ref_pf, er_ref_dt, er_ref_dl);
            }
            ScopedEnvVar cov_ext("MAYA_NC_RESERVE_COVERS_EXTERNAL", "0");
            ScopedEnvVar ep_env("MAYA_DS4_GGUF_TP_FORCE_EP", "1");
            maya::exec::module_backend_options opt{};
            opt.model_path = empty_rank_gguf.string(); opt.backend_name = kGpuBackendName;
            opt.gpu_ops = ops_tbl; opt.devices = {0, 1}; opt.repeatable = true;
            opt.vram_reserves = {small_res, small_res};
            opt.multi_gpu_mode = "tp";
            maya::exec::loaded_module_info er_info{};
            auto be = maya::exec::make_module_backend(opt, &er_info);
            require(er_info.tp_live_allreduce && er_info.tp_degree == 2u,
                    "P1-6: empty-rank EP test must run live TP=2 (got mode=" + er_info.execution_mode + ")");
            std::vector<float> er_pf;
            std::vector<uint32_t> er_dt;
            std::vector<std::vector<float>> er_dl;
            run_be(*be, er_pf, er_dt, er_dl);
            const auto er_plan = maya::e2e::ds4_last_group_tp_plan_for_test();
            require(er_plan.size() == 2u &&
                        er_plan[0].installed == std::vector<uint8_t>({0u, 0u, 0u, 0u}) &&
                        er_plan[1].installed == std::vector<uint8_t>({0u, 0u, 0u, 0u}),
                    "P1-6: empty-rank EP test must install {0,0,0,0} on both ranks");
            const double er_cos = cosine_sim(er_ref_pf.data(), er_pf.data(), er_pf.size());
            require(er_cos > 0.99999 && argmax_vec(er_pf) == argmax_vec(er_ref_pf),
                    "P1-6: empty-rank EP prefill parity mismatch cos=" + std::to_string(er_cos));
            for (size_t s = 0u; s < 4u; ++s) {
                const double dc = cosine_sim(er_ref_dl[s].data(), er_dl[s].data(), er_dl[s].size());
                require(dc > 0.99999 && er_dt[s] == er_ref_dt[s],
                        "P1-6: empty-rank EP decode parity mismatch step=" + std::to_string(s));
            }
            // Also verify empty-rank EP when Rank 1's experts live in RAM tier (force_ep_r)!
            {
                auto src_er = maya::loader::gguf_source::open(empty_rank_gguf.string());
                auto mf_er  = maya::loader::make_model_files(*src_er);
                auto in_er  = maya::loader::create(mod, nullptr, &mf_er->files);
                auto gm_er  = maya::loader::read_geometry(*src_er);
                maya::loader::role_binder bi_er(*src_er, mf_er->files.n_layer);
                require(bi_er.bind(mod, in_er.get(), gm_er) == 0, "empty-rank RAM binder failed");
                q4::gpu_backend_options gopt_er{};
                gopt_er.devices = {0, 1}; gopt_er.repeatable = true;
                auto ops_er = q4::open_backend(ops_tbl, gopt_er);
                maya::e2e::gpu_model er0(mod, in_er.get(), *src_er, bi_er, 4u, gm_er, *ops_er, 0, true);
                maya::e2e::gpu_model er1(mod, in_er.get(), *src_er, bi_er, 4u, gm_er, *ops_er, 1, true);
                er0.set_vram_reserve(small_res);
                er1.set_vram_reserve(force_ep_r);
                er1.set_device_memory_budget(256ULL << 20);
                for (int r = 0; r < 2; ++r) {
                    maya::e2e::gpu_model::tp_rank_config rcfg{};
                    rcfg.tp_degree = 2u; rcfg.tp_rank = static_cast<uint32_t>(r); rcfg.tp_devices = {0, 1};
                    rcfg.homogeneous = true; rcfg.replicate_shared_experts = true;
                    (r == 0 ? er0 : er1).configure_tp(rcfg);
                    (r == 0 ? er0 : er1).set_stage_roles(0u, 4u, true, true, r == 0);
                }
                maya::exec::MultiGpuAllReduce comm_er(*ops_er, {0, 1}, 0, true);
                std::vector<maya::e2e::ds4_tp_stage_exec> st_er(1);
                st_er[0].ranks = {&er0, &er1}; st_er[0].devs = {0, 1};
                st_er[0].layer_begin = 0u; st_er[0].layer_end = 4u; st_er[0].holds_head = true;
                st_er[0].comm = &comm_er;
                std::vector<float> ram_pf;
                maya::e2e::run_ds4_multigroup_tp_step(*ops_er, st_er, p_u32.data(),
                                                      static_cast<uint32_t>(p_u32.size()),
                                                      false, false, true, nullptr, &ram_pf, nullptr, false);
                require(er1.stats().expert_ram_slots > 0u && er1.stats().expert_cpu_ram_evals == 0u,
                        "P1-6: empty-rank RAM-tier rank 1 must have ram_slots>0 and 0 local expert evals");
                const double rc = cosine_sim(er_ref_pf.data(), ram_pf.data(), ram_pf.size());
                require(rc > 0.99999 && argmax_vec(ram_pf) == argmax_vec(er_ref_pf),
                        "P1-6: empty-rank RAM-tier EP parity mismatch cos=" + std::to_string(rc));
            }
            fs::remove(empty_rank_gguf, ec);
        }

        // (e) P1-7: Verify ACTUAL production per-layer reduction sites inside run_ds4_multigroup_tp_step
        //     in fast mode (layers 0, 2 precede kv_source_layers {1, 3} -> forced-FP64 attn & ffn;
        //     layers 1, 3 -> fast BF16 attn & ffn)!
        {
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0, 1};
            gopt.repeatable = false;
            auto ops = q4::open_backend(ops_tbl, gopt);
            maya::e2e::gpu_model gm0(mod, inst.get(), *src, binder, 4u, geom, *ops, 0, false);
            maya::e2e::gpu_model gm1(mod, inst.get(), *src, binder, 4u, geom, *ops, 1, false);
            for (int r = 0; r < 2; ++r) {
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree = 2u; rcfg.tp_rank = static_cast<uint32_t>(r); rcfg.tp_devices = {0, 1};
                rcfg.homogeneous = true; rcfg.replicate_shared_experts = true;
                (r == 0 ? gm0 : gm1).configure_tp(rcfg);
                (r == 0 ? gm0 : gm1).set_stage_roles(0u, 4u, true, true, r == 0);
            }
            maya::exec::MultiGpuAllReduce comm(*ops, {0, 1}, /*root_rank=*/0, false);
            std::vector<maya::e2e::ds4_tp_stage_exec> stages(1);
            stages[0].ranks = {&gm0, &gm1}; stages[0].devs = {0, 1};
            stages[0].layer_begin = 0u; stages[0].layer_end = 4u; stages[0].holds_head = true;
            stages[0].comm = &comm;
            std::vector<float> pf;
            maya::e2e::run_ds4_multigroup_tp_step(*ops, stages, p_u32.data(), static_cast<uint32_t>(p_u32.size()),
                                                  false, false, true, nullptr, &pf, nullptr, false);
            const auto ar_dbg = maya::e2e::ds4_debug_counters_for_test(&gm0);
            require(ar_dbg.forced_fp64_ar_calls == 4u && ar_dbg.bf16_ar_calls == 4u && ar_dbg.ar_sites.size() == 8u,
                    "P1-7: production layer-masked pre-indexer AR must record 8 per-layer sites (4 FP64, 4 BF16)");
            for (uint32_t il = 0u; il < 4u; ++il) {
                const uint8_t expect_fp64 = (il == 0u || il == 2u) ? 1u : 0u;
                const auto &s_attn = ar_dbg.ar_sites[il * 2u + 0u];
                const auto &s_ffn  = ar_dbg.ar_sites[il * 2u + 1u];
                require(s_attn.layer == il && s_attn.is_ffn == 0u && s_attn.forced_fp64 == expect_fp64 &&
                            s_ffn.layer == il && s_ffn.is_ffn == 1u && s_ffn.forced_fp64 == expect_fp64,
                        "P1-7: per-layer reduction site mismatch at layer=" + std::to_string(il));
            }
            const double pf_cos = cosine_sim(ref_fast_pf.data(), pf.data(), pf.size());
            require(pf_cos > 0.999 && argmax_vec(pf) == argmax_vec(ref_fast_pf),
                    "P1-7: production masked pre-indexer AR parity mismatch cos=" + std::to_string(pf_cos));
        }

        // (f) Round 5 P0-C (TP verification pre-window capture with wrapped 8-row ring pos0>=8 AND
        //     compress_ratio>1, keep-0, partial keep-2 via TP group, 2-slot interleaved verify windows,
        //     conflicting keep_pos & mismatched slot guards) + P0-D (per-slot ds4_tp_graphs_ vs graph-disabled
        //     reference, graph_captures>0 && graph_replays>0, AND cross-slot scratch growth followed by Slot 0
        //     replay!) + P0-A (TP=2 save/restore, scoped restore_agreed across completed restores, & mismatch)!
        {
            const fs::path cr2_gguf = fs::temp_directory_path() / "maya_n2_ds4_gguf_cr2.gguf";
            fs::remove(cr2_gguf, ec);
            build_synthetic_ds4_gguf_file(cr2_gguf, /*KVR=*/128u, /*ROT=*/64u, /*H=*/8u, /*FF=*/128u,
                                          0u, 1u, {}, /*compress_ratio=*/2u);
            auto src_cr2 = maya::loader::gguf_source::open(cr2_gguf.string());
            auto mf_cr2  = maya::loader::make_model_files(*src_cr2);
            auto in_cr2  = maya::loader::create(mod, nullptr, &mf_cr2->files);
            auto gm_cr2  = maya::loader::read_geometry(*src_cr2);
            maya::loader::role_binder bi_cr2(*src_cr2, mf_cr2->files.n_layer);
            require(bi_cr2.bind(mod, in_cr2.get(), gm_cr2) == 0, "cr2 binder failed");

            q4::gpu_backend_options gopt{};
            gopt.devices    = {0, 1};
            gopt.repeatable = true;
            auto ops = q4::open_backend(ops_tbl, gopt);

            auto make_tp2_pair_for = [&](const maya::loader::gguf_source &s_in,
                                         maya_arch *inst_in,
                                         const maya::loader::role_binder &b_in,
                                         const maya::loader::geometry_values &g_in,
                                         q4_dev_ops &o, bool rep,
                                         std::unique_ptr<maya::e2e::gpu_model> &m0,
                                         std::unique_ptr<maya::e2e::gpu_model> &m1,
                                         std::unique_ptr<maya::exec::MultiGpuAllReduce> &cm,
                                         std::vector<maya::e2e::ds4_tp_stage_exec> &st) {
                m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst_in, s_in, b_in, 4u, g_in, o, 0, rep);
                m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst_in, s_in, b_in, 4u, g_in, o, 1, rep);
                for (int r = 0; r < 2; ++r) {
                    maya::e2e::gpu_model::tp_rank_config rcfg{};
                    rcfg.tp_degree = 2u; rcfg.tp_rank = static_cast<uint32_t>(r); rcfg.tp_devices = {0, 1};
                    rcfg.homogeneous = true; rcfg.replicate_shared_experts = true;
                    (r == 0 ? m0 : m1)->configure_tp(rcfg);
                    (r == 0 ? m0 : m1)->set_stage_roles(0u, 4u, true, true, r == 0);
                }
                cm = std::make_unique<maya::exec::MultiGpuAllReduce>(o, std::vector<int>({0, 1}), 0, rep);
                st.resize(1);
                st[0].ranks = {m0.get(), m1.get()}; st[0].devs = {0, 1};
                st[0].layer_begin = 0u; st[0].layer_end = 4u; st[0].holds_head = true;
                st[0].comm = cm.get();
            };
            auto make_tp2_pair = [&](q4_dev_ops &o, bool rep,
                                     std::unique_ptr<maya::e2e::gpu_model> &m0,
                                     std::unique_ptr<maya::e2e::gpu_model> &m1,
                                     std::unique_ptr<maya::exec::MultiGpuAllReduce> &cm,
                                     std::vector<maya::e2e::ds4_tp_stage_exec> &st) {
                make_tp2_pair_for(*src, inst.get(), binder, geom, o, rep, m0, m1, cm, st);
            };

            // Wrap the 8-row sliding window ring (pos0 = 10 >= 8) with compress_ratio = 2!
            const std::vector<uint32_t> base_p  = {1u, 4u, 7u, 10u, 12u, 15u, 18u, 21u, 24u, 27u};
            const std::vector<uint32_t> win_t   = {13u, 16u, 19u, 22u};
            const uint32_t probe_tok            = 25u;

            // Ground-truth references for keep-0 (base_p -> probe_tok) and keep-2 (base_p + win_t[0..1] -> probe_tok).
            std::vector<float> ref_keep0, ref_keep2;
            {
                std::unique_ptr<maya::e2e::gpu_model> r0, r1;
                std::unique_ptr<maya::exec::MultiGpuAllReduce> cm;
                std::vector<maya::e2e::ds4_tp_stage_exec> st;
                make_tp2_pair_for(*src_cr2, in_cr2.get(), bi_cr2, gm_cr2, *ops, true, r0, r1, cm, st);
                std::vector<float> tmp;
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, base_p.data(), 10u, false, false, true, nullptr, &tmp, nullptr, false);
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, &probe_tok, 1u, false, false, true, nullptr, &ref_keep0, nullptr, false);
            }
            {
                std::unique_ptr<maya::e2e::gpu_model> r0, r1;
                std::unique_ptr<maya::exec::MultiGpuAllReduce> cm;
                std::vector<maya::e2e::ds4_tp_stage_exec> st;
                make_tp2_pair_for(*src_cr2, in_cr2.get(), bi_cr2, gm_cr2, *ops, true, r0, r1, cm, st);
                std::vector<float> tmp;
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, base_p.data(), 10u, false, false, true, nullptr, &tmp, nullptr, false);
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, win_t.data(), 2u, false, false, true, nullptr, &tmp, nullptr, false);
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, &probe_tok, 1u, false, false, true, nullptr, &ref_keep2, nullptr, false);
            }

            // (C1 & C2) TP verification window keep-0 & partial keep-2 with wrapped 8-row ring (pos0=10) +
            //           compress_ratio=2 + interleaved second slot + conflicting keep_pos & mismatched slot guards!
            {
                std::unique_ptr<maya::e2e::gpu_model> m0, m1;
                std::unique_ptr<maya::exec::MultiGpuAllReduce> cm;
                std::vector<maya::e2e::ds4_tp_stage_exec> st;
                make_tp2_pair_for(*src_cr2, in_cr2.get(), bi_cr2, gm_cr2, *ops, true, m0, m1, cm, st);
                std::vector<float> tmp, all_lg;
                // Slot 0: base_p (pos 0->10, wraps 8-row window ring!) -> verify win_t (pos 10->14)
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, base_p.data(), 10u, false, false, true, nullptr, &tmp, nullptr, false);
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, win_t.data(), 4u, true, false, true, nullptr, &all_lg, nullptr, /*record_window=*/true);
                // Switch to Slot 1 and start an independent verify window (must NOT clobber Slot 0's pre-window state!)
                m0->select_slot(1u); m1->select_slot(1u);
                const std::vector<uint32_t> s1_p = {2u, 5u, 8u, 11u, 14u, 17u, 20u, 23u, 26u, 29u};
                const std::vector<uint32_t> s1_w = {30u, 33u, 36u, 39u};
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, s1_p.data(), 10u, false, false, true, nullptr, &tmp, nullptr, false);
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, s1_w.data(), 4u, true, false, true, nullptr, &all_lg, nullptr, /*record_window=*/true);

                // Verify mismatched active slot across ranks is rejected cleanly!
                m0->select_slot(0u);  // m1 is still on slot 1!
                bool threw_slot = false;
                try { m0->window_keep(10u); } catch (const std::runtime_error &) { threw_slot = true; }
                require(threw_slot, "C: window_keep on mismatched TP rank active_slot must throw");

                // Switch m1 to Slot 0 and perform keep-0 rollback (both ranks via module_backend loop order)!
                m1->select_slot(0u);
                m0->window_keep(10u);
                // Conflicting keep_pos on rank 1 MUST throw exact conflict error (resolved check above !nc_win_active_)!
                bool threw_conflict = false;
                try {
                    m1->window_keep(11u);
                } catch (const std::runtime_error &e) {
                    threw_conflict = (std::string(e.what()).find("conflicting window_keep") != std::string::npos);
                }
                require(threw_conflict, "C: conflicting window_keep position across TP ranks must throw conflict error");
                m1->window_keep(10u);
                require(m0->position() == 10u && m1->position() == 10u, "C: TP keep-0 position mismatch");
                std::vector<float> got_k0;
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, &probe_tok, 1u, false, false, true, nullptr, &got_k0, nullptr, false);
                const double c_k0 = cosine_sim(ref_keep0.data(), got_k0.data(), ref_keep0.size());
                require(std::isfinite(c_k0) && c_k0 > 0.99999 && argmax_vec(got_k0) == argmax_vec(ref_keep0),
                        "C: TP keep-0 wrapped ring + cr=2 must NOT re-apply rejected slots (cos=" +
                            std::to_string(c_k0) + ")");

                // Now test partial keep-2 on Slot 0!
                m0->reset(); m1->reset();
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, base_p.data(), 10u, false, false, true, nullptr, &tmp, nullptr, false);
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, win_t.data(), 4u, true, false, true, nullptr, &all_lg, nullptr, /*record_window=*/true);
                m0->window_keep(12u); m1->window_keep(12u);
                require(m0->position() == 12u && m1->position() == 12u, "C: TP keep-2 position mismatch");
                std::vector<float> got_k2;
                maya::e2e::run_ds4_multigroup_tp_step(*ops, st, &probe_tok, 1u, false, false, true, nullptr, &got_k2, nullptr, false);
                const double c_k2 = cosine_sim(ref_keep2.data(), got_k2.data(), ref_keep2.size());
                require(std::isfinite(c_k2) && c_k2 > 0.99999 && argmax_vec(got_k2) == argmax_vec(ref_keep2),
                        "C: TP partial keep-2 wrapped ring + cr=2 must replay via full TP group (cos=" +
                            std::to_string(c_k2) + ")");

                // Slot 1's verify window must still roll back cleanly too!
                m0->select_slot(1u); m1->select_slot(1u);
                m0->window_keep(10u); m1->window_keep(10u);
                require(m0->position() == 10u && m1->position() == 10u, "C: Slot 1 verify window keep-0 failed");
            }

            // (D) Per-slot ds4_tp_graphs_ isolation vs GRAPH-DISABLED reference, asserting graph_captures > 0 &&
            //     graph_replays > 0, AND covering cross-slot scratch reallocation followed by Slot 0 replay!
            {
                q4::gpu_backend_options gopt_f{};
                gopt_f.devices = {0, 1}; gopt_f.repeatable = false;
                auto ops_f = q4::open_backend(ops_tbl, gopt_f);

                const std::vector<uint32_t> pA = {1u, 3u, 5u, 7u, 9u, 11u, 13u, 15u};
                const std::vector<uint32_t> pB = {20u, 22u, 24u, 26u, 28u, 30u, 32u, 34u};
                const uint32_t dA[4] = {17u, 19u, 21u, 23u};
                const uint32_t dB[3] = {36u, 38u, 40u};

                auto run_solo_tp_nograph = [&](const std::vector<uint32_t> &pr, const uint32_t *dt, int n_d) {
                    std::unique_ptr<maya::e2e::gpu_model> r0, r1;
                    std::unique_ptr<maya::exec::MultiGpuAllReduce> cm;
                    std::vector<maya::e2e::ds4_tp_stage_exec> st;
                    make_tp2_pair(*ops_f, false, r0, r1, cm, st);
                    // Graph-disabled reference!
                    r0->set_graph_capture(false); r1->set_graph_capture(false);
                    std::vector<float> tmp;
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_f, st, pr.data(), static_cast<uint32_t>(pr.size()),
                                                          false, false, true, nullptr, &tmp, nullptr, false);
                    std::vector<std::vector<float>> out(static_cast<size_t>(n_d));
                    for (int k = 0; k < n_d; ++k) {
                        maya::e2e::run_ds4_multigroup_tp_step(*ops_f, st, &dt[k], 1u, false, false, true, nullptr,
                                                              &out[static_cast<size_t>(k)], nullptr, false);
                    }
                    return out;
                };
                const auto refA = run_solo_tp_nograph(pA, dA, 4);
                const auto refB = run_solo_tp_nograph(pB, dB, 3);

                for (bool shared_pf : {false, true}) {
                    std::unique_ptr<maya::e2e::gpu_model> m0, m1;
                    std::unique_ptr<maya::exec::MultiGpuAllReduce> cm;
                    std::vector<maya::e2e::ds4_tp_stage_exec> st;
                    make_tp2_pair(*ops_f, false, m0, m1, cm, st);
                    m0->set_graph_capture(true); m1->set_graph_capture(true);
                    if (shared_pf) {
                        m0->set_prefix_sharing(true, 4u);
                        m1->set_prefix_sharing(true, 4u);
                    }
                    std::vector<float> tmp;
                    // Warm equal-capacity Slot 0 (A) and Slot 1 (B)
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_f, st, pA.data(), static_cast<uint32_t>(pA.size()),
                                                          false, false, true, nullptr, &tmp, nullptr, false);
                    m0->select_slot(1u); m1->select_slot(1u);
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_f, st, pB.data(), static_cast<uint32_t>(pB.size()),
                                                          false, false, true, nullptr, &tmp, nullptr, false);
                    // Alternate T=1 graphed decode steps: A[0] -> B[0] -> A[1] -> B[1] -> A[2] -> B[2]!
                    for (int k = 0; k < 3; ++k) {
                        m0->select_slot(0u); m1->select_slot(0u);
                        std::vector<float> lgA;
                        maya::e2e::run_ds4_multigroup_tp_step(*ops_f, st, &dA[k], 1u, false, false, true, nullptr,
                                                              &lgA, nullptr, false);
                        const double cA = cosine_sim(refA[k].data(), lgA.data(), lgA.size());
                        require(std::isfinite(cA) && cA > 0.9999 && argmax_vec(lgA) == argmax_vec(refA[k]),
                                std::string("D: alternating TP graph slot A mismatch shared=") +
                                    (shared_pf ? "1" : "0") + " step=" + std::to_string(k) +
                                    " cos=" + std::to_string(cA));

                        m0->select_slot(1u); m1->select_slot(1u);
                        std::vector<float> lgB;
                        maya::e2e::run_ds4_multigroup_tp_step(*ops_f, st, &dB[k], 1u, false, false, true, nullptr,
                                                              &lgB, nullptr, false);
                        const double cB = cosine_sim(refB[k].data(), lgB.data(), lgB.size());
                        require(std::isfinite(cB) && cB > 0.9999 && argmax_vec(lgB) == argmax_vec(refB[k]),
                                std::string("D: alternating TP graph slot B mismatch shared=") +
                                    (shared_pf ? "1" : "0") + " step=" + std::to_string(k) +
                                    " cos=" + std::to_string(cB));
                    }
                    const auto st_m0 = m0->stats();
                    const auto st_m1 = m1->stats();
                    require(st_m0.graph_captures > 0u && st_m0.graph_replays > 0u &&
                                st_m1.graph_captures > 0u && st_m1.graph_replays > 0u,
                            std::string("D: TP graphs must capture AND replay on both ranks (shared=") +
                                (shared_pf ? "1" : "0") + " r0=" + std::to_string(st_m0.graph_captures) + "/" +
                                std::to_string(st_m0.graph_replays) + " r1=" + std::to_string(st_m1.graph_captures) +
                                "/" + std::to_string(st_m1.graph_replays) + ")");

                    // Cross-slot scratch growth test: on Slot 1 (while Slot 0's graphs are parked!), run a
                    // 48-token prefill that forces ensure_buf() to reallocate shared scratch buffers (d_ds4_q_,
                    // d_ds4_o_, d_streams_, d_ds4_scores_, etc.), then switch BACK to Slot 0 and decode dA[3]!
                    std::vector<uint32_t> long_p1(48u);
                    for (uint32_t i = 0u; i < 48u; ++i) long_p1[i] = (i * 3u + 5u) % 60u;
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_f, st, long_p1.data(), 48u,
                                                          false, false, true, nullptr, &tmp, nullptr, false);
                    m0->select_slot(0u); m1->select_slot(0u);
                    std::vector<float> lgA3;
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_f, st, &dA[3], 1u, false, false, true, nullptr,
                                                          &lgA3, nullptr, false);
                    const double cA3 = cosine_sim(refA[3].data(), lgA3.data(), lgA3.size());
                    require(std::isfinite(cA3) && cA3 > 0.9999 && argmax_vec(lgA3) == argmax_vec(refA[3]),
                            std::string("D: Slot 0 decode after cross-slot scratch growth mismatch shared=") +
                                (shared_pf ? "1" : "0") + " cos=" + std::to_string(cA3));
                }
            }

            // (A) TP=2 save/restore: save MLA_FP4+idx_i8 TP=2 state, restore into fresh automatic TP=2 group,
            //     verify decode parity, then run a SECOND completed restore at the SAME position in F32 (proving
            //     restore_agreed is scoped to in-progress passes), and reject cross-rank format mismatch!
            {
                q4::gpu_backend_options gopt_r{};
                gopt_r.devices = {0, 1}; gopt_r.repeatable = false;
                auto ops_r = q4::open_backend(ops_tbl, gopt_r);

                const std::vector<uint32_t> rp_p = {2u, 6u, 10u, 14u, 18u, 22u};
                const uint32_t rp_probe          = 26u;
                std::vector<uint8_t> fp4_s0, fp4_s1, f32_s0, f32_s1, f32_ik_s0, f32_ik_s1;
                std::vector<float> ref_fp4_lg, ref_f32_lg, ref_f32_ik_lg;

                // Produce MLA_FP4+idx_i8 TP=2 snapshot + reference continuation
                {
                    std::unique_ptr<maya::e2e::gpu_model> m0, m1;
                    std::unique_ptr<maya::exec::MultiGpuAllReduce> cm;
                    std::vector<maya::e2e::ds4_tp_stage_exec> st;
                    make_tp2_pair(*ops_r, false, m0, m1, cm, st);
                    m0->set_kv_format(MAYA_KV_MLA_FP4); m1->set_kv_format(MAYA_KV_MLA_FP4);
                    m0->set_indexer_quant(true);        m1->set_indexer_quant(true);
                    std::vector<float> tmp;
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_r, st, rp_p.data(), 6u, false, false, true, nullptr, &tmp, nullptr, false);
                    m0->save_state(fp4_s0); m1->save_state(fp4_s1);
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_r, st, &rp_probe, 1u, false, false, true, nullptr, &ref_fp4_lg, nullptr, false);
                }
                // Produce F32 (idx_i8=false) TP=2 snapshot at pos=6 + reference continuation
                {
                    std::unique_ptr<maya::e2e::gpu_model> m0, m1;
                    std::unique_ptr<maya::exec::MultiGpuAllReduce> cm;
                    std::vector<maya::e2e::ds4_tp_stage_exec> st;
                    make_tp2_pair(*ops_r, false, m0, m1, cm, st);
                    std::vector<float> tmp;
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_r, st, rp_p.data(), 6u, false, false, true, nullptr, &tmp, nullptr, false);
                    m0->save_state(f32_s0); m1->save_state(f32_s1);
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_r, st, &rp_probe, 1u, false, false, true, nullptr, &ref_f32_lg, nullptr, false);
                }
                // Produce F32 + idx_i8=true TP=2 snapshot at the EXACT SAME pos=6 + reference continuation
                {
                    std::unique_ptr<maya::e2e::gpu_model> m0, m1;
                    std::unique_ptr<maya::exec::MultiGpuAllReduce> cm;
                    std::vector<maya::e2e::ds4_tp_stage_exec> st;
                    make_tp2_pair(*ops_r, false, m0, m1, cm, st);
                    m0->set_indexer_quant(true); m1->set_indexer_quant(true);
                    std::vector<float> tmp;
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_r, st, rp_p.data(), 6u, false, false, true, nullptr, &tmp, nullptr, false);
                    m0->save_state(f32_ik_s0); m1->save_state(f32_ik_s1);
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_r, st, &rp_probe, 1u, false, false, true, nullptr, &ref_f32_ik_lg, nullptr, false);
                }

                // Restore MLA_FP4+idx_i8 into FRESH automatic TP=2 group -> verify adoption + decode parity
                {
                    std::unique_ptr<maya::e2e::gpu_model> r0, r1;
                    std::unique_ptr<maya::exec::MultiGpuAllReduce> cm;
                    std::vector<maya::e2e::ds4_tp_stage_exec> st;
                    make_tp2_pair(*ops_r, false, r0, r1, cm, st);
                    r0->load_state(fp4_s0.data(), fp4_s0.size());
                    r1->load_state(fp4_s1.data(), fp4_s1.size());
                    require(r0->kv_format() == MAYA_KV_MLA_FP4 && r1->kv_format() == MAYA_KV_MLA_FP4 &&
                                r0->indexer_quant() && r1->indexer_quant(),
                            "A: fresh automatic TP=2 group must adopt restored MLA_FP4 + idx_i8 on both ranks");
                    std::vector<float> got_fp4;
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_r, st, &rp_probe, 1u, false, false, true, nullptr, &got_fp4, nullptr, false);
                    const double c_fp4 = cosine_sim(ref_fp4_lg.data(), got_fp4.data(), ref_fp4_lg.size());
                    require(std::isfinite(c_fp4) && c_fp4 > 0.9999 && argmax_vec(got_fp4) == argmax_vec(ref_fp4_lg),
                            "A: TP=2 restored MLA_FP4 decode mismatch cos=" + std::to_string(c_fp4));
                }
                // Test sequential completed restores #1 (F32, idx_i8=false, pos=6) -> #2 (F32, idx_i8=true, pos=6)
                // WITHOUT reset() (proving restore_agreed clears after restore #1 completes!), plus mismatch rejection!
                {
                    std::unique_ptr<maya::e2e::gpu_model> r0, r1;
                    std::unique_ptr<maya::exec::MultiGpuAllReduce> cm;
                    std::vector<maya::e2e::ds4_tp_stage_exec> st;
                    make_tp2_pair(*ops_r, false, r0, r1, cm, st);
                    r0->load_state(f32_s0.data(), f32_s0.size());
                    r1->load_state(f32_s1.data(), f32_s1.size());
                    require(!r0->indexer_quant() && !r1->indexer_quant(),
                            "A: TP=2 restore #1 must preserve idx_i8=false");
                    std::vector<float> got_f32;
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_r, st, &rp_probe, 1u, false, false, true, nullptr, &got_f32, nullptr, false);
                    const double c_f32 = cosine_sim(ref_f32_lg.data(), got_f32.data(), ref_f32_lg.size());
                    require(std::isfinite(c_f32) && c_f32 > 0.9999 && argmax_vec(got_f32) == argmax_vec(ref_f32_lg),
                            "A: TP=2 restored F32 decode mismatch cos=" + std::to_string(c_f32));

                    // Completed restore #2 at the EXACT SAME pos=6 with DIFFERENT indexer mode (idx_i8=true)!
                    r0->load_state(f32_ik_s0.data(), f32_ik_s0.size());
                    r1->load_state(f32_ik_s1.data(), f32_ik_s1.size());
                    require(r0->indexer_quant() && r1->indexer_quant(),
                            "A: TP=2 sequential restore #2 at same pos must adopt idx_i8=true after restore #1 cleared restore_agreed");
                    std::vector<float> got_f32_ik;
                    maya::e2e::run_ds4_multigroup_tp_step(*ops_r, st, &rp_probe, 1u, false, false, true, nullptr, &got_f32_ik, nullptr, false);
                    const double c_f32_ik = cosine_sim(ref_f32_ik_lg.data(), got_f32_ik.data(), ref_f32_ik_lg.size());
                    require(std::isfinite(c_f32_ik) && c_f32_ik > 0.9999 && argmax_vec(got_f32_ik) == argmax_vec(ref_f32_ik_lg),
                            "A: TP=2 sequential restore #2 decode mismatch cos=" + std::to_string(c_f32_ik));

                    // Now test cross-rank restore mismatch: rank 0 loads F32, rank 1 attempts MLA_FP4 -> MUST throw & latch!
                    std::unique_ptr<maya::e2e::gpu_model> x0, x1;
                    std::unique_ptr<maya::exec::MultiGpuAllReduce> xcm;
                    std::vector<maya::e2e::ds4_tp_stage_exec> xst;
                    make_tp2_pair(*ops_r, false, x0, x1, xcm, xst);
                    x0->load_state(f32_s0.data(), f32_s0.size());
                    bool threw_x = false;
                    try {
                        x1->load_state(fp4_s1.data(), fp4_s1.size());
                    } catch (const std::runtime_error &e) {
                        threw_x = (std::string(e.what()).find("mismatch across ranks") != std::string::npos);
                    }
                    require(threw_x, "A: TP=2 cross-rank restore format mismatch must throw exact error");
                    // Group must now require reset before running!
                    bool threw_nr = false;
                    try {
                        std::vector<float> dummy;
                        maya::e2e::run_ds4_multigroup_tp_step(*ops_r, xst, &rp_probe, 1u, false, false, true, nullptr, &dummy, nullptr, false);
                    } catch (const std::runtime_error &e) {
                        threw_nr = (std::string(e.what()).find("requires reset") != std::string::npos);
                    }
                    require(threw_nr, "A/E: partial TP=2 restore failure must latch needs_reset until reset()");
                    x0->reset(); x1->reset();
                }
            }
            fs::remove(cr2_gguf, ec);
        }

        std::cout << "[PASS] Test 8a[5]: P0-4+P0-5+A+C+D+P1-6+P1-7 deterministic budgets & inspected proposals/modes, "
                     "mismatch error string, empty-rank GPU+RAM, observed CpuRamExpertLane (cpu_evals="
                  << observed_cpu_ram_evals << "), per-layer AR sites, TP verify rollback, & per-slot TP graphs\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 8a TP2 leaked");

    // P1-6: Live 8-GPU DS4 GGUF TP=8 output parity (runs automatically when >= 8 GPUs visible!).
    if (n_dev >= 8) {
        for (bool rep : {true, false}) {
            maya::exec::module_backend_options opt{};
            opt.model_path = gguf_path.string(); opt.backend_name = kGpuBackendName;
            opt.gpu_ops = ops_tbl; opt.devices = {0, 1, 2, 3, 4, 5, 6, 7}; opt.repeatable = rep;
            maya::exec::loaded_module_info info{};
            auto be = maya::exec::make_module_backend(opt, &info);
            require(info.tp_live_allreduce && info.tp_degree == 8u,
                    "8-GPU DS4 GGUF must enable live TP=8 (got mode=" + info.execution_mode +
                        " tp_degree=" + std::to_string(info.tp_degree) + ")");
            std::vector<float> pf;
            std::vector<uint32_t> dt;
            std::vector<std::vector<float>> dl;
            run_be(*be, pf, dt, dl);
            const auto &base_pf = rep ? ref_pf : ref_fast_pf;
            const auto &base_dt = rep ? ref_dt : ref_fast_dt;
            const auto &base_dl = rep ? ref_dl : ref_fast_dl;
            const double pf_cos = cosine_sim(base_pf.data(), pf.data(), pf.size());
            double min_dc = 1.0;
            for (size_t s = 0; s < 4u; ++s) {
                const double dc = cosine_sim(base_dl[s].data(), dl[s].data(), dl[s].size());
                min_dc = std::min(min_dc, dc);
                require(dc > (rep ? 0.99999 : 0.995) && dt[s] == base_dt[s],
                        "8-GPU DS4 GGUF TP=8 decode mismatch rep=" + std::to_string(rep ? 1 : 0) +
                            " step=" + std::to_string(s) + " cos=" + std::to_string(dc));
            }
            require(pf_cos > (rep ? 0.99999 : 0.999) && argmax_vec(pf) == argmax_vec(base_pf),
                    "8-GPU DS4 GGUF TP=8 prefill mismatch rep=" + std::to_string(rep ? 1 : 0) +
                        " cos=" + std::to_string(pf_cos));
            std::cout << "[PASS] Test 8a-TP8: Live 8-GPU DS4 GGUF TP=8 (" << (rep ? "repeatable" : "fast")
                      << ", pf_cos=" << pf_cos << ", min_dec_cos=" << min_dc
                      << ", 4/4 greedy exact, transport=" << info.tp_transport << ")\n";
        }
        require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 8a TP8 leaked");
    }
    fs::remove(gguf_path, ec);

    // 8b. #2334 468K Exact End-of-List Recall Proof on 2 visible CUDA GPUs (dev 0 + dev 1):
    //     Full production geometry: N_KEYS=468,000, D=576 (512 NVFP4 latent + 64 FP16 k_pe),
    //     H=64 (TP2 -> 32 distinct heads/GPU), IH=32, ID=128 (idx_i8 + dp4a), cand_blk=8, cand_topk=2048
    //     (58,500 blocks via radix cand_blocks), TOPK=512, MlaFp4ColdPager O_DIRECT spill + T=10
    //     batched reload, D=576 MLA_FP4 sparse-MLA TC, per-query causal bounds, and ExactFp64 pre-indexer AR!
    {
        const fs::path r_cold_dir = fs::temp_directory_path() / "maya_n2_468k_recall_cold";
        fs::remove_all(r_cold_dir, ec);
        fs::create_directories(r_cold_dir);

        const int32_t N_KEYS   = 468000;
        const int32_t D        = 576;
        const int32_t RD       = 64;
        const int32_t H_FULL   = 64;
        const int32_t H_LOCAL  = 32;  // TP=2 across dev 0 and dev 1
        const int32_t IH       = 32;
        const int32_t ID       = 128;
        const int32_t CBLK     = 8;
        const int32_t CTOPK    = 2048;
        const int32_t TOPK     = 512;
        const int32_t N_PROBES = 10;
        const int32_t probe_pos0 = N_KEYS - N_PROBES;  // query p has causal limit [0 .. probe_pos0 + p] inclusive!
        const float   attn_sc  = 1.0f / std::sqrt(static_cast<float>(D));
        const size_t  i8_rb    = maya::kv::idx_i8_row_bytes(ID);
        const size_t  fp4_rb   = maya::kv::mla_fp4_cold_row_bytes(D - RD, RD);

        // 10 planted end-of-list needles at the exact per-query causal frontier [467,990 .. 467,999]!
        // Needle p is valid for query p (and later), and STRICTLY FUTURE for all queries < p!
        int32_t needle_pos[N_PROBES];
        for (int32_t p = 0; p < N_PROBES; ++p) needle_pos[p] = probe_pos0 + p;

        // Construct orthogonal unit-norm signatures for the 10 needles in ID=128 indexer space
        // and distinct signatures in D=576 MLA KV space (including the tail k_pe dims 512..575!).
        xorshift32 rng{0x23344680u};
        std::vector<uint8_t> h_ik_i8(static_cast<size_t>(N_KEYS) * i8_rb, 0u);
        std::vector<float>   bg_k(ID);
        // Fill 468,000 keys using 64 tiled deterministic background patterns (fast setup + realistic variance).
        std::vector<std::vector<uint8_t>> bg_pool(64u, std::vector<uint8_t>(i8_rb, 0u));
        for (size_t p = 0; p < 64u; ++p) {
            for (int32_t d = 0; d < ID; ++d) bg_k[d] = rng.uniform(-0.18f, 0.18f);
            maya::kv::idx_i8_encode_row_host(ID, bg_k.data(), bg_pool[p].data());
        }
        for (int32_t k = 0; k < N_KEYS; ++k) {
            std::memcpy(h_ik_i8.data() + static_cast<size_t>(k) * i8_rb, bg_pool[static_cast<size_t>(k) & 63u].data(),
                        i8_rb);
        }

        // Plant each needle key with a shared future-distractor subspace so needle p+1 scores HIGHER than needle p
        // for query p - proving per-query causal masking rejects future needle p+1 while selecting needle p!
        std::vector<std::vector<float>> needle_iq_r0(N_PROBES, std::vector<float>(static_cast<size_t>(IH) * ID, 0.0f));
        std::vector<std::vector<float>> needle_iq_r1(N_PROBES, std::vector<float>(static_cast<size_t>(IH) * ID, 0.0f));
        std::vector<std::vector<float>> needle_nk_ref(N_PROBES, std::vector<float>(ID, 0.0f));
        std::vector<std::vector<float>> needle_kv_f32(N_PROBES, std::vector<float>(D, 0.0f));
        std::vector<std::vector<float>> needle_q_f32(N_PROBES, std::vector<float>(static_cast<size_t>(H_FULL) * D, 0.0f));
        for (int32_t p = 0; p < N_PROBES; ++p) {
            const int32_t d_base = p * 12;
            std::vector<float> nk(ID, 0.0f);
            for (int32_t j = 0; j < 12; ++j) nk[d_base + j] = (j & 1) ? -1.0f : 1.0f;
            // Also give needle p a stronger copy of needle (p-1)'s subspace (1.5x) so query p-1 would wrongly
            // pick future needle p if per-query causal bounds failed!
            std::vector<float> key_p = nk;
            if (p > 0) {
                const int32_t prev_base = (p - 1) * 12;
                for (int32_t j = 0; j < 12; ++j) key_p[prev_base + j] = ((j & 1) ? -1.0f : 1.0f) * 1.5f;
            }
            needle_nk_ref[p] = nk;
            maya::kv::idx_i8_encode_row_host(ID, key_p.data(),
                                             h_ik_i8.data() + static_cast<size_t>(needle_pos[p]) * i8_rb);
            // Plant a near-miss distractor earlier in the 468K context (scaled by 0.92 so BF16 noise would threaten it).
            std::vector<float> dk(ID, 0.0f);
            for (int32_t j = 0; j < 12; ++j) dk[d_base + j] = nk[d_base + j] * 0.92f;
            maya::kv::idx_i8_encode_row_host(ID, dk.data(),
                                             h_ik_i8.data() + static_cast<size_t>(10000 + p * 7777) * i8_rb);

            // Split pre-indexer query across REAL GPU 0 and GPU 1 with large cancelling offset (257 + (-256) = +1):
            // BF16 rounds 257 -> 256 (destroying the +/-1 signal), whereas real multi-rank ExactFp64 AllReduce
            // across GPU 0 and GPU 1 recovers nk bit-exactly!
            std::vector<float> r0_part(ID), r1_part(ID);
            for (int32_t d = 0; d < ID; ++d) {
                const float big = 256.0f * ((d & 1) ? -1.0f : 1.0f);
                r0_part[d] = big + nk[d];  // +/-257 where nk != 0
                r1_part[d] = -big;         // -/+256
            }
            for (int32_t ih = 0; ih < IH; ++ih) {
                std::memcpy(needle_iq_r0[p].data() + static_cast<size_t>(ih) * ID, r0_part.data(),
                            static_cast<size_t>(ID) * sizeof(float));
                std::memcpy(needle_iq_r1[p].data() + static_cast<size_t>(ih) * ID, r1_part.data(),
                            static_cast<size_t>(ID) * sizeof(float));
            }

            // Plant distinct MLA_FP4 KV vector for needle p (using both latent [0..511] AND k_pe [512..575]!).
            for (int32_t d = 0; d < D; ++d) {
                const float phase = static_cast<float>((p + 1) * (d + 3));
                needle_kv_f32[p][d] = 0.6f * std::sin(phase * 0.13f);
            }
            // Give needle p a unique strong k_pe signature in dims [512..575] (warp-remainder band!).
            for (int32_t d = 512; d < 576; ++d) {
                needle_kv_f32[p][d] = ((d - 512) / 6 == p) ? 2.5f : -0.1f;
            }
            // Give EVERY head h in [0..63] a DISTINCT query (head-dependent weighting + perturbation across
            // both rank 0 heads 0..31 and rank 1 heads 32..63!) so all 64 heads are independently verified!
            for (int32_t h = 0; h < H_FULL; ++h) {
                float *qd = needle_q_f32[p].data() + static_cast<size_t>(h) * D;
                const float h_gain = 1.6f + 0.03f * static_cast<float>(h);
                for (int32_t d = 0; d < D; ++d) {
                    const float h_mod = 0.08f * std::cos(static_cast<float>((h + 1) * (d + 5)) * 0.17f);
                    qd[d] = h_gain * needle_kv_f32[p][d] + h_mod;
                }
            }
        }

        // Open 2-GPU backend (dev 0 and dev 1) and run the real 468K pipeline across TP=2!
        q4::gpu_backend_options gopt{};
        gopt.devices    = {0, 1};
        gopt.repeatable = false;
        auto ops = q4::open_backend(ops_tbl, gopt);

        // Spill all 468,000 MLA_FP4 rows to Direct-I/O NVMe via MlaFp4ColdPager (117,000 blocks of 4 rows = 209.7 MB)!
        maya::kv::GpuStore ckv_host_store;
        ckv_host_store.configure_custom_row_bytes(MAYA_KV_MLA_FP4, D, fp4_rb, 64u);
        q4_launch l0{0, q4_queue_compute, {}};
        l0.mode.fast = 1; l0.mode.any_fast = 1; l0.mode.prompt_fast = 1;
        q4_launch l1{1, q4_queue_compute, {}};
        l1.mode.fast = 1; l1.mode.any_fast = 1; l1.mode.prompt_fast = 1;

        ckv_host_store.ensure_capacity(*ops, 0, l0, static_cast<uint32_t>(N_KEYS), 0u);
        std::vector<uint8_t> h_ckv_fp4(static_cast<size_t>(N_KEYS) * fp4_rb, 0u);
        std::vector<float>   bg_kv(D, 0.0f);
        std::vector<uint8_t> bg_fp4(fp4_rb, 0u);
        for (int32_t d = 0; d < D; ++d) bg_kv[d] = rng.uniform(-0.08f, 0.08f);
        maya::kv::mla_fp4_pack_combined_row_host(D, RD, bg_kv.data(), bg_fp4.data());
        for (int32_t k = 0; k < N_KEYS; ++k) {
            std::memcpy(h_ckv_fp4.data() + static_cast<size_t>(k) * fp4_rb, bg_fp4.data(), fp4_rb);
        }
        for (int32_t p = 0; p < N_PROBES; ++p) {
            maya::kv::mla_fp4_pack_combined_row_host(
                D, RD, needle_kv_f32[p].data(),
                h_ckv_fp4.data() + static_cast<size_t>(needle_pos[p]) * fp4_rb);
        }
        ckv_host_store.upload_row_range(*ops, l0, 0u, static_cast<uint32_t>(N_KEYS), h_ckv_fp4.data());

        maya::kv::MlaFp4ColdPager pager;
        maya::kv::GpuStore::ColdSpillConfig ccfg{};
        ccfg.path             = (r_cold_dir / "ds4_468k_mla_fp4.kv").string();
        ccfg.block_rows       = 4u;
        ccfg.warm_cache_bytes = 8ull << 20;
        ccfg.direct_io        = true;
        ccfg.remove_on_close  = true;
        pager.configure(D, RD, ccfg, ops.get(), 0);
        pager.spill_ready_blocks(*ops, l0, ckv_host_store, static_cast<uint32_t>(N_KEYS));
        require(pager.spilled_blocks() == static_cast<uint32_t>(N_KEYS / 4),
                "Expected 117,000 spilled MLA_FP4 blocks for 468K context");

        // Upload 468,000 idx_i8 keys + T=10 cancelling partial queries to GPU 0 and GPU 1, then run a REAL
        // multi-rank ExactFp64 MultiGpuAllReduce (P1-7: 257 + (-256) on GPU 0 + GPU 1) before __dp4a scoring!
        const size_t iq_n = static_cast<size_t>(N_PROBES) * IH * ID;
        void *d_ik    = ops->alloc(0, h_ik_i8.size(), q4_mem::device);
        void *d_iq    = ops->alloc(0, iq_n * sizeof(float), q4_mem::device);
        void *d_iq_r1 = ops->alloc(1, iq_n * sizeof(float), q4_mem::device);
        void *d_iw    = ops->alloc(0, static_cast<size_t>(N_PROBES) * IH * sizeof(float), q4_mem::device);
        void *d_sc    = ops->alloc(0, static_cast<size_t>(N_PROBES) * N_KEYS * sizeof(float), q4_mem::device);
        void *d_bm    = ops->alloc(0, static_cast<size_t>(N_PROBES) * N_KEYS * sizeof(float), q4_mem::device);
        void *d_cand  = ops->alloc(0, static_cast<size_t>(N_PROBES) * CTOPK * sizeof(int32_t), q4_mem::device);
        void *d_sc2   = ops->alloc(0, static_cast<size_t>(N_PROBES) * CTOPK * CBLK * sizeof(float), q4_mem::device);
        void *d_topk  = ops->alloc(0, static_cast<size_t>(N_PROBES) * TOPK * sizeof(int32_t), q4_mem::device);

        std::vector<float> h_iq_r0_all(iq_n);
        std::vector<float> h_iq_r1_all(iq_n);
        for (int32_t p = 0; p < N_PROBES; ++p) {
            std::memcpy(h_iq_r0_all.data() + static_cast<size_t>(p) * IH * ID, needle_iq_r0[p].data(),
                        static_cast<size_t>(IH) * ID * sizeof(float));
            std::memcpy(h_iq_r1_all.data() + static_cast<size_t>(p) * IH * ID, needle_iq_r1[p].data(),
                        static_cast<size_t>(IH) * ID * sizeof(float));
        }
        std::vector<float> h_iw_all(static_cast<size_t>(N_PROBES) * IH, 1.0f / static_cast<float>(IH));

        // First demonstrate live 2-GPU BF16 AllReduce loses the 257+(-256)=+1 cancellation signal,
        // then run live 2-GPU ExactFp64 AllReduce which recovers every needle bit-exactly!
        {
            void *d_bf0 = ops->alloc(0, iq_n * sizeof(float), q4_mem::device);
            void *d_bf1 = ops->alloc(1, iq_n * sizeof(float), q4_mem::device);
            ops->copy(l0, d_bf0, h_iq_r0_all.data(), iq_n * sizeof(float));
            ops->copy(l1, d_bf1, h_iq_r1_all.data(), iq_n * sizeof(float));
            ops->sync(l0);
            ops->sync(l1);
            maya::exec::MultiGpuAllReduce comm_bf16(*ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/false);
            std::vector<const float *> bf_in  = {static_cast<const float *>(d_bf0), static_cast<const float *>(d_bf1)};
            std::vector<float *>       bf_out = {static_cast<float *>(d_bf0), static_cast<float *>(d_bf1)};
            comm_bf16.all_reduce_bf16(bf_in, bf_out, static_cast<uint64_t>(iq_n));
            ops->sync(l0);
            ops->sync(l1);
            std::vector<float> h_bf_res(ID, 0.0f);
            ops->copy(l0, h_bf_res.data(), d_bf0, static_cast<size_t>(ID) * sizeof(float));
            ops->sync(l0);
            float bf_err = 0.0f;
            for (int32_t d = 0; d < ID; ++d) bf_err = std::max(bf_err, std::fabs(h_bf_res[d] - needle_nk_ref[0][d]));
            require(bf_err >= 0.99f,
                    "Expected BF16 AllReduce to lose +/-1 signal on 257+(-256), got max_err=" + std::to_string(bf_err));
            ops->sync(l0);
            ops->sync(l1);
            ops->release(0, d_bf0, q4_mem::device);
            ops->release(1, d_bf1, q4_mem::device);
        }

        ops->copy(l0, d_ik, h_ik_i8.data(), h_ik_i8.size());
        ops->copy(l0, d_iq, h_iq_r0_all.data(), iq_n * sizeof(float));
        ops->copy(l1, d_iq_r1, h_iq_r1_all.data(), iq_n * sizeof(float));
        ops->copy(l0, d_iw, h_iw_all.data(), h_iw_all.size() * sizeof(float));
        ops->sync(l0);
        ops->sync(l1);
        {
            maya::exec::MultiGpuAllReduce comm_fp64(*ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/true);
            std::vector<float *> ar_ptrs = {static_cast<float *>(d_iq), static_cast<float *>(d_iq_r1)};
            comm_fp64.all_reduce_sum(ar_ptrs, static_cast<uint64_t>(iq_n), /*broadcast=*/true);
            ops->sync(l0);
            ops->sync(l1);
            std::vector<float> h_fp64_res(ID, 0.0f);
            ops->copy(l0, h_fp64_res.data(), d_iq, static_cast<size_t>(ID) * sizeof(float));
            ops->sync(l0);
            float fp64_err = 0.0f;
            for (int32_t d = 0; d < ID; ++d) {
                fp64_err = std::max(fp64_err, std::fabs(h_fp64_res[d] - needle_nk_ref[0][d]));
            }
            require(fp64_err == 0.0f,
                    "Expected real multi-rank ExactFp64 AllReduce to recover 257+(-256) bit-exactly, got max_err=" +
                        std::to_string(fp64_err) + " res0=" + std::to_string(h_fp64_res[0]) +
                        " exp0=" + std::to_string(needle_nk_ref[0][0]));
        }

        // Step 1: Full 468K __dp4a idx_i8 scoring (mode=2) with per-query causal bounds!
        q4a_ds4 isc{};
        isc.op = q4_ds4_index_score; isc.T = N_PROBES; isc.IH = IH; isc.ID = ID; isc.n_keys = N_KEYS;
        isc.pos0 = probe_pos0; isc.ratio = 1; isc.score_stride = N_KEYS; isc.kv_cap = N_KEYS;
        isc.kv_fmt = 3; isc.mode = 2;  // __dp4a!
        isc.x = static_cast<const float *>(d_iq); isc.x2 = static_cast<const float *>(d_iw);
        isc.x3 = static_cast<const float *>(d_ik); isc.scores = static_cast<float *>(d_sc);
        ops->ds4_ext(l0, isc);

        // Step 2: Radix cand_blocks (cand_topk=2048 over 58,500 blocks).
        q4a_ds4 cb{};
        cb.op = q4_ds4_cand_blocks; cb.T = N_PROBES; cb.pos0 = probe_pos0; cb.ratio = 1;
        cb.cand_blk = CBLK; cb.cand_topk = CTOPK; cb.score_stride = N_KEYS; cb.cand_stride = CTOPK;
        cb.x = static_cast<const float *>(d_sc); cb.out = static_cast<float *>(d_bm);
        cb.sel_out = static_cast<int32_t *>(d_cand);
        ops->ds4_ext(l0, cb);

        // Step 3: Candidate-restricted __dp4a idx_i8 scoring (mode=3) + index_topk (TOPK=512).
        q4a_ds4 isc2 = isc;
        isc2.n_keys = CTOPK * CBLK; isc2.score_stride = CTOPK * CBLK;
        isc2.cand_blk = CBLK; isc2.cand_topk = CTOPK; isc2.cand_stride = CTOPK;
        isc2.mode = 3;  // candidate-restricted + __dp4a!
        isc2.sel_in = static_cast<const int32_t *>(d_cand); isc2.scores = static_cast<float *>(d_sc2);
        ops->ds4_ext(l0, isc2);

        q4a_ds4 tk{};
        tk.op = q4_ds4_index_topk; tk.T = N_PROBES; tk.pos0 = probe_pos0; tk.ratio = 1;
        tk.top_k = TOPK; tk.cand_blk = CBLK; tk.cand_topk = CTOPK;
        tk.score_stride = CTOPK * CBLK; tk.topk_stride = TOPK; tk.cand_stride = CTOPK;
        tk.mode = 1; tk.scores = static_cast<float *>(d_sc2);
        tk.sel_in = static_cast<const int32_t *>(d_cand); tk.sel_out = static_cast<int32_t *>(d_topk);
        ops->ds4_ext(l0, tk);
        ops->sync(l0);

        std::vector<int32_t> h_topk(static_cast<size_t>(N_PROBES) * TOPK);
        ops->copy(l0, h_topk.data(), d_topk, h_topk.size() * sizeof(int32_t));
        ops->sync(l0);

        // Deduplicate & reload selected cold MLA_FP4 rows via MlaFp4ColdPager (T=10 batched reload!).
        std::vector<int32_t> unique_rows;
        for (int32_t r : h_topk) if (r >= 0 && r < N_KEYS) unique_rows.push_back(r);
        std::sort(unique_rows.begin(), unique_rows.end());
        unique_rows.erase(std::unique(unique_rows.begin(), unique_rows.end()), unique_rows.end());

        std::vector<int32_t> h_remap(h_topk.size(), -1);
        for (size_t i = 0; i < h_topk.size(); ++i) {
            if (h_topk[i] >= 0) {
                auto it = std::lower_bound(unique_rows.begin(), unique_rows.end(), h_topk[i]);
                if (it != unique_rows.end() && *it == h_topk[i]) {
                    h_remap[i] = static_cast<int32_t>(it - unique_rows.begin());
                }
            }
        }

        maya::kv::ColdKvDmaPrefetcher prefetcher0, prefetcher1;
        const auto ticket0 = pager.reload_selected_rows_async(
            *ops, 0, l0, ckv_host_store, unique_rows.data(), static_cast<uint32_t>(unique_rows.size()), prefetcher0);
        const auto ticket1 = pager.reload_selected_rows_async(
            *ops, 1, l1, ckv_host_store, unique_rows.data(), static_cast<uint32_t>(unique_rows.size()), prefetcher1);
        require(ticket0.dev_ptr != nullptr && ticket1.dev_ptr != nullptr, "MlaFp4ColdPager reload returned null");

        // Step 4: Run TP=2 D=576 MLA_FP4 sparse-MLA TC across GPU 0 (heads 0..31) and GPU 1 (heads 32..63)!
        std::vector<float> h_win(static_cast<size_t>(1 + N_PROBES) * D, 0.0f);
        std::vector<float> h_q0(static_cast<size_t>(N_PROBES) * H_LOCAL * D);
        std::vector<float> h_q1(static_cast<size_t>(N_PROBES) * H_LOCAL * D);
        for (int32_t p = 0; p < N_PROBES; ++p) {
            std::memcpy(h_q0.data() + static_cast<size_t>(p) * H_LOCAL * D,
                        needle_q_f32[p].data(), static_cast<size_t>(H_LOCAL) * D * sizeof(float));
            std::memcpy(h_q1.data() + static_cast<size_t>(p) * H_LOCAL * D,
                        needle_q_f32[p].data() + static_cast<size_t>(H_LOCAL) * D,
                        static_cast<size_t>(H_LOCAL) * D * sizeof(float));
        }

        auto run_tp_rank_attn = [&](int dev_i, const q4_launch &li, const std::vector<float> &hq,
                                    const void *d_kv_reloaded, std::vector<float> &out_h) {
            void *dq  = ops->alloc(dev_i, hq.size() * sizeof(float), q4_mem::device);
            void *dw  = ops->alloc(dev_i, h_win.size() * sizeof(float), q4_mem::device);
            void *dr  = ops->alloc(dev_i, h_remap.size() * sizeof(int32_t), q4_mem::device);
            void *dout = ops->alloc(dev_i, hq.size() * sizeof(float), q4_mem::device);
            // P1-7: Poison recall attention output with NaN BEFORE launch so unwritten outputs cannot slip through!
            const std::vector<float> nan_poison(hq.size(), std::numeric_limits<float>::quiet_NaN());
            ops->copy(li, dout, nan_poison.data(), nan_poison.size() * sizeof(float));
            ops->copy(li, dq, hq.data(), hq.size() * sizeof(float));
            ops->copy(li, dw, h_win.data(), h_win.size() * sizeof(float));
            ops->copy(li, dr, h_remap.data(), h_remap.size() * sizeof(int32_t));
            q4a_ds4 sa{};
            sa.op = q4_ds4_sparse_attn; sa.mode = 1;  // D=576 MLA_FP4 Sparse-MLA TC!
            sa.T = N_PROBES; sa.H = H_LOCAL; sa.D = D; sa.rd = RD;
            sa.win = 1; sa.pos0 = probe_pos0; sa.ratio = 1; sa.top_k = TOPK; sa.topk_stride = TOPK;
            sa.kv_cap = static_cast<int32_t>(unique_rows.size()); sa.kv_fmt = 4; sa.sel_packed = 0;
            sa.attn_scale = attn_sc;
            sa.x = static_cast<const float *>(dq); sa.x2 = static_cast<const float *>(dw);
            sa.x3 = static_cast<const float *>(d_kv_reloaded); sa.sel_in = static_cast<const int32_t *>(dr);
            sa.out = static_cast<float *>(dout);
            ops->ds4_ext(li, sa);
            ops->sync(li);
            out_h.resize(hq.size());
            ops->copy(li, out_h.data(), dout, hq.size() * sizeof(float));
            ops->sync(li);
            ops->release(dev_i, dq, q4_mem::device);
            ops->release(dev_i, dw, q4_mem::device);
            ops->release(dev_i, dr, q4_mem::device);
            ops->release(dev_i, dout, q4_mem::device);
        };

        std::vector<float> out0, out1;
        run_tp_rank_attn(0, l0, h_q0, ticket0.dev_ptr, out0);
        run_tp_rank_attn(1, l1, h_q1, ticket1.dev_ptr, out1);

        // Compute exact FP64 per-head reference over the unfolded reloaded MLA_FP4 rows for ALL 64 distinct heads!
        std::vector<float> unique_unfold(unique_rows.size() * static_cast<size_t>(D), 0.0f);
        for (size_t ui = 0u; ui < unique_rows.size(); ++ui) {
            const int32_t orig_r = unique_rows[ui];
            require(maya::kv::mla_fp4_unfold_combined_row_host(
                        D, RD, h_ckv_fp4.data() + static_cast<size_t>(orig_r) * fp4_rb,
                        unique_unfold.data() + ui * static_cast<size_t>(D)) == 0,
                    "Test 8b: unfold reloaded unique row failed");
        }

        int exact_hits = 0;
        double min_needle_cos = 1.0;
        double min_head_ref_cos = 1.0;
        for (int32_t p = 0; p < N_PROBES; ++p) {
            const int32_t clen_p = probe_pos0 + p + 1;
            const int32_t top1_key = h_topk[static_cast<size_t>(p) * TOPK + 0];
            // Verify per-query causal bound: every selected key must satisfy 0 <= k < clen_p!
            for (int32_t s = 0; s < TOPK; ++s) {
                const int32_t k = h_topk[static_cast<size_t>(p) * TOPK + s];
                require(k >= 0 && k < clen_p,
                        "P1-7: causal bound violated on probe p=" + std::to_string(p) +
                            " selected key=" + std::to_string(k) + " (clen=" + std::to_string(clen_p) + ")");
            }
            const bool idx_hit = (top1_key == needle_pos[p]);

            // Verify ALL 32 heads on Rank 0 AND ALL 32 heads on Rank 1 against exact per-head FP64 reference
            // AND verify needle recovery including k_pe tail dims [512..575]!
            bool all_heads_ok = true;
            for (int32_t h = 0; h < H_FULL; ++h) {
                const float *qr = needle_q_f32[p].data() + static_cast<size_t>(h) * D;
                double mx = -std::numeric_limits<double>::infinity();
                std::vector<double> scs;
                std::vector<const float *> rows;
                scs.reserve(TOPK + 1u);
                rows.reserve(TOPK + 1u);
                // 1 window row (all zeros)
                {
                    const float *kr = h_win.data() + static_cast<size_t>(p + 1) * D;
                    double dot = 0.0;
                    for (int32_t d = 0; d < D; ++d) dot += static_cast<double>(qr[d]) * kr[d];
                    const double sc = dot * attn_sc;
                    mx = std::max(mx, sc);
                    scs.push_back(sc);
                    rows.push_back(kr);
                }
                for (int32_t s = 0; s < TOPK; ++s) {
                    const int32_t ui = h_remap[static_cast<size_t>(p) * TOPK + s];
                    if (ui < 0 || ui >= static_cast<int32_t>(unique_rows.size())) continue;
                    const float *kr = unique_unfold.data() + static_cast<size_t>(ui) * D;
                    double dot = 0.0;
                    for (int32_t d = 0; d < D; ++d) dot += static_cast<double>(qr[d]) * kr[d];
                    const double sc = dot * attn_sc;
                    mx = std::max(mx, sc);
                    scs.push_back(sc);
                    rows.push_back(kr);
                }
                double lsum = 0.0;
                std::vector<double> acc(D, 0.0);
                for (size_t j = 0u; j < rows.size(); ++j) {
                    const double w = std::exp(scs[j] - mx);
                    lsum += w;
                    for (int32_t d = 0; d < D; ++d) acc[d] += w * rows[j][d];
                }
                std::vector<float> ref_h(D, 0.0f);
                for (int32_t d = 0; d < D; ++d) ref_h[d] = static_cast<float>(acc[d] / lsum);

                const float *got_h = (h < H_LOCAL)
                                         ? (out0.data() + (static_cast<size_t>(p) * H_LOCAL + h) * D)
                                         : (out1.data() + (static_cast<size_t>(p) * H_LOCAL + (h - H_LOCAL)) * D);
                // P1-7: Assert std::isfinite on EVERY output element and cosine so NaN can never bypass ch <= limit!
                for (int32_t d = 0; d < D; ++d) {
                    require(std::isfinite(got_h[d]),
                            "P1-7: non-finite recall attention output p=" + std::to_string(p) +
                                " h=" + std::to_string(h) + " d=" + std::to_string(d));
                }
                const double ch_ref = cosine_sim(got_h, ref_h.data(), D);
                const double ch_ndl = cosine_sim(got_h, needle_kv_f32[p].data(), D);
                require(std::isfinite(ch_ref) && std::isfinite(ch_ndl),
                        "P1-7: non-finite recall cosine p=" + std::to_string(p) + " h=" + std::to_string(h));
                min_head_ref_cos = std::min(min_head_ref_cos, ch_ref);
                min_needle_cos   = std::min(min_needle_cos, ch_ndl);
                if (!(ch_ref > 0.9999) || !(ch_ndl > 0.995)) all_heads_ok = false;
            }
            if (idx_hit && all_heads_ok) ++exact_hits;
        }
        require(exact_hits == N_PROBES,
                "#2334 468K recall failed: " + std::to_string(exact_hits) + "/" + std::to_string(N_PROBES) +
                    " (min_head_ref_cos=" + std::to_string(min_head_ref_cos) +
                    " min_needle_cos=" + std::to_string(min_needle_cos) + ")");

        // Cleanup all allocations cleanly (0B leaked!).
        prefetcher0.release(ops.get(), 0);
        prefetcher1.release(ops.get(), 1);
        pager.release();
        ckv_host_store.release(*ops, 0);
        ops->release(0, d_ik, q4_mem::device);
        ops->release(0, d_iq, q4_mem::device);
        ops->release(1, d_iq_r1, q4_mem::device);
        ops->release(0, d_iw, q4_mem::device);
        ops->release(0, d_sc, q4_mem::device);
        ops->release(0, d_bm, q4_mem::device);
        ops->release(0, d_cand, q4_mem::device);
        ops->release(0, d_sc2, q4_mem::device);
        ops->release(0, d_topk, q4_mem::device);
        fs::remove_all(r_cold_dir, ec);

        std::cout << "[PASS] Test 8b: #2334 468K End-of-List Recall on 2-GPU TP=2 (visible_devs=" << n_dev
                  << ", D=576 MLA_FP4 + idx_i8 dp4a + radix cand_blocks + MlaFp4ColdPager T=10 reload + "
                     "Sparse-MLA TC + ExactFp64 pre-ix AR + 64 distinct heads + causal bounds): "
                  << exact_hits << "/" << N_PROBES << " EXACT (min_head_ref_cos=" << min_head_ref_cos
                  << ", min_needle_cos=" << min_needle_cos << ", unique_reloaded=" << unique_rows.size() << ")\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 8b leaked device memory");
}

// ---- Test 9: RC6 Fast Preallocated Double-Buffered Pinned Parallel FP64 AllReduce ----

void test_all_reduce_fp64_pinned(const maya_backend_ops_v1 *ops_tbl, int visible_devs) {
    require(visible_devs >= 2, "Test 9 requires >= 2 visible GPUs");

    std::vector<size_t> widths = {2u};
    if (visible_devs >= 4) widths.push_back(4u);

    constexpr size_t kSmallNf = 5120u;           // T = 1 (DS4 E = 5120)
    constexpr size_t kOddNf   = 5125u;           // unaligned SIMD tail check
    constexpr size_t kBigNf   = 512u * 5120u;    // T = 512 (2,621,440 floats)

    auto fill_rank_inputs = [](xorshift32 &rng, size_t W, size_t nf, std::vector<std::vector<float>> &h_in,
                               std::vector<float> &h_ref) {
        h_in.assign(W, std::vector<float>(nf, 0.0f));
        for (size_t r = 0u; r < W; ++r) {
            for (size_t i = 0u; i < nf; ++i) {
                h_in[r][i] = rng.uniform(-10.0f, 10.0f);
            }
        }
        // Inject IEEE-754 precision, cancellation, and signed-zero corner cases.
        if (nf >= 8u && W >= 2u) {
            h_in[0][0] = 257.0f;
            h_in[1][0] = -256.0f;
            for (size_t r = 2u; r < W; ++r) h_in[r][0] = 0.0f;

            for (size_t r = 0u; r < W; ++r) h_in[r][1] = -0.0f;

            h_in[0][2] = 16777216.0f;
            h_in[1][2] = 0.5f;
            if (W >= 4u) {
                h_in[2][2] = -16777216.0f;
                h_in[3][2] = 0.25f;
            }
            h_in[0][3] = 1e6f;
            h_in[1][3] = 1e-4f;
            if (W >= 4u) {
                h_in[2][3] = -1e6f;
                h_in[3][3] = 3e-4f;
            }
        }
        h_ref.assign(nf, 0.0f);
        for (size_t i = 0u; i < nf; ++i) {
            double acc = 0.0;
            for (size_t r = 0u; r < W; ++r) {
                acc += static_cast<double>(h_in[r][i]);
            }
            h_ref[i] = static_cast<float>(acc);
        }
    };

    for (size_t W : widths) {
        std::vector<int> devs(W);
        for (size_t r = 0u; r < W; ++r) devs[r] = static_cast<int>(r);

        q4::gpu_backend_options gopt{};
        gopt.devices    = devs;
        gopt.repeatable = false;
        auto ops = q4::open_backend(ops_tbl, gopt);

        std::vector<float *> d_a(W, nullptr);
        std::vector<float *> d_b(W, nullptr);
        std::vector<float *> d_big_a(W, nullptr);
        std::vector<float *> d_big_b(W, nullptr);
        for (size_t r = 0u; r < W; ++r) {
            d_a[r]     = static_cast<float *>(ops->alloc(devs[r], kOddNf * sizeof(float), q4_mem::device));
            d_b[r]     = static_cast<float *>(ops->alloc(devs[r], kOddNf * sizeof(float), q4_mem::device));
            d_big_a[r] = static_cast<float *>(ops->alloc(devs[r], kBigNf * sizeof(float), q4_mem::device));
            d_big_b[r] = static_cast<float *>(ops->alloc(devs[r], kBigNf * sizeof(float), q4_mem::device));
        }

        auto upload_bufs = [&](const std::vector<float *> &dsts, const std::vector<std::vector<float>> &srcs,
                               size_t nf) {
            for (size_t r = 0u; r < W; ++r) {
                ops->copy(q4_launch{devs[r], q4_queue_compute, {}}, dsts[r], srcs[r].data(), nf * sizeof(float));
            }
        };

        auto verify_exact = [&](const std::vector<float *> &bufs, const std::vector<float> &ref, size_t nf,
                                bool broadcast, const std::vector<std::vector<float>> *orig_nonroot,
                                const std::string &tag) {
            std::vector<float> got(nf, 0.0f);
            for (size_t r = 0u; r < W; ++r) {
                const q4_launch l{devs[r], q4_queue_compute, {}};
                ops->copy(l, got.data(), bufs[r], nf * sizeof(float));
                ops->sync(l);
                const std::vector<float> &expect = (broadcast || r == 0u) ? ref : (*orig_nonroot)[r];
                float max_abs = 0.0f;
                for (size_t i = 0u; i < nf; ++i) {
                    max_abs = std::max(max_abs, std::fabs(got[i] - expect[i]));
                }
                const bool bit_eq = (std::memcmp(got.data(), expect.data(), nf * sizeof(float)) == 0);
                require(max_abs == 0.0f && bit_eq,
                        "RC6 all_reduce_fp64_pinned mismatch (" + tag + ", W=" + std::to_string(W) +
                            ", rank=" + std::to_string(r) + ", max_abs=" + std::to_string(max_abs) + ")");
            }
        };

        {
            maya::exec::MultiGpuAllReduce comm(*ops, devs, /*root_rank=*/0, /*repeatable=*/false);
            maya::exec::ExpertWorkerPool  pool(4, /*numa_pin=*/false);
            xorshift32 rng{0x64640000u + static_cast<uint32_t>(W)};

            std::vector<std::vector<float>> in0, in1, in2;
            std::vector<float> ref0, ref1, ref2;

            // 1. Back-to-back T=1 (5120) burst exercising bank 0 -> bank 1 without host sync in between,
            //    followed by bank 0 reuse waiting ev_h2d[0].
            fill_rank_inputs(rng, W, kSmallNf, in0, ref0);
            fill_rank_inputs(rng, W, kSmallNf, in1, ref1);
            upload_bufs(d_a, in0, kSmallNf);
            upload_bufs(d_b, in1, kSmallNf);
            comm.all_reduce_fp64_pinned(d_a, kSmallNf, /*broadcast=*/true, nullptr);
            comm.all_reduce_fp64_pinned(d_b, kSmallNf, /*broadcast=*/true, &pool);
            verify_exact(d_a, ref0, kSmallNf, true, nullptr, "T=1_bank0_nopool");
            verify_exact(d_b, ref1, kSmallNf, true, nullptr, "T=1_bank1_pool");

            fill_rank_inputs(rng, W, kSmallNf, in2, ref2);
            upload_bufs(d_a, in2, kSmallNf);
            comm.all_reduce_fp64_pinned(d_a, kSmallNf, /*broadcast=*/true, nullptr);
            verify_exact(d_a, ref2, kSmallNf, true, nullptr, "T=1_bank0_reuse");

            // 2. Grow pinned double-buffered pool to T=512 (2,621,440 floats) and run 3 back-to-back
            //    calls exercising both banks, ExpertWorkerPool parallel reduction, and built-in TpWorkerPool.
            fill_rank_inputs(rng, W, kBigNf, in0, ref0);
            fill_rank_inputs(rng, W, kBigNf, in1, ref1);
            upload_bufs(d_big_a, in0, kBigNf);
            upload_bufs(d_big_b, in1, kBigNf);
            comm.all_reduce_fp64_pinned(d_big_a, kBigNf, /*broadcast=*/true, &pool);
            comm.all_reduce_fp64_pinned(d_big_b, kBigNf, /*broadcast=*/true, nullptr);
            verify_exact(d_big_a, ref0, kBigNf, true, nullptr, "T=512_bank1_pool");
            verify_exact(d_big_b, ref1, kBigNf, true, nullptr, "T=512_bank0_internal_pool");

            fill_rank_inputs(rng, W, kBigNf, in2, ref2);
            upload_bufs(d_big_a, in2, kBigNf);
            comm.all_reduce_fp64_pinned(d_big_a, kBigNf, /*broadcast=*/true, &pool);
            verify_exact(d_big_a, ref2, kBigNf, true, nullptr, "T=512_bank1_reuse");

            // 3. Odd tail size (5125) with broadcast=false (only root rank updated; peers untouched).
            fill_rank_inputs(rng, W, kOddNf, in0, ref0);
            upload_bufs(d_a, in0, kOddNf);
            comm.all_reduce_fp64_pinned(d_a, kOddNf, /*broadcast=*/false, &pool);
            verify_exact(d_a, ref0, kOddNf, false, &in0, "odd_5125_nobroadcast");

            // 4. Verify ExactFp64 (--repeatable) all_reduce_sum routes through fast pinned FP64 bit-exactly.
            maya::exec::MultiGpuAllReduce comm_rep(*ops, devs, /*root_rank=*/0, /*repeatable=*/true);
            fill_rank_inputs(rng, W, kSmallNf, in1, ref1);
            upload_bufs(d_b, in1, kSmallNf);
            comm_rep.all_reduce_sum(d_b, kSmallNf, /*broadcast=*/true);
            verify_exact(d_b, ref1, kSmallNf, true, nullptr, "repeatable_all_reduce_sum_5120");
            fill_rank_inputs(rng, W, kBigNf, in2, ref2);
            upload_bufs(d_big_b, in2, kBigNf);
            comm_rep.all_reduce_sum(d_big_b, kBigNf, /*broadcast=*/true);
            verify_exact(d_big_b, ref2, kBigNf, true, nullptr, "repeatable_all_reduce_sum_2621440");
        }

        for (size_t r = 0u; r < W; ++r) {
            ops->release(devs[r], d_a[r], q4_mem::device);
            ops->release(devs[r], d_b[r], q4_mem::device);
            ops->release(devs[r], d_big_a[r], q4_mem::device);
            ops->release(devs[r], d_big_b[r], q4_mem::device);
        }
        ops.reset();
        require(maya::e2e::gpu_model::global_live_allocs() == 0u,
                "RC6 Test 9 leaked device memory for W=" + std::to_string(W));
        std::cout << "[PASS] Test 9: RC6 all_reduce_fp64_pinned (W=" << W
                  << ", T=1 [5120], odd [5125], T=512 [2621440], double-buffered banks, pool/nopool, "
                     "broadcast/root-only, ExactFp64 all_reduce_sum): BIT-EXACT (max_abs=0.0, 0 leaks)\n";
    }
}

// ---- Test 11: Exact IEEE FP32 Wire Fast-1k + Cross-NUMA Zero-Copy Host-Mapped Fast-1k ----

void test_all_reduce_fp32_fast_and_hostmap(const maya_backend_ops_v1 *ops_tbl, int visible_devs) {
    require(visible_devs >= 2, "Test 11 requires >= 2 visible GPUs");
    maya::tp::q4g_tp_allreduce_check();

    std::vector<size_t> widths = {2u};
    if (visible_devs >= 4) widths.push_back(4u);

    constexpr size_t kSmallNf   = 5120u;  // DS4 E = 5120
    constexpr size_t kOddNf     = 5125u;  // unaligned tail
    constexpr size_t kMaxFp32Nf = 8192u;  // exact max FP32 fast-1k capacity
    constexpr size_t kOverMaxNf = 8193u;  // forces seamless fallback to all_reduce_fp64_pinned

    auto fill_precise_inputs = [](xorshift32 &rng, size_t W, size_t nf, uint32_t salt,
                                  std::vector<std::vector<float>> &h_in, std::vector<float> &h_ref) {
        h_in.assign(W, std::vector<float>(nf, 0.0f));
        for (size_t r = 0u; r < W; ++r) {
            for (size_t i = 0u; i < nf; ++i) {
                // Fine mantissa values in [-6, +6] where FP32 ULP at W=4 sum (<= 24) is <= 1.9e-6
                // (guaranteeing max_abs < 1e-5 vs FP64) while BF16 loses ~0.0156/rank (> 1e-2 total).
                const float base = 1.000123f + 0.000371f * static_cast<float>(r + 1u) +
                                   0.001739f * static_cast<float>((i + salt) & 31u);
                const float sign = ((i + r + salt) & 1u) ? -1.0f : 1.0f;
                const float mag  = ((i & 7u) == 0u) ? 4.015625f : 1.0f;
                h_in[r][i]       = sign * (mag + base) + rng.uniform(-0.25f, 0.25f);
            }
        }
        if (nf >= 5u && W >= 2u) {
            for (size_t r = 0u; r < W; ++r) {
                h_in[r][0] = 1.000123f + 0.000234f * static_cast<float>(r + salt);
                h_in[r][1] = -3.1415926f + 0.000789f * static_cast<float>(r + salt);
                h_in[r][2] = 5.015625f;  // exact half-ULP in BF16 (0.015625/rank -> >= 0.03125 error at W>=2)
                h_in[r][3] = 0.00012345f * static_cast<float>(r + 1u + salt);
                h_in[r][4] = 5.015625f + 0.000123f * static_cast<float>(r + 1u);
            }
        }
        h_ref.assign(nf, 0.0f);
        for (size_t i = 0u; i < nf; ++i) {
            double acc = 0.0;
            for (size_t r = 0u; r < W; ++r) {
                acc += static_cast<double>(h_in[r][i]);
            }
            h_ref[i] = static_cast<float>(acc);
        }
    };

    for (size_t W : widths) {
        std::vector<int> devs(W);
        for (size_t r = 0u; r < W; ++r) devs[r] = static_cast<int>(r);

        double bf16_us[2] = {0.0, 0.0};
        double fp32_us[2] = {0.0, 0.0};
        bool   ran_bench[2] = {false, false};
        bool   auto_hm = false;

        // Verify hardware-calibrated HOSTMAP=auto gate (OFF for W=2 where direct P2P wins; ON for multi-NUMA W>=4).
        {
            ScopedEnvVar env_hm_auto("MAYA_TP_AR_FAST_HOSTMAP", "auto");
            ScopedEnvVar env_1k("MAYA_TP_1K_P2P", "1");
            maya::tp::TpA2aCommunicator auto_comm(devs, 16384u, maya::tp::AllReduceMode::Auto);
            auto_hm = auto_comm.fast_1k_host_mapped();
            if (W == 2u) {
                require(!auto_hm, "Test 11: MAYA_TP_AR_FAST_HOSTMAP=auto must keep host_mapped OFF for W=2");
            }
        }

        for (int hm = 0; hm <= 1; ++hm) {
            ScopedEnvVar env_hm("MAYA_TP_AR_FAST_HOSTMAP", hm ? "1" : "0");
            ScopedEnvVar env_1k("MAYA_TP_1K_P2P", "1");

            // 11a. Full ABI stack via MultiGpuAllReduce::all_reduce_fp32_fast
            {
                q4::gpu_backend_options gopt{};
                gopt.devices    = devs;
                gopt.repeatable = false;
                auto ops = q4::open_backend(ops_tbl, gopt);

                std::vector<float *> d_a(W, nullptr);
                std::vector<float *> d_b(W, nullptr);
                for (size_t r = 0u; r < W; ++r) {
                    d_a[r] = static_cast<float *>(ops->alloc(devs[r], kOverMaxNf * sizeof(float), q4_mem::device));
                    d_b[r] = static_cast<float *>(ops->alloc(devs[r], kOverMaxNf * sizeof(float), q4_mem::device));
                }

                auto upload = [&](const std::vector<float *> &dsts, const std::vector<std::vector<float>> &srcs,
                                  size_t nf) {
                    for (size_t r = 0u; r < W; ++r) {
                        ops->copy(q4_launch{devs[r], q4_queue_compute, {}}, dsts[r], srcs[r].data(),
                                  nf * sizeof(float));
                    }
                };

                auto check_fp32_result = [&](const std::vector<float *> &bufs, const std::vector<float> &ref,
                                             size_t nf, const std::string &tag) -> float {
                    std::vector<std::vector<float>> got(W, std::vector<float>(nf, 0.0f));
                    for (size_t r = 0u; r < W; ++r) {
                        const q4_launch l{devs[r], q4_queue_compute, {}};
                        ops->copy(l, got[r].data(), bufs[r], nf * sizeof(float));
                        ops->sync(l);
                    }
                    float max_abs = 0.0f;
                    for (size_t i = 0u; i < nf; ++i) {
                        require(std::isfinite(got[0][i]), tag + ": non-finite output");
                        max_abs = std::max(max_abs, std::fabs(got[0][i] - ref[i]));
                    }
                    for (size_t r = 1u; r < W; ++r) {
                        require(std::memcmp(got[r].data(), got[0].data(), nf * sizeof(float)) == 0,
                                tag + ": output not bit-identical across rank 0 and rank " + std::to_string(r));
                    }
                    require(max_abs < 1e-5f,
                            tag + ": FP32 fast AllReduce exceeded 1e-5 tolerance (max_abs=" +
                                std::to_string(max_abs) + ")");
                    return max_abs;
                };

                {
                    maya::exec::MultiGpuAllReduce comm(*ops, devs, /*root_rank=*/0, /*repeatable=*/false, 16384u);
                    xorshift32 rng{0x32320000u + static_cast<uint32_t>(W * 17u + static_cast<size_t>(hm))};

                    // 4 back-to-back distinct payloads exercising bank 0 -> bank 1 -> bank 0 -> bank 1 reuse
                    // (directly verifies L2-bypassing ld.global.cv freshness in HOSTMAP=1 mode!).
                    std::vector<std::vector<float>> in_p[4];
                    std::vector<float>              ref_p[4];
                    for (int iter = 0; iter < 4; ++iter) {
                        fill_precise_inputs(rng, W, kSmallNf, static_cast<uint32_t>(iter + 1), in_p[iter], ref_p[iter]);
                        auto &dst = (iter & 1) ? d_b : d_a;
                        upload(dst, in_p[iter], kSmallNf);
                        comm.all_reduce_fp32_fast(dst, kSmallNf, /*broadcast=*/true, nullptr);
                        if (iter >= 1) {
                            auto &prev_dst = ((iter - 1) & 1) ? d_b : d_a;
                            (void) check_fp32_result(prev_dst, ref_p[iter - 1], kSmallNf,
                                                     "fp32_fast_5120_hm" + std::to_string(hm) + "_iter" +
                                                         std::to_string(iter - 1));
                        }
                    }
                    const float fp32_err = check_fp32_result(
                        d_b, ref_p[3], kSmallNf, "fp32_fast_5120_hm" + std::to_string(hm) + "_iter3");

                    // Compare against BF16 on the exact same input to prove FP32 wire avoids BF16 rounding.
                    upload(d_a, in_p[3], kSmallNf);
                    std::vector<const float *> c_a(W);
                    for (size_t r = 0u; r < W; ++r) c_a[r] = d_a[r];
                    comm.all_reduce_bf16(c_a, d_a, kSmallNf, {}, /*sync_after=*/true);
                    std::vector<float> got_bf16(kSmallNf, 0.0f);
                    ops->copy(q4_launch{devs[0], q4_queue_compute, {}}, got_bf16.data(), d_a[0],
                              kSmallNf * sizeof(float));
                    ops->sync(q4_launch{devs[0], q4_queue_compute, {}});
                    float bf16_err = 0.0f;
                    for (size_t i = 0u; i < kSmallNf; ++i) {
                        bf16_err = std::max(bf16_err, std::fabs(got_bf16[i] - ref_p[3][i]));
                    }
                    require(bf16_err > 1e-2f && fp32_err < 1e-5f,
                            "Test 11a: expected FP32 (<1e-5) to strictly beat BF16 (>1e-2), got fp32=" +
                                std::to_string(fp32_err) + " bf16=" + std::to_string(bf16_err));

                    // Odd tail (5125), max capacity (8192), and over-capacity fallback (8193 -> fp64_pinned).
                    for (size_t nf : {kOddNf, kMaxFp32Nf, kOverMaxNf}) {
                        std::vector<std::vector<float>> inp;
                        std::vector<float>              ref;
                        fill_precise_inputs(rng, W, nf, static_cast<uint32_t>(nf), inp, ref);
                        upload(d_a, inp, nf);
                        comm.all_reduce_fp32_fast(d_a, nf, /*broadcast=*/true, nullptr);
                        (void) check_fp32_result(d_a, ref, nf,
                                                 "fp32_fast_nf" + std::to_string(nf) + "_hm" + std::to_string(hm));
                    }

                    // Non-broadcast fallback (broadcast=false -> root updated, peers untouched).
                    {
                        std::vector<std::vector<float>> inp;
                        std::vector<float>              ref;
                        fill_precise_inputs(rng, W, kSmallNf, 99u, inp, ref);
                        upload(d_a, inp, kSmallNf);
                        comm.all_reduce_fp32_fast(d_a, kSmallNf, /*broadcast=*/false, nullptr);
                        std::vector<float> got(kSmallNf, 0.0f);
                        for (size_t r = 0u; r < W; ++r) {
                            const q4_launch l{devs[r], q4_queue_compute, {}};
                            ops->copy(l, got.data(), d_a[r], kSmallNf * sizeof(float));
                            ops->sync(l);
                            const auto &exp = (r == 0u) ? ref : inp[r];
                            require(std::memcmp(got.data(), exp.data(), kSmallNf * sizeof(float)) == 0,
                                    "Test 11a: broadcast=false fallback mismatch on rank " + std::to_string(r));
                        }
                    }
                    require(comm.stats().all_reduce_calls >= 9u && comm.stats().wire_bytes > 0u,
                            "Test 11a: expected MultiGpuAllReduce stats updated");
                }

                for (size_t r = 0u; r < W; ++r) {
                    ops->release(devs[r], d_a[r], q4_mem::device);
                    ops->release(devs[r], d_b[r], q4_mem::device);
                }
            }

            // 11b. Direct TpA2aCommunicator::try_all_reduce_fast_1k_fp32 + residual + WireFormat::Fp32 + Microbench
            {
                maya::tp::TpA2aCommunicator raw_comm(devs, 16384u, maya::tp::AllReduceMode::Auto);
                if (raw_comm.full_p2p_mesh()) {
                    std::vector<void *>        streams(W, nullptr);
                    std::vector<float *>       d_in(W, nullptr), d_out(W, nullptr), d_res(W, nullptr);
                    std::vector<const float *> c_in(W, nullptr), c_res(W, nullptr);
                    for (size_t r = 0u; r < W; ++r) {
                        streams[r] = raw_comm.stream_handle(static_cast<int>(r));
                        d_in[r]    = static_cast<float *>(maya::tp::tp_dev_alloc(devs[r], kOverMaxNf * sizeof(float)));
                        d_out[r]   = static_cast<float *>(maya::tp::tp_dev_alloc(devs[r], kOverMaxNf * sizeof(float)));
                        d_res[r]   = static_cast<float *>(maya::tp::tp_dev_alloc(devs[r], kOverMaxNf * sizeof(float)));
                        c_in[r]    = d_in[r];
                        c_res[r]   = d_res[r];
                    }

                    xorshift32 rng{0x1f320000u + static_cast<uint32_t>(W * 31u + static_cast<size_t>(hm))};
                    std::vector<std::vector<float>> h_in;
                    std::vector<float>              h_ref;
                    std::vector<float>              h_res(kSmallNf, 0.0f);
                    for (size_t i = 0u; i < kSmallNf; ++i) {
                        h_res[i] = 0.500123f * static_cast<float>((i & 15u) + 1u);
                    }
                    for (size_t r = 0u; r < W; ++r) {
                        maya::tp::tp_copy_h2d(devs[r], d_res[r], h_res.data(), kSmallNf * sizeof(float));
                    }

                    // Verify 4 consecutive calls with residual (bank reuse + exact IEEE FP32 + WireFormat::Fp32).
                    bool used_fp32_fast = true;
                    for (int iter = 0; iter < 4; ++iter) {
                        fill_precise_inputs(rng, W, kSmallNf, static_cast<uint32_t>(100 + iter), h_in, h_ref);
                        for (size_t r = 0u; r < W; ++r) {
                            maya::tp::tp_copy_h2d(devs[r], d_in[r], h_in[r].data(), kSmallNf * sizeof(float));
                        }
                        const bool ok = raw_comm.try_all_reduce_fast_1k_fp32(
                            streams.data(), c_in.data(), d_out.data(), kSmallNf, c_res.data());
                        if (!ok) {
                            used_fp32_fast = false;
                            break;
                        }
                        raw_comm.sync_all();
                        std::vector<std::vector<float>> got(W, std::vector<float>(kSmallNf, 0.0f));
                        for (size_t r = 0u; r < W; ++r) {
                            maya::tp::tp_copy_d2h(devs[r], got[r].data(), d_out[r], kSmallNf * sizeof(float));
                        }
                        float max_abs = 0.0f;
                        for (size_t i = 0u; i < kSmallNf; ++i) {
                            const float expect = h_ref[i] + h_res[i];
                            max_abs = std::max(max_abs, std::fabs(got[0][i] - expect));
                        }
                        require(max_abs < 1e-5f,
                                "Test 11b: try_all_reduce_fast_1k_fp32 residual max_abs=" + std::to_string(max_abs));
                        for (size_t r = 1u; r < W; ++r) {
                            require(std::memcmp(got[r].data(), got[0].data(), kSmallNf * sizeof(float)) == 0,
                                    "Test 11b: residual output not bit-identical across ranks");
                        }
                    }

                    if (used_fp32_fast) {
                        require(raw_comm.fast_1k_host_mapped() == (hm == 1),
                                "Test 11b: MAYA_TP_AR_FAST_HOSTMAP=" + std::to_string(hm) +
                                    " did not match raw_comm.fast_1k_host_mapped()");
                        const auto lc = raw_comm.last_call();
                        require(lc.algo == maya::tp::ExecutedAlgo::P2pFast1k &&
                                    lc.wire_fmt == maya::tp::WireFormat::Fp32 &&
                                    lc.wire_bytes == static_cast<uint64_t>(W) * kSmallNf * sizeof(float) &&
                                    lc.n_floats == kSmallNf && lc.has_residual,
                                "Test 11b: unexpected LastCallInfo after try_all_reduce_fast_1k_fp32");
                        require(raw_comm.stats().fast_1k_calls >= 4u,
                                "Test 11b: expected stats.fast_1k_calls >= 4");
                        // Over-capacity (> 8192) must decline cleanly without faulting.
                        require(!raw_comm.try_all_reduce_fast_1k_fp32(
                                    streams.data(), c_in.data(), d_out.data(), kOverMaxNf, nullptr),
                                "Test 11b: n_floats=8193 must return false cleanly");

                        // Verify fused BF16 uint4(0..5119) + uint2(5120..5123) + uint16_t(5124) odd tail + residual!
                        {
                            std::vector<std::vector<float>> bf_in(W, std::vector<float>(kOddNf, 0.0f));
                            std::vector<float>              bf_res(kOddNf, 0.0f);
                            std::vector<float>              bf_ref(kOddNf, 0.0f);
                            for (size_t i = 0u; i < kOddNf; ++i) {
                                bf_res[i] = 0.25f * static_cast<float>((i & 15u) + 1u);
                                float acc = 0.0f;
                                for (size_t r = 0u; r < W; ++r) {
                                    // Exact BF16-representable values (multiples of 0.125) => 0.0f rounding error.
                                    const float v = 0.125f * static_cast<float>(((i + r * 7u) & 31u) + 1u) *
                                                    (((i + r) & 1u) ? -1.0f : 1.0f);
                                    bf_in[r][i] = v;
                                    acc += v;
                                }
                                bf_ref[i] = acc + bf_res[i];
                            }
                            for (size_t r = 0u; r < W; ++r) {
                                maya::tp::tp_copy_h2d(devs[r], d_in[r], bf_in[r].data(), kOddNf * sizeof(float));
                                maya::tp::tp_copy_h2d(devs[r], d_res[r], bf_res.data(), kOddNf * sizeof(float));
                            }
                            require(raw_comm.try_all_reduce_fast_1k(streams.data(), c_in.data(), d_out.data(),
                                                                    kOddNf, c_res.data()),
                                    "Test 11b: fused BF16 odd-tail (5125) failed");
                            raw_comm.sync_all();
                            std::vector<std::vector<float>> got(W, std::vector<float>(kOddNf, 0.0f));
                            for (size_t r = 0u; r < W; ++r) {
                                maya::tp::tp_copy_d2h(devs[r], got[r].data(), d_out[r], kOddNf * sizeof(float));
                            }
                            for (size_t i = 0u; i < kOddNf; ++i) {
                                require(got[0][i] == bf_ref[i],
                                        "Test 11b: fused BF16 odd-tail mismatch at idx=" + std::to_string(i));
                            }
                            for (size_t r = 1u; r < W; ++r) {
                                require(std::memcmp(got[r].data(), got[0].data(), kOddNf * sizeof(float)) == 0,
                                        "Test 11b: fused BF16 odd-tail not bit-identical across ranks");
                            }
                        }

                        // Latency microbenchmark: 16 warmup + 256 timed calls on 5120 floats (BF16 & FP32).
                        constexpr int kWarm = 16;
                        constexpr int kIter = 256;
                        for (int i = 0; i < kWarm; ++i) {
                            require(raw_comm.try_all_reduce_fast_1k(streams.data(), c_in.data(), d_out.data(),
                                                                    kSmallNf, nullptr),
                                    "Test 11b: warmup BF16 fast_1k failed");
                        }
                        raw_comm.sync_all();
                        const auto t0_bf = std::chrono::steady_clock::now();
                        for (int i = 0; i < kIter; ++i) {
                            require(raw_comm.try_all_reduce_fast_1k(streams.data(), c_in.data(), d_out.data(),
                                                                    kSmallNf, nullptr),
                                    "Test 11b: timed BF16 fast_1k failed");
                        }
                        raw_comm.sync_all();
                        const auto t1_bf = std::chrono::steady_clock::now();
                        bf16_us[hm] =
                            std::chrono::duration<double, std::micro>(t1_bf - t0_bf).count() / static_cast<double>(kIter);

                        for (int i = 0; i < kWarm; ++i) {
                            require(raw_comm.try_all_reduce_fast_1k_fp32(streams.data(), c_in.data(), d_out.data(),
                                                                         kSmallNf, nullptr),
                                    "Test 11b: warmup FP32 fast_1k failed");
                        }
                        raw_comm.sync_all();
                        const auto t0_fp = std::chrono::steady_clock::now();
                        for (int i = 0; i < kIter; ++i) {
                            require(raw_comm.try_all_reduce_fast_1k_fp32(streams.data(), c_in.data(), d_out.data(),
                                                                         kSmallNf, nullptr),
                                    "Test 11b: timed FP32 fast_1k failed");
                        }
                        raw_comm.sync_all();
                        const auto t1_fp = std::chrono::steady_clock::now();
                        fp32_us[hm] =
                            std::chrono::duration<double, std::micro>(t1_fp - t0_fp).count() / static_cast<double>(kIter);
                        ran_bench[hm] = true;
                    }

                    for (size_t r = 0u; r < W; ++r) {
                        maya::tp::tp_dev_free(devs[r], d_in[r]);
                        maya::tp::tp_dev_free(devs[r], d_out[r]);
                        maya::tp::tp_dev_free(devs[r], d_res[r]);
                    }
                }
            }
        }

        require(maya::e2e::gpu_model::global_live_allocs() == 0u,
                "Test 11 leaked device memory for W=" + std::to_string(W));
        std::cout << "[PASS] Test 11: Exact IEEE FP32 Fast-1k + Fused uint4 + HostMap (W=" << W
                  << ", auto_hm=" << (auto_hm ? 1 : 0)
                  << ", 5120/5125/8192/8193, HOSTMAP=0&1, max_abs<1e-5 vs BF16>1e-2, bit-identical across ranks";
        if (ran_bench[0] && ran_bench[1]) {
            std::cout << ", bench5120 BF16=" << bf16_us[0] << "us(hm0)->" << bf16_us[1]
                      << "us(hm1), FP32=" << fp32_us[0] << "us(hm0)->" << fp32_us[1] << "us(hm1)";
        }
        std::cout << ", 0 leaks)\n";
    }
}

// ---- Test 12: Single-Token (n=1) Cancel Replay (Zero Per-Token Fixed-State D2H Snapshot) ----

namespace cancel_hook_detail {
const maya_backend_ops_v1 *g_base_ops = nullptr;
std::atomic<uint64_t>      g_sync_calls{0u};
std::atomic<uint64_t>      g_copy_calls{0u};
std::atomic<uint64_t>      g_ds4_calls{0u};
std::atomic<uint64_t>      g_cancel_at_ds4{0u};
std::atomic<bool>         *g_cancel_target = nullptr;

maya_backend_error hook_sync(void *ctx, const struct q4_launch *l) {
    g_sync_calls.fetch_add(1u, std::memory_order_relaxed);
    return g_base_ops->sync(ctx, l);
}
maya_backend_error hook_copy(void *ctx, const struct q4_launch *l, void *dst, const void *src, size_t n) {
    g_copy_calls.fetch_add(1u, std::memory_order_relaxed);
    return g_base_ops->copy(ctx, l, dst, src, n);
}
maya_backend_error hook_ds4_ext(void *ctx, const struct q4_launch *l, const struct q4a_ds4 *a) {
    const uint64_t idx = g_ds4_calls.fetch_add(1u, std::memory_order_relaxed) + 1u;
    const uint64_t arm = g_cancel_at_ds4.load(std::memory_order_acquire);
    if (arm != 0u && idx == arm && g_cancel_target != nullptr) {
        g_cancel_target->store(true, std::memory_order_release);
    }
    return g_base_ops->ds4_ext(ctx, l, a);
}
}  // namespace cancel_hook_detail

void test_single_token_cancel_replay_n1(const maya_backend_ops_v1 *ops_tbl) {
    const fs::path tmp_dir = fs::temp_directory_path() / "maya_h42c3_n1_cancel_replay";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    build_synthetic_ds4_exl3_tp4_dir(tmp_dir);

    struct HookResetGuard {
        ~HookResetGuard() noexcept {
            cancel_hook_detail::g_cancel_at_ds4.store(0u, std::memory_order_release);
            cancel_hook_detail::g_cancel_target = nullptr;
            cancel_hook_detail::g_base_ops      = nullptr;
        }
    } reset_guard;

    maya_backend_ops_v1 wrapped = *ops_tbl;
    cancel_hook_detail::g_base_ops = ops_tbl;
    wrapped.sync                   = &cancel_hook_detail::hook_sync;
    wrapped.copy                   = &cancel_hook_detail::hook_copy;
    if (wrapped.ds4_ext != nullptr) {
        wrapped.ds4_ext = &cancel_hook_detail::hook_ds4_ext;
    }

    {
        maya::exec::module_backend_options opt{};
        opt.model_path   = tmp_dir.string();
        opt.backend_name =
#ifdef Q4_WITH_HIP
            "hip";
#else
            "cuda";
#endif
        opt.gpu_ops      = &wrapped;
        opt.device_index = 0;
        opt.repeatable   = true;
        opt.n_seq_max    = 3;
        auto be = maya::exec::make_module_backend(opt);

        const std::vector<int32_t> prompt = {1, 5, 9};
        const int32_t t_warm  = 17;
        const int32_t t_step1 = 23;
        const int32_t t_abort = 42;
        const int32_t t_step2 = 31;

        const int32_t s_ref  = be->seq_new();
        const int32_t s_test = be->seq_new();

        // Prefill + 1 warmup n=1 decode on both sequences so lazy scratch init is settled identically.
        {
            std::vector<float> dummy;
            q4::append_options ao{};
            ao.logits     = q4::logits_mode::last;
            ao.logits_out = &dummy;
            q4::seq_input in{static_cast<int64_t>(prompt.size()), prompt.data(), nullptr, nullptr};
            be->append(s_ref, in, ao);
            be->append(s_test, in, ao);
            q4::seq_input win{1, &t_warm, nullptr, nullptr};
            be->append(s_ref, win, ao);
            be->append(s_test, win, ao);
        }

        // 12a. Compare n=1 decode WITHOUT opt.cancel vs WITH opt.cancel (no drafter):
        //      MUST perform ZERO extra encode_fixed_state() sync/copy calls!
        std::vector<float> ref_lg1, got_lg1;
        cancel_hook_detail::g_sync_calls.store(0u, std::memory_order_relaxed);
        cancel_hook_detail::g_copy_calls.store(0u, std::memory_order_relaxed);
        {
            q4::append_options ao{};
            ao.logits     = q4::logits_mode::last;
            ao.logits_out = &ref_lg1;
            q4::seq_input in{1, &t_step1, nullptr, nullptr};
            const auto r = be->append(s_ref, in, ao);
            require(r.n_done == 1 && be->seq_len(s_ref) == 5, "Test 12a: ref step1 failed");
        }
        const uint64_t ref_syncs  = cancel_hook_detail::g_sync_calls.load(std::memory_order_relaxed);
        const uint64_t ref_copies = cancel_hook_detail::g_copy_calls.load(std::memory_order_relaxed);

        std::atomic<bool> cancel_off{false};
        cancel_hook_detail::g_sync_calls.store(0u, std::memory_order_relaxed);
        cancel_hook_detail::g_copy_calls.store(0u, std::memory_order_relaxed);
        {
            q4::append_options ao{};
            ao.logits     = q4::logits_mode::last;
            ao.logits_out = &got_lg1;
            ao.cancel     = &cancel_off;
            q4::seq_input in{1, &t_step1, nullptr, nullptr};
            const auto r = be->append(s_test, in, ao);
            require(r.n_done == 1 && be->seq_len(s_test) == 5, "Test 12a: test step1 failed");
        }
        const uint64_t can_syncs  = cancel_hook_detail::g_sync_calls.load(std::memory_order_relaxed);
        const uint64_t can_copies = cancel_hook_detail::g_copy_calls.load(std::memory_order_relaxed);
        require(can_syncs == ref_syncs && can_copies == ref_copies,
                "Test 12a: n=1 decode with opt.cancel triggered unexpected encode_fixed_state (syncs " +
                    std::to_string(can_syncs) + " vs " + std::to_string(ref_syncs) + ", copies " +
                    std::to_string(can_copies) + " vs " + std::to_string(ref_copies) + ")");
        require(ref_lg1.size() == got_lg1.size() &&
                    std::memcmp(ref_lg1.data(), got_lg1.data(), ref_lg1.size() * sizeof(float)) == 0,
                "Test 12a: n=1 decode with opt.cancel diverged from uncancelled ref");

        // Reference step 2 logits on s_ref.
        std::vector<float> ref_lg2;
        {
            q4::append_options ao{};
            ao.logits     = q4::logits_mode::last;
            ao.logits_out = &ref_lg2;
            q4::seq_input in{1, &t_step2, nullptr, nullptr};
            const auto r = be->append(s_ref, in, ao);
            require(r.n_done == 1 && be->seq_len(s_ref) == 6, "Test 12a: ref step2 failed");
        }

        // 12b. Deterministic mid-layer n=1 cancel on s_test (no drafter, empty cancel_pre_state -> token replay!).
        if (wrapped.ds4_ext != nullptr) {
            std::atomic<bool> cancel_mid{false};
            cancel_hook_detail::g_ds4_calls.store(0u, std::memory_order_relaxed);
            cancel_hook_detail::g_cancel_target = &cancel_mid;
            cancel_hook_detail::g_cancel_at_ds4.store(2u, std::memory_order_release);

            std::vector<float> abort_lg;
            q4::append_options ao_ab{};
            ao_ab.logits     = q4::logits_mode::last;
            ao_ab.logits_out = &abort_lg;
            ao_ab.cancel     = &cancel_mid;
            const auto rab = be->append(s_test, q4::seq_input{1, &t_abort, nullptr, nullptr}, ao_ab);
            cancel_hook_detail::g_cancel_at_ds4.store(0u, std::memory_order_release);
            cancel_hook_detail::g_cancel_target = nullptr;
            require(cancel_mid.load(std::memory_order_acquire) && rab.n_done == 0 && be->seq_len(s_test) == 5,
                    "Test 12b: mid-layer n=1 cancel did not roll back to pos=5 cleanly");

            std::vector<float> got_lg2;
            q4::append_options ao2{};
            ao2.logits     = q4::logits_mode::last;
            ao2.logits_out = &got_lg2;
            const auto r2 = be->append(s_test, q4::seq_input{1, &t_step2, nullptr, nullptr}, ao2);
            require(r2.n_done == 1 && be->seq_len(s_test) == 6, "Test 12b: post-cancel step2 failed");
            const double cos2 = cosine_sim(ref_lg2.data(), got_lg2.data(), ref_lg2.size());
            float max_diff2 = 0.0f;
            for (size_t i = 0u; i < ref_lg2.size(); ++i) {
                max_diff2 = std::max(max_diff2, std::fabs(ref_lg2[i] - got_lg2[i]));
            }
            require(cos2 > 0.99999 && max_diff2 < 1e-3f && argmax_vec(got_lg2) == argmax_vec(ref_lg2),
                    "Test 12b: post-cancel token replay mismatch cos=" + std::to_string(cos2) +
                        " max_diff=" + std::to_string(max_diff2));
        }

        // 12c. After seq_read (has_embd_history == true), n=1 with opt.cancel MUST fall back to encode_fixed_state
        //      and still roll back mid-layer cancellation cleanly!
        std::vector<uint8_t> saved_pos6;
        be->seq_write(s_ref, saved_pos6);
        const int32_t s_loaded = be->seq_new();
        be->seq_read(s_loaded, saved_pos6.data(), saved_pos6.size());
        require(be->seq_len(s_loaded) == 6, "Test 12c: seq_read pos mismatch");

        // Non-cancelled n=1 decode on seq_read slot must take fixed-state snapshot (extra D2H copies > ref_copies).
        {
            std::vector<float> ld_lg;
            cancel_hook_detail::g_copy_calls.store(0u, std::memory_order_relaxed);
            q4::append_options ao_ld0{};
            ao_ld0.logits     = q4::logits_mode::last;
            ao_ld0.logits_out = &ld_lg;
            ao_ld0.cancel     = &cancel_off;
            const auto rld0 = be->append(s_loaded, q4::seq_input{1, &t_step1, nullptr, nullptr}, ao_ld0);
            require(rld0.n_done == 1 && be->seq_len(s_loaded) == 7, "Test 12c: loaded step failed");
            require(cancel_hook_detail::g_copy_calls.load(std::memory_order_relaxed) > ref_copies,
                    "Test 12c: expected seq_read slot to fall back to encode_fixed_state snapshot");
        }

        if (wrapped.ds4_ext != nullptr) {
            std::atomic<bool> cancel_ld{false};
            cancel_hook_detail::g_ds4_calls.store(0u, std::memory_order_relaxed);
            cancel_hook_detail::g_cancel_target = &cancel_ld;
            cancel_hook_detail::g_cancel_at_ds4.store(2u, std::memory_order_release);

            std::vector<float> ab_lg;
            q4::append_options ao_ld{};
            ao_ld.logits     = q4::logits_mode::last;
            ao_ld.logits_out = &ab_lg;
            ao_ld.cancel     = &cancel_ld;
            const auto rld = be->append(s_loaded, q4::seq_input{1, &t_abort, nullptr, nullptr}, ao_ld);
            cancel_hook_detail::g_cancel_at_ds4.store(0u, std::memory_order_release);
            cancel_hook_detail::g_cancel_target = nullptr;
            require(cancel_ld.load(std::memory_order_acquire) && rld.n_done == 0 && be->seq_len(s_loaded) == 7,
                    "Test 12c: mid-layer cancel after seq_read failed rollback");
        }

        be->seq_free(s_loaded);
        be->seq_free(s_test);
        be->seq_free(s_ref);
    }

    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 12 leaked device memory");
    fs::remove_all(tmp_dir, ec);
    std::cout << "[PASS] Test 12: n=1 cancel replay skips encode_fixed_state (0 extra sync/D2H copies), "
                 "rolls back mid-layer cancel via token replay, and preserves seq_read fallback (0 leaks)\n";
}

// ---- Test 10: RC4 DS4_MOE_LATE_PART + Zero-Sync T=1 + Spin-Wait + RC5 Multi-Slot Grouped Streamed Prefill ----

void test_ds4_rc4_late_part_and_rc5_grouped_stream(const maya_backend_ops_v1 *ops_tbl, int visible_devs) {
    require(visible_devs >= 2, "Test 10 requires >= 2 visible GPUs");

    std::vector<size_t> widths = {2u};
    if (visible_devs >= 4) widths.push_back(4u);

    std::error_code ec;
    const fs::path dir_late = fs::temp_directory_path() / "maya_h42c3_rc4_late_part";
    const fs::path dir_rc5  = fs::temp_directory_path() / "maya_h42c3_rc5_grouped_stream";
    fs::remove_all(dir_late, ec);
    fs::remove_all(dir_rc5, ec);
    build_synthetic_ds4_exl3_tp4_dir(dir_late, /*mixed_codebooks=*/false, /*ne_override=*/8u);
    build_synthetic_ds4_exl3_tp4_dir(dir_rc5,  /*mixed_codebooks=*/false, /*ne_override=*/24u);

    // ---- 10a. RC4: DS4_MOE_LATE_PART=1 vs DS4_MOE_LATE_PART=0 vs --repeatable + Zero-Sync + Unwind ----
    {
        auto src = maya::loader::gguf_source::open(dir_late.string());
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size  = sizeof(view);
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        const auto mod = reg.select(view);
        auto mfiles = maya::loader::make_model_files(*src);
        auto inst   = maya::loader::create(mod, nullptr, &mfiles->files);
        auto geom   = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, mfiles->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "Test 10a binder failed: " + binder.error());

        const std::vector<uint32_t> prompt_u32 = {
            3, 11, 19, 27, 35, 44, 53, 62, 71, 80, 89, 98, 107, 116, 125, 134};
        constexpr size_t kDecSteps = 6u;

        struct LateRunOut {
            std::vector<float>              pf_logits;
            std::vector<uint32_t>           dec_toks;
            std::vector<std::vector<float>> dec_logits;
            uint64_t                        cpu_evals      = 0u;
            uint64_t                        vram_hits      = 0u;
            uint64_t                        completed_jobs = 0u;
        };

        for (size_t W : widths) {
            std::vector<int> devs(W);
            for (size_t r = 0u; r < W; ++r) devs[r] = static_cast<int>(r);

            auto run_tp_mode = [&](bool repeatable, bool late_part_on) -> LateRunOut {
                ScopedEnvVar env_late("MAYA_DS4_MOE_LATE_PART", late_part_on ? "1" : "0");
                ScopedEnvVar env_spin("MAYA_DS4_CPU_ASYNC_SPIN_US", "2000");

                q4::gpu_backend_options gopt{};
                gopt.devices    = devs;
                gopt.repeatable = repeatable;
                auto ops = q4::open_backend(ops_tbl, gopt);

                maya::exec::MultiGpuAllReduce comm(*ops, devs, /*root_rank=*/0, repeatable, 65536u);
                std::vector<std::unique_ptr<maya::e2e::gpu_model>> models;
                models.reserve(W);
                std::vector<maya::e2e::gpu_model *> raw_ptrs(W, nullptr);
                for (size_t r = 0u; r < W; ++r) {
                    auto m = std::make_unique<maya::e2e::gpu_model>(
                        mod, inst.get(), *src, binder, 4u, geom, *ops, devs[r], repeatable);
                    // Tight VRAM cap = 4 -> 2 resident + 2 stream slots -> guarantees BOTH VRAM hits AND CPU cold evals!
                    m->set_ds4_exl3_vram_slots_cap(4u);
                    maya::e2e::gpu_model::tp_rank_config rcfg{};
                    rcfg.tp_degree                = static_cast<uint32_t>(W);
                    rcfg.tp_rank                  = static_cast<uint32_t>(r);
                    rcfg.tp_devices               = devs;
                    rcfg.homogeneous              = true;
                    rcfg.replicate_shared_experts = true;
                    rcfg.transport                = maya::exec::tp_allreduce_transport_name(comm.effective_transport());
                    m->configure_tp(rcfg);
                    m->set_stage_roles(0u, 4u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
                    m->preload_weights();
                    m->prepopulate_ds4_exl3_expert_cache();
                    raw_ptrs[r] = m.get();
                    models.push_back(std::move(m));
                }

                std::vector<maya::e2e::ds4_tp_stage_exec> stages(1);
                stages[0].ranks       = raw_ptrs;
                stages[0].devs        = devs;
                stages[0].comm        = &comm;
                stages[0].layer_begin = 0u;
                stages[0].layer_end   = 4u;
                stages[0].holds_head  = true;

                LateRunOut out{};
                maya::e2e::run_ds4_multigroup_tp_step(
                    *ops, stages, prompt_u32.data(), static_cast<uint32_t>(prompt_u32.size()),
                    false, false, true, nullptr, &out.pf_logits);
                for (size_t r = 0u; r < W; ++r) {
                    require(raw_ptrs[r]->ds4_cpu_async_idle(), "Test 10a: async CPU worker must be idle after prefill");
                }

                uint32_t tok = argmax_vec(out.pf_logits);
                for (size_t s = 0u; s < kDecSteps; ++s) {
                    std::vector<float> lg;
                    maya::e2e::run_ds4_multigroup_tp_step(*ops, stages, &tok, 1u, false, false, true, nullptr, &lg);
                    for (size_t r = 0u; r < W; ++r) {
                        require(raw_ptrs[r]->ds4_cpu_async_idle(),
                                "Test 10a: async CPU worker must be idle after decode step " + std::to_string(s));
                    }
                    tok = argmax_vec(lg);
                    out.dec_toks.push_back(tok);
                    out.dec_logits.push_back(std::move(lg));
                }

                const auto st0     = raw_ptrs[0]->stats();
                out.cpu_evals      = st0.ds4_exl3_exp_cpu_evals;
                out.vram_hits      = st0.ds4_exl3_exp_vram_hits;
                out.completed_jobs = raw_ptrs[0]->ds4_cpu_async_completed_jobs();
                return out;
            };

            const LateRunOut ref_rep = run_tp_mode(/*repeatable=*/true,  /*late_part_on=*/true);
            const LateRunOut late0   = run_tp_mode(/*repeatable=*/false, /*late_part_on=*/false);
            const LateRunOut late1   = run_tp_mode(/*repeatable=*/false, /*late_part_on=*/true);

            require(late1.cpu_evals > 0u && late1.vram_hits > 0u && late1.completed_jobs > 0u,
                    "Test 10a: DS4_MOE_LATE_PART=1 must exercise both VRAM hits and NUMA CPU cold evals");
            double min_cos_ref   = 1.0;
            double min_cos_late0 = 1.0;
            for (size_t s = 0u; s < kDecSteps; ++s) {
                const double c_ref = cosine_sim(ref_rep.dec_logits[s].data(), late1.dec_logits[s].data(),
                                                late1.dec_logits[s].size());
                const double c_l0  = cosine_sim(late0.dec_logits[s].data(), late1.dec_logits[s].data(),
                                                late1.dec_logits[s].size());
                min_cos_ref   = std::min(min_cos_ref, c_ref);
                min_cos_late0 = std::min(min_cos_late0, c_l0);
                require(std::isfinite(c_ref) && c_ref >= 0.9999 && late1.dec_toks[s] == ref_rep.dec_toks[s],
                        "Test 10a (W=" + std::to_string(W) + "): LATE_PART=1 vs repeatable mismatch step=" +
                            std::to_string(s) + " cos=" + std::to_string(c_ref));
                require(std::isfinite(c_l0) && c_l0 >= 0.9999 && late1.dec_toks[s] == late0.dec_toks[s],
                        "Test 10a (W=" + std::to_string(W) + "): LATE_PART=1 vs LATE_PART=0 mismatch step=" +
                            std::to_string(s) + " cos=" + std::to_string(c_l0));
            }
            require(maya::e2e::gpu_model::global_live_allocs() == 0u,
                    "Test 10a leaked device memory for W=" + std::to_string(W));
            std::cout << "[PASS] Test 10a: RC4 DS4_MOE_LATE_PART=1 + Zero-Sync T=1 + Spin-Wait (W=" << W
                      << ", 6/6 greedy exact, min_cos_vs_rep=" << min_cos_ref
                      << ", min_cos_vs_late0=" << min_cos_late0
                      << ", cpu_evals=" << late1.cpu_evals << ", vram_hits=" << late1.vram_hits
                      << ", completed_jobs=" << late1.completed_jobs << ")\n";
        }

        // ---- 10b. RC4 Error Unwind & True In-Flight Deferral Proof (W=2) ----
        {
            ScopedEnvVar env_late("MAYA_DS4_MOE_LATE_PART", "1");
            ScopedEnvVar env_spin("MAYA_DS4_CPU_ASYNC_SPIN_US", "1000");
            const std::vector<int> devs = {0, 1};
            q4::gpu_backend_options gopt{};
            gopt.devices    = devs;
            gopt.repeatable = false;
            auto ops = q4::open_backend(ops_tbl, gopt);

            maya::exec::MultiGpuAllReduce comm(*ops, devs, /*root_rank=*/0, /*repeatable=*/false, 65536u);
            auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, binder, 4u, geom, *ops, 0, false);
            auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, binder, 4u, geom, *ops, 1, false);
            for (uint32_t r = 0u; r < 2u; ++r) {
                maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                mr->set_ds4_exl3_vram_slots_cap(4u);
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree                = 2u;
                rcfg.tp_rank                  = r;
                rcfg.tp_devices               = devs;
                rcfg.homogeneous              = true;
                rcfg.replicate_shared_experts = true;
                rcfg.transport                = maya::exec::tp_allreduce_transport_name(comm.effective_transport());
                mr->configure_tp(rcfg);
                mr->set_stage_roles(0u, 4u, true, true, r == 0u);
                mr->preload_weights();
                mr->prepopulate_ds4_exl3_expert_cache();
            }

            std::vector<maya::e2e::ds4_tp_stage_exec> stages(1);
            stages[0].ranks       = {m0.get(), m1.get()};
            stages[0].devs        = devs;
            stages[0].comm        = &comm;
            stages[0].layer_begin = 0u;
            stages[0].layer_end   = 4u;
            stages[0].holds_head  = true;

            // (i) Step-level fault unwind under DS4_MOE_LATE_PART=1 (head failure + rollback + recovery).
            std::vector<float> lg_warm;
            uint32_t tok0 = 7u;
            maya::e2e::run_ds4_multigroup_tp_step(*ops, stages, &tok0, 1u, false, false, true, nullptr, &lg_warm);
            const uint32_t tok1 = argmax_vec(lg_warm);

            m0->set_test_ds4_cpu_async_delay_ms(10u);
            m0->set_test_fail_ds4_tp_head_after(0);
            bool head_threw = false;
            try {
                std::vector<float> lg_fail;
                maya::e2e::run_ds4_multigroup_tp_step(*ops, stages, &tok1, 1u, false, false, true, nullptr, &lg_fail);
            } catch (const std::exception &) {
                head_threw = true;
            }
            require(head_threw, "Test 10b(i): injected head failure must throw");
            require(m0->ds4_cpu_async_idle() && m1->ds4_cpu_async_idle(),
                    "Test 10b(i): ds4_cpu_async_idle() must be true after step error unwind");
            m0->set_test_ds4_cpu_async_delay_ms(0u);
            m0->set_test_fail_ds4_tp_head_after(-1);
            std::vector<float> lg_rec;
            maya::e2e::run_ds4_multigroup_tp_step(*ops, stages, &tok1, 1u, false, false, true, nullptr, &lg_rec);
            require(!lg_rec.empty() && m0->ds4_cpu_async_idle(),
                    "Test 10b(i): recovery step after LATE_PART unwind must succeed cleanly");

            // (ii) Mid-layer TRUE in-flight async deferral proof + ds4_tp_abort_late_cpu() unwind!
            const uint32_t tok2 = argmax_vec(lg_rec);
            const uint32_t pos2 = m0->position();
            m0->ds4_tp_begin_step(&tok2, 1u);
            m1->ds4_tp_begin_step(&tok2, 1u);
            std::vector<float *> ar_ptrs(2, nullptr);
            ar_ptrs[0] = m0->ds4_tp_layer_attn(0u, 1u, pos2);
            ar_ptrs[1] = m1->ds4_tp_layer_attn(0u, 1u, pos2);
            comm.all_reduce_fp64_pinned(ar_ptrs, 128u, /*broadcast=*/true, nullptr);
            std::vector<uint8_t> cg0, cg1;
            maya::e2e::Ds4TpSharedRouteT1 shared_rt{};
            m0->ds4_tp_layer_ffn_prepare(0u, 1u, /*run_cpu_cold=*/true,  cg0, &shared_rt);
            m1->ds4_tp_layer_ffn_prepare(0u, 1u, /*run_cpu_cold=*/false, cg1, &shared_rt);
            std::vector<uint8_t> group_cg(std::max(cg0.size(), cg1.size()), 1u);
            for (size_t ei = 0u; ei < group_cg.size(); ++ei) {
                if (ei >= cg0.size() || ei >= cg1.size() || cg0[ei] == 0u || cg1[ei] == 0u) group_cg[ei] = 0u;
            }
            const uint64_t comp_before = m0->ds4_cpu_async_completed_jobs();
            m0->set_test_ds4_cpu_async_delay_ms(50u);
            (void) m0->ds4_tp_layer_ffn_execute(0u, 1u, group_cg, /*defer_cpu_wait=*/true, /*late_cpu_bank=*/0u);
            const bool still_running_on_return = !m0->ds4_cpu_async_idle();
            require(still_running_on_return,
                    "Test 10b(ii): defer_cpu_wait=true must return BEFORE 50ms async CPU job finishes (true overlap!)");
            m0->ds4_tp_abort_late_cpu();
            require(m0->ds4_cpu_async_idle(),
                    "Test 10b(ii): ds4_tp_abort_late_cpu() must join in-flight worker cleanly");
            require(m0->ds4_cpu_async_completed_jobs() == comp_before + 1u,
                    "Test 10b(ii): joined late CPU job must increment completed_jobs");
            m0->set_test_ds4_cpu_async_delay_ms(0u);
            m0->reset();
            m1->reset();
        }
        require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Test 10b leaked device memory");
        std::cout << "[PASS] Test 10b: RC4 true in-flight deferral + error unwind & recovery "
                     "(ds4_cpu_async_idle verified on normal exit & unwind, 0 leaks)\n";
    }

    // ---- 10c. RC5: Multi-Slot Streaming Ring (8 slots = 2x4 half-rings) + Grouped Streamed TC Prefill (T=128) ----
    {
        auto src = maya::loader::gguf_source::open(dir_rc5.string());
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size  = sizeof(view);
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        const auto mod = reg.select(view);
        auto mfiles = maya::loader::make_model_files(*src);
        auto inst   = maya::loader::create(mod, nullptr, &mfiles->files);
        auto geom   = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, mfiles->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "Test 10c binder failed: " + binder.error());

        constexpr uint32_t kTStream = 128u;
        constexpr uint32_t kV       = 256u;
        std::vector<uint32_t> p128(kTStream);
        for (uint32_t i = 0u; i < kTStream; ++i) p128[i] = (i * 29u + 7u) % kV;

        for (size_t W : widths) {
            std::vector<int> devs(W);
            for (size_t r = 0u; r < W; ++r) devs[r] = static_cast<int>(r);

            struct Rc5RunOut {
                std::vector<float> logits_all;
                uint32_t           stream_slots       = 0u;
                uint64_t           gpu_launches       = 0u;
                uint64_t           grouped_launches   = 0u;
                uint64_t           cold_streamed      = 0u;
                uint64_t           resident_fallbacks = 0u;
            };

            auto run_rc5 = [&](bool grouped_pf) -> Rc5RunOut {
                ScopedEnvVar env_gpf("MAYA_DS4_EXL3_GROUPED_PF", grouped_pf ? "1" : "0");
                ScopedEnvVar env_sm("MAYA_DS4_EXL3_STREAM_MIN_M", "2");
                ScopedEnvVar env_ms("MAYA_DS4_EXL3_MAX_STREAM_EXPS", "24");

                q4::gpu_backend_options gopt{};
                gopt.devices    = devs;
                gopt.repeatable = false;
                auto ops = q4::open_backend(ops_tbl, gopt);

                maya::exec::MultiGpuAllReduce comm(*ops, devs, /*root_rank=*/0, /*repeatable=*/false, 65536u);
                std::vector<std::unique_ptr<maya::e2e::gpu_model>> models;
                models.reserve(W);
                std::vector<maya::e2e::gpu_model *> raw_ptrs(W, nullptr);
                for (size_t r = 0u; r < W; ++r) {
                    auto m = std::make_unique<maya::e2e::gpu_model>(
                        mod, inst.get(), *src, binder, 4u, geom, *ops, devs[r], /*repeatable=*/false);
                    // cap = 68 >= 64 on 4L x 24E = 96 experts -> 8 stream slots (2x4 half-rings!) + 60 resident!
                    m->set_ds4_exl3_vram_slots_cap(68u);
                    maya::e2e::gpu_model::tp_rank_config rcfg{};
                    rcfg.tp_degree                = static_cast<uint32_t>(W);
                    rcfg.tp_rank                  = static_cast<uint32_t>(r);
                    rcfg.tp_devices               = devs;
                    rcfg.homogeneous              = true;
                    rcfg.replicate_shared_experts = true;
                    rcfg.transport                = maya::exec::tp_allreduce_transport_name(comm.effective_transport());
                    m->configure_tp(rcfg);
                    m->set_stage_roles(0u, 4u, true, true, r == 0u);
                    m->preload_weights();
                    m->prepopulate_ds4_exl3_expert_cache();
                    raw_ptrs[r] = m.get();
                    models.push_back(std::move(m));
                }

                std::vector<maya::e2e::ds4_tp_stage_exec> stages(1);
                stages[0].ranks       = raw_ptrs;
                stages[0].devs        = devs;
                stages[0].comm        = &comm;
                stages[0].layer_begin = 0u;
                stages[0].layer_end   = 4u;
                stages[0].holds_head  = true;

                Rc5RunOut out{};
                out.stream_slots = raw_ptrs[0]->ds4_exl3_stream_slot_count();
                const auto d0    = maya::e2e::ds4_debug_counters_for_test(raw_ptrs[0]);
                const uint64_t l0 = raw_ptrs[0]->stats().gpu_launches;
                maya::e2e::run_ds4_multigroup_tp_step(
                    *ops, stages, p128.data(), kTStream, /*all_logits=*/true, false, true, nullptr, &out.logits_all);
                const auto d1    = maya::e2e::ds4_debug_counters_for_test(raw_ptrs[0]);
                const uint64_t l1 = raw_ptrs[0]->stats().gpu_launches;
                out.gpu_launches       = l1 - l0;
                out.grouped_launches   = d1.grouped_pf_launches - d0.grouped_pf_launches;
                out.cold_streamed      = d1.grouped_pf_streamed - d0.grouped_pf_streamed;
                out.resident_fallbacks = d1.grouped_pf_resident_fallbacks - d0.grouped_pf_resident_fallbacks;
                return out;
            };

            const Rc5RunOut ungrp = run_rc5(/*grouped_pf=*/false);
            const Rc5RunOut grp   = run_rc5(/*grouped_pf=*/true);

            require(grp.stream_slots == 8u,
                    "Test 10c (W=" + std::to_string(W) + "): expected 8 stream slots (2x4 half-rings) for cap=68, got " +
                        std::to_string(grp.stream_slots));
            require(grp.cold_streamed > 0u && grp.grouped_launches > 4u && grp.resident_fallbacks == 0u,
                    "Test 10c (W=" + std::to_string(W) + "): expected grouped streamed TC prefill launches (got grp_l=" +
                        std::to_string(grp.grouped_launches) + ", streamed=" + std::to_string(grp.cold_streamed) +
                        ", fallbacks=" + std::to_string(grp.resident_fallbacks) + ")");
            require(grp.gpu_launches < ungrp.gpu_launches,
                    "Test 10c (W=" + std::to_string(W) + "): grouped streamed prefill must reduce total GPU launches (" +
                        std::to_string(grp.gpu_launches) + " vs " + std::to_string(ungrp.gpu_launches) + ")");
            require(grp.logits_all.size() == static_cast<size_t>(kTStream) * kV &&
                        ungrp.logits_all.size() == grp.logits_all.size(),
                    "Test 10c: all_logits size mismatch");

            double min_cos = 1.0;
            for (uint32_t t = 0u; t < kTStream; ++t) {
                const float *r_t = ungrp.logits_all.data() + static_cast<size_t>(t) * kV;
                const float *g_t = grp.logits_all.data() + static_cast<size_t>(t) * kV;
                const double c_t = cosine_sim(r_t, g_t, kV);
                min_cos = std::min(min_cos, c_t);
                uint32_t br = 0u, bg = 0u;
                for (uint32_t v = 1u; v < kV; ++v) {
                    if (r_t[v] > r_t[br]) br = v;
                    if (g_t[v] > g_t[bg]) bg = v;
                }
                require(std::isfinite(c_t) && c_t >= 0.9999 && br == bg,
                        "Test 10c (W=" + std::to_string(W) + "): grouped streamed prefill parity mismatch tok=" +
                            std::to_string(t) + " cos=" + std::to_string(c_t));
            }
            require(maya::e2e::gpu_model::global_live_allocs() == 0u,
                    "Test 10c leaked device memory for W=" + std::to_string(W));
            std::cout << "[PASS] Test 10c: RC5 Multi-Slot Ring (" << grp.stream_slots
                      << " slots = 2x4 half-rings) + Grouped Streamed TC Prefill (W=" << W
                      << ", T=128, cold_streamed=" << grp.cold_streamed
                      << ", grouped_launches=" << grp.grouped_launches
                      << ", total_gpu_launches=" << grp.gpu_launches << " vs ungrouped=" << ungrp.gpu_launches
                      << ", min_cos=" << min_cos << ", 128/128 greedy exact, 0 leaks)\n";
        }

        // ---- 10d. Live Multi-GPU 2-Stage Async DS4_RECENT Promotions + Drain + Zero Leaks ----
        {
            const std::vector<uint32_t> pf16 = {
                1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46};
            // Repeat tokens across 8 T=1 decode steps so cold experts reach >= 2 hits within 8 steps!
            const std::vector<uint32_t> dec_seq = {5u, 17u, 5u, 17u, 5u, 17u, 5u, 17u};

            for (size_t W : widths) {
                std::vector<int> devs(W);
                for (size_t r = 0u; r < W; ++r) devs[r] = static_cast<int>(r);

                struct AsyncPromoOut {
                    std::vector<std::vector<float>> dec_logits;
                    std::vector<uint32_t>           dec_toks;
                    uint64_t                        promotions   = 0u;
                    uint32_t                        recent_slots = 0u;
                };

                auto run_promo_mode = [&](bool repeatable, bool async_promo) -> AsyncPromoOut {
                    ScopedEnvVar env_ap("MAYA_DS4_ASYNC_PROMO", async_promo ? "1" : "0");
                    ScopedEnvVar env_lp("MAYA_DS4_MOE_LATE_PART", "1");
                    ScopedEnvVar env_rc1("MAYA_DS4_RECENT", nullptr);
                    ScopedEnvVar env_rc2("DS4_RECENT", nullptr);
                    ScopedEnvVar env_nd1("MAYA_DS4_RECENT_NEED", nullptr);
                    ScopedEnvVar env_nd2("DS4_RECENT_NEED", nullptr);

                    q4::gpu_backend_options gopt{};
                    gopt.devices    = devs;
                    gopt.repeatable = repeatable;
                    auto ops = q4::open_backend(ops_tbl, gopt);

                    maya::exec::MultiGpuAllReduce comm(*ops, devs, /*root_rank=*/0, repeatable, 65536u);
                    std::vector<std::unique_ptr<maya::e2e::gpu_model>> models;
                    models.reserve(W);
                    std::vector<maya::e2e::gpu_model *> raw_ptrs(W, nullptr);
                    for (size_t r = 0u; r < W; ++r) {
                        auto m = std::make_unique<maya::e2e::gpu_model>(
                            mod, inst.get(), *src, binder, 4u, geom, *ops, devs[r], repeatable);
                        // cap=34 on 4L x 24E -> 32 resident (8/layer = 4 static + 4 recent!) + 2 stream slots.
                        m->set_ds4_exl3_vram_slots_cap(34u);
                        maya::e2e::gpu_model::tp_rank_config rcfg{};
                        rcfg.tp_degree                = static_cast<uint32_t>(W);
                        rcfg.tp_rank                  = static_cast<uint32_t>(r);
                        rcfg.tp_devices               = devs;
                        rcfg.homogeneous              = true;
                        rcfg.replicate_shared_experts = true;
                        rcfg.transport                = maya::exec::tp_allreduce_transport_name(comm.effective_transport());
                        m->configure_tp(rcfg);
                        m->set_stage_roles(0u, 4u, true, true, r == 0u);
                        m->preload_weights();
                        m->prepopulate_ds4_exl3_expert_cache();
                        raw_ptrs[r] = m.get();
                        models.push_back(std::move(m));
                    }

                    const auto statics_init = raw_ptrs[0]->ds4_exl3_static_resident_keys();
                    std::vector<maya::e2e::ds4_tp_stage_exec> stages(1);
                    stages[0].ranks       = raw_ptrs;
                    stages[0].devs        = devs;
                    stages[0].comm        = &comm;
                    stages[0].layer_begin = 0u;
                    stages[0].layer_end   = 4u;
                    stages[0].holds_head  = true;

                    std::vector<float> pf_lg;
                    maya::e2e::run_ds4_multigroup_tp_step(
                        *ops, stages, pf16.data(), static_cast<uint32_t>(pf16.size()),
                        false, false, true, nullptr, &pf_lg);

                    AsyncPromoOut out{};
                    out.recent_slots = raw_ptrs[0]->ds4_exl3_layer_recent_slots(0u);
                    for (uint32_t tok : dec_seq) {
                        std::vector<float> lg;
                        maya::e2e::run_ds4_multigroup_tp_step(*ops, stages, &tok, 1u, false, false, true, nullptr, &lg);
                        out.dec_toks.push_back(argmax_vec(lg));
                        out.dec_logits.push_back(std::move(lg));
                    }
                    out.promotions = raw_ptrs[0]->ds4_exl3_exp_promotions();

                    // Verify statics untouched, resident_keys() drains & validates map/LRU invariants cleanly,
                    // and borrow/reclaim + reset() drain cleanly on every rank!
                    for (size_t r = 0u; r < W; ++r) {
                        const auto all_keys = raw_ptrs[r]->ds4_exl3_resident_keys();
                        require(all_keys.size() == 32u,
                                "Test 10d: resident_keys() invariant failed after async promotions");
                        require(raw_ptrs[r]->ds4_exl3_async_promo_in_flight() == 0u,
                                "Test 10d: resident_keys() must drain in-flight async promotions");
                    }
                    require(raw_ptrs[0]->ds4_exl3_static_resident_keys() == statics_init,
                            "Test 10d: static slots must never be evicted by async promotions");
                    if (!repeatable) {
                        const uint64_t lent = raw_ptrs[0]->ds4_tp_borrow_for_prompt(1ull << 20);
                        if (lent > 0u) (void) raw_ptrs[0]->ds4_tp_reclaim_for_decode();
                    }
                    for (size_t r = 0u; r < W; ++r) {
                        raw_ptrs[r]->reset();
                        require(raw_ptrs[r]->ds4_exl3_async_promo_in_flight() == 0u,
                                "Test 10d: reset() must drain all in-flight async promotions");
                    }
                    return out;
                };

                const AsyncPromoOut ref_rep = run_promo_mode(/*repeatable=*/true,  /*async_promo=*/true);
                const AsyncPromoOut sync_p  = run_promo_mode(/*repeatable=*/false, /*async_promo=*/false);
                const AsyncPromoOut async_p = run_promo_mode(/*repeatable=*/false, /*async_promo=*/true);

                require(async_p.recent_slots >= 2u && async_p.promotions > 0u,
                        "Test 10d (W=" + std::to_string(W) + "): expected live async DS4_RECENT promotions (recent=" +
                            std::to_string(async_p.recent_slots) + ", promos=" + std::to_string(async_p.promotions) + ")");
                double min_cos_rep  = 1.0;
                double min_cos_sync = 1.0;
                for (size_t s = 0u; s < dec_seq.size(); ++s) {
                    const double cr = cosine_sim(ref_rep.dec_logits[s].data(), async_p.dec_logits[s].data(),
                                                 async_p.dec_logits[s].size());
                    const double cs = cosine_sim(sync_p.dec_logits[s].data(), async_p.dec_logits[s].data(),
                                                 async_p.dec_logits[s].size());
                    min_cos_rep  = std::min(min_cos_rep, cr);
                    min_cos_sync = std::min(min_cos_sync, cs);
                    require(std::isfinite(cr) && cr >= 0.9999 && async_p.dec_toks[s] == ref_rep.dec_toks[s],
                            "Test 10d (W=" + std::to_string(W) + "): async promo vs repeatable mismatch step=" +
                                std::to_string(s) + " cos=" + std::to_string(cr));
                    require(std::isfinite(cs) && cs >= 0.9999 && async_p.dec_toks[s] == sync_p.dec_toks[s],
                            "Test 10d (W=" + std::to_string(W) + "): async promo vs sync promo mismatch step=" +
                                std::to_string(s) + " cos=" + std::to_string(cs));
                }
                require(maya::e2e::gpu_model::global_live_allocs() == 0u,
                        "Test 10d leaked device/pinned memory for W=" + std::to_string(W));
                std::cout << "[PASS] Test 10d: 2-Stage Async DS4_RECENT Promotions + Drain (W=" << W
                          << ", 8/8 greedy exact, promos=" << async_p.promotions
                          << ", min_cos_rep=" << min_cos_rep << ", min_cos_sync=" << min_cos_sync
                          << ", 0 leaks)\n";
            }
        }
    }

    fs::remove_all(dir_late, ec);
    fs::remove_all(dir_rc5, ec);
}

}  // namespace

int main() {
    try {
        test_2xtp4_group_planning();

        const maya_backend_ops_v1 *ops_tbl = maya_gpu_ops_v1();
        if (!ops_tbl) {
            std::cerr << "[SKIP] CUDA backend unavailable\n";
            return 77;
        }
        const auto devs = q4::probe_backend(ops_tbl);
        const int visible_devs = static_cast<int>(devs.size());
        if (visible_devs <= 0) {
            std::cerr << "[SKIP] No CUDA devices\n";
            return 77;
        }

        test_tc_prefill_attention_and_exl3(ops_tbl);
        test_grouped_exl3_p512_prefill(ops_tbl);
        test_ds4_d576_tc_dp4a_and_radix_cand(ops_tbl);
        test_mla_fp4_pager_t_gt_1_and_auto_64k(ops_tbl, visible_devs);
        test_single_token_cancel_replay_n1(ops_tbl);
        if (visible_devs >= 2) {
            test_all_reduce_fp64_pinned(ops_tbl, visible_devs);
            test_all_reduce_fp32_fast_and_hostmap(ops_tbl, visible_devs);
            test_ds4_rc4_late_part_and_rc5_grouped_stream(ops_tbl, visible_devs);
            test_ds4_gguf_tp2_and_468k_recall_2334(ops_tbl, visible_devs);
        }
        if (visible_devs >= 4) {
            test_live_ds4_tp4_numa_and_borrow(ops_tbl, visible_devs);
        } else {
            std::cout << "[INFO] Skipping >=4-GPU TP=4 / TP=8 tests (only " << visible_devs << " GPUs visible)\n";
        }
        require(maya::e2e::gpu_model::global_live_allocs() == 0u, "Final global_live_allocs() != 0");
        std::cout << "[ALL PASS] H42c3 DS4 2x TP4 + NUMA CpuRamExpertLane + DS4_TP_BORROW + TC Prefill tests\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
