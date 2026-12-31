// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h40d_ds4_safetensors_exl3_test.cpp - Clean-room tests for H40d:
//   1. Public EXL3 trellis GPU kernels (mul1, mcg, 3inst; k2=6,7,8,12; T=1,7;
//      strided pre/post Had128 + weighted accumulate) vs exact CPU reference.
//   2. Multi-shard HuggingFace safetensors EXL3 directory loader + inspect +
//      live 1-GPU & 2-GPU ds4 prefill/decode parity with 0 device leaks.

#include "cpu/q4_cpu_exl3.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4g_exl3_fast.h"
#include "q4_exl3_load.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_model.h"
#include "src/exec/inspect.h"
#include "src/exec/module_backend.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("H40d FAIL: " + msg);
}

struct xorshift32 {
    uint32_t s = 0x12345678u;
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

// ---- Test 1: EXL3 Trellis GPU vs CPU Reference ----------------------------

void test_trellis_kernels(int dev) {
    maya::exl3::q4g_exl3_fast_check();

    xorshift32 rng{0x40d1cafeu};
    const uint32_t k2_cases[] = {6u, 7u, 8u, 12u};
    const uint8_t  cb_cases[] = {q4::EXL3_CB_3INST, q4::EXL3_CB_MCG, q4::EXL3_CB_MUL1};
    const uint32_t t_cases[]  = {1u, 7u};

    for (uint8_t cb : cb_cases) {
        for (uint32_t k2 : k2_cases) {
            const uint32_t K = 256u;
            const uint32_t N = 256u;
            const size_t tr_bytes = static_cast<size_t>(K / 16u) * (N / 16u) * (4u * k2) * sizeof(uint32_t);
            std::vector<uint8_t> trellis(tr_bytes);
            for (size_t i = 0; i < tr_bytes; i += 4u) {
                const uint32_t v = rng.next();
                std::memcpy(trellis.data() + i, &v, 4u);
            }
            std::vector<uint16_t> suh(K), svh(N);
            for (uint32_t i = 0; i < K; ++i) suh[i] = f32_to_f16_rn(rng.uniform(-0.5f, 0.5f));
            for (uint32_t i = 0; i < N; ++i) svh[i] = f32_to_f16_rn(rng.uniform(-0.25f, 0.25f));

            void *d_tr  = maya::exl3::h6_dev_alloc(dev, tr_bytes);
            void *d_suh = maya::exl3::h6_dev_alloc(dev, K * sizeof(uint16_t));
            void *d_svh = maya::exl3::h6_dev_alloc(dev, N * sizeof(uint16_t));
            maya::exl3::h6_h2d(dev, d_tr, trellis.data(), tr_bytes);
            maya::exl3::h6_h2d(dev, d_suh, suh.data(), K * sizeof(uint16_t));
            maya::exl3::h6_h2d(dev, d_svh, svh.data(), N * sizeof(uint16_t));

            for (uint32_t T : t_cases) {
                std::vector<float> x(static_cast<size_t>(T) * K);
                for (float &v : x) v = rng.uniform(-1.0f, 1.0f);
                std::vector<float> y_cpu(static_cast<size_t>(T) * N, 0.0f);
                maya::exl3::trellis_gemm_f32(trellis.data(), suh.data(), svh.data(), K, N, k2, cb, x.data(), K,
                                             y_cpu.data(), N, T);

                void *d_x    = maya::exl3::h6_dev_alloc(dev, x.size() * sizeof(float));
                void *d_xrot = maya::exl3::h6_dev_alloc(dev, x.size() * sizeof(float));
                void *d_yrot = maya::exl3::h6_dev_alloc(dev, y_cpu.size() * sizeof(float));
                void *d_y    = maya::exl3::h6_dev_alloc(dev, y_cpu.size() * sizeof(float));
                maya::exl3::h6_h2d(dev, d_x, x.data(), x.size() * sizeof(float));

                maya::exl3::gpu_trellis_had128(dev, nullptr, static_cast<const float *>(d_x), K,
                                               static_cast<const uint16_t *>(d_suh), static_cast<float *>(d_xrot), K, T,
                                               K, 0u, 1.0f);
                maya::exl3::gpu_trellis_mm(dev, nullptr, static_cast<const uint8_t *>(d_tr),
                                           static_cast<const float *>(d_xrot), static_cast<float *>(d_yrot), T, K, N,
                                           k2, cb);
                maya::exl3::gpu_trellis_had128(dev, nullptr, static_cast<const float *>(d_yrot), N,
                                               static_cast<const uint16_t *>(d_svh), static_cast<float *>(d_y), N, T, N,
                                               1u, 1.0f);
                maya::exl3::h6_dev_sync(dev);

                std::vector<float> y_gpu(y_cpu.size(), 0.0f);
                maya::exl3::h6_d2h(dev, y_gpu.data(), d_y, y_gpu.size() * sizeof(float));

                float max_abs = 0.0f;
                for (size_t i = 0; i < y_cpu.size(); ++i) {
                    max_abs = std::max(max_abs, std::fabs(y_cpu[i] - y_gpu[i]));
                }
                const double cos = cosine_sim(y_cpu.data(), y_gpu.data(), y_cpu.size());
                require(max_abs < 5e-4f && cos > 0.999999,
                        "trellis parity cb=" + std::to_string(cb) + " k2=" + std::to_string(k2) +
                            " T=" + std::to_string(T) + " max_abs=" + std::to_string(max_abs) +
                            " cos=" + std::to_string(cos));

                // Also verify mode=2 weighted accumulate (alpha = 0.375f on top of base).
                std::vector<float> base(y_cpu.size());
                for (float &v : base) v = rng.uniform(-0.5f, 0.5f);
                maya::exl3::h6_h2d(dev, d_y, base.data(), base.size() * sizeof(float));
                const float alpha = 0.375f;
                maya::exl3::gpu_trellis_had128(dev, nullptr, static_cast<const float *>(d_yrot), N,
                                               static_cast<const uint16_t *>(d_svh), static_cast<float *>(d_y), N, T, N,
                                               2u, alpha);
                maya::exl3::h6_dev_sync(dev);
                maya::exl3::h6_d2h(dev, y_gpu.data(), d_y, y_gpu.size() * sizeof(float));
                float max_acc = 0.0f;
                for (size_t i = 0; i < y_cpu.size(); ++i) {
                    max_acc = std::max(max_acc, std::fabs((base[i] + alpha * y_cpu[i]) - y_gpu[i]));
                }
                require(max_acc < 5e-4f, "trellis mode=2 accum mismatch max_acc=" + std::to_string(max_acc));

                maya::exl3::h6_dev_free(dev, d_x);
                maya::exl3::h6_dev_free(dev, d_xrot);
                maya::exl3::h6_dev_free(dev, d_yrot);
                maya::exl3::h6_dev_free(dev, d_y);
            }
            maya::exl3::h6_dev_free(dev, d_tr);
            maya::exl3::h6_dev_free(dev, d_suh);
            maya::exl3::h6_dev_free(dev, d_svh);
        }
    }
    std::cout << "[PASS] Test 1: EXL3 trellis GPU kernels (3inst/mcg/mul1, k2=6,7,8,12, T=1,7, mode=2)\n";
}

// ---- Test 2: Synthetic Multi-Shard HF Safetensors EXL3 DS4 Directory ------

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
        require(os.good(), "failed to open shard for writing: " + path.string());
        os.write(reinterpret_cast<const char *>(&hlen), 8);
        os.write(hs.data(), static_cast<std::streamsize>(hs.size()));
        if (!payload.empty()) {
            os.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
        require(os.good(), "failed writing shard: " + path.string());
    }
};

void build_synthetic_ds4_exl3_dir(const fs::path &dir) {
    fs::create_directories(dir);
    xorshift32 rng{0x40d2beefu};

    const uint32_t NL = 4u, E = 128u, V = 256u, H = 4u, HD = 128u, QR = 128u;
    const uint32_t OG = 2u, OL = 128u, OA_PER = (H / OG) * HD, OA_TOT = OG * OL;
    const uint32_t IH = 2u, ID = 128u, NE = 4u, FF = 128u, HC = 4u;

    // Write config.json matching DeepSeek-V4.1-Flash EXL3 structure.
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
              "    \"compress_ratios\": [0, 2, 2, 2],\n"
              "    \"kv_source_layer_ids\": [1],\n"
              "    \"index_source_layer_ids\": [1, 3],\n"
              "    \"index_n_heads\": " << IH << ",\n"
              "    \"index_head_dim\": " << ID << ",\n"
              "    \"index_topk\": 8,\n"
              "    \"candidate_block_size\": 4,\n"
              "    \"candidate_top_k_blocks\": 4,\n"
              "    \"mhc_n_streams\": " << HC << ",\n"
              "    \"mhc_sinkhorn_iters\": 10,\n"
              "    \"mhc_eps\": 1e-6,\n"
              "    \"max_position_embeddings\": 2048\n"
              "  }\n"
              "}\n";
    }

    shard_builder shards[3];
    std::vector<std::pair<std::string, std::string>> wmap;
    const std::string shard_names[3] = {
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    };

    auto add_bf16 = [&](int si, const std::string &name, const std::vector<int64_t> &shape, float scale, float bias = 0.0f) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(bias + rng.uniform(-scale, scale));
        shards[si].add(name, "BF16", shape, v.data(), v.size() * sizeof(uint16_t));
        wmap.emplace_back(name, shard_names[si]);
    };
    auto add_f16 = [&](int si, const std::string &name, const std::vector<int64_t> &shape, float scale) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_f16_rn(rng.uniform(-scale, scale));
        shards[si].add(name, "F16", shape, v.data(), v.size() * sizeof(uint16_t));
        wmap.emplace_back(name, shard_names[si]);
    };
    auto add_f32 = [&](int si, const std::string &name, const std::vector<int64_t> &shape, float scale, float bias = 0.0f) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = bias + rng.uniform(-scale, scale);
        shards[si].add(name, "F32", shape, v.data(), v.size() * sizeof(float));
        wmap.emplace_back(name, shard_names[si]);
    };
    auto add_exl3 = [&](int si, const std::string &base, uint32_t k, uint32_t n, uint32_t k2) {
        const size_t n_i16 = static_cast<size_t>(k / 16u) * (n / 16u) * (8u * k2);
        std::vector<uint16_t> tr(n_i16);
        for (uint16_t &x : tr) x = static_cast<uint16_t>(rng.next() & 0xffffu);
        std::vector<uint16_t> suh(k), svh(n);
        for (uint32_t i = 0; i < k; ++i) suh[i] = f32_to_f16_rn(rng.uniform(-0.15f, 0.15f));
        for (uint32_t i = 0; i < n; ++i) svh[i] = f32_to_f16_rn(rng.uniform(-0.10f, 0.10f));
        const int32_t tag = 1;
        shards[si].add(base + ".trellis", "I16", {static_cast<int64_t>(k / 16u), static_cast<int64_t>(n / 16u),
                                                  static_cast<int64_t>(8u * k2)},
                       tr.data(), tr.size() * sizeof(uint16_t));
        shards[si].add(base + ".suh", "F16", {static_cast<int64_t>(k)}, suh.data(), suh.size() * sizeof(uint16_t));
        shards[si].add(base + ".svh", "F16", {static_cast<int64_t>(n)}, svh.data(), svh.size() * sizeof(uint16_t));
        shards[si].add(base + ".mul1", "I32", {}, &tag, sizeof(tag));
        wmap.emplace_back(base + ".trellis", shard_names[si]);
        wmap.emplace_back(base + ".suh", shard_names[si]);
        wmap.emplace_back(base + ".svh", shard_names[si]);
        wmap.emplace_back(base + ".mul1", shard_names[si]);
    };

    // Shard 0: embed + layers 0..1; Shard 1: layers 2..3; Shard 2: norm + head.
    add_bf16(0, "embed.weight", {static_cast<int64_t>(V), static_cast<int64_t>(E)}, 0.1f);
    add_bf16(2, "norm.weight", {static_cast<int64_t>(E)}, 0.05f, 1.0f);
    add_exl3(2, "head", E, V, 12u);  // 6 bpw head

    for (uint32_t il = 0; il < NL; ++il) {
        const int si = (il < 2u) ? 0 : 1;
        const std::string lp = "layers." + std::to_string(il) + ".";
        add_bf16(si, lp + "attn_norm.weight", {static_cast<int64_t>(E)}, 0.05f, 1.0f);
        add_bf16(si, lp + "ffn_norm.weight", {static_cast<int64_t>(E)}, 0.05f, 1.0f);
        add_f32(si, lp + "hc_attn_fn", {static_cast<int64_t>(HC * HC + 2u * HC), static_cast<int64_t>(HC * E)}, 0.02f);
        add_f32(si, lp + "hc_attn_base", {static_cast<int64_t>(HC * HC + 2u * HC)}, 0.05f);
        add_f32(si, lp + "hc_attn_scale", {3}, 0.05f, 0.1f);
        add_f32(si, lp + "hc_ffn_fn", {static_cast<int64_t>(HC * HC + 2u * HC), static_cast<int64_t>(HC * E)}, 0.02f);
        add_f32(si, lp + "hc_ffn_base", {static_cast<int64_t>(HC * HC + 2u * HC)}, 0.05f);
        add_f32(si, lp + "hc_ffn_scale", {3}, 0.05f, 0.1f);

        add_exl3(si, lp + "attn.wq_a", E, QR, 8u);
        add_bf16(si, lp + "attn.q_norm.weight", {static_cast<int64_t>(QR)}, 0.05f, 1.0f);
        add_exl3(si, lp + "attn.wq_b", QR, H * HD, 8u);
        add_exl3(si, lp + "attn.wkv", E, HD, 8u);
        add_bf16(si, lp + "attn.kv_norm.weight", {static_cast<int64_t>(HD)}, 0.05f, 1.0f);
        add_f32(si, lp + "attn.attn_sink", {static_cast<int64_t>(H)}, 0.1f);
        for (uint32_t gi = 0; gi < OG; ++gi) {
            add_exl3(si, lp + "attn.wo_a.slice." + std::to_string(gi), OA_PER, OL, 8u);
        }
        add_exl3(si, lp + "attn.wo_b", OA_TOT, E, 8u);

        if (il == 1u) {
            add_bf16(si, lp + "attn.compressor.norm.weight", {static_cast<int64_t>(HD)}, 0.05f, 1.0f);
            add_exl3(si, lp + "attn.compressor.wgate", E, HD, 8u);
            add_exl3(si, lp + "attn.compressor.wkv", E, HD, 8u);
            add_bf16(si, lp + "attn.indexer.k_norm.weight", {static_cast<int64_t>(ID)}, 0.05f, 1.0f);
            add_f16(si, lp + "attn.indexer.wk.weight", {static_cast<int64_t>(ID), static_cast<int64_t>(HD)}, 0.05f);
        }
        if (il == 1u || il == 3u) {
            add_f16(si, lp + "attn.indexer.weights_proj.weight", {static_cast<int64_t>(IH), static_cast<int64_t>(E)}, 0.05f);
            add_exl3(si, lp + "attn.indexer.wq_b", QR, IH * ID, 8u);
        }

        add_f16(si, lp + "ffn.gate.weight", {static_cast<int64_t>(NE), static_cast<int64_t>(E)}, 0.1f);
        add_f16(si, lp + "ffn.gate.bias", {static_cast<int64_t>(NE)}, 0.05f);
        add_exl3(si, lp + "ffn.shared_experts.w1", E, FF, 8u);
        add_exl3(si, lp + "ffn.shared_experts.w3", E, FF, 8u);
        add_exl3(si, lp + "ffn.shared_experts.w2", FF, E, 8u);

        const uint32_t exp_k2 = (il == 1u || il == 2u) ? 6u : 8u;  // mixed 3bpw + 4bpw across layers
        for (uint32_t e = 0; e < NE; ++e) {
            const std::string eb = lp + "ffn.experts." + std::to_string(e) + ".";
            add_exl3(si, eb + "w1", E, FF, exp_k2);
            add_exl3(si, eb + "w3", E, FF, exp_k2);
            add_exl3(si, eb + "w2", FF, E, exp_k2);
        }
    }

    for (int si = 0; si < 3; ++si) shards[si].write(dir / shard_names[si]);

    {
        std::ofstream idxf(dir / "model.safetensors.index.json", std::ios::trunc);
        idxf << "{\"metadata\":{\"total_size\":0},\"weight_map\":{\n";
        for (size_t i = 0; i < wmap.size(); ++i) {
            if (i > 0u) idxf << ",\n";
            idxf << "  \"" << wmap[i].first << "\": \"" << wmap[i].second << "\"";
        }
        idxf << "\n}}\n";
    }
}

void test_safetensors_dir_end_to_end(const maya_backend_ops_v1 *gpu_ops, int n_devs) {
    const fs::path tmp_dir = fs::temp_directory_path() / "maya_h40d_ds4_exl3_synth";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    build_synthetic_ds4_exl3_dir(tmp_dir);

    struct dir_guard {
        fs::path p;
        ~dir_guard() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } guard{tmp_dir};

    // 1. Resolver accepts directory, config.json, and model.safetensors.index.json.
    std::string r1, r2, r3;
    require(q4::exl3_safetensors_resolve_dir(tmp_dir.string(), r1), "resolve dir");
    require(q4::exl3_safetensors_resolve_dir((tmp_dir / "config.json").string(), r2), "resolve config.json");
    require(q4::exl3_safetensors_resolve_dir((tmp_dir / "model.safetensors.index.json").string(), r3),
            "resolve index.json");
    require(r1 == r2 && r2 == r3, "resolved paths must match");

    // 2. inspect_model recognizes deepseek41 (ds4) with 0 unmapped tensors.
    const auto ins = maya::exec::inspect_model(tmp_dir.string());
    require(ins.architecture == "deepseek41", "inspect arch=" + ins.architecture);
    require(ins.module.matched && ins.module.id == "ds4", "inspect module=" + ins.module.id);
    require(ins.has_n_layer && ins.n_layer == 4u, "inspect n_layer");
    require(ins.tensor_map.ok && ins.tensor_map.unmapped_tensors == 0u,
            "inspect unmapped=" + std::to_string(ins.tensor_map.unmapped_tensors));

    // 3. 1-GPU prefill + 3 decode steps + deterministic replay + 0 device leaks.
    const uint64_t leaks_before = maya::e2e::gpu_model::global_live_allocs();
    const std::vector<int32_t> prompt = {5, 17, 42, 99};

    auto run_session = [&](const std::vector<int> &devs, std::vector<int32_t> &out_toks,
                           std::vector<float> &last_logits) {
        maya::exec::module_backend_options opt{};
        opt.model_path   = tmp_dir.string();
        opt.backend_name = "cuda";
        opt.gpu_ops      = gpu_ops;
        opt.device_index = devs[0];
        if (devs.size() > 1u) opt.devices = devs;
        opt.n_ctx        = 256;
        opt.repeatable   = true;
        maya::exec::loaded_module_info info{};
        auto be = maya::exec::make_module_backend(opt, &info);
        require(info.module_id == "ds4" && info.unmapped_tensors == 0u, "backend module_id/unmapped");
        require(info.n_parts == 3u, "expected 3 safetensors shards, got " + std::to_string(info.n_parts));
        // Match --serve startup sequence (q4_main.cpp): preload weights, then verify INFO vram_slots telemetry is truthful.
        maya::exec::module_preload_weights(*be);
        const auto &binfo = be->info();
        require(binfo.experts_total > 0u && binfo.experts_vram > 0u && binfo.experts_vram_bytes > 0u &&
                    (binfo.experts_vram + binfo.experts_ram) == binfo.experts_total,
                "DS4 EXL3 INFO telemetry mismatch: total=" + std::to_string(binfo.experts_total) +
                    " vram=" + std::to_string(binfo.experts_vram) +
                    " ram=" + std::to_string(binfo.experts_ram) +
                    " vram_bytes=" + std::to_string(binfo.experts_vram_bytes));

        std::vector<float> logits(static_cast<size_t>(info.n_vocab), 0.0f);
        const int32_t seq = be->seq_new();
        q4::seq_input in{};
        in.n      = static_cast<int64_t>(prompt.size());
        in.tokens = prompt.data();
        q4::append_options ao{};
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = &logits;
        be->append(seq, in, ao);

        auto argmax = [&]() -> int32_t {
            int32_t best = 0;
            float bv = -1e30f;
            for (size_t i = 0; i < logits.size(); ++i) {
                require(std::isfinite(logits[i]), "non-finite logit");
                if (logits[i] > bv) {
                    bv   = logits[i];
                    best = static_cast<int32_t>(i);
                }
            }
            return best;
        };
        out_toks.clear();
        int32_t next_tok = argmax();
        out_toks.push_back(next_tok);
        for (int step = 0; step < 3; ++step) {
            q4::seq_input sin{};
            sin.n      = 1;
            sin.tokens = &next_tok;
            be->append(seq, sin, ao);
            next_tok = argmax();
            out_toks.push_back(next_tok);
        }
        be->seq_free(seq);
        last_logits = logits;
    };

    std::vector<int32_t> t1a, t1b;
    std::vector<float>   l1a, l1b;
    run_session({0}, t1a, l1a);
    run_session({0}, t1b, l1b);
    require(t1a == t1b, "1-GPU deterministic token mismatch");
    float max_det = 0.0f;
    for (size_t i = 0; i < l1a.size(); ++i) max_det = std::max(max_det, std::fabs(l1a[i] - l1b[i]));
    require(max_det < 1e-5f, "1-GPU deterministic logit drift=" + std::to_string(max_det));
    require(maya::e2e::gpu_model::global_live_allocs() == leaks_before, "1-GPU device leak detected");
    std::cout << "[PASS] Test 2a: 1-GPU multi-shard HF safetensors EXL3 DS4 prefill+decode (0 leaks)\n";

    // Test 2c: Phase 3C DS4 EXL3 partial StepGraph capture+replay parity vs eager
    {
        struct ScopedEnvVar {
            std::string name;
            bool        had_prev = false;
            std::string prev;
            bool        restored = false;
            ScopedEnvVar(const char *k, const char *v) : name(k) {
                if (const char *old = std::getenv(k)) {
                    had_prev = true;
                    prev     = old;
                }
                if (!set_raw(k, v)) {
                    throw std::runtime_error("ScopedEnvVar: failed to set " + name);
                }
            }
            bool restore() noexcept {
                if (restored) return true;
                restored = true;
                return set_raw(name.c_str(), had_prev ? prev.c_str() : nullptr);
            }
            ~ScopedEnvVar() noexcept {
                (void) restore();
            }
            static bool set_raw(const char *k, const char *v) noexcept {
#if defined(_WIN32)
                return _putenv_s(k, v ? v : "") == 0;
#else
                if (v) {
                    return setenv(k, v, 1) == 0;
                }
                return unsetenv(k) == 0;
#endif
            }
        };
        // F2.1: Verify checked restoration AND exception-path restoration of ScopedEnvVar.
        {
            const char *probe_k = "MAYA_Q4_TEST_SCOPED_ENV_PROBE";
            require(ScopedEnvVar::set_raw(probe_k, "orig_val"), "Test 2c: failed to seed env probe");
            bool threw_probe = false;
            try {
                ScopedEnvVar g(probe_k, "temp_val");
                const char *cur = std::getenv(probe_k);
                require(cur != nullptr && std::string(cur) == "temp_val", "Test 2c: ScopedEnvVar did not apply value");
                throw std::runtime_error("forced unwind");
            } catch (const std::runtime_error &) {
                threw_probe = true;
            }
            const char *after = std::getenv(probe_k);
            require(threw_probe && after != nullptr && std::string(after) == "orig_val",
                    "Test 2c: ScopedEnvVar failed exception-path restoration");
            require(ScopedEnvVar::set_raw(probe_k, nullptr), "Test 2c: failed to clear env probe");
        }
        auto run_ds4_exl3_graph = [&](bool graphs, std::vector<int32_t> &toks, std::vector<float> &out_l,
                                      std::string &cstat) {
            maya::exec::module_backend_options opt{};
            opt.model_path   = tmp_dir.string();
            opt.backend_name = "cuda";
            opt.gpu_ops      = gpu_ops;
            opt.device_index = 0;
            opt.n_ctx        = 256;
            opt.repeatable   = false;
            maya::exec::loaded_module_info info{};
            std::unique_ptr<q4::backend> be;
            {
                ScopedEnvVar guard("MAYA_Q4_GPU_GRAPH", graphs ? nullptr : "0");
                be = maya::exec::make_module_backend(opt, &info);
                require(guard.restore(), "Test 2c: ScopedEnvVar failed to restore MAYA_Q4_GPU_GRAPH");
            }
            std::vector<float> logits(static_cast<size_t>(info.n_vocab), 0.0f);
            const int32_t seq = be->seq_new();
            q4::seq_input in{};
            in.n      = static_cast<int64_t>(prompt.size());
            in.tokens = prompt.data();
            q4::append_options ao{};
            ao.logits     = q4::logits_mode::last;
            ao.logits_out = &logits;
            be->append(seq, in, ao);
            auto argmax = [&]() -> int32_t {
                int32_t best = 0;
                float bv = -1e30f;
                for (size_t i = 0; i < logits.size(); ++i) {
                    require(std::isfinite(logits[i]), "Test 2c: non-finite logit");
                    if (logits[i] > bv) {
                        bv = logits[i];
                        best = static_cast<int32_t>(i);
                    }
                }
                return best;
            };
            toks.clear();
            int32_t nt = argmax();
            toks.push_back(nt);
            for (int step = 0; step < 5; ++step) {
                q4::seq_input sin{};
                sin.n      = 1;
                sin.tokens = &nt;
                be->append(seq, sin, ao);
                nt = argmax();
                toks.push_back(nt);
            }
            cstat = be->capture_stat();
            be->seq_free(seq);
            out_l = logits;
        };
        std::vector<int32_t> tg_off, tg_on;
        std::vector<float>   lg_off, lg_on;
        std::string st_off, st_on;
        run_ds4_exl3_graph(false, tg_off, lg_off, st_off);
        run_ds4_exl3_graph(true, tg_on, lg_on, st_on);
        const double cos = cosine_sim(lg_off.data(), lg_on.data(), lg_off.size());
        auto parse_graphs = [](const std::string & st, uint64_t & cap_out, uint64_t & rep_out) {
            cap_out = 0;
            rep_out = 0;
            const auto gp = st.find("graphs=");
            if (gp != std::string::npos) {
                std::sscanf(st.c_str() + gp, "graphs=%llu/%llu",
                            reinterpret_cast<unsigned long long *>(&cap_out),
                            reinterpret_cast<unsigned long long *>(&rep_out));
            }
        };
        uint64_t c_off = 0, r_off = 0, c_on = 0, r_on = 0;
        parse_graphs(st_off, c_off, r_off);
        parse_graphs(st_on, c_on, r_on);
        require(c_off == 0u && r_off == 0u,
                "Test 2c: expected zero off-mode StepGraph captures/replays (stat='" + st_off + "')");
        require(c_on > 0u && r_on > 0u,
                "Test 2c: expected DS4 EXL3 partial StepGraph captures/replays > 0 (stat='" + st_on + "')");
        require(tg_off == tg_on && cos > 0.99999,
                "Test 2c: DS4 EXL3 partial StepGraph parity mismatch cos=" + std::to_string(cos));
        require(maya::e2e::gpu_model::global_live_allocs() == leaks_before, "Test 2c: device leak detected");
        std::cout << "[PASS] Test 2c: DS4 EXL3 partial StepGraph capture+replay (off=" << c_off << "/" << r_off
                  << ", on=" << c_on << "/" << r_on << ", cos=" << cos << ", 0 leaks)\n";
    }

    if (n_devs >= 2) {
        std::vector<int32_t> t2;
        std::vector<float>   l2;
        run_session({0, 1}, t2, l2);
        const double cos = cosine_sim(l1a.data(), l2.data(), l1a.size());
        require(t1a == t2 && cos > 0.99999,
                "2-GPU vs 1-GPU parity mismatch cos=" + std::to_string(cos));
        require(maya::e2e::gpu_model::global_live_allocs() == leaks_before, "2-GPU device leak detected");
        std::cout << "[PASS] Test 2b: 2-GPU multi-shard HF safetensors EXL3 DS4 pipeline parity (cos=" << cos
                  << ", 0 leaks)\n";
    }

    // Test 2d (P6-HF1 Fix 4): Verify (a) --repeatable keeps fixed EXL3 expert placement across
    // consecutive requests with partial VRAM cache + CPU RAM lane (zero dynamic promotion drift),
    // (b) trunk_expert_stats() reports live vram_slots & ram_slots, and (c) tight N5 DeviceMemoryLedger
    // budget clamps init_ds4_exl3_exp_cache() cleanly without tripping R3 device memory budget exceeded!
    {
        auto src = maya::loader::gguf_source::open(tmp_dir.string());
        auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size  = sizeof view;
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        auto mod   = reg.select(view);
        auto files = maya::loader::make_model_files(*src);
        auto inst  = maya::loader::create(mod, nullptr, &files->files);
        auto geom  = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, files->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "Test 2d: binder failed");

        q4::gpu_backend_options gopt{};
        gopt.repeatable = true;
        auto ops = q4::open_backend(gpu_ops, gopt);

        // (a) Partial VRAM cache (cap=2 -> 1 active slot + 1 stream slot out of 8 experts) + CPU RAM lane:
        // two consecutive requests on the SAME model must yield bit-identical logits and zero extra misses!
        {
            maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
            gm.set_cpu_ram_lane(true, 2);
            gm.set_ds4_exl3_vram_slots_cap(2u);
            gm.preload_weights();
            gm.prepopulate_ds4_exl3_expert_cache();
            const auto est = gm.trunk_expert_stats();
            require(gm.ds4_exl3_active() && est.vram_experts == 1u && est.ram_experts == est.total_experts - 1u &&
                        est.vram_bytes > 0u && est.ram_bytes > 0u,
                    "Test 2d: expected live EXL3 trunk_expert_stats with 1 VRAM slot + remaining RAM experts");

            std::vector<uint32_t> p_u32(prompt.begin(), prompt.end());
            const auto st0     = gm.stats();
            const auto lg_req1 = gm.forward(p_u32.data(), static_cast<uint32_t>(p_u32.size()));
            const uint32_t t1  = static_cast<uint32_t>(std::max_element(lg_req1.begin(), lg_req1.end()) - lg_req1.begin());
            const auto lg_d1   = gm.forward(&t1, 1u);
            const auto st1     = gm.stats();
            const uint64_t hits1 = st1.ds4_exl3_exp_vram_hits - st0.ds4_exl3_exp_vram_hits;
            const uint64_t cpu1  = st1.ds4_exl3_exp_cpu_evals - st0.ds4_exl3_exp_cpu_evals;

            // Reset and run an identical second request on the SAME gpu_model instance: must be bit-identical
            // with identical VRAM hit / CPU cold-lane counts (zero dynamic promotion drift)!
            gm.reset();
            const auto lg_req2 = gm.forward(p_u32.data(), static_cast<uint32_t>(p_u32.size()));
            const uint32_t t2  = static_cast<uint32_t>(std::max_element(lg_req2.begin(), lg_req2.end()) - lg_req2.begin());
            const auto lg_d2   = gm.forward(&t2, 1u);
            const auto st2     = gm.stats();
            const uint64_t hits2 = st2.ds4_exl3_exp_vram_hits - st1.ds4_exl3_exp_vram_hits;
            const uint64_t cpu2  = st2.ds4_exl3_exp_cpu_evals - st1.ds4_exl3_exp_cpu_evals;
            require(t1 == t2 && lg_req1 == lg_req2 && lg_d1 == lg_d2 && hits1 == hits2 && cpu1 == cpu2,
                    "Test 2d: --repeatable EXL3 drifted across consecutive requests (hits=" +
                        std::to_string(hits1) + "->" + std::to_string(hits2) +
                        " cpu=" + std::to_string(cpu1) + "->" + std::to_string(cpu2) + ")");
        }

        // (c) Tight N5 DeviceMemoryLedger budget on non-head rank must size EXL3 cache within remaining
        // ledger headroom (even clamping down cleanly) and never throw R3 device memory budget exceeded!
        {
            // First measure baseline dense+non-pool device bytes with cap=1 on a non-head stage.
            uint64_t baseline_bytes = 0u;
            {
                maya::e2e::gpu_model gm_probe(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                gm_probe.set_stage_roles(0u, files->files.n_layer, true, false, false);
                gm_probe.set_cpu_ram_lane(true, 2);
                gm_probe.set_ds4_exl3_vram_slots_cap(1u);
                gm_probe.preload_weights();
                const auto ldg = gm_probe.device_memory_ledger();
                const auto *le = ldg.find(0);
                baseline_bytes = le ? le->allocated_bytes : gm_probe.stats().device_bytes_allocated;
            }
            // Give a tight explicit budget just above dense weights + 4 MiB so unbounded EXL3 pool would trip R3,
            // and verify init_ds4_exl3_exp_cache() respects ledger headroom cleanly without throwing!
            {
                maya::e2e::gpu_model gm_nonhead(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                gm_nonhead.set_stage_roles(0u, files->files.n_layer, true, false, false);
                gm_nonhead.set_cpu_ram_lane(true, 2);
                gm_nonhead.set_device_memory_budget(baseline_bytes + (4ull << 20));
                gm_nonhead.preload_weights();
                require(gm_nonhead.ds4_exl3_active_vram_slots() <= files->files.n_layer * 4u,
                        "Test 2d: tight-ledger non-head active_vram_slots out of bounds");
            }
            {
                // Full-stage tight ledger: preload + forward must complete cleanly with 0 R3 errors.
                maya::e2e::gpu_model gm_tight(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                gm_tight.set_cpu_ram_lane(true, 2);
                gm_tight.set_device_memory_budget(baseline_bytes + (16ull << 20));
                gm_tight.preload_weights();
                std::vector<uint32_t> p_u32(prompt.begin(), prompt.end());
                const auto logits_tight = gm_tight.forward(p_u32.data(), static_cast<uint32_t>(p_u32.size()));
                require(!logits_tight.empty() && std::isfinite(logits_tight[0]),
                        "Test 2d: tight-ledger DS4 EXL3 forward failed");
            }
        }
        require(maya::e2e::gpu_model::global_live_allocs() == leaks_before, "Test 2d: device leak detected");
        std::cout << "[PASS] Test 2d: DS4 EXL3 --repeatable fixed residency, live INFO vram_slots & N5 R3 ledger sizing (0 leaks)\n";
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "[SKIP] CUDA backend unavailable\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        const int n_devs = static_cast<int>(devs.size());
        if (n_devs <= 0) {
            std::cout << "[SKIP] No CUDA devices\n";
            return 77;
        }
        test_trellis_kernels(0);
        test_safetensors_dir_end_to_end(gpu_ops, n_devs);
        std::cout << "[ALL PASS] H40d DS4 multi-shard safetensors EXL3 tests\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
