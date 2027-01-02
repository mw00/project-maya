// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// test_v205_needmorevram_cpp.cpp - Unit tests for v2.0.5 C++ kernel, loader, and
// mixed-pack integrations (#1868, #1940/#2467, #2009 reference contract):
//   1. #1868 vendor-agnostic mixed pack filter ("cuda+hip", "hip+cuda", "cuda+sycl",
//      "sycl+cuda", "hip+sycl", "sycl+hip") + negative filter rejection.
//   2. #1940 DS4_MTP_QUANT policy parser (all supported specs, off-tokens, invalid specs).
//   3. #1940/#2467 DeepSeek-V4.1-Flash EXL3 multi-shard directory loader binding:
//      - in-shard mtp.* (EXL3 routed experts, markov head, confidence head, DS4_MTP_QUANT)
//      - in-shard vision.* / aligner.* / image_* (fused mlp.w1 and split mlp.gate+up)
//      - sibling Engram-BF16 shards (model-00047/00048-of-00048.safetensors, both under
//        Engram-BF16/ and at root) bound into blk.<il>.engram_embd.weight + companions.
//   4. #2009 clamped ReLU^2 + 32-row MXFP8 requantization reference invariants.

#include "q4_exl3_load.h"
#include "q4_gguf.h"
#include "src/backend/pack_loader_h11.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error("test_v205_needmorevram_cpp FAIL: " + msg);
    }
}

struct dir_guard {
    fs::path p;
    ~dir_guard() {
        std::error_code ec;
        fs::remove_all(p, ec);
    }
};

struct env_guard {
    std::string key;
    bool        had_prev = false;
    std::string prev;

    explicit env_guard(const std::string & k) : key(k) {
#ifdef _WIN32
        char buf[512];
        const DWORD n = GetEnvironmentVariableA(k.c_str(), buf, static_cast<DWORD>(sizeof(buf)));
        if (n > 0u && n < static_cast<DWORD>(sizeof(buf))) {
            had_prev = true;
            prev.assign(buf, static_cast<size_t>(n));
        }
#else
        if (const char * v = std::getenv(k.c_str())) {
            had_prev = true;
            prev     = v;
        }
#endif
    }

    void set(const char * val) const {
#ifdef _WIN32
        SetEnvironmentVariableA(key.c_str(), val);
#else
        if (val == nullptr) {
            unsetenv(key.c_str());
        } else {
            setenv(key.c_str(), val, 1);
        }
#endif
    }

    ~env_guard() {
        set(had_prev ? prev.c_str() : nullptr);
    }
};

struct xorshift32 {
    uint32_t s = 0x205c0de1u;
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
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint16_t>(s | 0x7e00u);
    if (a >= 0x477ff000u) return static_cast<uint16_t>(s | 0x7c00u);
    if (a < 0x38800000u) {
        float af = 0.0f;
        std::memcpy(&af, &a, 4u);
        const uint32_t q = static_cast<uint32_t>(std::nearbyint(af * 16777216.0f));
        return static_cast<uint16_t>(s | q);
    }
    const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
    return static_cast<uint16_t>(s | (r >> 13));
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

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

    void add(const std::string & name, const std::string & dtype, const std::vector<int64_t> & shape,
             const void * src, size_t nbytes) {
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

    void write(const fs::path & path) const {
        if (path.has_parent_path()) {
            fs::create_directories(path.parent_path());
        }
        std::ostringstream hdr;
        hdr << "{";
        for (size_t i = 0; i < recs.size(); ++i) {
            if (i > 0u) hdr << ",";
            const auto & r = recs[i];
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

// ---- 1. #1868 Mixed-vendor pack discovery filter ---------------------------

void test_mixed_vendor_pack_discovery() {
    const fs::path root = fs::temp_directory_path() / "maya_v205_mixed_packs_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    dir_guard guard{root};

#ifdef _WIN32
    const std::string hip_id = "hip-win";
#else
    const std::string hip_id = "hip-rocm64";
#endif
    fs::create_directories(root / "cuda12");
    fs::create_directories(root / hip_id);
    fs::create_directories(root / "sycl");

    {
        const auto d = maya::backend::inspect_installed_packs_root(root, "");
        require(d.root_ok && d.root_exists && d.vendor_errors.empty(), "empty filter root ok");
        require(d.by_vendor.size() == 3u, "empty filter finds cuda+hip+sycl");
        require(d.by_vendor.count("cuda") == 1u && d.by_vendor.count("hip") == 1u && d.by_vendor.count("sycl") == 1u,
                "all 3 vendors present");
    }
    {
        const auto d = maya::backend::inspect_installed_packs_root(root, "cuda+hip");
        require(d.root_ok && d.vendor_errors.empty(), "cuda+hip ok");
        require(d.by_vendor.size() == 2u && d.by_vendor.count("cuda") == 1u && d.by_vendor.count("hip") == 1u &&
                    d.by_vendor.count("sycl") == 0u,
                "cuda+hip selects exactly cuda and hip");
    }
    {
        const auto d = maya::backend::inspect_installed_packs_root(root, "hip+cuda");
        require(d.root_ok && d.vendor_errors.empty(), "hip+cuda ok");
        require(d.by_vendor.size() == 2u && d.by_vendor.count("cuda") == 1u && d.by_vendor.count("hip") == 1u &&
                    d.by_vendor.count("sycl") == 0u,
                "hip+cuda selects exactly cuda and hip");
    }
    {
        const auto d = maya::backend::inspect_installed_packs_root(root, "cuda+sycl");
        require(d.by_vendor.size() == 2u && d.by_vendor.count("cuda") == 1u && d.by_vendor.count("sycl") == 1u,
                "cuda+sycl selects exactly cuda and sycl");
    }
    {
        const auto d = maya::backend::inspect_installed_packs_root(root, "sycl+cuda");
        require(d.by_vendor.size() == 2u && d.by_vendor.count("cuda") == 1u && d.by_vendor.count("sycl") == 1u,
                "sycl+cuda selects exactly cuda and sycl");
    }
    {
        const auto d = maya::backend::inspect_installed_packs_root(root, "hip+sycl");
        require(d.by_vendor.size() == 2u && d.by_vendor.count("hip") == 1u && d.by_vendor.count("sycl") == 1u,
                "hip+sycl selects exactly hip and sycl");
    }
    {
        const auto d = maya::backend::inspect_installed_packs_root(root, "hip");
        require(d.by_vendor.size() == 1u && d.by_vendor.count("hip") == 1u, "single hip filter");
    }
    for (const char * bad : {"cuda+cuda", "hip+hip", "cuda+", "+hip", "cuda+hip+sycl", "cuda+metal", "cpu+cuda", "nope"}) {
        const auto d = maya::backend::inspect_installed_packs_root(root, bad);
        require(d.by_vendor.empty(), std::string("malformed filter rejected: ") + bad);
    }
    std::cout << "[PASS] Test 1: #1868 vendor-agnostic mixed pack filter (cuda+hip / hip+cuda / cuda+sycl / negative)\n";
}

// ---- 2. #1940 DS4_MTP_QUANT parser -----------------------------------------

void test_mtp_quant_parser() {
    q4::exl3_mtp_quant_policy pol{};
    std::string err;

    require(q4::exl3_parse_mtp_quant(nullptr, true, pol, &err) && !pol.requested && pol.ggml_type == q4::T_EXL3 &&
                pol.tag == "exl3",
            "nullptr -> default exl3");
    require(q4::exl3_parse_mtp_quant("", true, pol, &err) && !pol.requested, "empty -> default exl3");
    for (const char * off : {"none", "OFF", "0", "EXL3"}) {
        require(q4::exl3_parse_mtp_quant(off, true, pol, &err) && !pol.requested && pol.tag == "exl3",
                std::string("allow_off accepts ") + off);
        require(!q4::exl3_parse_mtp_quant(off, false, pol, &err) && !err.empty(),
                std::string("!allow_off rejects ") + off);
    }

    struct spec_case {
        const char * input;
        uint32_t     expect_type;
        const char * expect_tag;
    };
    const spec_case cases[] = {
        {"mxfp4", q4::T_MXFP4, "mxfp4"},     {"4", q4::T_MXFP4, "mxfp4"},
        {"Q2_K", q4::T_Q2_K, "q2_k"},        {"q2", q4::T_Q2_K, "q2_k"},
        {"iq2_xxs", q4::T_IQ2_XXS, "iq2_xxs"}, {"IQ2", q4::T_IQ2_XXS, "iq2_xxs"},
        {"iq2_xs", q4::T_IQ2_XS, "iq2_xs"},  {"iq2_s", q4::T_IQ2_S, "iq2_s"},
        {"iq3_xxs", q4::T_IQ3_XXS, "iq3_xxs"}, {"iq3_s", q4::T_IQ3_S, "iq3_s"},
        {"q3_k", q4::T_Q3_K, "q3_k"},        {"Q3", q4::T_Q3_K, "q3_k"},
        {"iq4_xs", q4::T_IQ4_XS, "iq4_xs"},
    };
    for (const auto & c : cases) {
        require(q4::exl3_parse_mtp_quant(c.input, true, pol, &err) && pol.requested &&
                    pol.ggml_type == c.expect_type && pol.tag == c.expect_tag,
                std::string("valid DS4_MTP_QUANT=") + c.input);
    }
    for (const char * bad : {"q4_k", "fp8", "nvfp4", "bogus"}) {
        require(!q4::exl3_parse_mtp_quant(bad, true, pol, &err) && !err.empty(),
                std::string("invalid DS4_MTP_QUANT rejected: ") + bad);
    }
    std::cout << "[PASS] Test 2: #1940 DS4_MTP_QUANT parser (all 9 target quant types + aliases + rejections)\n";
}

// ---- 3. #1940/#2467 EXL3 in-shard MTP, Vision/Aligner & Sibling Engram -----

void build_synthetic_ds4_exl3_with_companions(const fs::path & dir, bool engram_in_subfolder) {
    fs::create_directories(dir);
    xorshift32 rng{0x19402467u};

    const uint32_t NL = 4u, E = 128u, V = 256u, H = 4u, HD = 128u, QR = 128u;
    const uint32_t OG = 2u, OL = 128u, OA_PER = (H / OG) * HD, OA_TOT = OG * OL;
    const uint32_t IH = 2u, ID = 128u, NE = 4u, FF = 128u, HC = 4u;
    const uint32_t EG_HD = 64u, EG_R1 = 128u, EG_R3 = 160u;
    const uint32_t VD = 64u, VH = 4u, VI = 128u, VP = 14u, VM = 2u, VL = 2u;
    const int32_t  IMG_TOK = 128815;

    {
        std::ofstream cf(dir / "config.json", std::ios::trunc);
        cf << "{\n"
              "  \"architectures\": [\"DeepseekV41ForCausalLM\"],\n"
              "  \"model_type\": \"deepseek_v41\",\n"
              "  \"image_token_id\": " << IMG_TOK << ",\n"
              "  \"quantization_config\": {\n"
              "    \"quant_method\": \"exl3\",\n"
              "    \"codebook\": \"mul1\",\n"
              "    \"head_bits\": 6,\n"
              "    \"avg_bits\": 3.5\n"
              "  },\n"
              "  \"vision_config\": {\n"
              "    \"num_hidden_layers\": " << VL << ",\n"
              "    \"hidden_size\": " << VD << ",\n"
              "    \"num_attention_heads\": " << VH << ",\n"
              "    \"intermediate_size\": " << VI << ",\n"
              "    \"patch_size\": " << VP << ",\n"
              "    \"downsample_ratio\": " << VM << ",\n"
              "    \"max_image_tokens\": 1024,\n"
              "    \"rope_theta\": 10000\n"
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
              "    \"n_routed_experts\": " << NE << ",\n"
              "    \"num_experts_per_tok\": 2,\n"
              "    \"engram_layer_ids\": [1, 3],\n"
              "    \"engram_head_dim\": " << EG_HD << ",\n"
              "    \"engram_n_heads\": 4,\n"
              "    \"engram_max_ngram_size\": 4,\n"
              "    \"kv_source_layer_ids\": [1],\n"
              "    \"index_source_layer_ids\": [1, 3],\n"
              "    \"index_n_heads\": " << IH << ",\n"
              "    \"index_head_dim\": " << ID << ",\n"
              "    \"hc_mult\": " << HC << "\n"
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

    auto add_bf16 = [&](int si, const std::string & name, const std::vector<int64_t> & shape, float scale,
                        float bias = 0.0f) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(bias + rng.uniform(-scale, scale));
        shards[si].add(name, "BF16", shape, v.data(), v.size() * sizeof(uint16_t));
        wmap.emplace_back(name, shard_names[si]);
    };
    auto add_f16 = [&](int si, const std::string & name, const std::vector<int64_t> & shape, float scale) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_f16_rn(rng.uniform(-scale, scale));
        shards[si].add(name, "F16", shape, v.data(), v.size() * sizeof(uint16_t));
        wmap.emplace_back(name, shard_names[si]);
    };
    auto add_f32 = [&](int si, const std::string & name, const std::vector<int64_t> & shape, float scale,
                       float bias = 0.0f) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = bias + rng.uniform(-scale, scale);
        shards[si].add(name, "F32", shape, v.data(), v.size() * sizeof(float));
        wmap.emplace_back(name, shard_names[si]);
    };
    auto add_exl3 = [&](int si, const std::string & base, uint32_t k, uint32_t n, uint32_t k2) {
        const size_t n_i16 = static_cast<size_t>(k / 16u) * (n / 16u) * (8u * k2);
        std::vector<uint16_t> tr(n_i16);
        for (uint16_t & x : tr) x = static_cast<uint16_t>(rng.next() & 0xffffu);
        std::vector<uint16_t> suh(k), svh(n);
        for (uint32_t i = 0; i < k; ++i) suh[i] = f32_to_f16_rn(rng.uniform(-0.15f, 0.15f));
        for (uint32_t i = 0; i < n; ++i) svh[i] = f32_to_f16_rn(rng.uniform(-0.10f, 0.10f));
        const int32_t tag = 1;
        shards[si].add(base + ".trellis", "I16",
                       {static_cast<int64_t>(k / 16u), static_cast<int64_t>(n / 16u), static_cast<int64_t>(8u * k2)},
                       tr.data(), tr.size() * sizeof(uint16_t));
        shards[si].add(base + ".suh", "F16", {static_cast<int64_t>(k)}, suh.data(), suh.size() * sizeof(uint16_t));
        shards[si].add(base + ".svh", "F16", {static_cast<int64_t>(n)}, svh.data(), svh.size() * sizeof(uint16_t));
        shards[si].add(base + ".mul1", "I32", {}, &tag, sizeof(tag));
        wmap.emplace_back(base + ".trellis", shard_names[si]);
        wmap.emplace_back(base + ".suh", shard_names[si]);
        wmap.emplace_back(base + ".svh", shard_names[si]);
        wmap.emplace_back(base + ".mul1", shard_names[si]);
    };

    // Trunk top-level + 4 layers.
    add_bf16(0, "embed.weight", {static_cast<int64_t>(V), static_cast<int64_t>(E)}, 0.1f);
    add_bf16(2, "norm.weight", {static_cast<int64_t>(E)}, 0.05f, 1.0f);
    add_exl3(2, "head", E, V, 12u);

    for (uint32_t il = 0; il < NL; ++il) {
        const int si = (il < 2u) ? 0 : 1;
        const std::string lp = "layers." + std::to_string(il) + ".";
        add_bf16(si, lp + "attn_norm.weight", {static_cast<int64_t>(E)}, 0.05f, 1.0f);
        add_bf16(si, lp + "ffn_norm.weight", {static_cast<int64_t>(E)}, 0.05f, 1.0f);
        add_exl3(si, lp + "attn.wq_a", E, QR, 8u);
        add_bf16(si, lp + "attn.q_norm.weight", {static_cast<int64_t>(QR)}, 0.05f, 1.0f);
        add_exl3(si, lp + "attn.wq_b", QR, H * HD, 8u);
        add_exl3(si, lp + "attn.wkv", E, HD, 8u);
        add_bf16(si, lp + "attn.kv_norm.weight", {static_cast<int64_t>(HD)}, 0.05f, 1.0f);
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
            add_f16(si, lp + "attn.indexer.weights_proj.weight", {static_cast<int64_t>(IH), static_cast<int64_t>(E)},
                    0.05f);
            add_exl3(si, lp + "attn.indexer.wq_b", QR, IH * ID, 8u);
            add_f16(si, lp + "engram.wkv.weight", {static_cast<int64_t>((HC + 1u) * E), static_cast<int64_t>(3u * 4u * EG_HD)},
                    0.05f);
            add_f32(si, lp + "engram.q_weight", {static_cast<int64_t>(HC), static_cast<int64_t>(E)}, 0.05f);
            add_f32(si, lp + "engram.k_weight", {static_cast<int64_t>(HC), static_cast<int64_t>(E)}, 0.05f);
        }
        add_f16(si, lp + "ffn.gate.weight", {static_cast<int64_t>(NE), static_cast<int64_t>(E)}, 0.1f);
        add_f16(si, lp + "ffn.gate.bias", {static_cast<int64_t>(NE)}, 0.05f);
        add_exl3(si, lp + "ffn.shared_experts.w1", E, FF, 8u);
        add_exl3(si, lp + "ffn.shared_experts.w3", E, FF, 8u);
        add_exl3(si, lp + "ffn.shared_experts.w2", FF, E, 8u);
        for (uint32_t e = 0; e < NE; ++e) {
            const std::string eb = lp + "ffn.experts." + std::to_string(e) + ".";
            add_exl3(si, eb + "w1", E, FF, 6u);
            add_exl3(si, eb + "w3", E, FF, 6u);
            add_exl3(si, eb + "w2", FF, E, 6u);
        }
    }

    // In-shard MTP (mtp.0.*) in shard 2.
    {
        const std::string mp = "mtp.0.";
        add_exl3(2, mp + "main_proj", E, E, 8u);
        add_bf16(2, mp + "main_norm.weight", {static_cast<int64_t>(E)}, 0.05f, 1.0f);
        add_bf16(2, mp + "attn_norm.weight", {static_cast<int64_t>(E)}, 0.05f, 1.0f);
        add_bf16(2, mp + "ffn_norm.weight", {static_cast<int64_t>(E)}, 0.05f, 1.0f);
        add_exl3(2, mp + "attn.wq_a", E, QR, 8u);
        add_bf16(2, mp + "attn.q_norm.weight", {static_cast<int64_t>(QR)}, 0.05f, 1.0f);
        add_exl3(2, mp + "attn.wq_b", QR, H * HD, 8u);
        add_exl3(2, mp + "attn.wkv", E, HD, 8u);
        add_bf16(2, mp + "attn.kv_norm.weight", {static_cast<int64_t>(HD)}, 0.05f, 1.0f);
        for (uint32_t gi = 0; gi < OG; ++gi) {
            add_exl3(2, mp + "attn.wo_a.slice." + std::to_string(gi), OA_PER, OL, 8u);
        }
        add_exl3(2, mp + "attn.wo_b", OA_TOT, E, 8u);
        add_f16(2, mp + "ffn.gate.weight", {static_cast<int64_t>(NE), static_cast<int64_t>(E)}, 0.1f);
        add_f16(2, mp + "ffn.gate.bias", {static_cast<int64_t>(NE)}, 0.05f);
        add_exl3(2, mp + "ffn.shared_experts.w1", E, FF, 8u);
        add_exl3(2, mp + "ffn.shared_experts.w3", E, FF, 8u);
        add_exl3(2, mp + "ffn.shared_experts.w2", FF, E, 8u);
        for (uint32_t e = 0; e < NE; ++e) {
            const std::string eb = mp + "ffn.experts." + std::to_string(e) + ".";
            add_exl3(2, eb + "w1", E, FF, 12u);
            add_exl3(2, eb + "w3", E, FF, 12u);
            add_exl3(2, eb + "w2", FF, E, 12u);
        }
        add_bf16(2, mp + "norm.weight", {static_cast<int64_t>(E)}, 0.05f, 1.0f);
        add_bf16(2, mp + "markov_head.embed.weight", {static_cast<int64_t>(V), static_cast<int64_t>(E)}, 0.05f);
        add_bf16(2, mp + "markov_head.head.weight", {static_cast<int64_t>(V), static_cast<int64_t>(E)}, 0.05f);
        add_f32(2, mp + "confidence_head.proj.weight", {1, static_cast<int64_t>(E)}, 0.05f);
        add_f32(2, mp + "confidence_head.proj.bias", {1}, 0.05f);
    }

    // In-shard Vision + Aligner + image markers in shard 2.
    {
        add_bf16(2, "vision.patch_embed.proj.weight", {static_cast<int64_t>(VD), static_cast<int64_t>(3u * VP * VP)},
                 0.05f);
        add_bf16(2, "vision.patch_embed.proj.bias", {static_cast<int64_t>(VD)}, 0.05f);
        add_bf16(2, "vision.norm.weight", {static_cast<int64_t>(VD)}, 0.05f, 1.0f);
        add_bf16(2, "aligner.w1.weight", {static_cast<int64_t>(E), static_cast<int64_t>(VD * VM * VM)}, 0.05f);
        add_bf16(2, "aligner.w1.bias", {static_cast<int64_t>(E)}, 0.05f);
        add_bf16(2, "aligner.w2.weight", {static_cast<int64_t>(E), static_cast<int64_t>(E)}, 0.05f);
        add_bf16(2, "aligner.w2.bias", {static_cast<int64_t>(E)}, 0.05f);
        add_bf16(2, "image_start", {static_cast<int64_t>(E)}, 0.05f);
        add_bf16(2, "image_newline", {static_cast<int64_t>(E)}, 0.05f);
        add_bf16(2, "image_end", {static_cast<int64_t>(E)}, 0.05f);
        for (uint32_t vl = 0; vl < VL; ++vl) {
            const std::string vp = "vision.blocks." + std::to_string(vl) + ".";
            add_bf16(2, vp + "norm1.weight", {static_cast<int64_t>(VD)}, 0.05f, 1.0f);
            add_bf16(2, vp + "norm2.weight", {static_cast<int64_t>(VD)}, 0.05f, 1.0f);
            add_bf16(2, vp + "attn.wqkv.weight", {static_cast<int64_t>(3u * VD), static_cast<int64_t>(VD)}, 0.05f);
            add_bf16(2, vp + "attn.wqkv.bias", {static_cast<int64_t>(3u * VD)}, 0.05f);
            add_bf16(2, vp + "attn.wo.weight", {static_cast<int64_t>(VD), static_cast<int64_t>(VD)}, 0.05f);
            add_bf16(2, vp + "attn.wo.bias", {static_cast<int64_t>(VD)}, 0.05f);
            if (vl == 0u) {
                add_bf16(2, vp + "mlp.w1.weight", {static_cast<int64_t>(2u * VI), static_cast<int64_t>(VD)}, 0.05f);
            } else {
                add_bf16(2, vp + "mlp.gate.weight", {static_cast<int64_t>(VI), static_cast<int64_t>(VD)}, 0.05f);
                add_bf16(2, vp + "mlp.up.weight", {static_cast<int64_t>(VI), static_cast<int64_t>(VD)}, 0.05f);
            }
            add_bf16(2, vp + "mlp.w2.weight", {static_cast<int64_t>(VD), static_cast<int64_t>(VI)}, 0.05f);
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

    // Sibling Engram-BF16 shards: model-00047-of-00048.safetensors (layer 1)
    // and model-00048-of-00048.safetensors (layer 3), with deterministic BF16 sentinel values.
    const fs::path eg_dir = engram_in_subfolder ? (dir / "Engram-BF16") : dir;
    {
        shard_builder sb47;
        std::vector<uint16_t> e1(static_cast<size_t>(EG_R1) * EG_HD);
        for (size_t i = 0; i < e1.size(); ++i) e1[i] = static_cast<uint16_t>(0x3f80u + (i & 0x3fu));
        sb47.add("layers.1.engram.embed.weight", "BF16", {static_cast<int64_t>(EG_R1), static_cast<int64_t>(EG_HD)},
                 e1.data(), e1.size() * sizeof(uint16_t));
        sb47.write(eg_dir / "model-00047-of-00048.safetensors");
    }
    {
        shard_builder sb48;
        std::vector<uint16_t> e3(static_cast<size_t>(EG_R3) * EG_HD);
        for (size_t i = 0; i < e3.size(); ++i) e3[i] = static_cast<uint16_t>(0x4000u + (i & 0x3fu));
        sb48.add("layers.3.engram.embed.weight", "BF16", {static_cast<int64_t>(EG_R3), static_cast<int64_t>(EG_HD)},
                 e3.data(), e3.size() * sizeof(uint16_t));
        sb48.write(eg_dir / "model-00048-of-00048.safetensors");
    }
}

void test_exl3_companion_loader() {
    for (int layout = 0; layout < 2; ++layout) {
        const bool in_sub = (layout == 0);
        const fs::path dir =
            fs::temp_directory_path() / (in_sub ? "maya_v205_ds4_exl3_sub_engram" : "maya_v205_ds4_exl3_root_engram");
        std::error_code ec;
        fs::remove_all(dir, ec);
        dir_guard guard{dir};
        build_synthetic_ds4_exl3_with_companions(dir, in_sub);

        env_guard eg("DS4_MTP_QUANT");
        eg.set("iq2_xxs");

        auto model = q4::gguf_model_file::open_exl3_safetensors(dir.string());
        require(model != nullptr, "open_exl3_safetensors succeeded");
        require(model->n_parts() == 5u, "3 backbone + 2 sibling Engram shards registered");

        // Verify sibling Engram-BF16 tables bound directly as blk.<il>.engram_embd.weight
        // with reversed ggml shape [engram_head_dim, rows] and exact zero-copy sentinel bytes.
        const q4::gguf_tensor * e1 = model->tensor("blk.1.engram_embd.weight");
        const q4::gguf_tensor * e3 = model->tensor("blk.3.engram_embd.weight");
        require(e1 != nullptr && e1->type == q4::T_BF16 && e1->n_dims == 2u && e1->ne[0] == 64 && e1->ne[1] == 128,
                "blk.1.engram_embd.weight bound with exact [64, 128] BF16 shape");
        require(e3 != nullptr && e3->type == q4::T_BF16 && e3->n_dims == 2u && e3->ne[0] == 64 && e3->ne[1] == 160,
                "blk.3.engram_embd.weight bound with exact [64, 160] BF16 shape");
        uint16_t s1_0 = 0u, s1_5 = 0u, s3_0 = 0u, s3_7 = 0u;
        std::memcpy(&s1_0, e1->data, 2u);
        std::memcpy(&s1_5, e1->data + 10u, 2u);
        std::memcpy(&s3_0, e3->data, 2u);
        std::memcpy(&s3_7, e3->data + 14u, 2u);
        require(s1_0 == 0x3f80u && s1_5 == 0x3f85u && s3_0 == 0x4000u && s3_7 == 0x4007u,
                "zero-copy Engram-BF16 sentinel bytes match");

        // Verify companion inspection bundle.
        q4::exl3_companions_desc comp{};
        require(q4::exl3_inspect_companions(*model, comp), "exl3_inspect_companions returned true");

        require(comp.engram.sibling_shards.size() == 2u, "2 sibling Engram shards tracked");
        require(comp.engram.layers.size() == 2u, "2 Engram layers bound");
        require(comp.engram.layers[0].layer_id == 1u && comp.engram.layers[0].from_sibling_shard &&
                    comp.engram.layers[0].embed_weight.data == e1->data &&
                    comp.engram.layers[0].q_weight.valid() && comp.engram.layers[0].k_weight.valid(),
                "Engram layer 1 companion metadata & zero-copy pointer match");
        require(comp.engram.layers[1].layer_id == 3u && comp.engram.layers[1].from_sibling_shard &&
                    comp.engram.layers[1].embed_weight.data == e3->data,
                "Engram layer 3 companion metadata & zero-copy pointer match");
        if (in_sub) {
            require(comp.engram.sibling_shards[0] == "Engram-BF16/model-00047-of-00048.safetensors" &&
                        comp.engram.sibling_shards[1] == "Engram-BF16/model-00048-of-00048.safetensors",
                    "Engram-BF16/ subfolder relative paths recorded");
        } else {
            require(comp.engram.sibling_shards[0] == "model-00047-of-00048.safetensors" &&
                        comp.engram.sibling_shards[1] == "model-00048-of-00048.safetensors",
                    "root Engram relative paths recorded");
        }

        // Verify in-shard MTP + DS4_MTP_QUANT binding.
        require(comp.mtp.present() && comp.mtp.n_layers == 1u, "MTP layer 0 bound");
        require(comp.mtp.quant_policy.requested && comp.mtp.quant_policy.ggml_type == q4::T_IQ2_XXS &&
                    comp.mtp.quant_policy.tag == "iq2_xxs",
                "DS4_MTP_QUANT=iq2_xxs propagated into MTP bundle");
        require(comp.mtp.main_proj.is_exl3() && comp.mtp.main_norm.valid() && comp.mtp.final_norm.valid() &&
                    comp.mtp.markov_embed.valid() && comp.mtp.markov_head.valid() &&
                    comp.mtp.confidence_weight.valid() && comp.mtp.confidence_bias.valid(),
                "MTP top-level tensors bound");
        require(comp.mtp.layers.size() == 1u && comp.mtp.layers[0].n_routed_experts == 4u &&
                    comp.mtp.layers[0].ffn_gate_exps != nullptr && comp.mtp.layers[0].ffn_gate_exps->n_slices == 4u &&
                    comp.mtp.layers[0].ffn_gate_exps->k2 == 12u && comp.mtp.layers[0].attn_output_a.is_exl3() &&
                    comp.mtp.layers[0].attn_output_b.is_exl3(),
                "MTP layer 0 EXL3 routed experts & grouped wo_a bound");

        // Verify in-shard Vision + Aligner + image markers binding.
        require(comp.vision.present() && comp.vision.n_layers == 2u && comp.vision.image_token_id == 128815,
                "Vision bundle config bound");
        require(comp.vision.patch_embed_weight.valid() && comp.vision.patch_embed_bias.valid() &&
                    comp.vision.norm_weight.valid() && comp.vision.aligner_w1_weight.valid() &&
                    comp.vision.aligner_w2_weight.valid() && comp.vision.image_start.valid() &&
                    comp.vision.image_newline.valid() && comp.vision.image_end.valid(),
                "Vision top-level & aligner tensors bound");
        require(comp.vision.blocks.size() == 2u && comp.vision.blocks[0].mlp_w1_weight.valid() &&
                    comp.vision.blocks[1].mlp_gate_weight.valid() && comp.vision.blocks[1].mlp_up_weight.valid() &&
                    comp.vision.blocks[0].mlp_w2_weight.valid() && comp.vision.blocks[1].mlp_w2_weight.valid(),
                "Vision fused mlp.w1 (blk 0) and split mlp.gate+up (blk 1) bound");

        // Verify synthesized GGUF KVs.
        auto get_u32 = [&](const char * k) -> uint32_t {
            uint32_t v = 0u;
            require(model->get(k, v), std::string("missing u32 KV ") + k);
            return v;
        };
        auto get_str = [&](const char * k) -> std::string {
            std::string v;
            require(model->get(k, v), std::string("missing str KV ") + k);
            return v;
        };
        require(get_u32("exl3.engram.sibling_shard_count") == 2u &&
                    get_u32("exl3.engram.bound_count") == 2u &&
                    get_u32("exl3.mtp.layer_count") == 1u &&
                    get_str("exl3.mtp.quant") == "iq2_xxs" &&
                    get_u32("exl3.vision.layer_count") == 2u &&
                    get_u32("exl3.vision.image_token_id") == 128815u,
                "companion GGUF metadata KVs match");

        // Negative test: invalid DS4_MTP_QUANT must throw q4::error cleanly.
        eg.set("unsupported_quant_xyz");
        bool threw = false;
        try {
            (void) q4::gguf_model_file::open_exl3_safetensors(dir.string());
        } catch (const q4::error &) {
            threw = true;
        }
        require(threw, "invalid DS4_MTP_QUANT throws q4::error");
    }
    std::cout << "[PASS] Test 3: #1940/#2467 EXL3 in-shard MTP, Vision/Aligner & Sibling Engram-BF16 (root + Engram-BF16/)\n";
}

// ---- 4. #2009 Clamped ReLU^2 + 32-row MXFP8 requant reference contract -----

float relu2_soft_clamp_ref(float v, float clamp_limit) {
    if (!(v > 0.0f)) return 0.0f;
    const float c = (clamp_limit > 0.0f) ? (clamp_limit * std::tanh(v / clamp_limit)) : v;
    return c * c;
}

uint8_t encode_ue8m0_from_amax_ref(float amax) {
    if (!std::isfinite(amax)) return 0xffu;
    if (!(amax > 0.0f)) return 0u;
    uint32_t bits = 0u;
    std::memcpy(&bits, &amax, 4u);
    int e = static_cast<int>((bits >> 23) & 0xffu) - 8;
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return static_cast<uint8_t>(e);
}

void test_sm120a_relu2_mxfp8_reference_contract() {
    // Non-positive -> 0; soft clamp saturates cleanly below clamp_limit^2.
    require(relu2_soft_clamp_ref(-3.5f, 7.0f) == 0.0f, "negative input -> 0");
    require(relu2_soft_clamp_ref(0.0f, 7.0f) == 0.0f, "zero input -> 0");
    const float lim = 7.0f;
    const float big = relu2_soft_clamp_ref(100.0f, lim);
    require(std::fabs(big - lim * lim) < 1e-4f, "soft clamp saturates at lim^2");
    const float mid = relu2_soft_clamp_ref(2.0f, lim);
    const float exp_mid = (lim * std::tanh(2.0f / lim)) * (lim * std::tanh(2.0f / lim));
    require(std::fabs(mid - exp_mid) < 1e-6f, "soft clamp matches lim*tanh(v/lim)^2");
    require(std::fabs(relu2_soft_clamp_ref(3.0f, 0.0f) - 9.0f) < 1e-6f, "unclamped ReLU^2 when lim<=0");

    // 32-row UE8M0 scale encoding: nonfinite -> 0xff, zero -> 0, finite positive preserves dynamic range <= 448.
    require(encode_ue8m0_from_amax_ref(std::numeric_limits<float>::quiet_NaN()) == 0xffu, "NaN -> 0xff UE8M0");
    require(encode_ue8m0_from_amax_ref(std::numeric_limits<float>::infinity()) == 0xffu, "Inf -> 0xff UE8M0");
    require(encode_ue8m0_from_amax_ref(0.0f) == 0u, "0 -> 0 UE8M0");
    const float test_amax = 49.0f;  // 7^2
    const uint8_t e8 = encode_ue8m0_from_amax_ref(test_amax);
    const float inv_s = std::ldexp(1.0f, 127 - static_cast<int>(e8));
    const float scaled = test_amax * inv_s;
    require(scaled <= 448.0f && scaled >= 256.0f, "UE8M0 places amax in E4M3 high-precision range [256, 448]");
    std::cout << "[PASS] Test 4: #2009 clamped ReLU^2 + 32-row UE8M0/MXFP8 reference contract\n";
}

}  // namespace

int main() {
    try {
        test_mixed_vendor_pack_discovery();
        test_mtp_quant_parser();
        test_exl3_companion_loader();
        test_sm120a_relu2_mxfp8_reference_contract();
        std::cout << "ALL test_v205_needmorevram_cpp TESTS PASSED\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
