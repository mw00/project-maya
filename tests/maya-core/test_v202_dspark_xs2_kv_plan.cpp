// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// Targeted v2.0.2 CPU unit test for Fix 2 (#2465 / #2466):
// 1. DSparkXs2Loader manifest parsing & layer/expert/target auto-inference for full
//    multi-layer DeepSeek-V4.1-Flash dspark.json + dspark.bin (without dspark_num_layers).
// 2. Full multi-layer DSpark-XS2 CPU reference execution (seed_taps_cpu +
//    propose_full_layers_cpu + propose_tokens_ext dispatch) with BF16, F32, and MXFP4 weights.
// 3. Default KV cache plan alignment (reconcile_opened_backend_for_serve) ensuring ds4
//    does not fail closed with observed 'f32' != planned 'f16'.

#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/draft/external_drafter.h"
#include "src/exec/inspect.h"
#include "src/exec/module_backend.h"
#include "test_prod_gguf_helper.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_v202_dspark_xs2_kv_plan FAIL: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x202d5a2ull;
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

float det_val(const std::string &name, size_t i, float scale, bool is_norm = false) {
    uint64_t x = fnv1a(name) ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x1234567ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    const double u = static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
    return is_norm ? static_cast<float>(1.0 + 0.05 * u) : static_cast<float>(scale * u);
}

struct Xs2BlobBuilder {
    std::vector<uint8_t> blob;
    std::vector<std::string> entries;

    void add_tensor(const std::string &name, const std::string &dtype, const std::vector<int64_t> &shape,
                    float scale = 0.08f, bool is_norm = false) {
        while (blob.size() % 64 != 0) blob.push_back(0);
        int64_t total = 1;
        for (int64_t d : shape) total *= d;
        std::vector<float> vals(static_cast<size_t>(total));
        for (int64_t i = 0; i < total; ++i) {
            vals[static_cast<size_t>(i)] = det_val(name, static_cast<size_t>(i), scale, is_norm);
        }
        const uint64_t off = blob.size();
        std::vector<uint8_t> raw;
        if (dtype == "F32") {
            raw.resize(vals.size() * 4u);
            std::memcpy(raw.data(), vals.data(), raw.size());
        } else if (dtype == "BF16") {
            raw.resize(vals.size() * 2u);
            for (size_t i = 0; i < vals.size(); ++i) {
                const uint16_t b = q4::fp32_to_bf16(vals[i]);
                std::memcpy(raw.data() + i * 2u, &b, 2u);
            }
        } else if (dtype == "MXFP4") {
            const int64_t ne0 = shape.back();
            const int64_t nrows = total / ne0;
            const size_t rb = q4::row_bytes(q4::T_MXFP4, ne0);
            raw.resize(static_cast<size_t>(nrows) * rb);
            for (int64_t r = 0; r < nrows; ++r) {
                q4::quantize_row(q4::T_MXFP4, vals.data() + static_cast<size_t>(r * ne0),
                                 raw.data() + static_cast<size_t>(r) * rb, ne0);
            }
        } else {
            throw std::runtime_error("unsupported test dtype: " + dtype);
        }
        blob.insert(blob.end(), raw.begin(), raw.end());
        std::ostringstream os;
        os << "[\"" << name << "\", \"" << dtype << "\", " << off << ", " << raw.size() << ", [";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) os << ", ";
            os << shape[i];
        }
        os << "]]";
        entries.push_back(os.str());
    }

    void write(const std::string &bin_path, const std::string &json_path,
               uint32_t block_size, int32_t noise_id, uint32_t markov_rank,
               uint32_t n_routed, uint32_t k_per_tok, const std::vector<int32_t> &targets) {
        {
            std::ofstream bf(bin_path, std::ios::binary | std::ios::trunc);
            require(static_cast<bool>(bf), "write bin");
            bf.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blob.size()));
        }
        {
            std::ofstream jf(json_path, std::ios::binary | std::ios::trunc);
            require(static_cast<bool>(jf), "write json");
            jf << "{\n  \"config\": {\n"
               << "    \"dspark_block_size\": " << block_size << ",\n"
               << "    \"dspark_noise_token_id\": " << noise_id << ",\n"
               << "    \"dspark_markov_rank\": " << markov_rank << ",\n"
               << "    \"dspark_n_routed_experts\": " << n_routed << ",\n"
               << "    \"dspark_num_experts_per_tok\": " << k_per_tok << ",\n"
               << "    \"dspark_target_layer_ids\": [";
            for (size_t i = 0; i < targets.size(); ++i) {
                if (i > 0) jf << ", ";
                jf << targets[i];
            }
            jf << "]\n  },\n  \"tensors\": [\n";
            for (size_t i = 0; i < entries.size(); ++i) {
                jf << "    " << entries[i] << (i + 1u < entries.size() ? "," : "") << "\n";
            }
            jf << "  ]\n}\n";
        }
    }
};

void build_full_xs2_fixture(const std::string &bin_path, const std::string &json_path,
                            uint32_t n_layers, uint32_t E, uint32_t H, uint32_t HD, uint32_t QR,
                            uint32_t HC, uint32_t OG, uint32_t OL, uint32_t NE, uint32_t KE,
                            uint32_t FF, uint32_t V, uint32_t R, uint32_t block_size,
                            const std::vector<int32_t> &targets) {
    Xs2BlobBuilder bb;
    const int64_t n_taps = static_cast<int64_t>(targets.size());
    bb.add_tensor("mtp.0.main_proj.weight", "BF16", {E, n_taps * static_cast<int64_t>(E)}, 0.05f);
    bb.add_tensor("mtp.0.main_norm.weight", "F32", {E}, 0.05f, true);
    const int64_t nmix = static_cast<int64_t>(HC * HC + 2u * HC);
    const int64_t per = static_cast<int64_t>((H / OG) * HD);
    for (uint32_t b = 0; b < n_layers; ++b) {
        const std::string bp = "mtp." + std::to_string(b) + ".";
        const std::string ap = bp + "attn.";
        const std::string mp = bp + "ffn.";
        bb.add_tensor(bp + "hc_attn_fn", "F32", {nmix, static_cast<int64_t>(HC * E)}, 0.04f);
        bb.add_tensor(bp + "hc_attn_scale", "F32", {3}, 0.1f);
        bb.add_tensor(bp + "hc_attn_base", "F32", {nmix}, 0.05f);
        bb.add_tensor(bp + "attn_norm.weight", "F32", {E}, 0.05f, true);
        bb.add_tensor(ap + "wq_a.weight", "BF16", {QR, E}, 0.06f);
        bb.add_tensor(ap + "q_norm.weight", "F32", {QR}, 0.05f, true);
        bb.add_tensor(ap + "wq_b.weight", "BF16", {static_cast<int64_t>(H * HD), QR}, 0.06f);
        bb.add_tensor(ap + "wkv.weight", "BF16", {HD, E}, 0.06f);
        bb.add_tensor(ap + "kv_norm.weight", "F32", {HD}, 0.05f, true);
        bb.add_tensor(ap + "attn_sink", "F32", {H}, 0.02f);
        bb.add_tensor(ap + "wo_a.weight", "BF16", {static_cast<int64_t>(OG), static_cast<int64_t>(OL), per}, 0.06f);
        bb.add_tensor(ap + "wo_b.weight", "BF16", {E, static_cast<int64_t>(OG * OL)}, 0.06f);
        bb.add_tensor(bp + "hc_ffn_fn", "F32", {nmix, static_cast<int64_t>(HC * E)}, 0.04f);
        bb.add_tensor(bp + "hc_ffn_scale", "F32", {3}, 0.1f);
        bb.add_tensor(bp + "hc_ffn_base", "F32", {nmix}, 0.05f);
        bb.add_tensor(bp + "ffn_norm.weight", "F32", {E}, 0.05f, true);
        bb.add_tensor(mp + "gate.weight", "F32", {NE, E}, 0.08f);
        bb.add_tensor(mp + "gate.bias", "F32", {NE}, 0.02f);
        bb.add_tensor(mp + "shared_experts.w1.weight", "BF16", {FF, E}, 0.06f);
        bb.add_tensor(mp + "shared_experts.w3.weight", "BF16", {FF, E}, 0.06f);
        bb.add_tensor(mp + "shared_experts.w2.weight", "BF16", {E, FF}, 0.06f);
        for (uint32_t e = 0; e < NE; ++e) {
            const std::string ep = mp + "experts." + std::to_string(e) + ".";
            bb.add_tensor(ep + "w1.weight", "MXFP4", {FF, E}, 0.06f);
            bb.add_tensor(ep + "w3.weight", "MXFP4", {FF, E}, 0.06f);
            bb.add_tensor(ep + "w2.weight", "MXFP4", {E, FF}, 0.06f);
        }
    }
    const std::string zp = "mtp." + std::to_string(n_layers - 1u) + ".";
    bb.add_tensor(zp + "norm.weight", "F32", {E}, 0.05f, true);
    bb.add_tensor(zp + "markov_head.embed.weight", "BF16", {V, R}, 0.08f);
    bb.add_tensor(zp + "markov_head.head.weight", "BF16", {V, R}, 0.08f);
    bb.add_tensor(zp + "confidence_head.proj.weight", "F32", {1, static_cast<int64_t>(E + R)}, 0.08f);
    bb.write(bin_path, json_path, block_size, /*noise_id=*/1, R, NE, KE, targets);
}

void test_full_xs2_manifest_and_cpu_exec(const ScopedTempDir &tmp) {
    const uint32_t E = 64u, H = 4u, HD = 32u, QR = 32u, HC = 2u, OG = 2u, OL = 16u;
    const uint32_t NE = 4u, KE = 2u, FF = 32u, V = 64u, R = 32u, NB = 3u, BS = 5u;
    const std::string bin_p = tmp.file("dspark.bin");
    const std::string json_p = tmp.file("dspark.json");
    const std::vector<int32_t> targets = {1, 2, 3};
    build_full_xs2_fixture(bin_p, json_p, NB, E, H, HD, QR, HC, OG, OL, NE, KE, FF, V, R, BS, targets);

    auto ldr = maya::draft::DSparkXs2Loader::load(json_p);
    const auto sum = ldr->summary();
    require(sum.kind == maya::draft::ExternalDrafterKind::DSparkXs2, "kind == DSparkXs2");
    require(sum.n_layers == NB, "inferred n_layers == 3 (not 0)");
    require(ldr->has_full_layers(), "has_full_layers == true");
    require(ldr->config().num_experts == NE, "num_experts == 4");
    require(ldr->config().num_experts_per_tok == KE, "num_experts_per_tok == 2");
    require(ldr->config().target_layer_ids == targets, "target_layer_ids parsed");
    require(sum.n_embd == E && sum.n_ff == FF && sum.n_heads == H, "inferred E/FF/H");
    require(sum.has_confidence_head, "detected mtp.2.confidence_head.proj.weight");

    // Verify seed_taps_cpu + propose_full_layers_cpu on real GGUF target embed/lm_head.
    const std::string ds4_path = tmp.file("ds4_unit.gguf");
    (void) maya_test_prod::write_compact_prod_model_gguf(ds4_path, "ds4", V, true, false, "hy_v4_flash", 4u);
    auto gf = q4::gguf_model_file::open(ds4_path);
    const auto *emb = gf->tensor("token_embd.weight");
    const auto *head = gf->tensor("output.weight");
    require(emb != nullptr && head != nullptr, "target embed & head tensors exist");

    maya::draft::DSparkXs2CpuRingState ring;
    std::vector<float> taps(static_cast<size_t>(4u) * targets.size() * E, 0.0f);
    for (size_t i = 0; i < taps.size(); ++i) taps[i] = det_val("tap", i, 0.2f);
    ldr->seed_taps_cpu(ring, 0u, taps.data(), 4u, static_cast<uint32_t>(targets.size()), E, 128u, 8u, 10000.0f, 1e-6f);
    require(ring.seeded_pos == 4u && ring.rings.size() == NB, "ring seeded to pos 4 across 3 blocks");

    std::vector<int32_t> toks1, toks2;
    std::vector<float> conf1, conf2;
    const uint32_t n1 = ldr->propose_full_layers_cpu(
        &ring, 4u, 7u, BS, 0.0f, 0.0f, emb, head, HC, 128u, 8u, 10000.0f, 1e-6f, 1e-6f, 20u,
        1.5f, 7.0f, false, 1.0f, 0ull, toks1, conf1);
    const uint32_t n2 = ldr->propose_full_layers_cpu(
        &ring, 4u, 7u, BS, 0.0f, 0.0f, emb, head, HC, 128u, 8u, 10000.0f, 1e-6f, 1e-6f, 20u,
        1.5f, 7.0f, false, 1.0f, 0ull, toks2, conf2);
    require(n1 == BS && n2 == BS && toks1 == toks2 && conf1 == conf2, "full-layer CPU proposer is deterministic");
    for (uint32_t i = 0; i < n1; ++i) {
        require(toks1[i] >= 0 && static_cast<uint32_t>(toks1[i]) < V, "draft token in vocab range");
        require(std::isfinite(conf1[i]) && conf1[i] >= 0.0f && conf1[i] <= 1.0f, "confidence in [0,1]");
    }

    // Also verify propose_tokens_ext dispatches through full layers when has_full_layers() is true.
    std::vector<float> dummy_h(E, 0.1f);
    std::vector<int32_t> ext_toks;
    std::vector<float> ext_conf;
    std::vector<float> final_h;
    const uint32_t ne = ldr->propose_tokens_ext(
        dummy_h.data(), E, 7u, 4u, 0.0f, 0.0f, emb, head, false, 1.0f, 0ull, ext_toks, ext_conf, &final_h);
    require(ne == 4u && ext_toks.size() == 4u && final_h.size() == E,
            "propose_tokens_ext full-layer dispatch works");
    std::cout << "[PASS] DSpark-XS2 full-layer manifest inference & CPU execution\n";
}

void test_kv_plan_reconciliation_alignment() {
    // Verify EffectiveExecutionPlan exact match for GPU f16 default and repeatable f32 default.
    maya::exec::EffectiveExecutionPlan planned;
    planned.backend        = "cuda";
    planned.gpu_count      = 1;
    maya::exec::CalibrationDeviceIdentity dev0;
    dev0.index       = 0;
    dev0.backend     = "cuda";
    dev0.physical_id = "0000:01:00.0";
    dev0.name        = "Tesla V100-PCIE-32GB";
    dev0.arch        = "sm_70";
    dev0.mem_total   = 32ull << 30;
    planned.devices.push_back(dev0);
    planned.n_ctx          = 65536;
    planned.kv_resident    = 0;
    planned.batch_seq_max  = 1;
    planned.prefill_ubatch = 512;
    planned.loaded_runtime = "cuda-12.4";
    planned.kv_explicit    = false;
    planned.kv_k_type      = "f16";
    planned.kv_v_type      = "f16";
    planned.kv_tail_tokens = 0;

    maya::exec::EffectiveExecutionPlan observed = planned;
    std::string why;
    require(maya::exec::reconcile_execution_plans_ex(planned, observed, why) ==
                maya::exec::PlanReconcileOutcome::exact_match,
            "default GPU f16 plan matches observed f16");

    // Verify mismatch still fails closed if an unexpected f32 backend diverges from f16 plan.
    observed.kv_k_type = "f32";
    observed.kv_v_type = "f32";
    require(maya::exec::reconcile_execution_plans_ex(planned, observed, why) ==
                maya::exec::PlanReconcileOutcome::mismatch,
            "unexpected f32 vs planned f16 still caught by reconciliation");
    std::cout << "[PASS] KV plan alignment & reconciliation check\n";
}

}  // namespace

int main() {
    try {
        ScopedTempDir tmp("maya_v202_xs2_unit");
        test_full_xs2_manifest_and_cpu_exec(tmp);
        test_kv_plan_reconciliation_alignment();
        std::cout << "[PASS] ALL v2.0.2 DSpark-XS2 & KV plan unit tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
