// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Deterministic regression tests for #2498 fixes on CPU/EMU and live GPU (HIP/CUDA):
//   1. Fix A: h_emb_pinned_ shared OS pin-budget fallback to pageable staging across DS4, GLM53, Hy4.
//   2. Fix B: Multi-stage vision embedding input (prepare_stage_step_embd + run_stage_prefill_embd)
//      for Hy4 (hy_v4_flash) and Inkling 2 (ik2), plus subsequent token step history sync.
//   3. Fix C: NemoChonk per-request ablate=true vs ablate=false parity across CPU and GPU
//      (ablate=false matches unsteered bit-for-bit; ablate=true alters logits consistently on CPU and GPU).

#include "q4_dev.h"
#include "q4_steer.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/cpu_model.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_model.h"
#include "src/exec/runtime_policy.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "test_prod_gguf_helper.h"

#include <algorithm>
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
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (cond) {                                                                                \
            ++g_pass;                                                                              \
        } else {                                                                                   \
            std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n";                           \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void set_env_var(const char *k, const char *v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;
    ScopedEnv(const char *k, const char *v) : key(k) {
        if (const char *cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        set_env_var(k, v);
    }
    ~ScopedEnv() {
        set_env_var(key.c_str(), had_old ? old_val.c_str() : nullptr);
    }
};

struct TempDir {
    std::filesystem::path root;
    TempDir() {
        const auto base = std::filesystem::temp_directory_path();
        for (int k = 0; k < 256; ++k) {
            auto p = base / ("maya_v204_2498_test_" + std::to_string(k) + "_" +
                             std::to_string(static_cast<unsigned long long>(std::rand())));
            std::error_code ec;
            if (std::filesystem::create_directories(p, ec) && !ec) {
                root = p;
                return;
            }
        }
        throw std::runtime_error("cannot create temp dir");
    }
    ~TempDir() {
        std::error_code ec;
        if (!root.empty()) std::filesystem::remove_all(root, ec);
    }
    std::string file(const std::string &name) const { return (root / name).string(); }
};

struct LoadedModelBundle {
    std::unique_ptr<maya::loader::gguf_source> source;
    std::unique_ptr<maya::loader::model_files_storage> files;
    maya::loader::Module module;
    std::shared_ptr<maya_arch> instance;
    maya::loader::geometry_values geom;
    std::unique_ptr<maya::loader::role_binder> binder;
};

LoadedModelBundle open_bundle(const std::string &path) {
    auto reg = maya::loader::builtin_registry(maya::loader::Paths{});
    LoadedModelBundle out;
    out.source = maya::loader::gguf_source::open(path);
    out.files  = maya::loader::make_model_files(*out.source);
    maya_file_view view{};
    view.struct_size  = sizeof view;
    view.format       = "gguf";
    view.architecture = out.source->architecture().c_str();
    out.module   = reg.select(view);
    out.instance = maya::loader::create(out.module, nullptr, &out.files->files);
    out.geom     = maya::loader::read_geometry(*out.source);
    out.binder   = std::make_unique<maya::loader::role_binder>(*out.source, out.files->files.n_layer);
    if (out.binder->bind(out.module, out.instance.get(), out.geom) != 0) {
        throw std::runtime_error("bind failed: " + out.binder->error());
    }
    return out;
}

bool all_finite(const std::vector<float> &v) {
    if (v.empty()) return false;
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.empty() || a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

bool bit_exact_equal(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.empty() || a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::unique_ptr<q4_dev_ops> open_test_dev_ops(bool &skipped) {
    skipped = false;
#if defined(Q4_TEST_LIVE_GPU)
    const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
    if (!gpu_ops) {
        skipped = true;
        return nullptr;
    }
    auto probed = q4::probe_backend(gpu_ops);
    if (probed.empty()) {
        skipped = true;
        return nullptr;
    }
    q4::gpu_backend_options gopt{};
    gopt.devices    = {0};
    gopt.repeatable = true;
    return q4::open_backend(gpu_ops, gopt);
#elif defined(Q4_TEST_HAS_EMU)
    q4::gpu_backend_options gopt{};
    gopt.devices    = {0};
    gopt.repeatable = true;
    return q4::make_gpu_native_test_ops(gopt);
#else
    skipped = true;
    return nullptr;
#endif
}

// Fix A: Verify DS4, GLM53, and Hy4 fall back cleanly to pageable embedding staging when
// SharedRamBudget OS pin budget is exhausted before a larger prefill chunk grows h_emb_pinned_.
void test_fix_a_pin_budget_fallback(const TempDir &dir, q4_dev_ops &dev_ops) {
    const std::vector<std::string> models = {"ds4", "glm53", "hy4"};
    const uint32_t warm_tok[2] = {1u, 2u};
    const uint32_t chunk[8]    = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};

    for (const std::string &mid : models) {
        const std::string path = dir.file("fix_a_" + mid + ".gguf");
        (void) maya_test_prod::write_compact_prod_model_gguf(path, mid, 64u, "", 1.0f, "hy_v4_flash", 2u);

        // Reference run with generous pin budget (pinned staging succeeds).
        std::vector<float> ref_logits;
        {
            auto b = open_bundle(path);
            maya::e2e::gpu_model gm(b.module, b.instance.get(), *b.source, *b.binder,
                                    b.files->files.n_layer, b.geom, dev_ops, 0, /*repeatable=*/true);
            (void) gm.forward(warm_tok, 2u);
            gm.reset();
            ref_logits = gm.forward(chunk, 8u);
        }
        CHECK(all_finite(ref_logits), "Fix A (" + mid + "): reference logits finite");

        // Constrained run: exhaust SharedRamBudget OS pin cap right after 2-token warmup so
        // growing h_emb_pinned_ from 2 tokens to 8 tokens hits the shared OS pin budget ceiling
        // and must fall back cleanly to pageable host staging without throwing.
        std::vector<float> fb_logits;
        uint64_t pinned_now = 0u;
        bool threw = false;
        std::string err;
        try {
            auto b = open_bundle(path);
            auto budget = std::make_shared<maya::exec::SharedRamBudget>(64ull << 20, 64ull << 20);
            maya::e2e::gpu_model gm(b.module, b.instance.get(), *b.source, *b.binder,
                                    b.files->files.n_layer, b.geom, dev_ops, 0, /*repeatable=*/true);
            gm.set_shared_ram_budget(budget);
            (void) gm.forward(warm_tok, 2u);
            gm.reset();
            pinned_now = budget->used_bytes() + budget->aux_pinned_bytes();
            budget->tighten_limit(budget->limit_bytes(), std::max<uint64_t>(pinned_now, 1u));
            fb_logits = gm.forward(chunk, 8u);
        } catch (const std::exception &e) {
            threw = true;
            err   = e.what();
        }
        CHECK(pinned_now > 0u, "Fix A (" + mid + "): warmup reserved h_emb_pinned_ in SharedRamBudget");
        CHECK(!threw, "Fix A (" + mid + "): pageable fallback succeeded under exhausted pin budget (err=" + err + ")");
        if (!threw) {
            CHECK(all_finite(fb_logits), "Fix A (" + mid + "): fallback logits finite");
#if defined(Q4_TEST_LIVE_GPU)
            const float diff = max_abs_diff(ref_logits, fb_logits);
            CHECK(diff < 1e-4f,
                  "Fix A (" + mid + "): fallback logits match pinned staging (max_abs_diff=" + std::to_string(diff) + ")");
#else
            if (mid != "ds4") {
                const float diff = max_abs_diff(ref_logits, fb_logits);
                CHECK(diff < 1e-4f,
                      "Fix A (" + mid + "): fallback logits match pinned staging (max_abs_diff=" + std::to_string(diff) + ")");
            } else {
                // On CPU-EMU, verify DS4 fallback logits directly against CPU reference.
                auto b = open_bundle(path);
                maya::e2e::cpu_model cm(b.module, b.instance.get(), *b.source, *b.binder,
                                        b.files->files.n_layer, b.geom);
                const auto cpu_logits = cm.forward(chunk, 8u);
                const float cdiff = max_abs_diff(cpu_logits, fb_logits);
                CHECK(cdiff < 1e-2f,
                      "Fix A (ds4): fallback logits match CPU reference (max_abs_diff=" + std::to_string(cdiff) + ")");
            }
#endif
        }
    }
}

// Fix B: Verify prepare_stage_step_embd + run_stage_prefill_embd works across a 2-stage pipeline
// for Hy4 (hy_v4_flash) and Inkling 2 (ik2), matches 1-stage GPU (and CPU forward_embd for Hy4),
// and keeps token history synced for subsequent token decode steps.
void test_fix_b_multistage_vision_embd(const TempDir &dir, q4_dev_ops &dev_ops) {
    const std::vector<std::string> models = {"hy4", "ik2"};
    const uint32_t count = 3u;
    const uint32_t next_tok = 5u;

    for (const std::string &mid : models) {
        const std::string path = dir.file("fix_b_" + mid + ".gguf");
        const auto dims = maya_test_prod::write_compact_prod_model_gguf(
            path, mid, 64u, "", 1.0f, "hy_v4_flash", 4u);

        std::vector<float> embd(static_cast<size_t>(count) * dims.n_embd);
        for (size_t i = 0; i < embd.size(); ++i) {
            embd[i] = 0.25f * std::sin(static_cast<float>(i + 1u) * 0.37f);
        }

        // Single-stage GPU reference via prepare_stage_step_embd + run_stage_prefill_embd.
        std::vector<float> gpu1_embd_logits;
        std::vector<float> gpu1_next_logits;
        {
            auto b = open_bundle(path);
            maya::e2e::gpu_model gm(b.module, b.instance.get(), *b.source, *b.binder,
                                    b.files->files.n_layer, b.geom, dev_ops, 0, /*repeatable=*/true);
            gm.prepare_stage_step_embd(count);
            gm.run_stage_prefill_embd(embd.data(), count, &gpu1_embd_logits);
            gm.prepare_stage_step(&next_tok, 1u);
            gm.run_stage_t1(next_tok, false, true, nullptr, &gpu1_next_logits);
        }
        CHECK(all_finite(gpu1_embd_logits), "Fix B (" + mid + "): 1-stage GPU embd logits finite");

        // 2-stage GPU pipeline.
        std::vector<float> gpu_embd_logits;
        std::vector<float> gpu_next_logits;
        bool threw = false;
        std::string err;
        try {
            auto b0 = open_bundle(path);
            auto b1 = open_bundle(path);
            const uint32_t nl = b0.files->files.n_layer;
            // ik2 has 24 physical layers with a looped core [6, 18); split cleanly at physical boundary 6.
            const uint32_t phys_end = (mid == "ik2") ? 24u : nl;
            const uint32_t split    = (mid == "ik2") ? 6u : (nl / 2u);

            maya::e2e::gpu_model st0(b0.module, b0.instance.get(), *b0.source, *b0.binder,
                                     nl, b0.geom, dev_ops, 0, /*repeatable=*/true);
            maya::e2e::gpu_model st1(b1.module, b1.instance.get(), *b1.source, *b1.binder,
                                     nl, b1.geom, dev_ops, 0, /*repeatable=*/true);
            st0.set_layer_range(0u, split, /*is_first_stage=*/true, /*is_last_stage=*/false);
            st1.set_layer_range(split, phys_end, /*is_first_stage=*/false, /*is_last_stage=*/true);

            st0.prepare_stage_step_embd(count);
            st1.prepare_stage_step_embd(count);
            st0.run_stage_prefill_embd(embd.data(), count, nullptr);

            const q4_launch l0{0, q4_queue_compute, {}};
            const size_t xfer_bytes = static_cast<size_t>(count) * st0.stage_stream_row_bytes();
            dev_ops.copy(l0, st1.stage_stream_ptr(), st0.stage_stream_ptr(), xfer_bytes);
            st1.run_stage_prefill_embd(nullptr, count, &gpu_embd_logits);

            // Follow with a normal token step to prove history length stays synced with position.
            st0.prepare_stage_step(&next_tok, 1u);
            st1.prepare_stage_step(&next_tok, 1u);
            st0.run_stage_t1(next_tok, false, false, nullptr, nullptr);
            dev_ops.copy(l0, st1.stage_stream_ptr(), st0.stage_stream_ptr(), st0.stage_stream_row_bytes());
            st1.run_stage_t1(next_tok, false, true, nullptr, &gpu_next_logits);
        } catch (const std::exception &e) {
            threw = true;
            err   = e.what();
        }
        CHECK(!threw, "Fix B (" + mid + "): 2-stage embd + follow-up token step succeeded (err=" + err + ")");
        if (!threw) {
            const float diff_g_e = max_abs_diff(gpu_embd_logits, gpu1_embd_logits);
            const float diff_g_n = max_abs_diff(gpu_next_logits, gpu1_next_logits);
            CHECK(all_finite(gpu_embd_logits), "Fix B (" + mid + "): 2-stage embd logits finite");
            CHECK(diff_g_e < 1e-4f,
                  "Fix B (" + mid + "): 2-stage embd logits match 1-stage GPU (max_abs_diff=" + std::to_string(diff_g_e) + ")");
            CHECK(all_finite(gpu_next_logits), "Fix B (" + mid + "): follow-up token logits finite");
            CHECK(diff_g_n < 1e-4f,
                  "Fix B (" + mid + "): follow-up token logits match 1-stage GPU (max_abs_diff=" + std::to_string(diff_g_n) + ")");

            if (mid == "hy4") {
                auto b = open_bundle(path);
                maya::e2e::cpu_model cm(b.module, b.instance.get(), *b.source, *b.binder,
                                        b.files->files.n_layer, b.geom);
                const auto cpu_embd_logits = cm.forward_embd(embd.data(), count);
                const auto cpu_next_logits = cm.forward(&next_tok, 1u);
                const float diff_c_e = max_abs_diff(gpu_embd_logits, cpu_embd_logits);
                const float diff_c_n = max_abs_diff(gpu_next_logits, cpu_next_logits);
                CHECK(diff_c_e < 1e-2f,
                      "Fix B (hy4): 2-stage embd logits match CPU forward_embd (max_abs_diff=" + std::to_string(diff_c_e) + ")");
                CHECK(diff_c_n < 1e-2f,
                      "Fix B (hy4): follow-up token logits match CPU after embd prefill (max_abs_diff=" + std::to_string(diff_c_n) + ")");
            }
        }
    }
}

// Fix C: Verify NemoChonk ablate=true alters logits consistently on CPU and GPU while
// ablate=false matches unsteered bit-for-bit across repeated per-request toggles.
void test_fix_c_nemochonk_ablate(const TempDir &dir, q4_dev_ops &dev_ops) {
    const std::string path = dir.file("fix_c_nemochonk.gguf");
    const auto dims = maya_test_prod::write_compact_prod_model_gguf(
        path, "nemochonk", 64u, "", 1.0f, "hy_v4_flash", 4u);

    // Deterministic unit-norm refusal direction per layer (project mode: add=false).
    q4::steer_table st{};
    st.add    = false;
    st.n_embd = static_cast<int64_t>(dims.n_embd);
    st.scale.assign(dims.n_layer, 1.0f);
    st.dir.resize(static_cast<size_t>(dims.n_layer) * dims.n_embd);
    for (uint32_t il = 0; il < dims.n_layer; ++il) {
        double norm2 = 0.0;
        for (uint32_t j = 0; j < dims.n_embd; ++j) {
            const double v = std::cos(static_cast<double>(il * 37u + j * 13u + 5u) * 0.19);
            st.dir[static_cast<size_t>(il) * dims.n_embd + j] = static_cast<float>(v);
            norm2 += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
        for (uint32_t j = 0; j < dims.n_embd; ++j) {
            st.dir[static_cast<size_t>(il) * dims.n_embd + j] *= inv;
        }
    }

    const uint32_t prompt[3] = {1u, 4u, 9u};
    const uint32_t dec_tok   = 7u;

    // CPU reference: unsteered, steer + ablate=false, steer + ablate=true.
    std::vector<float> cpu_unsteered_p, cpu_unsteered_d;
    std::vector<float> cpu_ab_false_p, cpu_ab_false_d;
    std::vector<float> cpu_ab_true_p, cpu_ab_true_d;
    {
        auto b = open_bundle(path);
        maya::e2e::cpu_model cm(b.module, b.instance.get(), *b.source, *b.binder,
                                b.files->files.n_layer, b.geom);
        cpu_unsteered_p = cm.forward(prompt, 3u);
        cpu_unsteered_d = cm.forward(&dec_tok, 1u);

        cm.set_steer(st);

        cm.reset();
        cm.set_ablate_active(false);
        cpu_ab_false_p = cm.forward(prompt, 3u);
        cpu_ab_false_d = cm.forward(&dec_tok, 1u);

        cm.reset();
        cm.set_ablate_active(true);
        cpu_ab_true_p = cm.forward(prompt, 3u);
        cpu_ab_true_d = cm.forward(&dec_tok, 1u);
    }

    CHECK(bit_exact_equal(cpu_ab_false_p, cpu_unsteered_p),
          "Fix C (CPU): NemoChonk prefill ablate=false matches unsteered bit-for-bit");
    CHECK(bit_exact_equal(cpu_ab_false_d, cpu_unsteered_d),
          "Fix C (CPU): NemoChonk decode ablate=false matches unsteered bit-for-bit");
    CHECK(max_abs_diff(cpu_ab_true_p, cpu_unsteered_p) > 1e-3f,
          "Fix C (CPU): NemoChonk prefill ablate=true materially alters logits");
    CHECK(max_abs_diff(cpu_ab_true_d, cpu_unsteered_d) > 1e-3f,
          "Fix C (CPU): NemoChonk decode ablate=true materially alters logits");

    // GPU: unsteered, steer + ablate=false, steer + ablate=true, and toggle back to ablate=false.
    std::vector<float> gpu_unsteered_p, gpu_unsteered_d;
    std::vector<float> gpu_ab_false_p, gpu_ab_false_d;
    std::vector<float> gpu_ab_true_p, gpu_ab_true_d;
    std::vector<float> gpu_ab_false2_p, gpu_ab_false2_d;
    {
        auto b = open_bundle(path);
        maya::e2e::gpu_model gm(b.module, b.instance.get(), *b.source, *b.binder,
                                b.files->files.n_layer, b.geom, dev_ops, 0, /*repeatable=*/true);
        gpu_unsteered_p = gm.forward(prompt, 3u);
        gpu_unsteered_d = gm.forward(&dec_tok, 1u);

        gm.set_steer(st);

        gm.reset();
        gm.set_ablate_active(false);
        gpu_ab_false_p = gm.forward(prompt, 3u);
        gpu_ab_false_d = gm.forward(&dec_tok, 1u);

        gm.reset();
        gm.set_ablate_active(true);
        gpu_ab_true_p = gm.forward(prompt, 3u);
        gpu_ab_true_d = gm.forward(&dec_tok, 1u);

        gm.reset();
        gm.set_ablate_active(false);
        gpu_ab_false2_p = gm.forward(prompt, 3u);
        gpu_ab_false2_d = gm.forward(&dec_tok, 1u);
    }

    CHECK(bit_exact_equal(gpu_ab_false_p, gpu_unsteered_p),
          "Fix C (GPU): NemoChonk prefill ablate=false matches unsteered bit-for-bit");
    CHECK(bit_exact_equal(gpu_ab_false_d, gpu_unsteered_d),
          "Fix C (GPU): NemoChonk decode ablate=false matches unsteered bit-for-bit");
    CHECK(bit_exact_equal(gpu_ab_false2_p, gpu_unsteered_p),
          "Fix C (GPU): NemoChonk prefill ablate=false after toggle matches unsteered bit-for-bit");
    CHECK(bit_exact_equal(gpu_ab_false2_d, gpu_unsteered_d),
          "Fix C (GPU): NemoChonk decode ablate=false after toggle matches unsteered bit-for-bit");
    CHECK(max_abs_diff(gpu_ab_true_p, gpu_unsteered_p) > 1e-3f,
          "Fix C (GPU): NemoChonk prefill ablate=true materially alters logits");
    CHECK(max_abs_diff(gpu_ab_true_d, gpu_unsteered_d) > 1e-3f,
          "Fix C (GPU): NemoChonk decode ablate=true materially alters logits");
    CHECK(max_abs_diff(gpu_unsteered_p, cpu_unsteered_p) < 1e-2f,
          "Fix C (CPU/GPU): NemoChonk unsteered prefill parity");
    CHECK(max_abs_diff(gpu_ab_true_p, cpu_ab_true_p) < 1e-2f,
          "Fix C (CPU/GPU): NemoChonk ablate=true prefill parity");
    CHECK(max_abs_diff(gpu_ab_true_d, cpu_ab_true_d) < 1e-2f,
          "Fix C (CPU/GPU): NemoChonk ablate=true decode parity");
}

void write_compact_dspark_xs2_fixture(const std::string &bin_path, const std::string &json_path, uint32_t n_embd) {
    std::vector<float> fc(n_embd, 0.25f);
    std::vector<float> cw(n_embd, 0.5f);
    std::vector<uint8_t> blob;
    auto push_f32 = [&](const std::vector<float> &v) -> uint64_t {
        while (blob.size() % 64u != 0u) blob.push_back(0u);
        const uint64_t off = blob.size();
        const uint8_t *p   = reinterpret_cast<const uint8_t *>(v.data());
        blob.insert(blob.end(), p, p + v.size() * sizeof(float));
        return off;
    };
    const uint64_t off_fc = push_f32(fc);
    const uint64_t off_cw = push_f32(cw);
    {
        std::ofstream bf(bin_path, std::ios::binary | std::ios::trunc);
        bf.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blob.size()));
    }
    {
        std::ofstream jf(json_path, std::ios::binary | std::ios::trunc);
        jf << "{\"config\":{\"dspark_block_size\":4,\"dspark_noise_token_id\":0,"
           << "\"dspark_markov_rank\":32,\"dspark_num_layers\":2,\"dspark_num_experts\":4},"
           << "\"tensors\":["
           << "[\"dspark.fc.weight\",\"F32\"," << off_fc << "," << (fc.size() * 4u) << ",[" << n_embd << "]],"
           << "[\"confidence_head.weight\",\"F32\"," << off_cw << "," << (cw.size() * 4u) << ",[" << n_embd << "]]"
           << "]}\n";
    }
}

void test_fix_2465_dspark_r3_and_headroom(const TempDir &dir, q4_dev_ops &dev_ops) {
    // 1. --parallel 1 + dspark_xs2 R3 accounting: attach DSpark-XS2 BEFORE preload_weights()
    //    under a tight R3 device memory budget that forces ExpertPool to fill remaining VRAM
    //    and spill to RAM/Disk. Must never throw R3 budget exceeded on 3rd pointer table or
    //    ensure_dspark_xs2_slot_buf(), AND must not double-subtract dspark_weight_bytes_gpu
    //    in vram_budget_breakdown().external_drafter_bytes.
    const std::string ds4_path = dir.file("fix_2465_ds4.gguf");
    const std::string xs2_bin  = dir.file("fix_2465_dspark.bin");
    const std::string xs2_json = dir.file("fix_2465_dspark.json");
    (void) maya_test_prod::write_compact_prod_model_gguf(ds4_path, "ds4", 64u, "", 1.0f, "hy_v4_flash", 2u);

    uint32_t ds4_embd = 64u;
    uint64_t full_used_bytes = 0u;
    {
        auto b = open_bundle(ds4_path);
        ds4_embd = b.geom.n_embd;
        write_compact_dspark_xs2_fixture(xs2_bin, xs2_json, ds4_embd);

        maya::e2e::gpu_model gm(b.module, b.instance.get(), *b.source, *b.binder,
                                b.files->files.n_layer, b.geom, dev_ops, 0, /*repeatable=*/true);
        gm.attach_dspark(xs2_json);
        gm.preload_weights();
        const auto vb = gm.vram_budget_breakdown();
        CHECK(gm.has_dspark_xs2(), "Fix #2465: DSpark-XS2 active on DS4");
        CHECK(gm.stats().dspark_weight_bytes_gpu > 0u,
              "Fix #2465: DSpark-XS2 weights charged to GPU stats");
        CHECK(vb.external_drafter_bytes == 0u,
              "Fix #2465: already-allocated DSpark-XS2 weights must NOT be double-subtracted as external_drafter_bytes");
        const uint32_t t0 = 1u;
        const auto logits = gm.forward(&t0, 1u);
        CHECK(all_finite(logits), "Fix #2465: DS4 + DSpark-XS2 forward logits finite");
        full_used_bytes = gm.device_memory_ledger().total_allocated_bytes();
    }

    // Tight R3 cap: trim budget below full_used_bytes so ExpertPool fills right up to the
    // R3 ceiling and must still leave exact room for all 3 pointer tables + StepGraph +
    // DSpark-XS2 slot tap buffer without throwing R3 budget exceeded!
    {
        auto b = open_bundle(ds4_path);
        maya::e2e::gpu_model gm(b.module, b.instance.get(), *b.source, *b.binder,
                                b.files->files.n_layer, b.geom, dev_ops, 0, /*repeatable=*/true);
        // Set a tight explicit R3 budget slightly below unconstrained total so ExpertPool spills
        // while keeping room for dense trunk + DSpark + StepGraph + 3 pointer tables + T=1 scratch.
        const uint64_t tight_cap = (full_used_bytes > (256ull << 10))
                                       ? (full_used_bytes - (64ull << 10))
                                       : full_used_bytes;
        gm.set_device_memory_budget(tight_cap);
        bool threw = false;
        std::string err;
        try {
            gm.attach_dspark(xs2_json);
            gm.preload_weights();
            const uint32_t t0 = 1u;
            const auto logits = gm.forward(&t0, 1u);
            CHECK(all_finite(logits), "Fix #2465 (tight R3): DS4 + DSpark-XS2 forward logits finite");
        } catch (const std::exception &e) {
            threw = true;
            err   = e.what();
        }
        CHECK(!threw, "Fix #2465 (tight R3): --parallel 1 + dspark_xs2 init/forward must not throw R3 budget exceeded (err=" + err + ")");
    }

    // 2. --parallel 4 A40 headroom accounting: DS4 GGUF (include_exl3_rot_scratch=false)
    //    must not over-reserve EXL3 rotated scratch and must leave ample VRAM for hot experts
    //    on a 46,068 MiB A40 budget (--kv f16 --reserve-gb 1 + 8.1 GiB DSpark-XS2 resident).
    {
        maya::policy::Ds4Exl3HeadroomInputs in_exl3{};
        in_exl3.planned_max_context = 32768u;
        in_exl3.prefill_chunk       = 512u;
        in_exl3.n_embd              = 7168u;
        in_exl3.n_head_local        = 64u;
        in_exl3.head_dim            = 576u;
        in_exl3.hc_mult             = 4u;
        in_exl3.q_lora_rank         = 1536u;
        in_exl3.out_groups_local    = 8u;
        in_exl3.out_lora_rank       = 1024u;
        in_exl3.ff_local            = 2048u;
        in_exl3.indexer_heads       = 32u;
        in_exl3.indexer_dim         = 128u;
        in_exl3.ckv_row_bytes       = 576u * 2u;  // f16
        in_exl3.ik_row_bytes        = 128u * 4u;
        in_exl3.stage_holds_head    = true;
        in_exl3.need_step_graph_min = true;
        in_exl3.active_src_ratios   = {1u, 1u, 2u, 2u, 4u, 4u, 8u, 8u, 16u, 16u};

        auto in_gguf = in_exl3;
        in_gguf.include_exl3_rot_scratch = false;

        // Remaining VRAM on 46,068 MiB A40 after 8.1 GiB DSpark-XS2 + ~11 GiB dense trunk + 2 GiB reserve/driver.
        const uint64_t avail_rem = 24ull << 30;
        const auto hr_exl3 = maya::policy::compute_ds4_exl3_ledger_headroom(in_exl3, avail_rem);
        const auto hr_gguf = maya::policy::compute_ds4_exl3_ledger_headroom(in_gguf, avail_rem);
        CHECK(hr_gguf.chunk_scratch_bytes < hr_exl3.chunk_scratch_bytes,
              "Fix #2465: DS4 GGUF headroom must not charge EXL3-only rotated scratch");
        CHECK(hr_gguf.total_headroom_bytes < (4ull << 30),
              "Fix #2465: DS4 GGUF --kv f16 32K headroom on A40 must stay bounded (< 4 GiB) so experts fill VRAM");
    }
}

}  // namespace

int main() {
    try {
#if defined(Q4_TEST_HAS_EMU) && !defined(Q4_TEST_LIVE_GPU)
        ScopedEnv e_devs("Q4_EMU_DEVICES", "1");
        ScopedEnv e_mem("Q4_EMU_MEM_MB", "4096");
#endif
        bool skipped = false;
        auto dev_ops = open_test_dev_ops(skipped);
        if (skipped || !dev_ops) {
            std::printf("SKIP: no GPU/EMU backend available\n");
            return 77;
        }
        TempDir dir;
        test_fix_a_pin_budget_fallback(dir, *dev_ops);
        test_fix_b_multistage_vision_embd(dir, *dev_ops);
        test_fix_c_nemochonk_ablate(dir, *dev_ops);
        test_fix_2465_dspark_r3_and_headroom(dir, *dev_ops);

        std::printf("=== test_v204_2498_fixes: %s (passed=%d, failed=%d) ===\n",
                    g_fail == 0 ? "ALL PASS" : "FAILED", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }
}
