// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Standalone CUDA Graph / Capture Benchmark & ExpertPool Profiler for nemochonk
// & hy4 on Ampere (sm_86) and Blackwell (sm_120) (Task #7).
//
// Usage:
//   q4_test_nc_hy4_bench [--real-nemochonk <path.gguf>] [--real-hy4 <path.gguf>]
//                        [--max-layers N] [--decode-steps N] [--device D]
//                        [--json <out.json>]

#include "include/maya/core_blocks.h"
#include "q4_dev.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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

using clock_t = std::chrono::steady_clock;

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_nc_hy4_bench FAIL: " + msg);
}

struct Loaded {
    std::unique_ptr<maya::loader::gguf_source> source;
    std::unique_ptr<maya::loader::model_files_storage> files;
    maya::loader::Module module;
    std::shared_ptr<maya_arch> instance;
    maya::loader::geometry_values geom{};
    std::unique_ptr<maya::loader::role_binder> binder;
};

Loaded load_model(const maya::loader::Registry &registry, const std::string &path) {
    Loaded out;
    out.source = maya::loader::gguf_source::open(path);
    out.files  = maya::loader::make_model_files(*out.source);
    maya_file_view view{};
    view.struct_size  = sizeof view;
    view.format       = "gguf";
    view.architecture = out.source->architecture().c_str();
    out.module        = registry.select(view);
    out.instance      = maya::loader::create(out.module, nullptr, &out.files->files);
    out.geom          = maya::loader::read_geometry(*out.source);
    out.binder        = std::make_unique<maya::loader::role_binder>(*out.source, out.files->files.n_layer);
    if (out.binder->bind(out.module, out.instance.get(), out.geom) != 0)
        throw std::runtime_error("bind failed: " + out.binder->error());
    return out;
}

struct BenchRow {
    std::string label;
    std::string device_name;
    std::string arch;
    uint32_t layers_run = 0;
    uint32_t decode_steps = 0;
    double prefill_ms = 0.0;
    double prefill_tps = 0.0;
    double eager_ms_per_tok = 0.0;
    double eager_tps = 0.0;
    double graph_ms_per_tok = 0.0;
    double graph_tps = 0.0;
    double graph_speedup = 1.0;
    double launch_saved_us = 0.0;
    uint64_t graph_captures = 0;
    uint64_t graph_replays = 0;
    uint64_t expert_lookups = 0;
    uint64_t expert_vram_hits = 0;
    uint64_t expert_vram_slots = 0;
    uint64_t expert_promotions = 0;
    double expert_hit_rate_pct = 0.0;
    uint64_t side_table_ram_bytes = 0;
    bool greedy_match = true;
};

BenchRow bench_loaded_gguf(const std::string &label, const std::string &gguf_path,
                           const maya::loader::Registry &registry,
                           const maya_backend_ops_v1 *gpu_ops, int dev_idx,
                           uint32_t max_layers, uint32_t decode_steps) {
    Loaded lm = load_model(registry, gguf_path);
    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    BenchRow row{};
    row.label        = label;
    row.layers_run   = (max_layers > 0) ? std::min(max_layers, lm.files->files.n_layer) : lm.files->files.n_layer;
    row.decode_steps = decode_steps;

    const std::vector<uint32_t> prompt = {1u, 10u, 20u, 30u, 40u, 50u, 60u, 70u,
                                          80u, 90u, 100u, 110u, 120u, 130u, 140u, 150u};

    {
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder,
                                 lm.files->files.n_layer, lm.geom, gpu_ops, dev_idx, /*repeatable=*/false);
        if (max_layers > 0) gpu.set_max_layers(max_layers);
        const q4_dev_info info = gpu.device_info();
        row.device_name = info.name;
        row.arch        = info.arch;

        // 1. Eager (graph capture OFF)
        gpu.reset();
        gpu.reset_expert_pool_cold();
        gpu.set_graph_capture(false);

        const auto tp0 = clock_t::now();
        const auto lg0 = gpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
        const auto tp1 = clock_t::now();
        row.prefill_ms  = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        row.prefill_tps = (row.prefill_ms > 0.0) ? (1000.0 * static_cast<double>(prompt.size()) / row.prefill_ms) : 0.0;

        uint32_t tok = 0;
        for (uint32_t i = 1; i < lg0.size(); ++i) {
            if (lg0[i] > lg0[tok]) tok = i;
        }
        // Warmup 2 decode steps before timing steady-state eager decode.
        std::vector<uint32_t> eager_toks;
        for (uint32_t w = 0; w < 2; ++w) {
            tok = gpu.forward_argmax(tok);
            eager_toks.push_back(tok);
        }
        const auto te0 = clock_t::now();
        for (uint32_t s = 0; s < decode_steps; ++s) {
            tok = gpu.forward_argmax(tok);
            eager_toks.push_back(tok);
        }
        const auto te1 = clock_t::now();
        const double eager_total_ms = std::chrono::duration<double, std::milli>(te1 - te0).count();
        row.eager_ms_per_tok = eager_total_ms / static_cast<double>(decode_steps);
        row.eager_tps        = (row.eager_ms_per_tok > 0.0) ? (1000.0 / row.eager_ms_per_tok) : 0.0;

        // 2. CUDA Graph Capture ON (cold reset for fair A/B comparison)
        gpu.reset();
        gpu.reset_expert_pool_cold();
        gpu.set_graph_capture(true);

        const auto lg1 = gpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
        uint32_t gtok = 0;
        for (uint32_t i = 1; i < lg1.size(); ++i) {
            if (lg1[i] > lg1[gtok]) gtok = i;
        }
        // Warmup 2 steps so StepGraph captures on step 1 and replays on steady-state steps.
        std::vector<uint32_t> graph_toks;
        for (uint32_t w = 0; w < 2; ++w) {
            gtok = gpu.forward_argmax(gtok);
            graph_toks.push_back(gtok);
        }
        const auto tg0 = clock_t::now();
        for (uint32_t s = 0; s < decode_steps; ++s) {
            gtok = gpu.forward_argmax(gtok);
            graph_toks.push_back(gtok);
        }
        const auto tg1 = clock_t::now();
        const double graph_total_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        row.graph_ms_per_tok = graph_total_ms / static_cast<double>(decode_steps);
        row.graph_tps        = (row.graph_ms_per_tok > 0.0) ? (1000.0 / row.graph_ms_per_tok) : 0.0;
        row.graph_speedup    = (row.graph_ms_per_tok > 0.0) ? (row.eager_ms_per_tok / row.graph_ms_per_tok) : 1.0;
        row.launch_saved_us  = (row.eager_ms_per_tok - row.graph_ms_per_tok) * 1000.0;
        row.greedy_match     = (graph_toks == eager_toks);

        const auto st = gpu.stats();
        row.graph_captures       = st.graph_captures;
        row.graph_replays        = st.graph_replays;
        row.expert_lookups       = st.expert_lookups;
        row.expert_vram_hits     = st.expert_vram_hits;
        row.expert_vram_slots    = st.expert_vram_slots;
        row.expert_promotions    = st.expert_promotions;
        row.expert_hit_rate_pct  = (st.expert_lookups > 0)
                                       ? (100.0 * static_cast<double>(st.expert_vram_hits) /
                                          static_cast<double>(st.expert_lookups))
                                       : 100.0;
        row.side_table_ram_bytes = st.side_table_ram_bytes;
        require(st.side_table_ram_bytes == 0, label + ": side_table_ram_bytes must be 0");
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, label + ": GPU memory leak detected");
    return row;
}

void write_json(const std::string &path, const std::vector<BenchRow> &rows) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("failed to write JSON: " + path);
    f << "[\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto &r = rows[i];
        f << "  {\n"
          << "    \"label\": \"" << r.label << "\",\n"
          << "    \"device_name\": \"" << r.device_name << "\",\n"
          << "    \"arch\": \"" << r.arch << "\",\n"
          << "    \"layers_run\": " << r.layers_run << ",\n"
          << "    \"decode_steps\": " << r.decode_steps << ",\n"
          << "    \"prefill_ms\": " << std::fixed << std::setprecision(3) << r.prefill_ms << ",\n"
          << "    \"prefill_tps\": " << std::setprecision(2) << r.prefill_tps << ",\n"
          << "    \"eager_ms_per_tok\": " << std::setprecision(3) << r.eager_ms_per_tok << ",\n"
          << "    \"eager_tps\": " << std::setprecision(2) << r.eager_tps << ",\n"
          << "    \"graph_ms_per_tok\": " << std::setprecision(3) << r.graph_ms_per_tok << ",\n"
          << "    \"graph_tps\": " << std::setprecision(2) << r.graph_tps << ",\n"
          << "    \"graph_speedup\": " << std::setprecision(3) << r.graph_speedup << ",\n"
          << "    \"launch_saved_us\": " << std::setprecision(1) << r.launch_saved_us << ",\n"
          << "    \"graph_captures\": " << r.graph_captures << ",\n"
          << "    \"graph_replays\": " << r.graph_replays << ",\n"
          << "    \"expert_lookups\": " << r.expert_lookups << ",\n"
          << "    \"expert_vram_hits\": " << r.expert_vram_hits << ",\n"
          << "    \"expert_vram_slots\": " << r.expert_vram_slots << ",\n"
          << "    \"expert_promotions\": " << r.expert_promotions << ",\n"
          << "    \"expert_hit_rate_pct\": " << std::setprecision(2) << r.expert_hit_rate_pct << ",\n"
          << "    \"side_table_ram_bytes\": " << r.side_table_ram_bytes << ",\n"
          << "    \"greedy_match\": " << (r.greedy_match ? "true" : "false") << "\n"
          << "  }" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    f << "]\n";
}

}  // namespace

int main(int argc, char **argv) {
    try {
        std::string real_nc, real_hy4, json_out;
        uint32_t max_layers = 4;
        uint32_t decode_steps = 16;
        int only_dev = -1;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--real-nemochonk" && i + 1 < argc) real_nc = argv[++i];
            else if (a == "--real-hy4" && i + 1 < argc) real_hy4 = argv[++i];
            else if (a == "--max-layers" && i + 1 < argc) max_layers = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--decode-steps" && i + 1 < argc) decode_steps = static_cast<uint32_t>(std::stoul(argv[++i]));
            else if (a == "--device" && i + 1 < argc) only_dev = std::stoi(argv[++i]);
            else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
        }

        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "SKIP q4_test_nc_hy4_bench: no GPU backend\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "SKIP q4_test_nc_hy4_bench: 0 GPUs visible\n";
            return 77;
        }

        maya::loader::Paths paths{};
        auto registry = maya::loader::builtin_registry(paths);

        std::vector<int> target_devs;
        if (only_dev >= 0) {
            target_devs.push_back(only_dev);
        } else {
            std::vector<int> seen_cc;
            for (size_t d = 0; d < devs.size(); ++d) {
                if (std::find(seen_cc.begin(), seen_cc.end(), devs[d].cc) != seen_cc.end()) continue;
                seen_cc.push_back(devs[d].cc);
                target_devs.push_back(static_cast<int>(d));
            }
        }

        std::vector<BenchRow> results;
        for (int dev : target_devs) {
            if (!real_nc.empty() && std::filesystem::exists(real_nc)) {
                auto r = bench_loaded_gguf("nemochonk-real", real_nc, registry, gpu_ops, dev, max_layers, decode_steps);
                results.push_back(r);
            }
            if (!real_hy4.empty() && std::filesystem::exists(real_hy4)) {
                auto r = bench_loaded_gguf("hy4-real", real_hy4, registry, gpu_ops, dev, max_layers, decode_steps);
                results.push_back(r);
            }
        }

        if (results.empty()) {
            std::cout << "SKIP q4_test_nc_hy4_bench: pass --real-nemochonk <path.gguf> or --real-hy4 <path.gguf>\n";
            return 77;
        }

        std::cout << "q4_test_nc_hy4_bench results:\n";
        for (const auto &r : results) {
            std::cout << "  [" << r.label << "] " << r.device_name << " (" << r.arch << ", L=" << r.layers_run
                      << ", steps=" << r.decode_steps << "):\n"
                      << "    prefill16: " << std::fixed << std::setprecision(2) << r.prefill_ms
                      << " ms (" << r.prefill_tps << " tok/s)\n"
                      << "    decode eager: " << std::setprecision(3) << r.eager_ms_per_tok
                      << " ms/tok (" << std::setprecision(2) << r.eager_tps << " tok/s)\n"
                      << "    decode graph: " << std::setprecision(3) << r.graph_ms_per_tok
                      << " ms/tok (" << std::setprecision(2) << r.graph_tps << " tok/s, "
                      << std::setprecision(3) << r.graph_speedup << "x, saved=" << std::setprecision(1)
                      << r.launch_saved_us << " us/tok, captures=" << r.graph_captures
                      << ", replays=" << r.graph_replays << ")\n"
                      << "    ExpertPool: hit_rate=" << std::setprecision(2) << r.expert_hit_rate_pct
                      << "% (" << r.expert_vram_hits << "/" << r.expert_lookups
                      << ", slots=" << r.expert_vram_slots << ", promos=" << r.expert_promotions
                      << "), side_ram=" << r.side_table_ram_bytes
                      << ", greedy_match=" << (r.greedy_match ? "YES" : "NO") << "\n";
            require(r.greedy_match, r.label + ": graph=ON vs graph=OFF greedy token mismatch");
        }
        if (!json_out.empty()) write_json(json_out, results);
        std::cout << "q4_test_nc_hy4_bench: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
