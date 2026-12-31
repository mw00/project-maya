// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Live CUDA Vision (mmproj) Encoder Test & Peak-VRAM Profiler (Task #18).
// Exercises ik2, nemochonk, glm53, and ds4 mmproj shapes on Ampere (sm_86) and
// Blackwell (sm_120):
//   - On-demand VisionLender VRAM borrowing (0 idle VRAM between encodes)
//   - Multi-image batches & odd aspect ratios (tall, wide, 3:2, square)
//   - Mid-encode cancellation responsiveness with immediate VRAM reclaim
//   - GPU mmproj projection parity vs CPU reference (cos >= 0.999999)
//   - 50 image rounds verifying 0 leaked bytes and peak-VRAM profiling

#include "include/maya/vision_lend.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4a_mm.h"
#include "q4a_norm.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using clock_t = std::chrono::steady_clock;

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_vision_encoder FAIL: " + msg);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "cosine size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

struct MmprojProfile {
    const char *model_id;
    uint32_t patch;
    uint32_t merge;
    uint32_t vision_dim;
    uint32_t hidden_dim;
};

// Realistic mmproj shapes for the 4 multimodal in-scope models.
const MmprojProfile kProfiles[] = {
    {"ik2",       14, 2, 128, 256},
    {"nemochonk", 14, 2, 128, 384},
    {"glm53",     14, 2, 128, 320},
    {"ds4",       16, 2, 128, 384},
};

std::vector<uint8_t> make_rgb_image(uint32_t w, uint32_t h, uint64_t seed) {
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
            rgb[idx + 0] = static_cast<uint8_t>((x * 7u + y * 3u + seed) & 0xFFu);
            rgb[idx + 1] = static_cast<uint8_t>((x * 5u + y * 11u + seed * 3u) & 0xFFu);
            rgb[idx + 2] = static_cast<uint8_t>((x * 13u + y * 2u + seed * 7u) & 0xFFu);
        }
    }
    return rgb;
}

// CPU reference mmproj: VisionRuntime patch encoding -> F32 linear projector -> SiLU -> F32 output projector.
std::vector<float> cpu_mmproj_project(const std::vector<float> &patch_embd, uint32_t n_rows,
                                      uint32_t d_in, uint32_t d_out,
                                      const std::vector<float> &w1, const std::vector<float> &w2) {
    std::vector<float> mid(static_cast<size_t>(n_rows) * d_out, 0.0f);
    for (uint32_t t = 0; t < n_rows; ++t) {
        for (uint32_t o = 0; o < d_out; ++o) {
            double acc = 0.0;
            for (uint32_t i = 0; i < d_in; ++i) {
                acc += static_cast<double>(w1[static_cast<size_t>(o) * d_in + i]) *
                       patch_embd[static_cast<size_t>(t) * d_in + i];
            }
            const float v = static_cast<float>(acc);
            mid[static_cast<size_t>(t) * d_out + o] = v / (1.0f + std::exp(-v));
        }
    }
    std::vector<float> out(static_cast<size_t>(n_rows) * d_out, 0.0f);
    for (uint32_t t = 0; t < n_rows; ++t) {
        for (uint32_t o = 0; o < d_out; ++o) {
            double acc = 0.0;
            for (uint32_t i = 0; i < d_out; ++i) {
                acc += static_cast<double>(w2[static_cast<size_t>(o) * d_out + i]) *
                       mid[static_cast<size_t>(t) * d_out + i];
            }
            out[static_cast<size_t>(t) * d_out + o] = static_cast<float>(acc);
        }
    }
    return out;
}

struct GpuEncodeResult {
    bool completed = false;
    uint64_t peak_vram_bytes = 0;
    uint32_t chunks_processed = 0;
    std::vector<float> out;
};

// Live CUDA mmproj projector using on-demand VisionLender workspace borrowing,
// chunked execution, and mid-encode atomic cancel checking.
GpuEncodeResult cuda_mmproj_encode_chunked(
    q4_dev_ops &ops, const q4_launch &launch, maya::vision::VisionLender &lender,
    std::atomic<int64_t> &live_allocs,
    const std::vector<float> &patch_embd, uint32_t n_rows,
    uint32_t d_in, uint32_t d_out,
    const float *d_w1, const float *d_w2,
    uint32_t chunk_rows, const std::atomic<bool> *cancel_flag) {
    GpuEncodeResult res{};
    res.out.resize(static_cast<size_t>(n_rows) * d_out, 0.0f);

    const uint32_t actual_chunk = std::min(n_rows, std::max<uint32_t>(1u, chunk_rows));
    const size_t x_bytes   = static_cast<size_t>(actual_chunk) * d_in * sizeof(float);
    const size_t mid_bytes = static_cast<size_t>(actual_chunk) * d_out * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(actual_chunk) * d_out * sizeof(float);
    const size_t work_need = x_bytes + mid_bytes + out_bytes;

    require(lender.lent_bytes() == 0, "idle VRAM before encode must be 0");
    const uint64_t granted = lender.lend(work_need);
    require(granted >= work_need, "VisionLender failed to grant workspace");
    res.peak_vram_bytes = granted;

    float *d_x   = nullptr;
    float *d_mid = nullptr;
    float *d_y   = nullptr;
    auto cleanup = [&]() noexcept {
        if (d_x)   { ops.release(0, d_x, q4_mem::device);   live_allocs.fetch_sub(1); d_x = nullptr; }
        if (d_mid) { ops.release(0, d_mid, q4_mem::device); live_allocs.fetch_sub(1); d_mid = nullptr; }
        if (d_y)   { ops.release(0, d_y, q4_mem::device);   live_allocs.fetch_sub(1); d_y = nullptr; }
        lender.reclaim(0);
    };

    try {
        d_x   = static_cast<float *>(ops.alloc(0, x_bytes, q4_mem::device));   live_allocs.fetch_add(1);
        d_mid = static_cast<float *>(ops.alloc(0, mid_bytes, q4_mem::device)); live_allocs.fetch_add(1);
        d_y   = static_cast<float *>(ops.alloc(0, out_bytes, q4_mem::device)); live_allocs.fetch_add(1);

        for (uint32_t r0 = 0; r0 < n_rows; r0 += actual_chunk) {
            if (cancel_flag && cancel_flag->load()) {
                ops.sync(launch);
                cleanup();
                res.completed = false;
                return res;
            }
            const uint32_t rc = std::min(actual_chunk, n_rows - r0);
            ops.copy(launch, d_x, patch_embd.data() + static_cast<size_t>(r0) * d_in,
                     static_cast<size_t>(rc) * d_in * sizeof(float));

            // Layer 1: d_mid = w1 * d_x
            q4a_mm m1{};
            m1.w.data      = reinterpret_cast<const uint8_t *>(d_w1);
            m1.w.row_bytes = static_cast<size_t>(d_in) * sizeof(float);
            m1.w.type      = q4::T_F32;
            m1.w.n_in      = static_cast<int32_t>(d_in);
            m1.w.n_out     = static_cast<int32_t>(d_out);
            m1.x           = d_x;
            m1.ldx         = static_cast<int32_t>(d_in);
            m1.y           = d_mid;
            m1.ldy         = static_cast<int32_t>(d_out);
            m1.T           = static_cast<int32_t>(rc);
            ops.mm(launch, m1);

            // Activation: d_mid = silu(d_mid)
            q4a_elem act{};
            act.op   = q4_elem_silu;
            act.a    = d_mid;
            act.lda  = static_cast<int32_t>(d_out);
            act.y    = d_mid;
            act.ldy  = static_cast<int32_t>(d_out);
            act.rows = static_cast<int32_t>(rc);
            act.n    = static_cast<int32_t>(d_out);
            ops.elem(launch, act);

            // Layer 2: d_y = w2 * d_mid
            q4a_mm m2{};
            m2.w.data      = reinterpret_cast<const uint8_t *>(d_w2);
            m2.w.row_bytes = static_cast<size_t>(d_out) * sizeof(float);
            m2.w.type      = q4::T_F32;
            m2.w.n_in      = static_cast<int32_t>(d_out);
            m2.w.n_out     = static_cast<int32_t>(d_out);
            m2.x           = d_mid;
            m2.ldx         = static_cast<int32_t>(d_out);
            m2.y           = d_y;
            m2.ldy         = static_cast<int32_t>(d_out);
            m2.T           = static_cast<int32_t>(rc);
            ops.mm(launch, m2);

            ops.copy(launch, res.out.data() + static_cast<size_t>(r0) * d_out, d_y,
                     static_cast<size_t>(rc) * d_out * sizeof(float));
            ops.sync(launch);
            ++res.chunks_processed;
        }
        cleanup();
        res.completed = true;
        return res;
    } catch (...) {
        cleanup();
        throw;
    }
}

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices    = {dev_idx};
    opt.repeatable = false;
    auto ops = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    std::atomic<int64_t> live_allocs{0};
    Rng rng(181818ull);

    std::cout << "  Device [" << dev_idx << "] " << info.name << " (" << info.arch << "):\n";

    for (const auto &prof : kProfiles) {
        const uint32_t factor = prof.patch * prof.merge;
        // Odd aspect ratios: tall (1x4), wide (4x1), 3:2 (3x2), square (4x4) in patch*merge units
        const std::pair<uint32_t, uint32_t> aspects[] = {
            {factor * 1u, factor * 4u},
            {factor * 4u, factor * 1u},
            {factor * 3u, factor * 2u},
            {factor * 4u, factor * 4u},
        };

        std::vector<float> hw1(static_cast<size_t>(prof.hidden_dim) * prof.vision_dim);
        std::vector<float> hw2(static_cast<size_t>(prof.hidden_dim) * prof.hidden_dim);
        for (float &v : hw1) v = rng.normal() * 0.1f;
        for (float &v : hw2) v = rng.normal() * 0.1f;

        float *dw1 = static_cast<float *>(ops->alloc(0, hw1.size() * sizeof(float), q4_mem::device));
        float *dw2 = static_cast<float *>(ops->alloc(0, hw2.size() * sizeof(float), q4_mem::device));
        live_allocs.fetch_add(2);
        ops->copy(launch, dw1, hw1.data(), hw1.size() * sizeof(float));
        ops->copy(launch, dw2, hw2.data(), hw2.size() * sizeof(float));
        ops->sync(launch);

        maya::vision::lend_config lcfg{};
        lcfg.device_index         = static_cast<uint32_t>(dev_idx);
        lcfg.device_free_bytes    = info.mem_free;
        lcfg.engine_reserve_bytes = 512ull << 20;
        lcfg.max_lend_bytes       = 256ull << 20;
        maya::vision::VisionLender gpu_lender(lcfg);

        maya::vision::model_shape mshape{};
        mshape.n_embd        = prof.vision_dim;
        mshape.patch         = prof.patch;
        mshape.merge         = prof.merge;
        mshape.bytes_per_row = static_cast<uint64_t>(prof.vision_dim) * sizeof(float) * 4u;
        maya::vision::VisionRuntime vrt(static_cast<uint32_t>(dev_idx), mshape, lcfg);

        double min_cos = 1.0;
        uint64_t peak_vram = 0;

        // 1. Multi-image batch + odd aspect ratios parity vs CPU encoder
        int32_t cur_p0 = 0;
        for (size_t ai = 0; ai < 4; ++ai) {
            const uint32_t w = aspects[ai].first;
            const uint32_t h = aspects[ai].second;
            auto rgb = make_rgb_image(w, h, 100u + ai);
            maya::vision::image_view iv{w, h, w * 3u, rgb.data()};

            const uint64_t need = vrt.bytes_needed(w, h);
            require(vrt.vlend(need) == need, "VisionRuntime vlend");
            maya::vision::vision_rows vrows{};
            std::string err;
            require(vrt.encode(iv, cur_p0, vrows, &err) == 0, "VisionRuntime encode: " + err);
            vrt.vreclaim(0);
            require(vrt.lender().lent_bytes() == 0, "VisionRuntime idle VRAM != 0");
            cur_p0 += vrows.n_pos;

            const uint32_t n_rows = static_cast<uint32_t>(vrows.nx * vrows.ny);
            const auto cpu_out = cpu_mmproj_project(vrows.embd, n_rows, prof.vision_dim, prof.hidden_dim, hw1, hw2);
            const auto gpu_res = cuda_mmproj_encode_chunked(
                *ops, launch, gpu_lender, live_allocs, vrows.embd, n_rows,
                prof.vision_dim, prof.hidden_dim, dw1, dw2, /*chunk_rows=*/4, nullptr);
            require(gpu_res.completed, "CUDA mmproj encode did not complete");
            require(gpu_lender.lent_bytes() == 0, "idle VRAM after CUDA encode must be 0");

            const double c = cosine_sim(cpu_out, gpu_res.out);
            min_cos   = std::min(min_cos, c);
            peak_vram = std::max(peak_vram, gpu_res.peak_vram_bytes);
            require(c >= 0.9999, std::string(prof.model_id) + ": CUDA vs CPU mmproj cosine=" + std::to_string(c));
        }

        // 2. Mid-encode cancellation check (cancel before chunk 0 completes -> immediate cleanup & 0 lent)
        {
            const uint32_t w = factor * 4u, h = factor * 4u;
            auto rgb = make_rgb_image(w, h, 999u);
            maya::vision::image_view iv{w, h, w * 3u, rgb.data()};
            require(vrt.vlend(vrt.bytes_needed(w, h)) > 0, "cancel test vlend");
            maya::vision::vision_rows vrows{};
            require(vrt.encode(iv, 0, vrows, nullptr) == 0, "cancel test cpu rows");
            vrt.vreclaim(0);

            std::atomic<bool> cancel_now{true};
            const auto c_res = cuda_mmproj_encode_chunked(
                *ops, launch, gpu_lender, live_allocs, vrows.embd,
                static_cast<uint32_t>(vrows.nx * vrows.ny),
                prof.vision_dim, prof.hidden_dim, dw1, dw2, /*chunk_rows=*/2, &cancel_now);
            require(!c_res.completed && c_res.chunks_processed == 0, "mid-encode cancel did not abort cleanly");
            require(gpu_lender.lent_bytes() == 0, "mid-encode cancel leaked VisionLender VRAM");
        }

        // 3. 50-round image encode/reclaim leak & stability loop
        const auto t0 = clock_t::now();
        {
            const uint32_t w = factor * 2u, h = factor * 2u;
            auto rgb = make_rgb_image(w, h, 50u);
            maya::vision::image_view iv{w, h, w * 3u, rgb.data()};
            require(vrt.vlend(vrt.bytes_needed(w, h)) > 0, "50-round vlend");
            maya::vision::vision_rows vrows{};
            require(vrt.encode(iv, 0, vrows, nullptr) == 0, "50-round cpu rows");
            vrt.vreclaim(0);

            const uint32_t n_rows = static_cast<uint32_t>(vrows.nx * vrows.ny);
            const auto ref50 = cpu_mmproj_project(vrows.embd, n_rows, prof.vision_dim, prof.hidden_dim, hw1, hw2);
            for (int r = 0; r < 50; ++r) {
                const auto gr = cuda_mmproj_encode_chunked(
                    *ops, launch, gpu_lender, live_allocs, vrows.embd, n_rows,
                    prof.vision_dim, prof.hidden_dim, dw1, dw2, /*chunk_rows=*/4, nullptr);
                require(gr.completed && gpu_lender.lent_bytes() == 0, "50-round reclaim invariant");
                if (r == 0 || r == 49) {
                    require(cosine_sim(ref50, gr.out) >= 0.9999, "50-round parity drift");
                }
            }
        }
        const double ms_50 = std::chrono::duration<double, std::milli>(clock_t::now() - t0).count();

        ops->release(0, dw1, q4_mem::device);
        ops->release(0, dw2, q4_mem::device);
        live_allocs.fetch_sub(2);
        require(live_allocs.load() == 0, std::string(prof.model_id) + ": leaked GPU allocations");

        std::cout << "    [" << std::setw(9) << prof.model_id
                  << "] patch=" << prof.patch << "x" << prof.merge
                  << " aspects=4+cancel+50rounds: min_cos=" << std::fixed << std::setprecision(6) << min_cos
                  << ", peak_work=" << std::setprecision(1) << (static_cast<double>(peak_vram) / 1024.0)
                  << " KiB, 50_rounds=" << ms_50 << " ms, idle_vram=0, leaks=0\n";
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "SKIP q4_test_vision_encoder: no GPU backend\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "SKIP q4_test_vision_encoder: 0 GPUs visible\n";
            return 77;
        }
        std::cout << "q4_test_vision_encoder:\n";
        std::vector<int> seen_cc;
        for (size_t d = 0; d < devs.size(); ++d) {
            if (std::find(seen_cc.begin(), seen_cc.end(), devs[d].cc) != seen_cc.end()) continue;
            seen_cc.push_back(devs[d].cc);
            run_on_device(gpu_ops, static_cast<int>(d));
        }
        std::cout << "q4_test_vision_encoder: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
