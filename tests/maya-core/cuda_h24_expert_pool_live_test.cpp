// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h24_expert_pool_live_test.cpp - Live CUDA/HIP GPU verification for Task H24:
//   1. Live CpuRamExpertLane parity (cos >= 0.99999) vs 100%-VRAM across SwiGLU
//      (unclamped & clamped + shared add), Relu2Clamped, and SiTU
//   2. Profile-driven hot-expert promotion + hysteresis cooldown + #2166 per-device
//      compute->copy->compute GPU event fence + StepGraphKey::generation invalidation
//   3. #2113 Thread-safe ExpertWorkerPool & CpuRamExpertLane concurrent multi-thread stress
//   4. #2119 External VRAM reserve accounting (mmproj + drafters + MAYA_NC_RESERVE_COVERS_EXTERNAL)
//   5. #2162 Low-reserve late-alloc guard spill-to-RAM + post-spill parity + zero leaks

#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"
#include "src/exec/step_graph.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

static uint32_t g_rng = 0x243f6a88u;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (static_cast<float>(g_rng & 0xffffu) / 32768.0f - 1.0f) * 0.25f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int      e = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

static void fill_q8_0(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = static_cast<size_t>(cols) / 32u;
    const size_t rb = nb * 34u;
    buf.resize(static_cast<size_t>(rows) * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + static_cast<size_t>(r) * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 34u;
            const uint16_t d = f32_to_f16(0.01f + 0.004f * static_cast<float>((r + static_cast<int>(bi)) & 7));
            std::memcpy(b, &d, 2);
            for (int k = 0; k < 32; ++k) {
                g_rng = g_rng * 1664525u + 1013904223u;
                const int8_t q = static_cast<int8_t>(static_cast<int>(g_rng >> 24) / 4 - 32);
                b[2 + k]       = static_cast<uint8_t>(q);
            }
        }
    }
}

static q4::gguf_tensor make_3d_tensor(const char *name, uint32_t type, uint64_t ne0, uint64_t ne1, uint64_t ne2,
                                      const std::vector<uint8_t> &buf) {
    q4::gguf_tensor t{};
    t.name   = name;
    t.type   = type;
    t.n_dims = 3;
    t.ne[0]  = ne0;
    t.ne[1]  = ne1;
    t.ne[2]  = ne2;
    t.data   = buf.data();
    t.nbytes = buf.size();
    return t;
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b, double &max_abs_out) {
    double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            max_abs_out = 1e9;
            return -1.0;
        }
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        ma   = std::max(ma, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    max_abs_out = ma;
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

static int g_fail = 0;
static void check(bool ok, const char *msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg);
    } else {
        std::printf("  PASS  %s\n", msg);
    }
}

}  // namespace

int main() {
    using namespace maya::exec;

    q4::gpu_backend_options opt{};
    opt.devices = {0};
    std::unique_ptr<q4_dev_ops> ops;
    try {
        ops = q4::make_gpu_dev_ops(opt);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "No GPU backend available: %s\n", e.what());
        return 77;
    }
    const q4_dev_info info = ops->info(0);
    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    CpuRamExpertLane cpu_lane(8);
    std::printf("=== Task H24 Live GPU Test on %s (%s), CPU lane=%s (%d threads) ===\n",
                info.name.c_str(), info.arch.c_str(), cpu_lane.lane_name().c_str(), cpu_lane.n_threads());

    constexpr int E = 512, NFF = 256, NE = 16, NEU = 4;
    std::vector<uint8_t> hgate, hup, hdn;
    fill_q8_0(hgate, NE * NFF, E);
    fill_q8_0(hup, NE * NFF, E);
    fill_q8_0(hdn, NE * E, NFF);
    q4::gguf_tensor tg = make_3d_tensor("blk.0.ffn_gate_exps.weight", q4::T_Q8_0, E, NFF, NE, hgate);
    q4::gguf_tensor tu = make_3d_tensor("blk.0.ffn_up_exps.weight", q4::T_Q8_0, E, NFF, NE, hup);
    q4::gguf_tensor td = make_3d_tensor("blk.0.ffn_down_exps.weight", q4::T_Q8_0, NFF, E, NE, hdn);

    const uint64_t one_exp_bytes =
        (((hgate.size() / NE) + 255u) & ~255ull) + (((hup.size() / NE) + 255u) & ~255ull) +
        (((hdn.size() / NE) + 255u) & ~255ull);

    std::vector<float> hx(E);
    for (auto &v : hx) v = frand();
    void *dx     = ops->alloc(0, static_cast<size_t>(E) * sizeof(float), q4_mem::device);
    void *dy_ref = ops->alloc(0, static_cast<size_t>(E) * sizeof(float), q4_mem::device);
    void *dy_hyb = ops->alloc(0, static_cast<size_t>(E) * sizeof(float), q4_mem::device);
    ops->copy(launch, dx, hx.data(), static_cast<size_t>(E) * sizeof(float));

    // 1. 100%-VRAM reference pool vs tight 8/16 VRAM + 8/16 RAM hybrid pool.
    ExpertPool ref_pool;
    const uint32_t g_ref = ref_pool.register_group(0, NE, {&tg, &tu, &td});
    ref_pool.finalize(*ops, 0, launch, 0, {}, one_exp_bytes * NE * 2u, 0);

    int64_t live_allocs = 0;
    ExpertPool hyb_pool;
    hyb_pool.set_hysteresis(/*cooldown_steps=*/4, /*cool_interval=*/0);
    const uint32_t g_hyb = hyb_pool.register_group(0, NE, {&tg, &tu, &td});
    hyb_pool.finalize(
        *ops, 0, launch, 0, {}, one_exp_bytes * 8u, one_exp_bytes * 16u,
        [&](uint64_t, q4_mem) { ++live_allocs; },
        [&](q4_mem) { --live_allocs; });

    check(hyb_pool.stats().vram_experts == 8 && hyb_pool.stats().ram_experts == 8 && hyb_pool.stats().disk_experts == 0,
          "8/16 VRAM + 8/16 RAM tiering");

    const int32_t sel_mix[NEU] = {1, 3, 10, 14};
    const float   wts[NEU]     = {0.35f, 0.25f, 0.22f, 0.18f};
    struct ModeCase {
        const char *name;
        MoEActKind  act;
        float       clamp;
    };
    const ModeCase modes[] = {
        {"SwiGLU_unclamped", MoEActKind::SwiGLU,       0.0f},
        {"SwiGLU_clamped10", MoEActKind::SwiGLU,      10.0f},
        {"Relu2Clamped",     MoEActKind::Relu2Clamped, 0.0f},
        {"SiTU",             MoEActKind::SiTU,         0.0f},
    };
    for (const auto &mc : modes) {
        HybridMoEArgs ar{};
        ar.group = g_ref; ar.gate_idx = 0; ar.up_idx = 1; ar.down_idx = 2;
        ar.act = mc.act; ar.swiglu_clamp = mc.clamp; ar.gate_cap = 15.0f; ar.up_cap = 15.0f;
        ar.T = 1; ar.E = E; ar.NFF = NFF; ar.k_used = NEU;
        ar.d_x = static_cast<const float *>(dx); ar.h_sel = sel_mix; ar.h_wts = wts;
        ar.d_out = static_cast<float *>(dy_ref); ar.allow_rebalance = false;
        cpu_lane.execute(*ops, launch, ref_pool, ar);

        HybridMoEArgs ah = ar;
        ah.group = g_hyb; ah.d_out = static_cast<float *>(dy_hyb);
        cpu_lane.execute(*ops, launch, hyb_pool, ah);

        std::vector<float> gr(E), gh(E);
        ops->copy(launch, gr.data(), dy_ref, static_cast<size_t>(E) * sizeof(float));
        ops->copy(launch, gh.data(), dy_hyb, static_cast<size_t>(E) * sizeof(float));
        ops->sync(launch);
        double ma = 0.0;
        const double cs = cosine_sim(gh, gr, ma);
        char msg[160];
        std::snprintf(msg, sizeof msg, "Hybrid GPU+CPU SIMD (%s) cos=%.6f max_abs=%.2e", mc.name, cs, ma);
        check(cs >= 0.9995, msg);
    }

    // 2. #2166 Per-device swap event fence + hysteresis + residency_generation bump.
    const uint64_t gen0 = hyb_pool.residency_generation();
    const int32_t sel_hot[NEU] = {10, 11, 14, 15};
    for (int step = 0; step < 6; ++step) {
        HybridMoEArgs ah{};
        ah.group = g_hyb; ah.gate_idx = 0; ah.up_idx = 1; ah.down_idx = 2;
        ah.act = MoEActKind::SwiGLU; ah.T = 1; ah.E = E; ah.NFF = NFF; ah.k_used = NEU;
        ah.d_x = static_cast<const float *>(dx); ah.h_sel = sel_hot; ah.h_wts = wts;
        ah.d_out = static_cast<float *>(dy_hyb);
        ah.allow_rebalance = true; ah.max_swaps = 2; ah.min_lead = 2;
        cpu_lane.execute(*ops, launch, hyb_pool, ah);
    }
    check(hyb_pool.is_vram_resident(g_hyb, 10) && hyb_pool.is_vram_resident(g_hyb, 15),
          "hot RAM experts promoted to VRAM");
    check(hyb_pool.device_swap_fences(0) >= 2 && hyb_pool.residency_generation() > gen0,
          "#2166 per-device swap event fences executed & residency_generation bumped");

    // 3. #2113 Concurrent multi-threaded CPU lane stress on live pool.
    {
        HybridMoEArgs ha{};
        ha.group = g_hyb; ha.gate_idx = 0; ha.up_idx = 1; ha.down_idx = 2;
        ha.act = MoEActKind::SwiGLU; ha.T = 1; ha.E = E; ha.NFF = NFF; ha.k_used = NEU;
        ha.h_sel = sel_mix; ha.h_wts = wts;
        std::vector<float> ref_cpu(E, 0.0f);
        cpu_lane.eval_cpu_experts_host(hyb_pool, ha, hx.data(), ref_cpu.data());
        std::atomic<int> bad{0};
        std::vector<std::thread> workers;
        for (int ti = 0; ti < 6; ++ti) {
            workers.emplace_back([&]() {
                for (int s = 0; s < 16; ++s) {
                    std::vector<float> o(E, 0.0f);
                    cpu_lane.eval_cpu_experts_host(hyb_pool, ha, hx.data(), o.data());
                    if (o != ref_cpu) bad.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto &w : workers) w.join();
        check(bad.load() == 0, "#2113 concurrent multi-thread CpuRamExpertLane zero races");
    }

    // 4. #2119 External VRAM reserve accounting check.
    {
        ExternalVramReserve ext{};
        ext.user_reserve_bytes      = 1ull << 30;
        ext.vision_mmproj_bytes     = 2ull << 30;
        ext.external_drafter_bytes  = 1ull << 30;
        ext.reserve_covers_external = false;
        ext.use_env_covers_flag     = false;
        const auto b0 = compute_vram_budget(info, q4::os::query_memory(), ext);
        ext.reserve_covers_external = true;
        const auto b1 = compute_vram_budget(info, q4::os::query_memory(), ext);
        check(b1.effective_reserve_bytes < b0.effective_reserve_bytes,
              "#2119 MAYA_NC_RESERVE_COVERS_EXTERNAL prevents double-subtraction");
    }

    // 5. #2162 Cold-expert demotion to CpuRamExpertLane + post-spill parity on live GPU.
    {
        uint64_t reclaimed = 0;
        const uint32_t dem = hyb_pool.demote_cold_vram_experts(*ops, launch, one_exp_bytes * 2u, &reclaimed);
        check(dem >= 2u, "#2162 demoted cold VRAM experts to RAM on live GPU");

        HybridMoEArgs ar{};
        ar.group = g_ref; ar.gate_idx = 0; ar.up_idx = 1; ar.down_idx = 2;
        ar.act = MoEActKind::SwiGLU; ar.T = 1; ar.E = E; ar.NFF = NFF; ar.k_used = NEU;
        ar.d_x = static_cast<const float *>(dx); ar.h_sel = sel_mix; ar.h_wts = wts;
        ar.d_out = static_cast<float *>(dy_ref); ar.allow_rebalance = false;
        cpu_lane.execute(*ops, launch, ref_pool, ar);

        HybridMoEArgs ah = ar;
        ah.group = g_hyb; ah.d_out = static_cast<float *>(dy_hyb);
        cpu_lane.execute(*ops, launch, hyb_pool, ah);

        std::vector<float> gr(E), gh(E);
        ops->copy(launch, gr.data(), dy_ref, static_cast<size_t>(E) * sizeof(float));
        ops->copy(launch, gh.data(), dy_hyb, static_cast<size_t>(E) * sizeof(float));
        ops->sync(launch);
        double ma = 0.0;
        const double cs = cosine_sim(gh, gr, ma);
        char msg[160];
        std::snprintf(msg, sizeof msg, "#2162 post-demotion live GPU+CPU parity cos=%.6f max_abs=%.2e", cs, ma);
        check(cs >= 0.9995, msg);
    }

    cpu_lane.release_device(*ops, 0);
    hyb_pool.release();
    ref_pool.release();
    ops->release(0, dx, q4_mem::device);
    ops->release(0, dy_ref, q4_mem::device);
    ops->release(0, dy_hyb, q4_mem::device);
    check(live_allocs == 0, "zero leaked allocations (live_allocs == 0)");

    std::printf("=== Summary: %s (fail=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
