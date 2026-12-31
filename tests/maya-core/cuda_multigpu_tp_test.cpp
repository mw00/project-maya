// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_multigpu_tp_test.cpp - Live multi-GPU TP=2/4 (homogeneous) and Lead+Helper
// (asymmetric) verification & benchmark suite for Phase A.1.

#include "q4_dev.h"
#include "q4_quant.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/multi_gpu_tp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

static uint32_t g_rng = 0x517cc1b7u;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float)(g_rng & 0xffffu) / 32768.0f - 1.0f) * 0.25f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static void fill_q8_0(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = (size_t)cols / 32u;
    const size_t rb = nb * 34u;
    buf.resize((size_t)rows * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + (size_t)r * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 34u;
            uint16_t d = f32_to_f16(0.01f + 0.004f * (float)((r + (int)bi) & 7));
            std::memcpy(b, &d, 2);
            for (int k = 0; k < 32; ++k) {
                g_rng = g_rng * 1664525u + 1013904223u;
                int8_t q = (int8_t)((int)(g_rng >> 24) / 4 - 32);
                b[2 + k] = (uint8_t)q;
            }
        }
    }
}

static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    double ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        ma = std::max(ma, std::fabs((double)a[i] - (double)b[i]));
    }
    return ma;
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -1.0;
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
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

    std::printf("=== Phase A.1 Multi-GPU TP & Lead+Helper Tests ===\n");

    // -------------------------------------------------------------------------
    // 1. Topology Planner Unit Tests (Homogeneous TP, Asymmetric Lead+Helper, Pipeline)
    // -------------------------------------------------------------------------
    {
        std::vector<DeviceBudget> homog(4);
        for (int i = 0; i < 4; ++i) {
            homog[i] = DeviceBudget{i + 1, 14ull << 30, 448.0 * 10.0, 448.0, false};
        }
        TopologyInput tin{};
        tin.layer_in.n_layer = 32;
        tin.layer_in.layer_bytes.assign(32, 1ull << 30);
        tin.n_head = 32;
        tin.n_kv_head = 8;
        tin.n_expert = 64;
        tin.expert_bytes_per_layer = 900ull << 20;
        tin.dense_bytes_total = 4ull << 30;
        const MultiGpuPlan tp_p = plan_multi_gpu_topology(homog, tin);
        std::printf("  Planner homogeneous 4x 5060 Ti -> %s\n", tp_p.summary.c_str());
        check(tp_p.topology == MultiGpuTopology::TensorParallel, "homogeneous 4x selects TensorParallel");
        check(tp_p.head_tp.devices == 4 && tp_p.expert_ep.devices == 4, "TP plan shards heads and experts across 4 GPUs");

        std::vector<DeviceBudget> asym(2);
        asym[0] = DeviceBudget{0, 22ull << 30, 936.0 * 12.0, 936.0, false};  // RTX 3090
        asym[1] = DeviceBudget{1, 14ull << 30, 448.0 * 10.0, 448.0, false};  // RTX 5060 Ti
        const MultiGpuPlan lh_p = plan_multi_gpu_topology(asym, tin);
        std::printf("  Planner asymmetric 3090 + 5060 Ti -> %s\n", lh_p.summary.c_str());
        check(lh_p.topology == MultiGpuTopology::LeadHelper, "asymmetric 3090+5060Ti selects LeadHelper");
        check(lh_p.lead_rank == 0 && lh_p.helper_ranks.size() == 1 && lh_p.helper_ranks[0] == 1,
              "RTX 3090 selected as Lead, RTX 5060 Ti as Helper");
        check(lh_p.lead_experts > 0 && lh_p.lead_experts < tin.n_expert, "Lead gets hot expert slice, Helper gets overflow");

        TopologyInput tin_pipe = tin;
        tin_pipe.layer_in.manual_counts = {16, 16};
        const MultiGpuPlan pp = plan_multi_gpu_topology(asym, tin_pipe);
        check(pp.topology == MultiGpuTopology::Pipeline, "manual --layer-split forces Pipeline");
    }

    // Probe physical GPUs
    const auto all_devs = q4::probe_gpu_devices();
    std::printf("  Detected %zu CUDA/HIP devices\n", all_devs.size());
    if (all_devs.size() < 2u) {
        std::printf("  SKIP live multi-GPU tests (< 2 devices)\n");
        return g_fail == 0 ? 77 : 1;
    }

    // Find homogeneous group (same arch/name) for TP=2/4, and asymmetric pair (if present) for Lead+Helper.
    std::vector<int> homog_ids;
    for (size_t i = 0; i < all_devs.size(); ++i) {
        std::vector<int> group;
        for (size_t j = 0; j < all_devs.size(); ++j) {
            if (all_devs[j].arch == all_devs[i].arch) group.push_back(all_devs[j].index);
        }
        if (group.size() > homog_ids.size()) homog_ids = group;
    }
    if (homog_ids.size() > 4u) homog_ids.resize(4u);

    // -------------------------------------------------------------------------
    // 2. Live Homogeneous TP=2 & TP=4 (RowParallelLinear + TpMoELayer)
    // -------------------------------------------------------------------------
    if (homog_ids.size() >= 2u) {
        std::vector<int> tp_sizes = {2};
        if (homog_ids.size() >= 4u) tp_sizes.push_back(4);

        const int K = 2048, N = 2048;
        std::vector<uint8_t> hw_lin;
        fill_q8_0(hw_lin, N, K);
        const uint64_t lin_rb = (uint64_t)(K / 32) * 34u;
        std::vector<float> hx_lin(32 * K);
        for (auto &v : hx_lin) v = frand();

        // Reference TP=1 linear on homog_ids[0] (both canonical repeatable and fast dp4a)
        std::vector<float> ref_lin_t1(N), ref_lin_t32(32 * N), ref_fast_t1(N), ref_fast_t32(32 * N);
        {
            q4::gpu_backend_options o1{};
            o1.devices = {homog_ids[0]};
            auto ops1 = q4::make_gpu_dev_ops(o1);
            void *dx = ops1->alloc(0, hx_lin.size() * 4, q4_mem::device);
            void *dy = ops1->alloc(0, (size_t)32 * N * 4, q4_mem::device);
            ops1->copy(q4_launch{0, q4_queue_compute}, dx, hx_lin.data(), hx_lin.size() * 4);
            {
                TpRowParallelLinear lin1(*ops1, {0}, q4::T_Q8_0, K, N, true);
                lin1.upload_row_parallel(hw_lin.data(), lin_rb, 32);
                lin1.forward({(const float *)dx}, {(float *)dy}, 1, false);
                ops1->copy(q4_launch{0, q4_queue_compute}, ref_lin_t1.data(), dy, (size_t)N * 4);
                lin1.forward({(const float *)dx}, {(float *)dy}, 32, false);
                ops1->copy(q4_launch{0, q4_queue_compute}, ref_lin_t32.data(), dy, (size_t)32 * N * 4);
            }
            {
                TpRowParallelLinear lin1f(*ops1, {0}, q4::T_Q8_0, K, N, false);
                lin1f.upload_row_parallel(hw_lin.data(), lin_rb, 32);
                lin1f.forward({(const float *)dx}, {(float *)dy}, 1, false);
                ops1->copy(q4_launch{0, q4_queue_compute}, ref_fast_t1.data(), dy, (size_t)N * 4);
                lin1f.forward({(const float *)dx}, {(float *)dy}, 32, false);
                ops1->copy(q4_launch{0, q4_queue_compute}, ref_fast_t32.data(), dy, (size_t)32 * N * 4);
            }
            ops1->release(0, dx, q4_mem::device);
            ops1->release(0, dy, q4_mem::device);
        }

        // Reference TP=1 MoE on homog_ids[0]
        const int E = 1024, NFF = 512, NE = 16, NEU = 4;
        const uint64_t up_rb = (uint64_t)(E / 32) * 34u;
        const uint64_t dn_rb = (uint64_t)(NFF / 32) * 34u;
        std::vector<uint8_t> hgate, hup, hdn;
        fill_q8_0(hgate, NE * NFF, E);
        fill_q8_0(hup, NE * NFF, E);
        fill_q8_0(hdn, NE * E, NFF);
        std::vector<float> hx_moe(E);
        for (auto &v : hx_moe) v = frand();
        const int32_t sel_spread[NEU] = {0, 5, 10, 15};
        const float   wts_spread[NEU] = {0.30f, 0.28f, 0.22f, 0.20f};
        std::vector<float> ref_moe(E);
        uint64_t tp1_vram = 0;
        double tp1_us = 0.0;
        {
            q4::gpu_backend_options o1{};
            o1.devices = {homog_ids[0]};
            auto ops1 = q4::make_gpu_dev_ops(o1);
            std::vector<uint64_t> eb(NE, 1ull);
            auto ep1 = maya::multigpu::plan_expert_parallel(1, eb.data(), NE, nullptr);
            TpMoELayer moe1(*ops1, {0}, ep1, 0, q4::T_Q8_0, E, NFF, false);
            moe1.upload_experts(hgate.data(), hup.data(), hdn.data(), up_rb, dn_rb);
            tp1_vram = moe1.rank_vram_bytes(0);
            void *dx = ops1->alloc(0, (size_t)E * 4, q4_mem::device);
            void *dy = ops1->alloc(0, (size_t)E * 4, q4_mem::device);
            ops1->copy(q4_launch{0, q4_queue_compute}, dx, hx_moe.data(), (size_t)E * 4);
            moe1.forward((const float *)dx, 1, NEU, sel_spread, wts_spread, (float *)dy);
            ops1->copy(q4_launch{0, q4_queue_compute}, ref_moe.data(), dy, (size_t)E * 4);
            for (int i = 0; i < 5; ++i) moe1.forward((const float *)dx, 1, NEU, sel_spread, wts_spread, (float *)dy);
            ops1->sync(q4_launch{0, q4_queue_compute});
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 30; ++i) moe1.forward((const float *)dx, 1, NEU, sel_spread, wts_spread, (float *)dy);
            ops1->sync(q4_launch{0, q4_queue_compute});
            auto t1 = std::chrono::steady_clock::now();
            tp1_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 30.0;
            ops1->release(0, dx, q4_mem::device);
            ops1->release(0, dy, q4_mem::device);
        }

        for (int tp : tp_sizes) {
            std::vector<int> devs(homog_ids.begin(), homog_ids.begin() + tp);
            std::vector<int> local_ranks(tp);
            for (int r = 0; r < tp; ++r) local_ranks[r] = r;

            q4::gpu_backend_options o{};
            o.devices = devs;
            auto ops = q4::make_gpu_dev_ops(o);

            // Row-parallel linear parity (fast P2P + repeatable)
            for (bool rep : {false, true}) {
                TpRowParallelLinear lin(*ops, local_ranks, q4::T_Q8_0, K, N, rep);
                lin.upload_row_parallel(hw_lin.data(), lin_rb, 32);
                const auto &sp = lin.shard_plan();
                std::vector<void *> dxs(tp), dys(tp);
                std::vector<const float *> rxs(tp);
                std::vector<float *> rys(tp);
                for (int r = 0; r < tp; ++r) {
                    const int loc_k = (int)sp.shards[r].count();
                    std::vector<float> hx_s((size_t)32 * loc_k);
                    for (int t = 0; t < 32; ++t) {
                        std::memcpy(&hx_s[(size_t)t * loc_k], &hx_lin[(size_t)t * K + sp.shards[r].begin],
                                    (size_t)loc_k * 4);
                    }
                    dxs[r] = ops->alloc(r, hx_s.size() * 4, q4_mem::device);
                    dys[r] = ops->alloc(r, (size_t)32 * N * 4, q4_mem::device);
                    ops->copy(q4_launch{r, q4_queue_compute}, dxs[r], hx_s.data(), hx_s.size() * 4);
                    rxs[r] = (const float *)dxs[r];
                    rys[r] = (float *)dys[r];
                }
                lin.forward(rxs, rys, 1, true);
                std::vector<float> g1(N), g1_last(N);
                ops->copy(q4_launch{0, q4_queue_compute}, g1.data(), dys[0], (size_t)N * 4);
                ops->copy(q4_launch{tp - 1, q4_queue_compute}, g1_last.data(), dys[tp - 1], (size_t)N * 4);
                lin.forward(rxs, rys, 32, false);
                std::vector<float> g32(32 * N);
                ops->copy(q4_launch{0, q4_queue_compute}, g32.data(), dys[0], (size_t)32 * N * 4);
                for (int r = 0; r < tp; ++r) {
                    ops->release(r, dxs[r], q4_mem::device);
                    ops->release(r, dys[r], q4_mem::device);
                }
                const auto &r1  = rep ? ref_lin_t1 : ref_fast_t1;
                const auto &r32 = rep ? ref_lin_t32 : ref_fast_t32;
                const double d1  = max_abs_diff(g1, r1);
                const double c1  = cosine_sim(g1, r1);
                const double db  = max_abs_diff(g1, g1_last);
                const double d32 = max_abs_diff(g32, r32);
                const double cos32 = cosine_sim(g32, r32);
                char msg[200];
                std::snprintf(msg, sizeof msg,
                              "TP=%d RowParallelLinear (%s) T=1 d=%.2e cos1=%.6f bcast=%.2e T=32 d=%.2e cos32=%.6f",
                              tp, rep ? "repeatable" : "fast-p2p-bf16", d1, c1, db, d32, cos32);
                check(db == 0.0 && (rep ? (d1 < 2e-4 && d32 < 2e-4) : (c1 >= 0.9999 && cos32 >= 0.9999)), msg);
            }

            // TP MoE layer parity + 1/N per-GPU VRAM check + timing
            std::vector<uint64_t> eb(NE, 1ull);
            auto ep = maya::multigpu::plan_expert_parallel((uint32_t)tp, eb.data(), NE, nullptr);
            TpMoELayer moe(*ops, local_ranks, ep, 0, q4::T_Q8_0, E, NFF, false);
            moe.upload_experts(hgate.data(), hup.data(), hdn.data(), up_rb, dn_rb);
            void *dx = ops->alloc(0, (size_t)E * 4, q4_mem::device);
            void *dy = ops->alloc(0, (size_t)E * 4, q4_mem::device);
            ops->copy(q4_launch{0, q4_queue_compute}, dx, hx_moe.data(), (size_t)E * 4);
            moe.forward((const float *)dx, 1, NEU, sel_spread, wts_spread, (float *)dy);
            std::vector<float> got_moe(E);
            ops->copy(q4_launch{0, q4_queue_compute}, got_moe.data(), dy, (size_t)E * 4);
            for (int i = 0; i < 5; ++i) moe.forward((const float *)dx, 1, NEU, sel_spread, wts_spread, (float *)dy);
            ops->sync(q4_launch{0, q4_queue_compute});
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 30; ++i) moe.forward((const float *)dx, 1, NEU, sel_spread, wts_spread, (float *)dy);
            ops->sync(q4_launch{0, q4_queue_compute});
            auto t1 = std::chrono::steady_clock::now();
            double tp_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 30.0;
            ops->release(0, dx, q4_mem::device);
            ops->release(0, dy, q4_mem::device);

            const double dm = max_abs_diff(got_moe, ref_moe);
            const double cm = cosine_sim(got_moe, ref_moe);
            const uint64_t per_gpu = moe.rank_vram_bytes(0);
            char msg[180];
            std::snprintf(msg, sizeof msg,
                          "TP=%d MoE parity d=%.2e cos=%.6f vram=%.1fMiB/gpu (1/%d of %.1fMiB) %.1f us (vs TP1 %.1f us)",
                          tp, dm, cm, per_gpu / (1024.0 * 1024.0), tp, tp1_vram / (1024.0 * 1024.0), tp_us, tp1_us);
            check(cm >= 0.9995 && per_gpu * (uint64_t)tp == tp1_vram, msg);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Live Asymmetric Lead+Helper Test (e.g. RTX 3090 GPU 0 + RTX 5060 Ti GPU 1)
    // -------------------------------------------------------------------------
    {
        int dev_a = all_devs[0].index;
        int dev_b = all_devs[1].index;
        for (size_t i = 1; i < all_devs.size(); ++i) {
            if (all_devs[i].arch != all_devs[0].arch) {
                dev_b = all_devs[i].index;
                break;
            }
        }
        q4::gpu_backend_options o{};
        o.devices = {dev_a, dev_b};
        auto ops = q4::make_gpu_dev_ops(o);

        const int E = 1024, NFF = 512, NE = 12, NEU = 4;
        const uint64_t up_rb = (uint64_t)(E / 32) * 34u;
        const uint64_t dn_rb = (uint64_t)(NFF / 32) * 34u;
        std::vector<uint8_t> hgate, hup, hdn;
        fill_q8_0(hgate, NE * NFF, E);
        fill_q8_0(hup, NE * NFF, E);
        fill_q8_0(hdn, NE * E, NFF);
        std::vector<float> hx(E);
        for (auto &v : hx) v = frand();

        // Lead GPU 0 gets hot experts 0..7 (8/12 = 67%); Helper GPU 1 gets cold experts 8..11 (4/12 = 33%).
        maya::multigpu::ep_plan lh_ep{};
        lh_ep.devices = 2;
        lh_ep.experts = NE;
        lh_ep.owner.resize(NE);
        lh_ep.load.assign(2, 0ull);
        for (int e = 0; e < NE; ++e) {
            lh_ep.owner[e] = (e < 8) ? 0u : 1u;
            lh_ep.load[lh_ep.owner[e]] += 1ull;
        }
        maya::multigpu::ep_plan single_ep{};
        single_ep.devices = 1;
        single_ep.experts = NE;
        single_ep.owner.assign(NE, 0u);
        single_ep.load = {NE};

        TpMoELayer moe_ref(*ops, {0}, single_ep, 0, q4::T_Q8_0, E, NFF, false);
        moe_ref.upload_experts(hgate.data(), hup.data(), hdn.data(), up_rb, dn_rb);
        TpMoELayer moe_lh(*ops, {0, 1}, lh_ep, 0, q4::T_Q8_0, E, NFF, false);
        moe_lh.upload_experts(hgate.data(), hup.data(), hdn.data(), up_rb, dn_rb);

        void *dx = ops->alloc(0, (size_t)E * 4, q4_mem::device);
        void *dy_ref = ops->alloc(0, (size_t)E * 4, q4_mem::device);
        void *dy_lh = ops->alloc(0, (size_t)E * 4, q4_mem::device);
        ops->copy(q4_launch{0, q4_queue_compute}, dx, hx.data(), (size_t)E * 4);

        // Case A: All 4 selected experts on Lead -> ZERO peer copies!
        const int32_t sel_hot[NEU] = {0, 2, 4, 7};
        const float   wts[NEU]     = {0.35f, 0.25f, 0.22f, 0.18f};
        moe_ref.forward((const float *)dx, 1, NEU, sel_hot, wts, (float *)dy_ref);
        moe_lh.forward((const float *)dx, 1, NEU, sel_hot, wts, (float *)dy_lh);
        std::vector<float> gr(E), gl(E);
        ops->copy(q4_launch{0, q4_queue_compute}, gr.data(), dy_ref, (size_t)E * 4);
        ops->copy(q4_launch{0, q4_queue_compute}, gl.data(), dy_lh, (size_t)E * 4);
        const double d_hot = max_abs_diff(gl, gr);
        char msg[160];
        std::snprintf(msg, sizeof msg,
                      "Lead+Helper (dev %d+%d) hot-hit d=%.2e fast_hits=%llu peer_copies=%llu",
                      dev_a, dev_b, d_hot, (unsigned long long)moe_lh.stats().lead_only_fast_hits,
                      (unsigned long long)moe_lh.stats().peer_copies);
        check(d_hot < 1e-5 && moe_lh.stats().lead_only_fast_hits == 1 && moe_lh.stats().peer_copies == 0, msg);

        // Case B: Mixed hot (Lead) + cold (Helper) experts -> parallel overlapped execution + exact parity!
        const int32_t sel_mix[NEU] = {1, 3, 9, 11};
        moe_ref.forward((const float *)dx, 1, NEU, sel_mix, wts, (float *)dy_ref);
        moe_lh.forward((const float *)dx, 1, NEU, sel_mix, wts, (float *)dy_lh);
        ops->copy(q4_launch{0, q4_queue_compute}, gr.data(), dy_ref, (size_t)E * 4);
        ops->copy(q4_launch{0, q4_queue_compute}, gl.data(), dy_lh, (size_t)E * 4);
        const double d_mix = max_abs_diff(gl, gr);
        const double c_mix = cosine_sim(gl, gr);
        std::snprintf(msg, sizeof msg,
                      "Lead+Helper (dev %d+%d) mixed Lead+Helper d=%.2e cos=%.6f parallel_steps=%llu peer_copies=%llu",
                      dev_a, dev_b, d_mix, c_mix, (unsigned long long)moe_lh.stats().parallel_moe_steps,
                      (unsigned long long)moe_lh.stats().peer_copies);
        check(c_mix >= 0.9995 && moe_lh.stats().parallel_moe_steps == 1 && moe_lh.stats().peer_copies >= 2, msg);

        // Case C: Out-of-bounds expert indices (negative and >= experts) must throw std::out_of_range
        bool threw_neg = false;
        const int32_t sel_neg[NEU] = {0, -1, 2, 3};
        try {
            moe_lh.forward((const float *)dx, 1, NEU, sel_neg, wts, (float *)dy_lh);
        } catch (const std::out_of_range &) {
            threw_neg = true;
        }
        bool threw_hi = false;
        const int32_t sel_hi[NEU] = {0, 1, NE, 3};
        try {
            moe_lh.forward((const float *)dx, 1, NEU, sel_hi, wts, (float *)dy_lh);
        } catch (const std::out_of_range &) {
            threw_hi = true;
        }
        check(threw_neg && threw_hi, "TpMoELayer::forward rejects negative and >=experts sel[i]");

        ops->release(0, dx, q4_mem::device);
        ops->release(0, dy_ref, q4_mem::device);
        ops->release(0, dy_lh, q4_mem::device);
    }

    std::printf("=== Summary: %s (fail=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
