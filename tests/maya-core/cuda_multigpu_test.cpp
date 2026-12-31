// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Standalone NVIDIA multi-GPU planner, host_all_reduce, speed-weighted
// --layer-split auto, and live CUDA P2P / fallback verification suite
// covering 1, 2, 3, and 4 GPU plans across homogeneous and mixed Ampere/Blackwell rigs.

#include "include/maya/multi_gpu.h"
#include "q4_dev.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace maya::multigpu;

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_multigpu_nvidia FAIL: " + msg);
}

void test_uneven_tp_1_to_4_gpus() {
    for (uint32_t devs : {1u, 2u, 3u, 4u}) {
        for (uint64_t units : {0ull, 1ull, 7ull, 40ull, 45ull, 72ull, 256ull, 512ull}) {
            const tp_plan p = plan_uneven_tp(devs, units);
            require(p.check().empty(), "tp_plan check failed: " + p.check());
            uint64_t sum = 0;
            uint64_t lo = std::numeric_limits<uint64_t>::max(), hi = 0;
            for (const auto &s : p.shards) {
                sum += s.count();
                lo = std::min(lo, s.count());
                hi = std::max(hi, s.count());
            }
            require(sum == units, "tp_plan total mismatch");
            require(hi - lo <= 1, "tp_plan imbalance > 1");
        }
    }
    bool threw = false;
    try {
        (void)plan_uneven_tp(0, 72);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    require(threw, "plan_uneven_tp(0, ...) must throw");
    std::cout << "  PASS plan_uneven_tp (1/2/3/4 GPUs)\n";
}

void test_expert_parallel_plans() {
    const uint64_t GiB = 1ull << 30;
    // 512 experts x 96 MiB = 48 GiB total (exceeds any single 16 GB or 24 GB card).
    const uint32_t NE = 512;
    std::vector<uint64_t> sizes(NE, 96ull << 20);

    // 1. Mixed 4-GPU rig: RTX 3090 (24 GB) + 3x RTX 5060 Ti (16 GB) = 72 GB aggregate.
    const uint64_t caps4[4] = {22 * GiB, 14 * GiB, 14 * GiB, 14 * GiB};
    const ep_plan p4 = plan_expert_parallel(4, sizes.data(), NE, caps4);
    require(p4.check().empty(), "ep_plan 4-GPU check: " + p4.check());
    require(p4.within_capacity(caps4), "ep_plan 4-GPU must fit within 64 GiB aggregate");

    // 2. Degenerate overflow: 2x 16 GB cards cannot hold 48 GiB -> within_capacity() must be false.
    const uint64_t caps2_small[2] = {14 * GiB, 14 * GiB};
    const ep_plan p2_over = plan_expert_parallel(2, sizes.data(), NE, caps2_small);
    require(p2_over.check().empty(), "ep_plan overflow check still valid structure");
    require(!p2_over.within_capacity(caps2_small), "ep_plan overflow must report !within_capacity");

    // 3. Zero capacity card alongside roomy card: zero-cap card gets 0 experts.
    const uint64_t caps_zero[2] = {0, 64 * GiB};
    const ep_plan p_zero = plan_expert_parallel(2, sizes.data(), NE, caps_zero);
    require(p_zero.within_capacity(caps_zero) && p_zero.load[0] == 0, "zero-cap card must receive 0 experts");

    // 4. Fail-closed on 0 devices or null sizes.
    bool threw = false;
    try {
        (void)plan_expert_parallel(0, sizes.data(), NE, nullptr);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    require(threw, "plan_expert_parallel(0, ...) must throw");
    std::cout << "  PASS plan_expert_parallel (512e balanced, uneven, overflow & zero-cap)\n";
}

void test_weighted_layer_split_auto() {
    const uint64_t GiB = 1ull << 30;
    const uint64_t per_layer = 700ull << 20;  // ~700 MiB/layer (72L ~ 49 GiB)

    // 1. Single GPU.
    {
        const auto p1 = plan_weighted_layer_split({{0, 24 * GiB, 1.0}}, 24, per_layer);
        require(p1.check().empty() && p1.shards[0].count() == 24, "1-GPU weighted split");
    }
    // 2. Mixed Ampere (RTX 3090 24 GB, speed 1.0) + Blackwell (RTX 5090 32 GB, speed 1.8) over 72 layers.
    {
        const std::vector<device_profile> profs = {{0, 22 * GiB, 1.0}, {1, 30 * GiB, 1.8}};
        const auto p2 = plan_weighted_layer_split(profs, 72, per_layer);
        require(p2.check().empty(), "2-GPU mixed split check: " + p2.check());
        require(p2.shards[1].count() > p2.shards[0].count(), "faster+larger card must get more layers");
        require(p2.shards[0].count() * per_layer <= profs[0].free_vram &&
                    p2.shards[1].count() * per_layer <= profs[1].free_vram,
                "2-GPU mixed split must respect VRAM caps");
    }
    // 3. Mixed 3-GPU and 4-GPU rigs (RTX 3090 24 GB + 2..3x RTX 5060 Ti 16 GB).
    {
        const std::vector<device_profile> profs3 = {
            {0, 22 * GiB, 1.35}, {1, 15 * GiB, 1.0}, {2, 15 * GiB, 1.0},
        };
        const auto p3 = plan_weighted_layer_split(profs3, 72, per_layer);
        require(p3.check().empty(), "3-GPU mixed split check: " + p3.check());
        for (size_t i = 0; i < 3; ++i)
            require(p3.shards[i].count() * per_layer <= profs3[i].free_vram, "3-GPU VRAM cap");
        require(p3.shards[0].count() > p3.shards[1].count(), "RTX 3090 gets more layers than 5060 Ti");

        const std::vector<device_profile> profs4 = {
            {0, 22 * GiB, 1.35}, {1, 15 * GiB, 1.0}, {2, 15 * GiB, 1.0}, {3, 15 * GiB, 1.0},
        };
        const auto p4 = plan_weighted_layer_split(profs4, 72, per_layer);
        require(p4.check().empty(), "4-GPU mixed split check: " + p4.check());
        for (size_t i = 0; i < 4; ++i)
            require(p4.shards[i].count() * per_layer <= profs4[i].free_vram, "4-GPU VRAM cap");
    }
    // 4. Degenerate fail-closed cases: empty, zero free VRAM, non-positive/NaN speed, insufficient aggregate VRAM.
    auto must_throw = [](auto fn, const char *what) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        require(threw, std::string("expected fail-closed invalid_argument for ") + what);
    };
    must_throw([&] { (void)plan_weighted_layer_split({}, 32, per_layer); }, "empty devices");
    must_throw([&] { (void)plan_weighted_layer_split({{0, 0, 1.0}, {1, 16 * GiB, 1.0}}, 16, per_layer); },
               "zero free VRAM");
    must_throw([&] { (void)plan_weighted_layer_split({{0, 16 * GiB, 0.0}}, 16, per_layer); }, "zero speed");
    must_throw([&] { (void)plan_weighted_layer_split({{0, 16 * GiB, std::numeric_limits<double>::quiet_NaN()}}, 16, per_layer); },
               "NaN speed");
    must_throw([&] { (void)plan_weighted_layer_split({{0, 2 * GiB, 1.0}, {1, 2 * GiB, 1.0}}, 72, per_layer); },
               "insufficient aggregate VRAM");
    std::cout << "  PASS plan_weighted_layer_split (1/2/3/4 GPUs + fail-closed zero-VRAM)\n";
}

void test_host_all_reduce_determinism() {
    const uint64_t N = 4096;
    for (uint32_t devs : {1u, 2u, 3u, 4u}) {
        const tp_plan plan = plan_uneven_tp(devs, 64);
        std::vector<std::vector<float>> parts(devs, std::vector<float>(N));
        std::vector<const float *> ptrs(devs);
        for (uint32_t d = 0; d < devs; ++d) {
            for (uint64_t i = 0; i < N; ++i) {
                // Mix large positive/negative values and tiny sub-ulp tails to exercise double accumulation.
                const double base = ((i + d) % 2 == 0 ? 1.0 : -1.0) * (1000.0 + static_cast<double>(i % 97));
                const double tiny = 1e-4 * std::sin(static_cast<double>(d * 131 + i));
                parts[d][i] = static_cast<float>(base + tiny);
            }
            ptrs[d] = parts[d].data();
        }
        std::vector<float> out_a(N, 0.0f), out_b(N, 0.0f), ref(N, 0.0f);
        require(host_all_reduce(plan, ptrs.data(), N, out_a.data()) == 0, "host_all_reduce call A");
        require(host_all_reduce(plan, ptrs.data(), N, out_b.data()) == 0, "host_all_reduce call B");
        for (uint64_t i = 0; i < N; ++i) {
            double acc = 0.0;
            for (uint32_t d = 0; d < devs; ++d) acc += static_cast<double>(parts[d][i]);
            ref[i] = static_cast<float>(acc);
            require(std::memcmp(&out_a[i], &out_b[i], sizeof(float)) == 0, "host_all_reduce deterministic bits");
            require(std::memcmp(&out_a[i], &ref[i], sizeof(float)) == 0, "host_all_reduce exact double-acc parity");
        }
        // Fail closed on null partial or null out.
        require(host_all_reduce(plan, ptrs.data(), N, nullptr) != 0, "host_all_reduce rejects null out");
        ptrs[0] = nullptr;
        require(host_all_reduce(plan, ptrs.data(), N, out_a.data()) != 0, "host_all_reduce rejects null partial");
    }
    std::cout << "  PASS host_all_reduce (1/2/3/4 GPUs bit-exact double-accumulator parity)\n";
}

void test_live_cuda_multigpu_and_p2p() {
    const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
    if (!gpu_ops) {
        std::cout << "  SKIP live CUDA multi-GPU probe (no backend ops)\n";
        return;
    }
    const auto devs = q4::probe_backend(gpu_ops);
    if (devs.empty()) {
        std::cout << "  SKIP live CUDA multi-GPU probe (0 GPUs visible)\n";
        return;
    }

    const size_t n_use = std::min<size_t>(devs.size(), 4u);
    q4::gpu_backend_options opt{};
    for (size_t i = 0; i < n_use; ++i) opt.devices.push_back(static_cast<int>(i));
    opt.repeatable = true;
    auto ops = q4::open_backend(gpu_ops, opt);

    // Build real device_profiles from live GPU telemetry and verify weighted layer split.
    std::vector<device_profile> live_profs;
    std::cout << "  LIVE CUDA TOPOLOGY (" << n_use << "/" << devs.size() << " GPUs opened):\n";
    for (size_t i = 0; i < n_use; ++i) {
        const q4_dev_info di = ops->info(static_cast<int>(i));
        std::cout << "    dev[" << i << "] " << di.name << " arch=" << di.arch << " CUs=" << di.n_cu
                  << " free=" << (di.mem_free >> 20) << "MiB total=" << (di.mem_total >> 20) << "MiB\n";
        require(di.mem_free > 0, "live GPU reported 0 free VRAM");
        live_profs.push_back(device_profile{static_cast<uint32_t>(i), di.mem_free,
                                            std::max(1.0, static_cast<double>(di.n_cu) / 36.0)});
    }
    const tp_plan live_plan = plan_weighted_layer_split(live_profs, 72, 128ull << 20);
    require(live_plan.check().empty(), "live weighted layer split check: " + live_plan.check());

    // Live device buffer round-trip + copy_peer (P2P or non-mesh fallback) + host_all_reduce parity.
    const uint64_t N = 2048;
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);
    std::vector<void *> dev_bufs(n_use, nullptr);
    std::vector<std::vector<float>> host_in(n_use, std::vector<float>(N));
    std::vector<std::vector<float>> host_out(n_use, std::vector<float>(N));
    std::vector<const float *> partial_ptrs(n_use, nullptr);

    try {
        for (size_t i = 0; i < n_use; ++i) {
            dev_bufs[i] = ops->alloc(static_cast<int>(i), bytes, q4_mem::device);
            for (uint64_t k = 0; k < N; ++k) {
                host_in[i][k] = static_cast<float>(std::sin(static_cast<double>((i + 1) * 37 + k)) * 0.5);
            }
            q4_launch l{};
            l.dev = static_cast<int>(i);
            l.queue = q4_queue_compute;
            ops->copy(l, dev_bufs[i], host_in[i].data(), bytes);
            ops->sync(l);
        }

        // Exercise copy_peer between adjacent devices (covers mixed sm_86 <-> sm_120 AND sm_120 <-> sm_120).
        if (n_use >= 2) {
            void *peer_dst = ops->alloc(1, bytes, q4_mem::device);
            try {
                ops->copy_peer(1, peer_dst, 0, dev_bufs[0], bytes);
                q4_launch l1{};
                l1.dev = 1;
                l1.queue = q4_queue_compute;
                std::vector<float> peer_back(N, 0.0f);
                ops->copy(l1, peer_back.data(), peer_dst, bytes);
                ops->sync(l1);
                require(std::memcmp(peer_back.data(), host_in[0].data(), bytes) == 0,
                        "copy_peer dev0 -> dev1 bit-exact check failed");
                std::cout << "  PASS live copy_peer dev0(" << ops->info(0).arch << ") -> dev1(" << ops->info(1).arch
                          << ") bit-exact\n";
            } catch (...) {
                ops->release(1, peer_dst, q4_mem::device);
                throw;
            }
            ops->release(1, peer_dst, q4_mem::device);
        }
        if (n_use >= 3) {
            void *peer_dst = ops->alloc(2, bytes, q4_mem::device);
            try {
                ops->copy_peer(2, peer_dst, 1, dev_bufs[1], bytes);
                q4_launch l2{};
                l2.dev = 2;
                l2.queue = q4_queue_compute;
                std::vector<float> peer_back(N, 0.0f);
                ops->copy(l2, peer_back.data(), peer_dst, bytes);
                ops->sync(l2);
                require(std::memcmp(peer_back.data(), host_in[1].data(), bytes) == 0,
                        "copy_peer dev1 -> dev2 bit-exact check failed");
                std::cout << "  PASS live copy_peer dev1(" << ops->info(1).arch << ") -> dev2(" << ops->info(2).arch
                          << ") bit-exact\n";
            } catch (...) {
                ops->release(2, peer_dst, q4_mem::device);
                throw;
            }
            ops->release(2, peer_dst, q4_mem::device);
        }

        // Read back partials and run host_all_reduce, verifying bit-exactness vs single-CPU reference sum.
        for (size_t i = 0; i < n_use; ++i) {
            q4_launch l{};
            l.dev = static_cast<int>(i);
            l.queue = q4_queue_compute;
            ops->copy(l, host_out[i].data(), dev_bufs[i], bytes);
            ops->sync(l);
            partial_ptrs[i] = host_out[i].data();
        }
        std::vector<float> reduced(N, 0.0f);
        require(host_all_reduce(live_plan, partial_ptrs.data(), N, reduced.data()) == 0,
                "live host_all_reduce failed");
        for (uint64_t k = 0; k < N; ++k) {
            double ref = 0.0;
            for (size_t i = 0; i < n_use; ++i) ref += static_cast<double>(host_in[i][k]);
            const float rf = static_cast<float>(ref);
            require(std::memcmp(&reduced[k], &rf, sizeof(float)) == 0, "live host_all_reduce parity mismatch");
        }
        std::cout << "  PASS live " << n_use << "-GPU host_all_reduce bit-exact\n";
    } catch (...) {
        for (size_t i = 0; i < n_use; ++i) {
            if (dev_bufs[i]) ops->release(static_cast<int>(i), dev_bufs[i], q4_mem::device);
        }
        throw;
    }
    for (size_t i = 0; i < n_use; ++i) {
        if (dev_bufs[i]) ops->release(static_cast<int>(i), dev_bufs[i], q4_mem::device);
    }
}

}  // namespace

int main() {
    try {
        std::cout << "q4_test_multigpu_nvidia:\n";
        test_uneven_tp_1_to_4_gpus();
        test_expert_parallel_plans();
        test_weighted_layer_split_auto();
        test_host_all_reduce_determinism();
        test_live_cuda_multigpu_and_p2p();
        std::cout << "q4_test_multigpu_nvidia: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
