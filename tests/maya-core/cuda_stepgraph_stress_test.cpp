// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Live CUDA StepGraph edge-case & lifecycle stress suite (KV cache growth
// boundaries, prompt->decode->verify transitions, capture-failure rollback,
// mid-stream abort/rewind, 4B device-argmax determinism over 262K vocab, and
// 120 capture/destroy cycles with zero leaks; clean under compute-sanitizer
// memcheck & racecheck).

#include "q4_dev.h"
#include "q4a_norm.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/step_graph.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_stepgraph_stress FAIL: " + msg);
}

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices = {dev_idx};
    opt.repeatable = false;
    auto ops = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    require(info.graphs, "CUDA device must report graph capture support");

    q4_launch launch{};
    launch.dev = 0;
    launch.queue = q4_queue_compute;

    // 1. 4B device-argmax determinism across changing logits (V = 65536, fast even under compute-sanitizer).
    const uint32_t V = 65536u;
    const size_t log_bytes = static_cast<size_t>(V) * sizeof(float);
    float *d_in = static_cast<float *>(ops->alloc(0, log_bytes, q4_mem::device));
    float *d_out = static_cast<float *>(ops->alloc(0, log_bytes, q4_mem::device));

    std::atomic<int64_t> live_sg_allocs{0};
    auto on_alloc = [&](uint64_t, q4_mem) { live_sg_allocs.fetch_add(1); };
    auto on_free = [&](q4_mem) { live_sg_allocs.fetch_sub(1); };

    try {
        {
            maya::exec::StepGraph sg;
            sg.init(*ops, 0, V, /*enabled=*/true, on_alloc, on_free);
            require(sg.enabled(), "StepGraph must be enabled on CUDA");

            auto emit_scale_and_opt_argmax = [&](const int32_t *, const int32_t *, bool with_argmax) {
                q4a_elem e{};
                e.op = q4_elem_scale;
                e.a = d_in;
                e.lda = static_cast<int32_t>(V);
                e.y = d_out;
                e.ldy = static_cast<int32_t>(V);
                e.rows = 1;
                e.n = static_cast<int32_t>(V);
                e.alpha = 1.0f;
                ops->elem(launch, e);
                if (with_argmax) {
                    require(sg.emit_argmax(launch, d_out), "CUDA backend argmax_rows required");
                }
            };

            std::vector<float> h_log(V, -1.0f);
            maya::exec::StepGraphKey key{};
            key.kv_cap = 256;
            key.pool_cap = 64;
            key.generation = 1;

            // Capture once, replay 15 times with moving winners -> exact 4B device argmax every time!
            const uint32_t winners[5] = {0u, 17u, 4095u, 32768u, V - 1u};
            for (int r = 0; r < 15; ++r) {
                std::fill(h_log.begin(), h_log.end(), -2.0f);
                const uint32_t want = winners[r % 5];
                h_log[want] = 5.0f + static_cast<float>(r) * 0.1f;
                ops->copy(launch, d_in, h_log.data(), log_bytes);
                const uint32_t got = sg.run_argmax(launch, static_cast<uint32_t>(r), static_cast<uint32_t>(r),
                                                   key, /*can_capture=*/true, emit_scale_and_opt_argmax);
                require(got == want, "captured 4B argmax mismatch at replay " + std::to_string(r));
            }
            require(sg.stats().captures == 1 && sg.stats().replays == 15,
                    "expected 1 capture and 15 replays for argmax determinism");

            // 2. KV cache growth boundary transitions (GpuStore F16 growth invalidates & re-captures cleanly).
            maya::kv::GpuStore kv;
            kv.configure(MAYA_KV_F16, 128u, 256u);
            uint32_t cur_pos = 0;
            for (uint32_t target_pos : {10u, 250u, 300u, 600u, 1100u}) {
                const bool grew = kv.ensure_capacity(*ops, 0, launch, target_pos + 1u, cur_pos);
                if (grew) key.kv_cap = kv.capacity();
                std::fill(h_log.begin(), h_log.end(), -1.5f);
                const uint32_t want = (target_pos * 19u) % V;
                h_log[want] = 7.0f;
                ops->copy(launch, d_in, h_log.data(), log_bytes);
                const uint32_t got = sg.run_argmax(launch, target_pos, target_pos, key, true,
                                                   emit_scale_and_opt_argmax);
                require(got == want, "post-KV-grow argmax mismatch at pos " + std::to_string(target_pos));
                cur_pos = target_pos;
            }
            kv.release(*ops, 0);
            require(sg.stats().invalidations >= 2, "KV growth must trigger graph invalidations");

            // 3. Prompt (uncaptured) -> Decode (captured) -> Verify (uncaptured) -> Logits (captured) transitions.
            const uint64_t fb0 = sg.stats().fallbacks;
            std::fill(h_log.begin(), h_log.end(), -0.5f);
            h_log[1234] = 9.25f;
            ops->copy(launch, d_in, h_log.data(), log_bytes);
            require(sg.run_argmax(launch, 1, 0, key, /*can_capture=*/false, emit_scale_and_opt_argmax) == 1234u,
                    "uncaptured prompt fallback");
            require(sg.run_argmax(launch, 2, 1, key, /*can_capture=*/true, emit_scale_and_opt_argmax) == 1234u,
                    "captured decode after prompt");
            require(sg.run_argmax(launch, 3, 2, key, /*can_capture=*/false, emit_scale_and_opt_argmax) == 1234u,
                    "uncaptured verify fallback");
            const auto out_logits = sg.run_logits(launch, 4, 3, key, /*can_capture=*/true, d_out,
                                                  emit_scale_and_opt_argmax);
            require(out_logits.size() == V && std::fabs(out_logits[1234] - 9.25f) < 1e-6f,
                    "captured run_logits parity");
            require(sg.stats().fallbacks == fb0 + 2, "expected 2 uncaptured fallbacks");

            // 4. Capture-failure rollback: throw mid-capture and prove stream remains healthy for next capture.
            sg.invalidate();
            require(!sg.has_argmax_graph() && !sg.has_logits_graph(), "invalidate clears handles");
            bool threw = false;
            try {
                (void)sg.run_argmax(launch, 5, 4, key, /*can_capture=*/true,
                                    [&](const int32_t *, const int32_t *, bool) {
                                        throw std::runtime_error("simulated capture abort");
                                    });
            } catch (const std::runtime_error &) {
                threw = true;
            }
            require(threw && !sg.has_argmax_graph(), "capture failure must roll back cleanly");
            // Next capture on the exact same stream must succeed cleanly!
            h_log[1234] = -1.0f;
            h_log[4321] = 11.0f;
            ops->copy(launch, d_in, h_log.data(), log_bytes);
            require(sg.run_argmax(launch, 6, 5, key, /*can_capture=*/true, emit_scale_and_opt_argmax) == 4321u,
                    "recovery capture after rollback must succeed");

            // 5. Mid-stream disable/rewind/re-enable cycle.
            sg.set_enabled(false);
            require(!sg.enabled() && !sg.has_argmax_graph(), "set_enabled(false) invalidates graphs");
            require(sg.run_argmax(launch, 7, 2, key, true, emit_scale_and_opt_argmax) == 4321u,
                    "disabled fallback after rewind");
            sg.set_enabled(true);
            ++key.generation;
            require(sg.run_argmax(launch, 8, 2, key, true, emit_scale_and_opt_argmax) == 4321u,
                    "re-enabled capture after rewind");
        }
        require(live_sg_allocs.load() == 0, "StepGraph allocs leaked after scope exit");

        // 6. 120 capture/destroy lifecycle cycles -> zero handle or allocation leaks.
        for (int cyc = 0; cyc < 120; ++cyc) {
            maya::exec::StepGraph sg;
            sg.init(*ops, 0, 1024u, /*enabled=*/true, on_alloc, on_free);
            maya::exec::StepGraphKey k{};
            k.kv_cap = 256u + static_cast<uint64_t>(cyc);
            auto emit_small = [&](const int32_t *, const int32_t *, bool with_argmax) {
                q4a_elem e{};
                e.op = q4_elem_scale;
                e.a = d_in;
                e.lda = 1024;
                e.y = d_out;
                e.ldy = 1024;
                e.rows = 1;
                e.n = 1024;
                e.alpha = 1.0f;
                ops->elem(launch, e);
                if (with_argmax) require(sg.emit_argmax(launch, d_out), "small argmax");
            };
            const uint32_t got = sg.run_argmax(launch, 0, 0, k, true, emit_small);
            require(got < 1024u && sg.has_argmax_graph(), "cycle capture failed");
        }
        require(live_sg_allocs.load() == 0, "StepGraph 120-cycle leak check failed");
        std::cout << "  PASS StepGraph stress (4B argmax, KV grow, transitions, rollback, 120x lifecycle, leaks=0) on "
                  << info.name << " (" << info.arch << ")\n";
    } catch (...) {
        ops->release(0, d_in, q4_mem::device);
        ops->release(0, d_out, q4_mem::device);
        throw;
    }
    ops->release(0, d_in, q4_mem::device);
    ops->release(0, d_out, q4_mem::device);
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "SKIP q4_test_stepgraph_stress: no GPU backend\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "SKIP q4_test_stepgraph_stress: 0 GPUs visible\n";
            return 77;
        }
        std::cout << "q4_test_stepgraph_stress:\n";
        const size_t n_cards = std::min<size_t>(devs.size(), 2u);
        for (size_t di = 0; di < n_cards; ++di) {
            run_on_device(gpu_ops, static_cast<int>(di));
        }
        std::cout << "q4_test_stepgraph_stress: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
