// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
//
// H13: CUDA Graph / StepGraph + Non-Blocking Stream + Linux MAYA_HOST_ALLOC=nostall
// Hardening & Sanitizer Audit Test Suite.
//
// Verifies:
//   1. Linux CUDA MAYA_HOST_ALLOC=nostall page-aligned mmap + MADV_NOHUGEPAGE +
//      HostRegister for host_pinned & host_mapped (unaligned + multi-MiB sizes),
//      plus deterministic HostRegister-failure fallback to q4g_malloc_host with
//      zero leaked mappings or sticky CUDA errors.
//   2. Non-blocking dual-queue (q4_queue_copy <-> q4_queue_compute) event
//      synchronization across 64 overlapping H2D -> compute -> D2H rounds.
//   3. StepGraph async run_void() ring-buffer safety across 48 back-to-back
//      pipelined calls without host sync, plus immediate StepGraph::release()
//      drain safety (no host-write race or UAF).
//   4. 120 dynamic KV grow / rewind / capture-abort / destroy cycles with zero
//      graph or event leaks, clean under both compute-sanitizer memcheck & racecheck.

#include "gpu/q4g_ctx.h"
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
    if (!cond) {
        throw std::runtime_error("q4_test_h13_stepgraph_audit FAIL: " + msg);
    }
}

void test_nostall_allocator(q4_dev_ops &ops, const q4_launch &launch) {
    q4g_nostall_reset_stats();
    struct ResetGuard {
        ~ResetGuard() { q4g_nostall_set_override(-1); }
    } guard;

    const size_t sizes[3] = {7u, 4096u, 2u * 1024u * 1024u};
    const size_t max_bytes = sizes[2];
    void *d_buf = ops.alloc(0, max_bytes, q4_mem::device);
    try {
        // Phase A: Force nostall ON (Linux CUDA uses mmap + MADV_NOHUGEPAGE + HostRegister).
        q4g_nostall_set_override(1);
        for (q4_mem kind : {q4_mem::host_pinned, q4_mem::host_mapped}) {
            for (size_t sz : sizes) {
                uint8_t *h_src = static_cast<uint8_t *>(ops.alloc(0, sz, kind));
                uint8_t *h_dst = static_cast<uint8_t *>(ops.alloc(0, sz, kind));
                for (size_t i = 0; i < sz; ++i) {
                    h_src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
                    h_dst[i] = 0u;
                }
                ops.copy(launch, d_buf, h_src, sz);
                ops.copy(launch, h_dst, d_buf, sz);
                ops.sync(launch);
                require(std::memcmp(h_src, h_dst, sz) == 0,
                        "nostall DMA round-trip mismatch for size " + std::to_string(sz));
                ops.release(0, h_src, kind);
                ops.release(0, h_dst, kind);
            }
        }
        const q4g_nostall_stats st_on = q4g_nostall_get_stats();
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        require(st_on.mmap_ok == 12u, "expected 12 nostall mmap+HostRegister allocations");
        require(st_on.live_bytes == 0u, "expected 0 live nostall bytes after release");
#else
        (void)st_on;
#endif

        // Phase B: Inject HostRegister failure -> must munmap + cleanly fall back to q4g_malloc_host.
        q4g_nostall_set_override(2);
        for (q4_mem kind : {q4_mem::host_pinned, q4_mem::host_mapped}) {
            const size_t sz = 16384u;
            uint8_t *h_fb = static_cast<uint8_t *>(ops.alloc(0, sz, kind));
            uint8_t *h_rd = static_cast<uint8_t *>(ops.alloc(0, sz, kind));
            for (size_t i = 0; i < sz; ++i) {
                h_fb[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xffu);
                h_rd[i] = 0u;
            }
            ops.copy(launch, d_buf, h_fb, sz);
            ops.copy(launch, h_rd, d_buf, sz);
            ops.sync(launch);
            require(std::memcmp(h_fb, h_rd, sz) == 0, "nostall fallback DMA round-trip mismatch");
            ops.release(0, h_fb, kind);
            ops.release(0, h_rd, kind);
        }
        const q4g_nostall_stats st_fb = q4g_nostall_get_stats();
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        require(st_fb.register_fallbacks == 4u, "expected 4 HostRegister fallback transitions");
        require(st_fb.live_bytes == 0u, "expected 0 live nostall bytes after fallback release");
#else
        (void)st_fb;
#endif

        // Phase C: Force nostall OFF -> standard cudaHostAlloc path.
        q4g_nostall_set_override(0);
        uint8_t *h_std = static_cast<uint8_t *>(ops.alloc(0, 8192u, q4_mem::host_pinned));
        std::memset(h_std, 0x5a, 8192u);
        ops.copy(launch, d_buf, h_std, 8192u);
        ops.sync(launch);
        ops.release(0, h_std, q4_mem::host_pinned);
    } catch (...) {
        ops.release(0, d_buf, q4_mem::device);
        throw;
    }
    ops.release(0, d_buf, q4_mem::device);
    std::cout << "  PASS  MAYA_HOST_ALLOC=nostall (page-aligned mmap + MADV_NOHUGEPAGE + HostRegister fallback)\n";
}

void test_dual_nonblocking_queues(q4_dev_ops &ops) {
    const q4_launch q_comp{0, q4_queue_compute};
    const q4_launch q_copy{0, q4_queue_copy};
    constexpr int32_t N = 4096;
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);

    float *h_in  = static_cast<float *>(ops.alloc(0, bytes, q4_mem::host_pinned));
    float *h_out = static_cast<float *>(ops.alloc(0, bytes, q4_mem::host_pinned));
    float *d_a   = static_cast<float *>(ops.alloc(0, bytes, q4_mem::device));
    float *d_b   = static_cast<float *>(ops.alloc(0, bytes, q4_mem::device));

    try {
        for (int iter = 0; iter < 64; ++iter) {
            const float base = static_cast<float>(iter + 1) * 0.25f;
            for (int32_t i = 0; i < N; ++i) {
                h_in[i] = base + static_cast<float>(i & 63) * 0.01f;
            }
            // H2D on non-blocking copy queue -> event handoff -> scale on compute queue -> event handoff -> D2H on copy queue.
            ops.copy(q_copy, d_a, h_in, bytes);
            const int ev_h2d = ops.event_record(q_copy);
            ops.event_wait(q_comp, ev_h2d);
            ops.event_free(ev_h2d);

            q4a_elem e{};
            e.op    = q4_elem_scale;
            e.a     = d_a;
            e.lda   = N;
            e.y     = d_b;
            e.ldy   = N;
            e.rows  = 1;
            e.n     = N;
            e.alpha = 2.0f;
            ops.elem(q_comp, e);

            const int ev_comp = ops.event_record(q_comp);
            ops.event_wait(q_copy, ev_comp);
            ops.event_free(ev_comp);

            ops.copy(q_copy, h_out, d_b, bytes);
            ops.sync(q_copy);

            for (int32_t i = 0; i < N; i += 257) {
                const float want = h_in[i] * 2.0f;
                require(std::fabs(h_out[i] - want) < 1e-5f, "dual non-blocking queue sync mismatch");
            }
        }
    } catch (...) {
        ops.release(0, d_b, q4_mem::device);
        ops.release(0, d_a, q4_mem::device);
        ops.release(0, h_out, q4_mem::host_pinned);
        ops.release(0, h_in, q4_mem::host_pinned);
        throw;
    }
    ops.release(0, d_b, q4_mem::device);
    ops.release(0, d_a, q4_mem::device);
    ops.release(0, h_out, q4_mem::host_pinned);
    ops.release(0, h_in, q4_mem::host_pinned);
    std::cout << "  PASS  Non-blocking dual-queue (copy <-> compute) event sync (64 rounds)\n";
}

void test_stepgraph_async_and_120_cycles(q4_dev_ops &ops) {
    const q4_launch launch{0, q4_queue_compute};
    constexpr uint32_t V = 2048u;
    const size_t bytes = static_cast<size_t>(V) * sizeof(float);

    float *d_in  = static_cast<float *>(ops.alloc(0, bytes, q4_mem::device));
    float *d_out = static_cast<float *>(ops.alloc(0, bytes, q4_mem::device));
    int32_t *d_state_log = static_cast<int32_t *>(ops.alloc(0, 48u * 2u * sizeof(int32_t), q4_mem::device));
    std::vector<int32_t> h_state_log(48u * 2u, -1);

    std::atomic<int64_t> live_allocs{0};
    auto on_alloc = [&](uint64_t, q4_mem) { live_allocs.fetch_add(1); };
    auto on_free  = [&](q4_mem) { live_allocs.fetch_sub(1); };

    try {
        // 1. 48 back-to-back async run_void() calls (exceeding 32-slot ring!) without manual host sync,
        //    followed immediately by StepGraph::release() to prove drain-before-free safety under memcheck/racecheck.
        {
            maya::exec::StepGraph sg;
            sg.init(ops, 0, V, /*enabled=*/true, on_alloc, on_free);
            maya::exec::StepGraphKey key{};
            key.kv_cap = 128;
            key.generation = 1;

            for (uint32_t step = 0; step < 48u; ++step) {
                const uint32_t tok = 100u + step;
                const uint32_t pos = 1000u + step * 3u;
                // Copy the device-side (d_tok, d_pos) snapshot into d_state_log[step] on the compute stream.
                // Vary key on step 0 vs uncaptured capture-safe copy so every step's state is recorded verbatim.
                sg.run_void(launch, tok, pos, key, /*can_capture=*/false,
                            [&](const int32_t *d_tok, const int32_t *, bool) {
                                ops.copy(launch, d_state_log + static_cast<size_t>(step) * 2u,
                                         d_tok, 2u * sizeof(int32_t));
                            });
            }
            // Now test captured run_void() replay + immediate release() without manual sync.
            auto emit_scale = [&](const int32_t *, const int32_t *, bool) {
                q4a_elem e{};
                e.op    = q4_elem_scale;
                e.a     = d_in;
                e.lda   = static_cast<int32_t>(V);
                e.y     = d_out;
                e.ldy   = static_cast<int32_t>(V);
                e.rows  = 1;
                e.n     = static_cast<int32_t>(V);
                e.alpha = 1.0f;
                ops.elem(launch, e);
            };
            for (uint32_t r = 0; r < 16u; ++r) {
                sg.run_void(launch, r, r, key, /*can_capture=*/true, emit_scale);
            }
            // Intentionally do NOT call ops.sync(launch) here: StepGraph destructor / release() MUST drain!
        }
        require(live_allocs.load() == 0, "async run_void StepGraph leaked allocations");

        ops.copy(launch, h_state_log.data(), d_state_log, h_state_log.size() * sizeof(int32_t));
        ops.sync(launch);
        for (uint32_t step = 0; step < 48u; ++step) {
            const int32_t got_tok = h_state_log[static_cast<size_t>(step) * 2u];
            const int32_t got_pos = h_state_log[static_cast<size_t>(step) * 2u + 1u];
            require(got_tok == static_cast<int32_t>(100u + step) &&
                        got_pos == static_cast<int32_t>(1000u + step * 3u),
                    "async run_void h_step_state ring-buffer race detected at step " + std::to_string(step));
        }

        // 2. 120 dynamic KV grow / rewind / capture-abort / destroy cycles.
        std::vector<float> h_log(V, -1.0f);
        for (int cyc = 0; cyc < 120; ++cyc) {
            maya::exec::StepGraph sg;
            sg.init(ops, 0, V, /*enabled=*/true, on_alloc, on_free);
            maya::kv::GpuStore kv;
            kv.configure(MAYA_KV_F16, 64u, 128u);

            maya::exec::StepGraphKey key{};
            key.kv_cap = kv.capacity();
            key.generation = static_cast<uint64_t>(cyc + 1);

            auto emit_work = [&](const int32_t *, const int32_t *, bool with_argmax) {
                q4a_elem e{};
                e.op    = q4_elem_scale;
                e.a     = d_in;
                e.lda   = static_cast<int32_t>(V);
                e.y     = d_out;
                e.ldy   = static_cast<int32_t>(V);
                e.rows  = 1;
                e.n     = static_cast<int32_t>(V);
                e.alpha = 1.0f;
                ops.elem(launch, e);
                if (with_argmax) {
                    require(sg.emit_argmax(launch, d_out), "emit_argmax required on CUDA");
                }
            };

            const uint32_t winner = static_cast<uint32_t>((cyc * 37 + 13) % static_cast<int>(V));
            std::fill(h_log.begin(), h_log.end(), -1.0f);
            h_log[winner] = 4.5f;
            ops.copy(launch, d_in, h_log.data(), bytes);

            // Dynamic KV grow on every cycle + capture + replay.
            const uint32_t grow_pos = (cyc % 3 == 0) ? 160u : 64u;
            if (kv.ensure_capacity(ops, 0, launch, grow_pos, 0u)) {
                key.kv_cap = kv.capacity();
            }
            require(sg.run_argmax(launch, 1, 0, key, /*can_capture=*/true, emit_work) == winner,
                    "cycle initial capture argmax mismatch");
            require(sg.run_argmax(launch, 2, 1, key, /*can_capture=*/true, emit_work) == winner,
                    "cycle replay argmax mismatch");

            // Every 10th cycle: simulate capture abort mid-capture, then rewind + recover cleanly.
            if (cyc % 10 == 0) {
                sg.invalidate();
                bool caught = false;
                try {
                    (void)sg.run_argmax(launch, 3, 2, key, /*can_capture=*/true,
                                        [&](const int32_t *, const int32_t *, bool) {
                                            throw std::runtime_error("abort");
                                        });
                } catch (const std::runtime_error &) {
                    caught = true;
                }
                require(caught && !sg.has_argmax_graph(), "capture abort did not unwind cleanly");
                ++key.generation;  // rewind generation bump
                require(sg.run_argmax(launch, 4, 0, key, /*can_capture=*/true, emit_work) == winner,
                        "post-abort recovery failed");
            }

            // Every 5th cycle: exercise async run_void followed immediately by destruction.
            if (cyc % 5 == 0) {
                sg.run_void(launch, 5, 1, key, /*can_capture=*/true, emit_work);
            }
            kv.release(ops, 0);
        }
        require(live_allocs.load() == 0, "120-cycle StepGraph leaked allocations");
    } catch (...) {
        ops.release(0, d_state_log, q4_mem::device);
        ops.release(0, d_out, q4_mem::device);
        ops.release(0, d_in, q4_mem::device);
        throw;
    }
    ops.release(0, d_state_log, q4_mem::device);
    ops.release(0, d_out, q4_mem::device);
    ops.release(0, d_in, q4_mem::device);
    std::cout << "  PASS  StepGraph async run_void ring-buffer + 120 KV grow/rewind/abort/destroy cycles (leaks=0)\n";
}

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices    = {dev_idx};
    opt.repeatable = false;
    auto ops = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    std::cout << "--- H13 StepGraph & Stream Audit on device " << dev_idx << " (" << info.name << ") ---\n";
    const q4_launch launch{0, q4_queue_compute};
    test_nostall_allocator(*ops, launch);
    test_dual_nonblocking_queues(*ops);
    test_stepgraph_async_and_120_cycles(*ops);
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "SKIP q4_test_h13_stepgraph_audit: no GPU backend\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "SKIP q4_test_h13_stepgraph_audit: 0 GPUs visible\n";
            return 77;
        }
        const size_t n_cards = std::min<size_t>(devs.size(), 2u);
        for (size_t di = 0; di < n_cards; ++di) {
            run_on_device(gpu_ops, static_cast<int>(di));
        }
        std::cout << "=== H13 Result: ALL PASS ===\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
