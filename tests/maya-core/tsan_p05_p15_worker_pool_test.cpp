// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Host ThreadSanitizer regression test for:
//   - P0.5: maya::exec::TpWorkerPool immutable per-slot dispatch (widths 9/4/9,
//           delayed worker paused after waking on generation G, throwing worker,
//           exact 1 execution per active (rank, generation)).
//   - P1.5: maya::exec::MultiGpuAllReduce rank-local accounting buckets aggregated
//           after worker join (zero concurrent stats_ races, exact logical vs rank
//           collective/submission/capture/replay counts).

#include "q4_dev.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/exec/tp_worker_pool.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char *msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    } else {
        std::printf("PASS: %s\n", msg);
        ++g_pass;
    }
}

class FakeTpDevOps final : public q4_dev_ops {
public:
    explicit FakeTpDevOps(int ndev) : ndev_(ndev) {}
    int n_devices() const override { return ndev_; }
    q4_dev_info info(int dev) const override {
        q4_dev_info i{};
        i.index = dev;
        i.name = "fake-tsan-dev";
        i.mem_total = 16ull << 30;
        i.mem_free = 16ull << 30;
        i.max_alloc = 8ull << 30;
        return i;
    }
    void *alloc(int, size_t bytes, q4_mem) override { return std::calloc(1, bytes ? bytes : 1); }
    void release(int, void *p, q4_mem) override { std::free(p); }
    void copy(const q4_launch &, void *dst, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }
    int  event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 1; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    void mm(const q4_launch &, const q4a_mm &) override {}
    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void norm(const q4_launch &, const q4a_norm &) override {}
    void rope(const q4_launch &, const q4a_rope &) override {}
    void elem(const q4_launch &, const q4a_elem &) override {}
    void steer(const q4_launch &, const q4a_steer &) override {}
    void hc_up_mix(const q4_launch &, const q4a_hc &) override {}
    void hc_combine(const q4_launch &, const q4a_hc &) override {}
    void router(const q4_launch &, const q4a_router &) override {}
    void moe_count(const q4_launch &, const q4a_moe &) override {}
    void moe_scan(const q4_launch &, const q4a_moe &) override {}
    void moe_fill(const q4_launch &, const q4a_moe &) override {}
    void moe_up(const q4_launch &, const q4a_moe &) override {}
    void moe_down(const q4_launch &, const q4a_moe &) override {}
    void attn_prep(const q4_launch &, const q4a_attn_prep &) override {}
    void qsa_pool(const q4_launch &, const q4a_qsa &) override {}
    void qsa_score(const q4_launch &, const q4a_qsa &) override {}
    void qsa_topk(const q4_launch &, const q4a_qsa &) override {}
    void attn(const q4_launch &, const q4a_attn &) override {}
    void attn_merge(const q4_launch &, const q4a_attn &) override {}
    void gdn_conv(const q4_launch &, const q4a_gdn &) override {}
    void gdn_prep(const q4_launch &, const q4a_gdn &) override {}
    void gdn_scan(const q4_launch &, const q4a_gdn &) override {}
    void gdn_wy(const q4_launch &, const q4a_gdn &) override {}
    void gdn_out(const q4_launch &, const q4a_gdn &) override {}
    void ple_gate(const q4_launch &, const q4a_ple &) override {}
    void ple_conv(const q4_launch &, const q4a_ple &) override {}
    void embed(const q4_launch &, const q4a_head &) override {}
    void mtp_in(const q4_launch &, const q4a_head &) override {}
    void draft_pick(const q4_launch &, const q4a_head &) override {}
    void decode_rows(const q4_launch &, const q4a_mm &) override {}
    void selftest(const q4_launch &, const q4a_selftest &) override {}

    bool tp_comm_create(const int32_t *, size_t n_devs, size_t max_floats, uint8_t, bool,
                        int32_t *comm_id_out, uint8_t *effective_mode_out, bool *full_p2p_out) override {
        comm_ranks_ = n_devs;
        comm_max_floats_ = max_floats;
        if (comm_id_out) *comm_id_out = 1;
        if (effective_mode_out) *effective_mode_out = 1;
        if (full_p2p_out) *full_p2p_out = true;
        return true;
    }
    void tp_comm_destroy(int32_t) override {}
    bool tp_comm_graph_barrier_info(int32_t, size_t *max_floats_out) override {
        if (max_floats_out) *max_floats_out = comm_max_floats_;
        return true;
    }
    void tp_comm_graph_barrier_begin_step(int32_t, uint32_t) override {}
    void tp_comm_graph_barrier_rank(int32_t, int32_t, const float *, float *, size_t, uint32_t,
                                    const float *) override {
        // Pure device-side enqueue simulation (called concurrently from all rank threads).
        enqueues_.fetch_add(1u, std::memory_order_relaxed);
    }
    void tp_comm_flush_rank_accounting(int32_t, bool, uint32_t, uint64_t) override {
        flushes_.fetch_add(1u, std::memory_order_relaxed);
    }
    bool tp_comm_check_barrier_fault(int32_t, uint32_t *, uint32_t *, uint32_t *, uint32_t *) override {
        return false;
    }

    std::atomic<uint64_t> enqueues_{0};
    std::atomic<uint64_t> flushes_{0};

private:
    int ndev_ = 0;
    size_t comm_ranks_ = 0;
    size_t comm_max_floats_ = 0;
};

void test_p05_widths_and_delayed_worker() {
    maya::exec::TpWorkerPool pool;

    // 1. Alternating widths 9 -> 4 -> 9 -> 1 -> 9 -> 4 across 300 iterations
    bool exact_counts = true;
    const size_t pattern[] = {9u, 4u, 9u, 1u, 9u, 4u, 2u, 9u};
    for (int iter = 0; iter < 300; ++iter) {
        const size_t W = pattern[iter % 8];
        std::vector<std::atomic<int>> hits(9);
        for (auto &h : hits) h.store(0, std::memory_order_relaxed);
        pool.run(W, [&](size_t idx) {
            if (idx < 9u) hits[idx].fetch_add(1, std::memory_order_relaxed);
        });
        for (size_t i = 0; i < 9u; ++i) {
            const int expect = (i < W) ? 1 : 0;
            if (hits[i].load(std::memory_order_relaxed) != expect) {
                exact_counts = false;
            }
        }
    }
    check(exact_counts, "P0.5 TpWorkerPool widths 9/4/9/1/2 exact 1x execution per active rank");

    // 2. Delayed worker paused inside worker_loop before job execution while other workers complete,
    //    followed immediately by width-4 and width-9 transitions.
    std::mutex hook_mu;
    std::condition_variable hook_cv;
    bool worker6_entered = false;
    bool release_worker6 = false;
    std::atomic<int> w6_runs{0};

    pool.set_test_pause_hook([&](size_t rank_idx, uint64_t) {
        if (rank_idx == 6u) {
            std::unique_lock<std::mutex> lk(hook_mu);
            worker6_entered = true;
            hook_cv.notify_all();
            hook_cv.wait(lk, [&]() { return release_worker6; });
        }
    });

    std::atomic<bool> run1_done{false};
    std::vector<std::atomic<int>> run1_hits(9);
    for (auto &h : run1_hits) h.store(0, std::memory_order_relaxed);

    std::thread driver([&]() {
        pool.run(9u, [&](size_t idx) {
            run1_hits[idx].fetch_add(1, std::memory_order_relaxed);
            if (idx == 6u) w6_runs.fetch_add(1, std::memory_order_relaxed);
        });
        run1_done.store(true, std::memory_order_release);
    });

    {
        std::unique_lock<std::mutex> lk(hook_mu);
        hook_cv.wait(lk, [&]() { return worker6_entered; });
    }
    // Sleep briefly to ensure workers 1..5, 7..8 have finished and driver is waiting cleanly on worker 6.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const bool still_waiting = !run1_done.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lk(hook_mu);
        release_worker6 = true;
    }
    hook_cv.notify_all();
    driver.join();
    pool.set_test_pause_hook(nullptr);

    bool delayed_ok = still_waiting && run1_done.load(std::memory_order_acquire) && (w6_runs.load() == 1);
    for (size_t i = 0; i < 9u; ++i) {
        if (run1_hits[i].load() != 1) delayed_ok = false;
    }
    // Immediately run width 4 then width 9 after delayed worker resumes.
    std::vector<std::atomic<int>> run2_hits(9), run3_hits(9);
    for (size_t i = 0; i < 9u; ++i) {
        run2_hits[i].store(0, std::memory_order_relaxed);
        run3_hits[i].store(0, std::memory_order_relaxed);
    }
    pool.run(4u, [&](size_t idx) { run2_hits[idx].fetch_add(1, std::memory_order_relaxed); });
    pool.run(9u, [&](size_t idx) { run3_hits[idx].fetch_add(1, std::memory_order_relaxed); });
    for (size_t i = 0; i < 9u; ++i) {
        if (run2_hits[i].load() != (i < 4u ? 1 : 0)) delayed_ok = false;
        if (run3_hits[i].load() != 1) delayed_ok = false;
    }
    check(delayed_ok, "P0.5 delayed worker 6 paused + 9->4->9 transition completes with 0 races");

    // 3. Throwing worker test (rank 3 throws, last rank throws, caller rank 0 throws; pool remains healthy).
    bool caught = false;
    try {
        pool.run(9u, [&](size_t idx) {
            if (idx == 3u) throw std::runtime_error("injected rank 3 error");
        });
    } catch (const std::runtime_error &e) {
        caught = (std::string(e.what()).find("injected rank 3 error") != std::string::npos);
    }
    bool caught_last = false;
    try {
        pool.run(9u, [&](size_t idx) {
            if (idx == 8u) throw std::runtime_error("injected last rank error");
        });
    } catch (const std::runtime_error &e) {
        caught_last = (std::string(e.what()).find("injected last rank error") != std::string::npos);
    }
    bool caught_caller = false;
    try {
        pool.run(9u, [&](size_t idx) {
            if (idx == 0u) throw std::runtime_error("injected caller rank 0 error");
        });
    } catch (const std::runtime_error &e) {
        caught_caller = (std::string(e.what()).find("injected caller rank 0 error") != std::string::npos);
    }
    std::atomic<int> after_sum{0};
    pool.run(4u, [&](size_t idx) { after_sum.fetch_add(static_cast<int>(idx + 1u), std::memory_order_relaxed); });
    pool.run(9u, [&](size_t idx) { after_sum.fetch_add(static_cast<int>(idx + 1u), std::memory_order_relaxed); });
    // sum(1..4)=10, sum(1..9)=45 -> 55
    check(caught && caught_last && caught_caller && after_sum.load() == 55,
          "P0.5 throwing worker/last/caller propagates exception and pool stays reusable");

    // 4. W1 / B3 / A01: Deterministic coordinated pre-sleep lost-wakeup latch (spin_iters=0).
    //    Worker 1 blocks RIGHT BEFORE acquiring mu_ for cv_.wait while the driver thread publishes
    //    req_gen and fires cv_.notify_all() into the void; once released, worker 1 must see req_gen
    //    under mu_ and never sleep/deadlock.
    {
        maya::exec::TpWorkerPool race_pool;
        race_pool.set_test_spin_iters(0);
        // Warm up workers so worker 1 exists and enters sleep path cleanly.
        race_pool.run(4u, [](size_t) {});

        bool coord_ok = true;
        for (int round = 0; round < 40; ++round) {
            std::mutex              lmu;
            std::condition_variable lcv;
            bool                    w1_at_pre_sleep = false;
            bool                    release_w1      = false;
            std::atomic<bool>       arm_latch{true};

            race_pool.set_test_pre_sleep_hook([&](size_t rank, uint64_t) {
                if (rank == 1u && arm_latch.exchange(false, std::memory_order_acq_rel)) {
                    std::unique_lock<std::mutex> lk(lmu);
                    w1_at_pre_sleep = true;
                    lcv.notify_all();
                    lcv.wait(lk, [&]() { return release_w1; });
                }
            });

            // Trigger worker 1 to finish a quick job and hit pre-sleep before the next generation.
            {
                std::unique_lock<std::mutex> lk(lmu);
                lcv.wait_for(lk, std::chrono::milliseconds(500), [&]() { return w1_at_pre_sleep; });
            }
            if (!w1_at_pre_sleep) {
                // Force one dispatch so worker 1 transitions through pre_sleep_hook.
                arm_latch.store(true, std::memory_order_release);
                race_pool.run(2u, [](size_t) {});
                std::unique_lock<std::mutex> lk(lmu);
                lcv.wait_for(lk, std::chrono::milliseconds(500), [&]() { return w1_at_pre_sleep; });
            }
            if (!w1_at_pre_sleep) {
                coord_ok = false;
                break;
            }

            std::vector<std::atomic<int>> hits(4);
            for (auto & h : hits) h.store(0, std::memory_order_relaxed);
            std::atomic<bool> rank0_ran{false};
            std::thread driver([&]() {
                race_pool.run(4u, [&](size_t idx) {
                    hits[idx].fetch_add(1, std::memory_order_relaxed);
                    if (idx == 0u) rank0_ran.store(true, std::memory_order_release);
                });
            });

            // Wait until driver has published req_gen + called cv_.notify_all() + run rank 0,
            // ALL while worker 1 is still parked before acquiring mu_!
            for (int spins = 0; spins < 1000 && !rank0_ran.load(std::memory_order_acquire); ++spins) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            {
                std::lock_guard<std::mutex> lk(lmu);
                release_w1 = true;
            }
            lcv.notify_all();
            driver.join();
            race_pool.set_test_pre_sleep_hook(nullptr);

            for (size_t i = 0; i < 4u; ++i) {
                if (hits[i].load(std::memory_order_relaxed) != 1) coord_ok = false;
            }
        }
        check(coord_ok, "W1/A01 TpWorkerPool coordinated pre-sleep lost-wakeup latch (40 rounds) has 0 deadlocks/races");

        // Also stress alternating widths with yield hook.
        race_pool.set_test_pre_sleep_hook([](size_t rank, uint64_t) {
            if ((rank & 1u) != 0u) {
                std::this_thread::yield();
            }
        });
        const size_t widths[] = { 1u, 2u, 4u, 8u, 2u, 1u, 9u, 4u };
        bool race_ok = true;
        for (int iter = 0; iter < 400; ++iter) {
            const size_t W = widths[iter % 8];
            std::vector<std::atomic<int>> hits(9);
            for (auto & h : hits) h.store(0, std::memory_order_relaxed);
            race_pool.run(W, [&](size_t idx) { hits[idx].fetch_add(1, std::memory_order_relaxed); });
            for (size_t i = 0; i < 9u; ++i) {
                if (hits[i].load(std::memory_order_relaxed) != (i < W ? 1 : 0)) race_ok = false;
            }
        }
        race_pool.set_test_pre_sleep_hook(nullptr);
        check(race_ok, "W1/B3 TpWorkerPool pre-sleep lost-wakeup stress (400 iters, spin=0) has 0 deadlocks/races");
    }

    // 4b. A01: Strict watchdog env parsing never coerces malformed strings to 0.
    {
        const bool parse_ok =
            maya::exec::tp_pool_parse_watchdog_ms("abc", 30000u) == 30000u &&
            maya::exec::tp_pool_parse_watchdog_ms("-1", 30000u) == 30000u &&
            maya::exec::tp_pool_parse_watchdog_ms("+10", 30000u) == 30000u &&
            maya::exec::tp_pool_parse_watchdog_ms("5ms", 30000u) == 30000u &&
            maya::exec::tp_pool_parse_watchdog_ms(" 10", 30000u) == 30000u &&
            maya::exec::tp_pool_parse_watchdog_ms("999999999999999999999999", 30000u) == 30000u &&
            maya::exec::tp_pool_parse_watchdog_ms("", 30000u) == 30000u &&
            maya::exec::tp_pool_parse_watchdog_ms(nullptr, 30000u) == 30000u &&
            maya::exec::tp_pool_parse_watchdog_ms("0", 30000u) == 0u &&
            maya::exec::tp_pool_parse_watchdog_ms("250", 30000u) == 250u;
        check(parse_ok, "A01 TpWorkerPool rejects malformed watchdog env strings without coercing to 0");
    }

    // 5. W1 / B3: Thread creation failure rollback preserves worker_count == slot_count and recovers cleanly.
    {
        maya::exec::TpWorkerPool rb_pool;
        rb_pool.set_test_fail_spawn_at(3);
        bool spawn_caught = false;
        try {
            rb_pool.run(9u, [](size_t) {});
        } catch (const std::runtime_error &) {
            spawn_caught = true;
        }
        const bool balanced_after_fail = (rb_pool.worker_count() == 3u && rb_pool.slot_count() == 3u);
        std::atomic<int> sum_small{0};
        rb_pool.run(4u, [&](size_t idx) { sum_small.fetch_add(static_cast<int>(idx + 1u), std::memory_order_relaxed); });
        std::atomic<int> sum_full{0};
        rb_pool.run(9u, [&](size_t idx) { sum_full.fetch_add(static_cast<int>(idx + 1u), std::memory_order_relaxed); });
        const bool balanced_after_full = (rb_pool.worker_count() == 8u && rb_pool.slot_count() == 8u);
        check(spawn_caught && balanced_after_fail && sum_small.load() == 10 && sum_full.load() == 45 &&
                  balanced_after_full,
              "W1/B3 TpWorkerPool thread creation rollback leaves slots balanced and recovers at small and full widths");
    }

    // 6a. W1 / A01: Borrowed run() timeout cancels unstarted worker BEFORE caller stack unwind,
    //     poisons pool, and rejects BOTH n_tasks==1 inline shortcut AND multi-task dispatch.
    {
        std::mutex              wmu;
        std::condition_variable wcv;
        bool                    worker4_entered = false;
        bool                    release_worker4 = false;

        maya::exec::TpWorkerPool wd_pool;
        wd_pool.set_watchdog_ms(25u);
        wd_pool.set_test_pause_hook([&](size_t rank_idx, uint64_t) {
            if (rank_idx == 4u) {
                std::unique_lock<std::mutex> lk(wmu);
                worker4_entered = true;
                wcv.notify_all();
                wcv.wait(lk, [&]() { return release_worker4; });
            }
        });

        bool             timed_out = false;
        std::atomic<int> live_late_hits{0};  // N10: kept alive THROUGH shutdown() to catch any late write after release!
        int              late_hits_copy = 0;
        {
            // Deliberately stack-local state that goes out of scope BEFORE worker 4 is released!
            std::atomic<int> stack_local_hits{0};
            try {
                wd_pool.run(8u, [&](size_t idx) {
                    if (idx == 4u) {
                        live_late_hits.fetch_add(1, std::memory_order_relaxed);
                        stack_local_hits.fetch_add(1, std::memory_order_relaxed);
                    }
                });
            } catch (const std::runtime_error &) {
                timed_out = true;
            }
            late_hits_copy = stack_local_hits.load(std::memory_order_relaxed);
        }
        const bool poisoned = wd_pool.is_poisoned();
        bool refused_inline = false;
        try {
            wd_pool.run(1u, [](size_t) {});
        } catch (const std::runtime_error &) {
            refused_inline = true;
        }
        bool refused_multi = false;
        try {
            wd_pool.run(4u, [](size_t) {});
        } catch (const std::runtime_error &) {
            refused_multi = true;
        }
        {
            std::lock_guard<std::mutex> lk(wmu);
            release_worker4 = true;
        }
        wcv.notify_all();
        wd_pool.shutdown();
        const int live_late_after_shutdown = live_late_hits.load(std::memory_order_acquire);
        check(worker4_entered && timed_out && poisoned && refused_inline && refused_multi && late_hits_copy == 0 &&
                  live_late_after_shutdown == 0 && !wd_pool.is_poisoned(),
              "A01/N10 borrowed run() cancels unstarted worker before stack unwind (live counter 0 after shutdown)");
    }

    // 6b. A01: Borrowed run() with worker ALREADY inside fn joins that worker before caller stack unwind (0 UAF).
    {
        maya::exec::TpWorkerPool wd_pool;
        wd_pool.set_watchdog_ms(20u);
        bool timed_out = false;
        int  observed_stack_writes = 0;
        {
            std::atomic<int> stack_local{0};
            try {
                wd_pool.run(4u, [&](size_t idx) {
                    if (idx == 2u) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(45));
                        stack_local.fetch_add(7, std::memory_order_relaxed);
                    }
                });
            } catch (const std::runtime_error &) {
                timed_out = true;
            }
            // Must already be joined before stack_local goes out of scope!
            observed_stack_writes = stack_local.load(std::memory_order_relaxed);
        }
        const bool poisoned = wd_pool.is_poisoned();
        wd_pool.shutdown();
        check(timed_out && poisoned && observed_stack_writes == 7,
              "A01 borrowed run() joins in-flight worker before stack unwind (0 UAF under TSan)");
    }

    // 6c. A01: run_owned() returns on timeout while paused worker still executes safely AFTER caller scope ends.
    {
        struct OwnedState {
            std::atomic<int> late_hits{0};
        };
        std::mutex              wmu;
        std::condition_variable wcv;
        bool                    worker3_entered = false;
        bool                    release_worker3 = false;

        maya::exec::TpWorkerPool wd_pool;
        wd_pool.set_watchdog_ms(25u);
        wd_pool.set_test_pause_hook([&](size_t rank_idx, uint64_t) {
            if (rank_idx == 3u) {
                std::unique_lock<std::mutex> lk(wmu);
                worker3_entered = true;
                wcv.notify_all();
                wcv.wait(lk, [&]() { return release_worker3; });
            }
        });

        auto state = std::make_shared<OwnedState>();
        bool timed_out = false;
        {
            // Caller scope with local reference ends right after run_owned throws;
            // state is heap-owned by shared_ptr captured inside the Job.
            int caller_scope_marker = 42;
            (void) caller_scope_marker;
            try {
                wd_pool.run_owned(6u, state, [](size_t idx, OwnedState & st) {
                    if (idx == 3u) st.late_hits.fetch_add(1, std::memory_order_relaxed);
                });
            } catch (const std::runtime_error &) {
                timed_out = true;
            }
        }
        const bool poisoned = wd_pool.is_poisoned();
        {
            std::lock_guard<std::mutex> lk(wmu);
            release_worker3 = true;
        }
        wcv.notify_all();
        wd_pool.shutdown();
        check(worker3_entered && timed_out && poisoned && state->late_hits.load() == 1 && !wd_pool.is_poisoned(),
              "A01 run_owned() safely executes delayed worker on shared_ptr state after caller scope ends (0 UAF)");
    }

    // 6d. A01/N10: run_owned() rejects null shared_ptr BEFORE dereference (both n_tasks==1 and multi-task)
    //     and keeps the pool unpoisoned.
    {
        struct DummyState {
            int v = 0;
        };
        maya::exec::TpWorkerPool null_pool;
        std::shared_ptr<DummyState> null_st;
        bool threw_inline = false;
        bool threw_multi  = false;
        try {
            null_pool.run_owned(1u, null_st, [](size_t, DummyState & st) { st.v = 1; });
        } catch (const std::invalid_argument &) {
            threw_inline = true;
        }
        try {
            null_pool.run_owned(4u, null_st, [](size_t, DummyState & st) { st.v = 2; });
        } catch (const std::invalid_argument &) {
            threw_multi = true;
        }
        auto good_st = std::make_shared<DummyState>();
        null_pool.run_owned(4u, good_st, [](size_t rank, DummyState & st) {
            if (rank == 0u) st.v = 77;
        });
        check(threw_inline && threw_multi && !null_pool.is_poisoned() && good_st->v == 77,
              "A01/N10 run_owned() rejects null shared_ptr without dereference and leaves pool healthy");
    }

    // 6e. A01/N10: run_owned() keeps shared_ptr state alive via weak_ptr + destruction signal even after caller
    //     drops its own shared_ptr immediately on watchdog timeout; state destroys cleanly on shutdown().
    {
        struct TrackedState {
            std::atomic<bool> * destroyed_flag = nullptr;
            std::atomic<int>    late_runs{0};
            explicit TrackedState(std::atomic<bool> * f) : destroyed_flag(f) {}
            ~TrackedState() {
                if (destroyed_flag != nullptr) {
                    destroyed_flag->store(true, std::memory_order_release);
                }
            }
        };
        std::mutex              wmu;
        std::condition_variable wcv;
        bool                    w2_entered = false;
        bool                    release_w2 = false;
        std::atomic<bool>       destroyed{false};

        maya::exec::TpWorkerPool life_pool;
        life_pool.set_watchdog_ms(20u);
        life_pool.set_test_pause_hook([&](size_t rank, uint64_t) {
            if (rank == 2u) {
                std::unique_lock<std::mutex> lk(wmu);
                w2_entered = true;
                wcv.notify_all();
                wcv.wait(lk, [&]() { return release_w2; });
            }
        });

        std::weak_ptr<TrackedState> weak_st;
        bool timed_out = false;
        {
            auto st = std::make_shared<TrackedState>(&destroyed);
            weak_st = st;
            try {
                life_pool.run_owned(4u, std::move(st), [](size_t rank, TrackedState & s) {
                    if (rank == 2u) s.late_runs.fetch_add(1, std::memory_order_relaxed);
                });
            } catch (const std::runtime_error &) {
                timed_out = true;
            }
            // Caller's shared_ptr has been moved-from and destroyed here.
        }
        const bool alive_while_parked = !weak_st.expired() && !destroyed.load(std::memory_order_acquire);
        int observed_runs = 0;
        {
            std::lock_guard<std::mutex> lk(wmu);
            release_w2 = true;
        }
        wcv.notify_all();
        if (auto sp = weak_st.lock()) {
            for (int i = 0; i < 400 && sp->late_runs.load(std::memory_order_relaxed) == 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            observed_runs = sp->late_runs.load(std::memory_order_relaxed);
        }
        life_pool.shutdown();
        const bool destroyed_after_shutdown = weak_st.expired() && destroyed.load(std::memory_order_acquire);
        check(w2_entered && timed_out && alive_while_parked && observed_runs == 1 && destroyed_after_shutdown,
              "A01/N10 run_owned() keeps shared_ptr alive across caller drop (weak_ptr + dtor verified)");
    }

    // 6f. A01/N10: Independent supervisor fires EscalationPolicy::InvokeHookAndWait WHILE callbacks are
    //     blocked past deadline on a latch (inline n_tasks==1, caller rank 0 in n_tasks==4, AND borrowed
    //     running worker rank 1). Supervisor hook reads watchdog_ms() WITHOUT deadlocking on run_mu_ and
    //     signals an external observer thread BEFORE releasing each latch (0 UAF, 0 deadlock under TSan).
    {
        auto run_latch_case = [](size_t n_tasks, size_t block_rank, bool verify_stack_write) -> bool {
            maya::exec::TpWorkerPool pool;
            pool.set_watchdog_ms(15u);
            std::mutex              lmu;
            std::condition_variable lcv;
            bool                    hook_fired      = false;
            bool                    release_cb      = false;
            bool                    poison_in_hook  = false;
            uint64_t                wd_read_in_hook = 0u;
            size_t                  wc_read_in_hook = 999u;
            size_t                  sc_read_in_hook = 999u;
            size_t                  esc_rank_seen   = 99u;

            pool.set_escalation_policy(
                maya::exec::TpWorkerPool::EscalationPolicy::InvokeHookAndWait, 5u,
                [&](size_t r, uint64_t, uint64_t) {
                    // A01: Reading watchdog_ms(), worker_count(), and slot_count() inside escalation hook
                    // MUST NEVER deadlock on run_mu_!
                    wd_read_in_hook = pool.watchdog_ms();
                    wc_read_in_hook = pool.worker_count();
                    sc_read_in_hook = pool.slot_count();
                    poison_in_hook  = pool.is_poisoned();
                    esc_rank_seen   = r;
                    {
                        std::lock_guard<std::mutex> lk(lmu);
                        hook_fired = true;
                    }
                    lcv.notify_all();
                });

            std::atomic<bool> observer_saw_escalation{false};
            std::thread observer([&]() {
                std::unique_lock<std::mutex> lk(lmu);
                const bool ok = lcv.wait_for(lk, std::chrono::milliseconds(2000), [&]() { return hook_fired; });
                observer_saw_escalation.store(ok, std::memory_order_release);
                release_cb = true;
                lcv.notify_all();
            });

            bool threw     = false;
            int  stack_val = 0;
            {
                std::atomic<int> stack_local{0};
                try {
                    pool.run(n_tasks, [&](size_t rank) {
                        if (rank == block_rank) {
                            std::unique_lock<std::mutex> lk(lmu);
                            lcv.wait(lk, [&]() { return release_cb; });
                            stack_local.fetch_add(13, std::memory_order_relaxed);
                        }
                    });
                } catch (const std::runtime_error &) {
                    threw = true;
                }
                stack_val = stack_local.load(std::memory_order_relaxed);
            }
            observer.join();
            const bool poisoned_after = pool.is_poisoned();
            const uint64_t esc_cnt    = pool.escalation_count();
            const size_t exp_workers  = (n_tasks > 1u) ? (n_tasks - 1u) : 0u;
            pool.shutdown();
            return threw && observer_saw_escalation.load() && poison_in_hook && wd_read_in_hook == 15u &&
                   wc_read_in_hook == exp_workers && sc_read_in_hook == exp_workers &&
                   esc_rank_seen == block_rank && poisoned_after && esc_cnt == 1u &&
                   (!verify_stack_write || stack_val == 13);
        };

        const bool inline_ok   = run_latch_case(1u, 0u, true);
        const bool rank0_ok    = run_latch_case(4u, 0u, true);
        const bool worker_ok   = run_latch_case(4u, 1u, true);
        check(inline_ok && rank0_ok && worker_ok,
              "A01/N10 independent supervisor escalates inline/rank0/worker once (esc_cnt==1) & reads worker/slot counts deadlock-free");

        // 6f2. A01: Inject supervisor spawn failure AFTER ordinary workers already exist -> ZERO workers
        //      may execute the borrowed job, pool stays healthy, and subsequent dispatch succeeds!
        {
            maya::exec::TpWorkerPool pre_pool;
            pre_pool.set_watchdog_ms(0u);  // start ordinary workers first without spawning supervisor
            std::atomic<int> warm{0};
            pre_pool.run(4u, [&](size_t r) { warm.fetch_add(static_cast<int>(r + 1u), std::memory_order_relaxed); });
            const size_t wc_before = pre_pool.worker_count();
            pre_pool.set_watchdog_ms(20u);
            pre_pool.set_test_fail_supervisor_spawn(true);
            std::atomic<int> leaked{0};
            bool             spawn_threw = false;
            try {
                pre_pool.run(4u, [&](size_t) { leaked.fetch_add(1, std::memory_order_relaxed); });
            } catch (const std::runtime_error &) {
                spawn_threw = true;
            }
            std::atomic<int> after{0};
            pre_pool.run(4u, [&](size_t r) { after.fetch_add(static_cast<int>(r + 1u), std::memory_order_relaxed); });
            pre_pool.shutdown();
            check(warm.load() == 10 && wc_before == 3u && spawn_threw && leaked.load() == 0 && after.load() == 10,
                  "A01 supervisor spawn failure after worker startup publishes 0 jobs and rolls back cleanly");
        }

        // 6f3. A01: Escalation hook with throwing-copy functor wrapped in std::function MUST NEVER be copied
        //      inside noexcept escalation (published immutably via shared_ptr at configuration time!).
        {
            struct ThrowingCopyHook {
                std::shared_ptr<std::atomic<int>>  copies;
                std::shared_ptr<std::atomic<bool>> allow_copy;
                std::shared_ptr<std::mutex>        mu;
                std::shared_ptr<std::condition_variable> cv;
                std::shared_ptr<bool>              fired;
                ThrowingCopyHook(std::shared_ptr<std::atomic<int>> c, std::shared_ptr<std::atomic<bool>> ac,
                                 std::shared_ptr<std::mutex> m, std::shared_ptr<std::condition_variable> v,
                                 std::shared_ptr<bool> f)
                    : copies(std::move(c)), allow_copy(std::move(ac)), mu(std::move(m)), cv(std::move(v)),
                      fired(std::move(f)) {}
                ThrowingCopyHook(const ThrowingCopyHook & o)
                    : copies(o.copies), allow_copy(o.allow_copy), mu(o.mu), cv(o.cv), fired(o.fired) {
                    if (!allow_copy->load(std::memory_order_acquire)) {
                        throw std::runtime_error("A01 forbidden copy inside noexcept escalation");
                    }
                    copies->fetch_add(1, std::memory_order_relaxed);
                }
                void operator()(size_t, uint64_t, uint64_t) const {
                    {
                        std::lock_guard<std::mutex> lk(*mu);
                        *fired = true;
                    }
                    cv->notify_all();
                }
            };
            maya::exec::TpWorkerPool tc_pool;
            tc_pool.set_watchdog_ms(15u);
            auto copies     = std::make_shared<std::atomic<int>>(0);
            auto allow_copy = std::make_shared<std::atomic<bool>>(true);
            auto mu         = std::make_shared<std::mutex>();
            auto cv         = std::make_shared<std::condition_variable>();
            auto fired      = std::make_shared<bool>(false);
            bool rel        = false;
            tc_pool.set_escalation_policy(
                maya::exec::TpWorkerPool::EscalationPolicy::InvokeHookAndWait, 5u,
                ThrowingCopyHook(copies, allow_copy, mu, cv, fired));
            // Forbid any further copy of the functor BEFORE dispatch/escalation!
            allow_copy->store(false, std::memory_order_release);
            const int copies_before = copies->load(std::memory_order_acquire);
            std::thread obs([&]() {
                std::unique_lock<std::mutex> lk(*mu);
                cv->wait_for(lk, std::chrono::milliseconds(1500), [&]() { return *fired; });
                rel = true;
                cv->notify_all();
            });
            bool threw = false;
            try {
                tc_pool.run(2u, [&](size_t r) {
                    if (r == 1u) {
                        std::unique_lock<std::mutex> lk(*mu);
                        cv->wait(lk, [&]() { return rel; });
                    }
                });
            } catch (const std::runtime_error &) {
                threw = true;
            }
            obs.join();
            const int copies_after = copies->load(std::memory_order_acquire);
            const uint64_t esc_cnt = tc_pool.escalation_count();
            tc_pool.shutdown();
            check(threw && *fired && copies_after == copies_before && esc_cnt == 1u,
                  "A01 immutable escalation config invokes throwing-copy hook with 0 copies in noexcept escalation");
        }
    }

    // 6g. R37/N10: Infrastructure hook exception AFTER pool readiness fails that exact dispatch, poisons pool,
    //     and refuses subsequent reuse without acknowledging skipped work.
    {
        maya::exec::TpWorkerPool infra_pool;
        std::atomic<int> warm{0};
        infra_pool.run(4u, [&](size_t r) { warm.fetch_add(static_cast<int>(r + 1u), std::memory_order_relaxed); });
        infra_pool.set_test_pause_hook([](size_t rank, uint64_t) {
            if (rank == 2u) throw std::runtime_error("R37 worker infra exception after readiness");
        });
        bool threw = false;
        try {
            infra_pool.run(4u, [](size_t) {});
        } catch (const std::runtime_error &) {
            threw = true;
        }
        const bool poisoned = infra_pool.is_poisoned();
        bool refused = false;
        try {
            infra_pool.run(4u, [](size_t) {});
        } catch (const std::runtime_error &) {
            refused = true;
        }
        infra_pool.shutdown();
        check(warm.load() == 10 && threw && poisoned && refused,
              "R37/N10 worker infrastructure exception after readiness fails dispatch, poisons pool, refuses reuse");
    }
}

void test_p15_concurrent_rank_accounting() {
    constexpr size_t W = 4u;
    constexpr uint32_t kSteps = 100u;
    constexpr uint32_t kArPerStep = 8u;
    constexpr uint64_t kFloats = 4096u;

    FakeTpDevOps ops(static_cast<int>(W));
    std::vector<int> devs = {0, 1, 2, 3};
    maya::exec::MultiGpuAllReduce ar(ops, devs, /*root_rank=*/0, /*repeatable=*/false, kFloats);

    maya::exec::TpWorkerPool pool;
    float dummy_buf[W] = {};

    // 1. Eager / capture path: W worker threads concurrently call graph_barrier_all_reduce_rank
    for (uint32_t step = 0; step < kSteps; ++step) {
        ar.graph_barrier_begin_step(kArPerStep);
        pool.run(W, [&](size_t r) {
            for (uint32_t a = 0; a < kArPerStep; ++a) {
                ar.graph_barrier_all_reduce_rank(static_cast<int>(r), &dummy_buf[r], &dummy_buf[r], kFloats, a, nullptr,
                                                 /*in_capture=*/(step == 0u));
            }
        });
        ar.graph_barrier_commit_step_stats(/*is_replay=*/false, 0u, 0u);
    }

    // 2. Replay path: 25 replayed steps
    constexpr uint32_t kReplays = 25u;
    for (uint32_t step = 0; step < kReplays; ++step) {
        ar.graph_barrier_begin_step(kArPerStep);
        ar.graph_barrier_commit_step_stats(/*is_replay=*/true, kArPerStep, kFloats);
    }

    const auto st = ar.stats();
    const uint64_t expect_logical  = static_cast<uint64_t>((kSteps - 1u) + kReplays) * kArPerStep;
    const uint64_t expect_rank_sub = expect_logical * W;
    const uint64_t expect_captures = static_cast<uint64_t>(kArPerStep);
    const uint64_t expect_replays  = static_cast<uint64_t>(kReplays);

    std::printf("  P1.5 stats: logical=%llu calls=%llu rank_sub=%llu captures=%llu replays=%llu wire_bytes=%llu\n",
                (unsigned long long) st.logical_collectives, (unsigned long long) st.all_reduce_calls,
                (unsigned long long) st.rank_submissions, (unsigned long long) st.graph_captures,
                (unsigned long long) st.graph_replays, (unsigned long long) st.wire_bytes);

    check(st.logical_collectives == expect_logical && st.all_reduce_calls == expect_logical &&
              st.rank_submissions == expect_rank_sub && st.graph_captures == expect_captures &&
              st.graph_replays == expect_replays && st.wire_bytes > 0u,
          "P1.5 concurrent rank callbacks aggregate exact logical/rank/capture/replay stats with 0 races");
}

}  // namespace

int main() {
    std::printf("=== P0.5 + P1.5 ThreadSanitizer Worker Pool & Rank Accounting Test ===\n");
    test_p05_widths_and_delayed_worker();
    test_p15_concurrent_rank_accounting();
    std::printf("=== Result: %s (passed=%d, failed=%d, total=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_pass,
                g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
