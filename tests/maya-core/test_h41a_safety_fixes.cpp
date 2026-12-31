// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// H41a unit tests for core safety fixes:
//   1. q4_threads same-pool re-entrancy (caller, inline, worker, self-wait, exceptions, C22 serialization)
//   2. StepGraph & capture_graph_safe failure recovery (begin/emit/end/instantiate/launch, zero duplicate tokens)
//   3. MultiGpuAllReduce stream priority opt-out (MAYA_DS4_STREAM_PRIO / DS4_STREAM_PRIO precedence & repeatable)
//   4. Host CPUID / XGETBV feature probe (q4::cpu & maya::exl3)
//   5. Atomic ExpertPoolPolicy::save_profile (normal replace, unique temp names, failed rename preserving prior file)

#include "cpu/q4_cpu.h"
#include "cpu/q4_cpu_exl3.h"
#include "q4_threads.h"
#include "src/exec/ds4_v1243_policy.h"
#include "src/exec/expert_pool.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/exec/step_graph.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <new>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("test_h41a_safety_fixes FAIL: " + msg);
}

void set_env_var(const char *name, const char *val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) {
        ::setenv(name, val, 1);
    } else {
        ::unsetenv(name);
    }
#endif
}

struct ScopedEnv {
    std::string name;
    bool        had = false;
    std::string old_val;

    explicit ScopedEnv(const char *n) : name(n) {
        if (const char *v = std::getenv(n)) {
            had     = true;
            old_val = v;
        }
    }
    ~ScopedEnv() {
        if (had) {
            set_env_var(name.c_str(), old_val.c_str());
        } else {
            set_env_var(name.c_str(), nullptr);
        }
    }
};

// =============================================================================
// 1. q4_threads same-pool re-entrancy (P0-1)
// =============================================================================
void test_threads_reentrancy() {
    // 1a. Inline path re-entrancy (1-thread pool and n <= min_chunk on 4-thread pool).
    {
        q4::thread_pool pool1(1, q4::numa::mode::off);
        std::vector<int> out(16, 0);
        pool1.parallel_for(16, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                pool1.parallel_for(4, [&](int64_t ib, int64_t ie) {
                    for (int64_t j = ib; j < ie; ++j) {
                        out[static_cast<size_t>(i)] += static_cast<int>(j + 1);
                    }
                });
            }
        });
        for (int v : out) require(v == 10, "pool(1) inline re-entry sum mismatch");
    }

    {
        q4::thread_pool pool4(4, q4::numa::mode::off);
        std::vector<int> out(8, 0);
        pool4.parallel_for(
            8,
            [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    pool4.parallel_for(5, [&](int64_t ib, int64_t ie) {
                        for (int64_t j = ib; j < ie; ++j) {
                            out[static_cast<size_t>(i)] += static_cast<int>(j + 1);
                        }
                    });
                }
            },
            /*min_chunk=*/16);
        for (int v : out) require(v == 15, "pool(4) n<=min_chunk inline re-entry sum mismatch");
    }

    // 1b. Caller + worker re-entry with 3-level nesting and self-wait guard.
    {
        q4::thread_pool pool(4, q4::numa::mode::off);
        constexpr int64_t N = 256;
        std::vector<int64_t> sums(static_cast<size_t>(N), 0);
        std::mutex tids_mu;
        std::set<std::thread::id> outer_tids;
        std::atomic<bool> worker_entered{false};
        const std::thread::id main_tid = std::this_thread::get_id();

        pool.parallel_for(
            N,
            [&](int64_t b, int64_t e) {
                const bool is_caller = (std::this_thread::get_id() == main_tid);
                {
                    std::lock_guard<std::mutex> lk(tids_mu);
                    outer_tids.insert(std::this_thread::get_id());
                }
                if (!is_caller) {
                    worker_entered.store(true, std::memory_order_release);
                } else if (!worker_entered.load(std::memory_order_acquire)) {
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
                    while (!worker_entered.load(std::memory_order_acquire) &&
                           std::chrono::steady_clock::now() < deadline) {
                        std::this_thread::yield();
                    }
                }
                for (int64_t i = b; i < e; ++i) {
                    int64_t acc = 0;
                    // Nested parallel_for on both caller and worker threads.
                    pool.parallel_for(8, [&](int64_t ib, int64_t ie) {
                        for (int64_t j = ib; j < ie; ++j) {
                            // 3rd level nesting + re-entrant start_async / wait_async self-wait guard.
                            pool.start_async(3, [&](int64_t kb, int64_t ke) {
                                for (int64_t k = kb; k < ke; ++k) {
                                    acc += (j + 1) * (k + 1);
                                }
                            });
                            pool.wait_async();
                        }
                    });
                    sums[static_cast<size_t>(i)] = acc;
                }
            },
            /*min_chunk=*/1);

        // Expected per index: sum_{j=1..8} j * sum_{k=1..3} k = 36 * 6 = 216.
        for (int64_t i = 0; i < N; ++i) {
            require(sums[static_cast<size_t>(i)] == 216, "nested caller/worker re-entry result mismatch");
        }
        require(worker_entered.load(std::memory_order_acquire),
                "at least one worker thread should execute nested re-entrant outer chunks");
    }

    // 1c. Re-entrant wait_async from inside start_async worker does not self-deadlock.
    {
        q4::thread_pool pool(4, q4::numa::mode::off);
        std::atomic<int> done{0};
        pool.start_async(
            64,
            [&](int64_t b, int64_t e) {
                pool.wait_async();  // self-wait guard: must return cleanly without deadlock
                pool.parallel_for(4, [&](int64_t ib, int64_t ie) {
                    done.fetch_add(static_cast<int>((e - b) * (ie - ib)), std::memory_order_relaxed);
                });
            },
            /*min_chunk=*/1);
        pool.wait_async();
        require(done.load() == 256, "start_async re-entrant wait_async + parallel_for count mismatch");
    }

    // 1d. Exception safety: thread-local ownership restored after inline and parallel throws.
    {
        q4::thread_pool pool(4, q4::numa::mode::off);
        bool caught_inline = false;
        try {
            pool.parallel_for(
                4,
                [&](int64_t, int64_t) {
                    pool.parallel_for(4, [&](int64_t, int64_t) {
                        throw std::runtime_error("inner_inline_boom");
                    });
                },
                /*min_chunk=*/8);
        } catch (const std::runtime_error &ex) {
            caught_inline = (std::string(ex.what()) == "inner_inline_boom");
        }
        require(caught_inline, "inline nested exception must propagate");

        bool caught_worker = false;
        try {
            pool.parallel_for(
                128,
                [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        if (i == 63) {
                            pool.parallel_for(4, [&](int64_t, int64_t) {
                                throw std::runtime_error("inner_worker_boom");
                            });
                        }
                    }
                },
                /*min_chunk=*/1);
        } catch (const std::runtime_error &ex) {
            caught_worker = (std::string(ex.what()) == "inner_worker_boom");
        }
        require(caught_worker, "worker nested exception must propagate");

        // Verify thread-local state was restored: subsequent parallel_for must still dispatch to workers!
        std::mutex tids_mu;
        std::set<std::thread::id> post_tids;
        std::atomic<bool> post_worker_entered{false};
        std::atomic<int64_t> count{0};
        const std::thread::id main_tid = std::this_thread::get_id();
        pool.parallel_for(
            256,
            [&](int64_t b, int64_t e) {
                const bool is_caller = (std::this_thread::get_id() == main_tid);
                {
                    std::lock_guard<std::mutex> lk(tids_mu);
                    post_tids.insert(std::this_thread::get_id());
                }
                if (!is_caller) {
                    post_worker_entered.store(true, std::memory_order_release);
                } else if (!post_worker_entered.load(std::memory_order_acquire)) {
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
                    while (!post_worker_entered.load(std::memory_order_acquire) &&
                           std::chrono::steady_clock::now() < deadline) {
                        std::this_thread::yield();
                    }
                }
                for (int64_t i = b; i < e; ++i) {
                    count.fetch_add(1, std::memory_order_relaxed);
                }
            },
            /*min_chunk=*/1);
        require(count.load() == 256, "post-exception parallel_for count mismatch");
        require(post_worker_entered.load(std::memory_order_acquire),
                "post-exception parallel_for must still dispatch to worker threads");
    }

    // 1e. External cross-caller serialization (C22): separate callers must never overlap inside pool.
    {
        q4::thread_pool pool(4, q4::numa::mode::off);
        std::mutex state_mu;
        int running_job    = -1;
        int running_chunks = 0;
        std::atomic<int> next_job_id{0};
        std::atomic<int> overlap_detected{0};
        std::atomic<int> completed{0};
        std::vector<std::thread> callers;
        for (int t = 0; t < 4; ++t) {
            callers.emplace_back([&, t]() {
                for (int iter = 0; iter < 15; ++iter) {
                    const int my_job = next_job_id.fetch_add(1, std::memory_order_relaxed);
                    pool.parallel_for(
                        32,
                        [&](int64_t b, int64_t e) {
                            {
                                std::lock_guard<std::mutex> lk(state_mu);
                                if (running_job != -1 && running_job != my_job) {
                                    overlap_detected.fetch_add(1, std::memory_order_relaxed);
                                }
                                running_job = my_job;
                                ++running_chunks;
                            }
                            for (int64_t i = b; i < e; ++i) {
                                volatile int spin = static_cast<int>(i + t);
                                (void) spin;
                            }
                            {
                                std::lock_guard<std::mutex> lk(state_mu);
                                if (--running_chunks == 0) {
                                    running_job = -1;
                                }
                            }
                        },
                        /*min_chunk=*/1);
                    completed.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto &th : callers) th.join();
        require(completed.load() == 60, "all cross-caller submissions must complete");
        require(overlap_detected.load() == 0, "external callers overlapped inside thread_pool (C22 violation)");
    }

    std::cout << "  PASS  q4_threads_reentrancy (inline, caller, worker, self-wait, exceptions, C22 serialization)\n";
}

// =============================================================================
// 2. StepGraph & capture_graph_safe failure recovery (P0-3 / G17)
// =============================================================================
enum class FaultMode { None, FailBegin, FailEmit, FailEnd, FailInstantiate, FailLaunch };

class FaultMockDevOps final : public q4_dev_ops {
public:
    FaultMode fault = FaultMode::None;
    bool      abort_end_throws_invalidated = false;

    int n_devices() const override { return 1; }
    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index     = dev;
        di.backend   = "mock";
        di.name      = "FaultMockGPU";
        di.arch      = "mock";
        di.mem_total = 16ull << 30;
        di.mem_free  = 14ull << 30;
        di.max_alloc = 4ull << 30;
        di.graphs    = true;
        return di;
    }

    void *alloc(int, size_t bytes, q4_mem) override {
        void *p = std::calloc(1, bytes == 0 ? 1 : bytes);
        if (!p) throw std::bad_alloc();
        allocs_[p] = bytes;
        ++live_allocs;
        return p;
    }
    void release(int, void *p, q4_mem) override {
        if (!p) return;
        auto it = allocs_.find(p);
        require(it != allocs_.end(), "FaultMockDevOps: unknown pointer release");
        allocs_.erase(it);
        std::free(p);
        --live_allocs;
    }
    void copy(const q4_launch &, void *dst, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }
    int event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}

    void graph_begin(const q4_launch &) override {
        require(!in_capture_, "FaultMockDevOps: nested graph_begin");
        ++begin_calls;
        if (fault == FaultMode::FailBegin) {
            throw q4::error("q4g_ctx: StreamBeginCapture: operation not permitted");
        }
        in_capture_ = true;
    }

    int graph_end(const q4_launch &) override {
        require(in_capture_, "FaultMockDevOps: graph_end without graph_begin");
        ++end_calls;
        in_capture_ = false;
        if (abort_end_throws_invalidated) {
            abort_end_throws_invalidated = false;
            throw q4::error("q4g_ctx: StreamEndCapture: operation failed due to a previous error during capture");
        }
        if (fault == FaultMode::FailEnd) {
            throw q4::error("q4g_ctx: StreamEndCapture: stream capture invalidated");
        }
        if (fault == FaultMode::FailInstantiate) {
            throw q4::error("q4g_ctx: graph_instantiate: out of memory");
        }
        const int id = next_graph_id_++;
        live_graphs_[id] = captured_argmax_;
        return id;
    }

    void graph_launch(const q4_launch &, int graph) override {
        auto it = live_graphs_.find(graph);
        require(it != live_graphs_.end(), "FaultMockDevOps: unknown graph launch");
        ++launch_calls;
        if (fault == FaultMode::FailLaunch) {
            throw q4::error("q4g_ctx: GraphLaunch: launch failed");
        }
        if (it->second.logits && it->second.out && it->second.vocab > 0) {
            run_argmax_rows(it->second.logits, it->second.n_rows, it->second.vocab, it->second.out);
        }
        ++executed_steps;
    }

    void graph_free(int graph) override {
        auto it = live_graphs_.find(graph);
        if (it != live_graphs_.end()) {
            live_graphs_.erase(it);
            ++free_calls;
        }
    }

    bool argmax_rows(const q4_launch &, const float *logits, int32_t n_rows, int32_t n_vocab,
                     void *, int32_t *out_dev) override {
        if (!logits || !out_dev || n_rows <= 0 || n_vocab <= 0) return false;
        if (in_capture_) {
            captured_argmax_ = ArgmaxOp{logits, n_rows, n_vocab, out_dev};
        } else {
            run_argmax_rows(logits, n_rows, n_vocab, out_dev);
            ++executed_steps;
        }
        return true;
    }

    bool is_capturing() const { return in_capture_; }
    size_t live_graph_count() const { return live_graphs_.size(); }

    // Unused pure virtual stubs.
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

    int64_t live_allocs    = 0;
    int64_t begin_calls    = 0;
    int64_t end_calls      = 0;
    int64_t launch_calls   = 0;
    int64_t free_calls     = 0;
    int64_t executed_steps = 0;

private:
    struct ArgmaxOp {
        const float *logits = nullptr;
        int32_t      n_rows = 0;
        int32_t      vocab  = 0;
        int32_t     *out    = nullptr;
    };

    static void run_argmax_rows(const float *logits, int32_t n_rows, int32_t vocab, int32_t *out) {
        for (int32_t r = 0; r < n_rows; ++r) {
            const float *row = logits + static_cast<size_t>(r) * static_cast<size_t>(vocab);
            int32_t best = 0;
            float   bv   = row[0];
            for (int32_t i = 0; i < vocab; ++i) {
                if (!std::isfinite(row[i])) {
                    best = -1;
                    break;
                }
                if (row[i] > bv) {
                    bv   = row[i];
                    best = i;
                }
            }
            out[r] = best;
        }
    }

    bool in_capture_   = false;
    int  next_graph_id_ = 1;
    ArgmaxOp captured_argmax_{};
    std::unordered_map<void *, size_t> allocs_;
    std::unordered_map<int, ArgmaxOp>  live_graphs_;
};

void test_step_graph_capture_recovery() {
    using namespace maya::exec;
    constexpr uint32_t kVocab = 16;
    const q4_launch launch{0, q4_queue_compute};
    const StepGraphKey key{64u, 0u, 0u, 1u};
    const BatchStepGraphKey bkey{0x3u, 64u, 0u, 0u, 1u};

    struct Case {
        FaultMode             mode;
        StepGraphFailurePhase expect_phase;
        const char           *label;
    };
    const Case cases[] = {
        {FaultMode::FailBegin,       StepGraphFailurePhase::Begin,       "begin"},
        {FaultMode::FailEmit,        StepGraphFailurePhase::Emit,        "emit"},
        {FaultMode::FailEnd,         StepGraphFailurePhase::End,         "end"},
        {FaultMode::FailInstantiate, StepGraphFailurePhase::Instantiate, "instantiate"},
    };

    // 2a. run_argmax, run_logits, run_void, run_batch_argmax, run_batch_logits recovery with 0 duplicate tokens.
    for (const auto &tc : cases) {
        // run_argmax
        {
            FaultMockDevOps ops;
            ops.fault = tc.mode;
            ops.abort_end_throws_invalidated = (tc.mode == FaultMode::FailEmit);
            float *d_log = static_cast<float *>(ops.alloc(0, kVocab * sizeof(float), q4_mem::device));
            for (uint32_t i = 0; i < kVocab; ++i) d_log[i] = static_cast<float>(i == 7 ? 5.0f : 0.1f);
            {
                StepGraph sg;
                sg.init(ops, 0, kVocab, /*enabled=*/true);
                int eager_emits = 0;
                auto emit = [&](const int32_t *, const int32_t *, bool with_argmax) {
                    if (ops.is_capturing() && tc.mode == FaultMode::FailEmit) {
                        throw q4::error("op not supported during stream capture");
                    }
                    if (!ops.is_capturing()) ++eager_emits;
                    if (with_argmax) sg.emit_argmax(launch, d_log);
                };
                const uint32_t tok0 = sg.run_argmax(launch, 1u, 0u, key, /*can_capture=*/true, emit);
                require(tok0 == 7u, std::string("run_argmax(") + tc.label + "): wrong token");
                require(!ops.is_capturing(), std::string("run_argmax(") + tc.label + "): left capturing");
                require(!sg.enabled(), std::string("run_argmax(") + tc.label + "): graphs not disarmed");
                require(eager_emits == 1 && ops.executed_steps == 1,
                        std::string("run_argmax(") + tc.label + "): duplicate or missing token execution");
                require(sg.first_failure().has_failure && sg.first_failure().phase == tc.expect_phase,
                        std::string("run_argmax(") + tc.label + "): first failure phase mismatch");
                require(sg.first_failure().aborted_cleanly,
                        std::string("run_argmax(") + tc.label + "): aborted_cleanly false");
                require(sg.stats().capture_failures == 1 && sg.stats().fallbacks == 1,
                        std::string("run_argmax(") + tc.label + "): stats mismatch");

                // Next step must run eagerly without re-entering capture.
                const int64_t begins_before = ops.begin_calls;
                d_log[7] = 0.0f;
                d_log[11] = 9.0f;
                const uint32_t tok1 = sg.run_argmax(launch, 7u, 1u, key, /*can_capture=*/true, emit);
                require(tok1 == 11u && ops.begin_calls == begins_before && eager_emits == 2 && ops.executed_steps == 2,
                        std::string("run_argmax(") + tc.label + "): post-disarm step mismatch");
            }
            ops.release(0, d_log, q4_mem::device);
            require(ops.live_allocs == 0 && ops.live_graph_count() == 0,
                    std::string("run_argmax(") + tc.label + "): leaked allocs/graphs");
        }

        // run_logits
        {
            FaultMockDevOps ops;
            ops.fault = tc.mode;
            float *d_log = static_cast<float *>(ops.alloc(0, kVocab * sizeof(float), q4_mem::device));
            for (uint32_t i = 0; i < kVocab; ++i) d_log[i] = static_cast<float>(i) * 0.25f;
            {
                StepGraph sg;
                sg.init(ops, 0, kVocab, /*enabled=*/true);
                int eager_emits = 0;
                auto emit = [&](const int32_t *, const int32_t *, bool) {
                    if (ops.is_capturing() && tc.mode == FaultMode::FailEmit) {
                        throw q4::error("capture invalidated during emit");
                    }
                    if (!ops.is_capturing()) ++eager_emits;
                };
                const auto out = sg.run_logits(launch, 2u, 0u, key, /*can_capture=*/true, d_log, emit);
                require(out.size() == kVocab && std::fabs(out[4] - 1.0f) < 1e-6f, "run_logits fallback values");
                require(!sg.enabled() && eager_emits == 1 && sg.first_failure().phase == tc.expect_phase,
                        "run_logits recovery invariant");
            }
            ops.release(0, d_log, q4_mem::device);
            require(ops.live_allocs == 0 && ops.live_graph_count() == 0, "run_logits leak check");
        }

        // run_void
        {
            FaultMockDevOps ops;
            ops.fault = tc.mode;
            {
                StepGraph sg;
                sg.init(ops, 0, kVocab, /*enabled=*/true);
                int eager_emits = 0;
                auto emit = [&](const int32_t *, const int32_t *, bool) {
                    if (ops.is_capturing() && tc.mode == FaultMode::FailEmit) {
                        throw q4::error("capture unsupported during void emit");
                    }
                    if (!ops.is_capturing()) ++eager_emits;
                };
                sg.run_void(launch, 3u, 0u, key, /*can_capture=*/true, emit);
                require(!sg.enabled() && eager_emits == 1 && sg.first_failure().phase == tc.expect_phase,
                        "run_void recovery invariant");
            }
            require(ops.live_allocs == 0 && ops.live_graph_count() == 0, "run_void leak check");
        }

        // run_batch_argmax & run_batch_logits
        {
            FaultMockDevOps ops;
            ops.fault = tc.mode;
            float *d_blog = static_cast<float *>(ops.alloc(0, 2u * kVocab * sizeof(float), q4_mem::device));
            for (uint32_t i = 0; i < kVocab; ++i) {
                d_blog[i]          = (i == 3) ? 4.0f : 0.0f;
                d_blog[kVocab + i] = (i == 12) ? 6.0f : 0.0f;
            }
            const uint32_t toks[2] = {1u, 2u};
            const uint32_t pos[2]  = {0u, 0u};
            {
                StepGraph sg;
                sg.init(ops, 0, kVocab, /*enabled=*/true);
                int eager_emits = 0;
                std::vector<uint32_t> arg;
                auto emit = [&](const int32_t *, const int32_t *, uint32_t active_n, bool with_argmax) {
                    if (ops.is_capturing() && tc.mode == FaultMode::FailEmit) {
                        throw q4::error("capture invalidated in batch emit");
                    }
                    if (!ops.is_capturing()) ++eager_emits;
                    if (with_argmax) sg.emit_batch_argmax(launch, d_blog, active_n);
                };
                sg.run_batch_argmax(launch, toks, pos, 2u, bkey, /*can_capture=*/true, emit, arg);
                require(arg.size() == 2 && arg[0] == 3u && arg[1] == 12u, "run_batch_argmax values");
                require(!sg.enabled() && eager_emits == 1 && ops.executed_steps == 1 &&
                            sg.first_failure().phase == tc.expect_phase,
                        "run_batch_argmax recovery invariant");
            }
            {
                StepGraph sg;
                sg.init(ops, 0, kVocab, /*enabled=*/true);
                int eager_emits = 0;
                std::vector<std::vector<float>> blog;
                auto emit = [&](const int32_t *, const int32_t *, uint32_t, bool) {
                    if (ops.is_capturing() && tc.mode == FaultMode::FailEmit) {
                        throw q4::error("capture invalidated in batch logits emit");
                    }
                    if (!ops.is_capturing()) ++eager_emits;
                };
                sg.run_batch_logits(launch, toks, pos, 2u, bkey, /*can_capture=*/true, d_blog, emit, blog);
                require(blog.size() == 2 && std::fabs(blog[0][3] - 4.0f) < 1e-6f &&
                            std::fabs(blog[1][12] - 6.0f) < 1e-6f,
                        "run_batch_logits values");
                require(!sg.enabled() && eager_emits == 1 && sg.first_failure().phase == tc.expect_phase,
                        "run_batch_logits recovery invariant");
            }
            ops.release(0, d_blog, q4_mem::device);
            require(ops.live_allocs == 0 && ops.live_graph_count() == 0, "batch recovery leak check");
        }

        // Direct capture_graph_safe (DSpark / ik2 independent capture site helper)
        {
            FaultMockDevOps ops;
            ops.fault = tc.mode;
            int gh = -1;
            bool disarmed = false;
            StepGraphFailureInfo fi{};
            uint64_t fail_cnt = 0;
            const bool captured = capture_graph_safe(
                ops, launch, gh,
                [&]() {
                    if (ops.is_capturing() && tc.mode == FaultMode::FailEmit) {
                        throw std::bad_alloc();
                    }
                },
                [&]() { disarmed = true; }, &fi, &fail_cnt);
            require(!captured && gh < 0 && disarmed && fail_cnt == 1, "capture_graph_safe fallback state");
            require(!ops.is_capturing() && fi.has_failure && fi.phase == tc.expect_phase && fi.aborted_cleanly,
                    "capture_graph_safe failure metadata");
            require(ops.live_graph_count() == 0, "capture_graph_safe leak check");
        }
    }

    // 2b. graph_launch failure must NOT double-launch uncertain work (rethrows & disarms).
    {
        FaultMockDevOps ops;
        ops.fault = FaultMode::FailLaunch;
        float *d_log = static_cast<float *>(ops.alloc(0, kVocab * sizeof(float), q4_mem::device));
        for (uint32_t i = 0; i < kVocab; ++i) d_log[i] = static_cast<float>(i == 5 ? 3.0f : 0.0f);
        {
            StepGraph sg;
            sg.init(ops, 0, kVocab, /*enabled=*/true);
            int eager_emits = 0;
            bool threw = false;
            try {
                (void) sg.run_argmax(launch, 1u, 0u, key, /*can_capture=*/true,
                                     [&](const int32_t *, const int32_t *, bool with_argmax) {
                                         if (!ops.is_capturing()) ++eager_emits;
                                         if (with_argmax) sg.emit_argmax(launch, d_log);
                                     });
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "graph_launch failure must rethrow");
            require(eager_emits == 0, "graph_launch failure must NOT double-launch uncertain work eagerly");
            require(!sg.enabled() && sg.first_failure().phase == StepGraphFailurePhase::Launch,
                    "graph_launch failure must disarm and record Launch phase");
        }
        ops.release(0, d_log, q4_mem::device);
        require(ops.live_allocs == 0 && ops.live_graph_count() == 0, "graph_launch failure leak check");
    }

    std::cout << "  PASS  step_graph_capture_recovery (begin/emit/end/instantiate/launch, 0 dup tokens, 0 leaks)\n";
}

// =============================================================================
// 3. Stream priority opt-out (P0-7 / #2236)
// =============================================================================
class TpPrioMockOps final : public q4_dev_ops {
public:
    int  create_calls   = 0;
    bool last_high_prio = false;

    int n_devices() const override { return 2; }
    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index     = dev;
        di.backend   = "mock";
        di.name      = "TpMockGPU";
        di.arch      = "mock";
        di.mem_total = 16ull << 30;
        di.mem_free  = 14ull << 30;
        di.max_alloc = 4ull << 30;
        return di;
    }

    bool tp_comm_create(const int32_t *, size_t, size_t, uint8_t, bool high_prio, int32_t *comm_id_out,
                        uint8_t *effective_mode_out, bool *full_p2p_out) override {
        ++create_calls;
        last_high_prio = high_prio;
        if (comm_id_out) *comm_id_out = create_calls;
        if (effective_mode_out) *effective_mode_out = 1u;
        if (full_p2p_out) *full_p2p_out = true;
        return true;
    }

    void *alloc(int, size_t bytes, q4_mem) override { return std::calloc(1, bytes == 0 ? 1 : bytes); }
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
    int event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {}
    int graph_end(const q4_launch &) override { return 1; }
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
};

void test_stream_prio_opt_out() {
    using namespace maya::exec;
    ScopedEnv save_maya("MAYA_DS4_STREAM_PRIO");
    ScopedEnv save_ds4("DS4_STREAM_PRIO");

    auto check = [](const char *maya_v, const char *ds4_v, bool expect_prio, const char *tag) {
        set_env_var("MAYA_DS4_STREAM_PRIO", maya_v);
        set_env_var("DS4_STREAM_PRIO", ds4_v);
        require(maya::ds4::stream_prio_enabled() == expect_prio, std::string("policy mismatch: ") + tag);
        TpPrioMockOps ops;
        MultiGpuAllReduce ar(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/false, 4096u, TpAllReduceTransport::Auto);
        require(ops.create_calls == 1, std::string("expected 1 tp_comm_create: ") + tag);
        require(ops.last_high_prio == expect_prio, std::string("MultiGpuAllReduce high_prio mismatch: ") + tag);
    };

    check(nullptr, nullptr, false, "both unset");
    check(nullptr, "0", false, "DS4=0");
    check(nullptr, "1", true, "DS4=1");
    check("0", nullptr, false, "MAYA=0");
    check("1", nullptr, true, "MAYA=1");
    check("0", "1", false, "MAYA=0 overrides DS4=1");
    check("1", "0", true, "MAYA=1 overrides DS4=0");

    // Repeatable mode must never create a high-priority communicator even with MAYA_DS4_STREAM_PRIO=1.
    set_env_var("MAYA_DS4_STREAM_PRIO", "1");
    set_env_var("DS4_STREAM_PRIO", "1");
    {
        TpPrioMockOps ops;
        MultiGpuAllReduce ar(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/true, 4096u, TpAllReduceTransport::Auto);
        require(ops.create_calls == 0, "repeatable mode must not create tp_comm");
        require(ar.effective_transport() == TpAllReduceTransport::ExactFp64,
                "repeatable mode must stay on ExactFp64");
    }

    std::cout << "  PASS  stream_prio_opt_out (unset, 0, 1, MAYA_DS4_STREAM_PRIO precedence, repeatable)\n";
}

// =============================================================================
// 4. Windows Clang / MSVC / GCC host CPUID / XGETBV probe (G38)
// =============================================================================
void test_cpuid_xgetbv_probe() {
    const q4::cpu::cpu_features f = q4::cpu::features();
    const char *tier = maya::exl3::active_cpu_tier();
    require(tier != nullptr, "exl3::active_cpu_tier() returned null");
    const std::string t(tier);
    require(t == "avx512" || t == "avx2" || t == "scalar", "unexpected exl3 CPU tier: " + t);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    require(f.x86, "x86 host must report f.x86 == true");
    if (f.avx2) require(f.avx && f.os_avx, "avx2 implies avx and os_avx");
    if (f.avx512f) require(f.avx2 && f.os_avx512, "avx512f implies avx2 and os_avx512");
#else
    (void) f;
#endif
    std::cout << "  PASS  cpuid_xgetbv_probe (x86=" << (f.x86 ? 1 : 0)
              << ", avx2=" << (f.avx2 ? 1 : 0) << ", avx512f=" << (f.avx512f ? 1 : 0)
              << ", exl3_tier=" << t << ")\n";
}

// =============================================================================
// 5. Atomic expert profile save (G34)
// =============================================================================
void test_atomic_expert_profile_save() {
    namespace fs = std::filesystem;
    using namespace maya::exec;

    const auto salt = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path dir = fs::temp_directory_path() / ("maya_h41a_atomic_prof_" + salt);
    fs::create_directories(dir);
    struct DirCleanup {
        fs::path p;
        ~DirCleanup() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleanup{dir};

    auto count_tmp_files = [&]() -> size_t {
        size_t n = 0;
        for (const auto &ent : fs::directory_iterator(dir)) {
            if (ent.path().filename().string().find(".tmp") != std::string::npos) ++n;
        }
        return n;
    };

    // 5a. Unique temp filenames (PID + strictly increasing monotonic counter, never fixed path + ".tmp").
    const fs::path prof = dir / "experts.profile";
    const std::string t1 = ExpertPoolPolicy::make_unique_profile_tmp_path(prof.string());
    const std::string t2 = ExpertPoolPolicy::make_unique_profile_tmp_path(prof.string());
    const std::string t3 = ExpertPoolPolicy::make_unique_profile_tmp_path(prof.string());
    require(t1 != prof.string() + ".tmp", "temp path must not be fixed path + .tmp");
    require(t1 != t2 && t2 != t3 && t1 != t3, "consecutive temp paths must be unique");
    require(t1.find(".tmp.") != std::string::npos, "temp path must contain .tmp.<pid>.<seq>");

    // 5b. Normal atomic replace (save v1, then atomically replace with v2).
    ExpertPoolPolicy pol1;
    const uint32_t g0 = pol1.add_group(ExpertPoolPolicy::GroupSpec{0, 4, 1024});
    pol1.plan(2048, 2048);
    const int32_t p1[2] = {1, 1};
    pol1.record_picks(g0, p1, 2);
    pol1.save_profile(prof.string());
    require(count_tmp_files() == 0, "no temp files should remain after save v1");
    const auto s1 = pol1.load_profile(prof.string());
    require(s1.size() == 4 && s1[1] == 2 && s1[3] == 0, "loaded v1 profile mismatch");

    const int32_t p2[3] = {3, 3, 3};
    pol1.record_picks(g0, p2, 3);
    pol1.save_profile(prof.string());
    require(count_tmp_files() == 0, "no temp files should remain after atomic replace v2");
    const auto s2 = pol1.load_profile(prof.string());
    require(s2.size() == 4 && s2[1] == 2 && s2[3] == 3, "loaded v2 profile mismatch after replace");

    // Read exact bytes of v2 before testing failed rename.
    auto read_all = [](const fs::path &p) -> std::string {
        std::ifstream f(p, std::ios::binary);
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    const std::string before_fail = read_all(prof);

    // 5c. Failed rename on existing regular file: throws, unlinks temp file, preserves prior file byte-for-byte.
    const int32_t p3[2] = {0, 0};
    pol1.record_picks(g0, p3, 2);
    std::string seen_tmp;
    bool rename_threw = false;
    try {
        pol1.save_profile_with_rename(prof.string(), [&](const std::string &tmp, const std::string &dst) -> bool {
            seen_tmp = tmp;
            require(dst == prof.string(), "dst path mismatch");
            require(fs::exists(tmp), "temp file must exist when rename_fn runs");
            return false;  // simulate rename failure
        });
    } catch (const std::runtime_error &) {
        rename_threw = true;
    }
    require(rename_threw, "failed rename must throw runtime_error");
    require(!seen_tmp.empty() && !fs::exists(seen_tmp), "failed rename must unlink temp file");
    require(count_tmp_files() == 0, "zero temp files left after failed rename");
    require(read_all(prof) == before_fail, "prior profile bytes must be preserved on failed rename");

    // 5d. Real OS rename failure: target is an existing directory with sentinel file.
    const fs::path target_dir = dir / "existing_dir_target";
    fs::create_directories(target_dir);
    const fs::path sentinel = target_dir / "keep.txt";
    {
        std::ofstream sf(sentinel, std::ios::trunc);
        sf << "preserve-me";
    }
    bool dir_threw = false;
    try {
        pol1.save_profile(target_dir.string());
    } catch (const std::runtime_error &) {
        dir_threw = true;
    }
    require(dir_threw, "save_profile over existing directory must throw");
    require(count_tmp_files() == 0, "zero temp files left after directory rename failure");
    require(fs::is_directory(target_dir) && read_all(sentinel) == "preserve-me",
            "existing directory target must be preserved on rename failure");

    std::cout << "  PASS  atomic_expert_profile_save (replace, unique PID+seq tmp, failed rename preserves prior)\n";
}

}  // namespace

int main() {
    try {
        std::cout << "=== H41a Core Safety Fixes Unit Suite ===\n";
        test_threads_reentrancy();
        test_step_graph_capture_recovery();
        test_stream_prio_opt_out();
        test_cpuid_xgetbv_probe();
        test_atomic_expert_profile_save();
        std::cout << "ALL H41A CORE SAFETY TESTS PASSED\n";
        return 0;
    } catch (const std::exception &ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
