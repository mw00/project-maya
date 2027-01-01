// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// tp_worker_pool.h - Data-race-free per-worker-slot TP dispatch pool (W1 / B3 / P0.5 / A01).
// Each worker owns a dedicated cache-line-aligned dispatch slot with an immutable typed
// shared_ptr<const Job> and independent request/ack sequence numbers. Requests are published
// under the wait-predicate mutex and notified after unlock so no worker sleep transition can
// miss a generation. Failed thread creation rolls back the unpaired slot cleanly, and a
// configurable host progress watchdog quarantines the pool without heap allocation while
// protecting borrowed caller stack frames (cancelling unstarted workers and joining any
// worker already inside a borrowed callable before unwind) or retaining shared_ptr-owned
// state via run_owned() until shutdown() joins.
#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif

namespace maya::exec {

inline constexpr uint64_t kTpWatchdogMaxSeconds = 7ull * 86400ull;           // 604,800 s (7 days)
inline constexpr uint64_t kTpWatchdogMaxMs      = kTpWatchdogMaxSeconds * 1000ull;  // 604,800,000 ms

inline void tp_pool_cpu_pause() noexcept {
#if defined(_MSC_VER) && !defined(__CUDA_ARCH__) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__x86_64__) || defined(__i386__))
    __builtin_ia32_pause();
#endif
}

// Checked, saturating steady_clock deadline arithmetic immune to signed 64-bit nanosecond overflow.
// Caps any requested wait horizon safely below INT64_MAX nanoseconds and saturates at time_point::max().
inline std::chrono::steady_clock::time_point tp_pool_safe_deadline(
    std::chrono::steady_clock::time_point start, uint64_t add_ms) noexcept {
    using steady_clock_t = std::chrono::steady_clock;
    using dur_t          = steady_clock_t::duration;
    // 10 years in milliseconds (~3.15e17 ns), safely below INT64_MAX nanoseconds and 64-bit timespec limits.
    constexpr uint64_t kMaxSafeHorizonMs = 3650ull * 86400ull * 1000ull;
    const uint64_t clamped_ms = (add_ms > kMaxSafeHorizonMs) ? kMaxSafeHorizonMs : add_ms;
    const auto add_dur = std::chrono::duration_cast<dur_t>(
        std::chrono::milliseconds(static_cast<int64_t>(clamped_ms)));
    const auto max_tp = steady_clock_t::time_point::max();
    if (start > max_tp - add_dur) {
        return max_tp;
    }
    return start + add_dur;
}

inline uint64_t tp_pool_elapsed_ms(std::chrono::steady_clock::time_point start,
                                   std::chrono::steady_clock::time_point now) noexcept {
    if (now <= start) {
        return 0u;
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
    return (ms > 0) ? static_cast<uint64_t>(ms) : 0u;
}

// Strict unsigned base-10 integer parser for watchdog env vars.
// Rejects malformed, signed, empty, whitespace-padded, trailing-garbage, or overflowing strings.
inline bool tp_pool_try_parse_u64_strict(const char * e, uint64_t & out) noexcept {
    if (e == nullptr || e[0] < '0' || e[0] > '9') {
        return false;
    }
    uint64_t acc = 0u;
    for (const char * p = e; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (acc > (UINT64_MAX - d) / 10ull) {
            return false;
        }
        acc = acc * 10ull + d;
    }
    out = acc;
    return true;
}

// Strict parser for MAYA_TP_WORKER_WATCHDOG_MS: accepts non-negative base-10 unsigned integers only,
// bounded at kTpWatchdogMaxMs (7 days = 604,800,000 ms).
// Rejects malformed, signed, empty, trailing-garbage, or decimal-overflowing strings without coercing to 0.
inline uint64_t tp_pool_parse_watchdog_ms(const char * e, uint64_t default_ms = 30000u) noexcept {
    const uint64_t bounded_def = (default_ms > kTpWatchdogMaxMs) ? kTpWatchdogMaxMs : default_ms;
    uint64_t v = 0u;
    if (!tp_pool_try_parse_u64_strict(e, v)) {
        return bounded_def;
    }
    return (v > kTpWatchdogMaxMs) ? kTpWatchdogMaxMs : v;
}

// Shared bounded resolver for both host TP worker pools and GPU collective worker pools:
//   1. Explicit MAYA_TP_WORKER_WATCHDOG_MS always takes precedence when valid (0 disables; values > 7d clamp to 7d).
//   2. Otherwise honors MAYA_Q4_WATCHDOG_S (0 disables; positive seconds converted to ms, clamped at 7d,
//      and floored at default_ms so long watchdog budgets are respected).
//   3. Falls back to bounded default_ms when unset, malformed, or decimal-overflowing.
inline uint64_t tp_pool_resolve_watchdog_ms(const char * ms_env, const char * s_env,
                                            uint64_t default_ms = 30000u) noexcept {
    const uint64_t bounded_def = (default_ms > kTpWatchdogMaxMs) ? kTpWatchdogMaxMs : default_ms;
    uint64_t ms_val = 0u;
    if (tp_pool_try_parse_u64_strict(ms_env, ms_val)) {
        return (ms_val > kTpWatchdogMaxMs) ? kTpWatchdogMaxMs : ms_val;
    }
    uint64_t s_val = 0u;
    if (tp_pool_try_parse_u64_strict(s_env, s_val)) {
        if (s_val == 0u) {
            return 0u;
        }
        const uint64_t clamped_ms = (s_val >= kTpWatchdogMaxSeconds) ? kTpWatchdogMaxMs : (s_val * 1000ull);
        return (clamped_ms > bounded_def) ? clamped_ms : bounded_def;
    }
    return bounded_def;
}

// Strict parser for MAYA_TP_WORKER_SPIN_US: bounded spin window in microseconds (0 disables spinning,
// clamped at 50,000 us = 50 ms so idle pools always sleep with 0% CPU).
inline uint32_t tp_pool_resolve_spin_us(const char * e, uint32_t default_us = 2000u) noexcept {
    uint64_t v = 0u;
    if (!tp_pool_try_parse_u64_strict(e, v)) {
        return default_us;
    }
    return (v > 50000ull) ? 50000u : static_cast<uint32_t>(v);
}

class TpWorkerPool {
public:
    using TestPauseHook    = std::function<void(size_t rank, uint64_t gen)>;
    using TestPreSleepHook = std::function<void(size_t rank, uint64_t seen_gen)>;
    using EscalationHook   = std::function<void(size_t rank, uint64_t gen, uint64_t waited_ms)>;

    // Explicit escalation policy for stuck inline callbacks or borrowed running workers that exceed
    // the watchdog / join grace period (A01). Borrowed calls never unwind while a running worker
    // can still dereference caller stack locals; callers needing non-blocking unwind must use run_owned().
    enum class EscalationPolicy : uint8_t {
        LogAndWait        = 0u,
        InvokeHookAndWait = 1u,
        Terminate         = 2u,
    };

    TpWorkerPool() {
        watchdog_ms_.store(
            tp_pool_resolve_watchdog_ms(std::getenv("MAYA_TP_WORKER_WATCHDOG_MS"),
                                        std::getenv("MAYA_Q4_WATCHDOG_S"), 30000u),
            std::memory_order_release);
        spin_us_.store(tp_pool_resolve_spin_us(std::getenv("MAYA_TP_WORKER_SPIN_US"), 2000u),
                       std::memory_order_release);
    }
    ~TpWorkerPool() { shutdown(); }

    TpWorkerPool(const TpWorkerPool &) = delete;
    TpWorkerPool &operator=(const TpWorkerPool &) = delete;

    void set_test_pause_hook(TestPauseHook hook) {
        std::lock_guard<std::mutex> lk(run_mu_);
        std::lock_guard<std::mutex> mlk(mu_);
        test_pause_hook_ = std::move(hook);
    }

    void set_test_pre_sleep_hook(TestPreSleepHook hook) {
        std::lock_guard<std::mutex> lk(run_mu_);
        std::lock_guard<std::mutex> mlk(mu_);
        test_pre_sleep_hook_ = std::move(hook);
    }

    // Invoked under mu_ right before cv_.wait(lk, pred) so tests can synchronize publisher entry
    // against the exact locked predicate-to-sleep transition.
    void set_test_wait_lock_hook(TestPreSleepHook hook) {
        std::lock_guard<std::mutex> lk(run_mu_);
        std::lock_guard<std::mutex> mlk(mu_);
        test_wait_lock_hook_ = std::move(hook);
    }

    void set_test_fail_spawn_at(int worker_idx) {
        std::lock_guard<std::mutex> lk(run_mu_);
        std::lock_guard<std::mutex> mlk(mu_);
        test_fail_spawn_at_ = worker_idx;
    }

    void set_test_fail_supervisor_spawn(bool fail) noexcept {
        test_fail_supervisor_spawn_.store(fail, std::memory_order_release);
    }

    void set_test_spin_iters(int iters) {
        std::lock_guard<std::mutex> lk(run_mu_);
        std::lock_guard<std::mutex> mlk(mu_);
        test_spin_iters_            = (iters >= 0) ? iters : 2000;
        test_spin_iters_overridden_ = true;
    }

    void set_spin_us(uint32_t us) noexcept {
        spin_us_.store((us > 50000u) ? 50000u : us, std::memory_order_release);
    }

    uint32_t spin_us() const noexcept {
        return spin_us_.load(std::memory_order_acquire);
    }

    // A01: Watchdog & escalation settings use lock-free atomics and immutable shared_ptr<const EscalationConfig>
    // published at configuration time so noexcept escalation never copies std::function and hooks never touch run_mu_.
    void set_watchdog_ms(uint64_t ms) noexcept {
        watchdog_ms_.store(ms, std::memory_order_release);
    }

    void set_escalation_policy(EscalationPolicy policy, uint64_t grace_ms = 0u, EscalationHook hook = nullptr) {
        auto cfg = std::make_shared<EscalationConfig>(EscalationConfig{policy, grace_ms, std::move(hook)});
        std::lock_guard<std::mutex> clk(cfg_mu_);
        escalation_cfg_ = std::move(cfg);
    }

    uint64_t escalation_count() const noexcept {
        return escalation_count_.load(std::memory_order_acquire);
    }

    uint64_t last_escalated_rank() const noexcept {
        return last_escalated_rank_.load(std::memory_order_acquire);
    }

    uint64_t last_escalated_gen() const noexcept {
        return last_escalated_gen_.load(std::memory_order_acquire);
    }

    uint64_t watchdog_ms() const noexcept {
        return watchdog_ms_.load(std::memory_order_acquire);
    }

    bool is_poisoned() const noexcept {
        return poisoned_.load(std::memory_order_acquire);
    }

    // A01: Lock-free atomic counts so escalation hooks calling worker_count() / slot_count() never block on run_mu_.
    size_t worker_count() const noexcept {
        return worker_count_.load(std::memory_order_acquire);
    }

    size_t slot_count() const noexcept {
        return slot_count_.load(std::memory_order_acquire);
    }

    // Borrowed-capture dispatch: fn may capture caller stack locals by reference.
    // An independent supervisor thread monitors both inline rank 0 and worker deadlines and fires
    // poisoning + escalation outside all dispatch locks even if a callback is blocked indefinitely.
    // Borrowed storage stays pinned until running callbacks exit or EscalationPolicy::Terminate fires.
    template <typename Fn>
    void run(size_t n_tasks, Fn &&fn) {
        if (poisoned_.load(std::memory_order_acquire)) {
            throw std::runtime_error("TpWorkerPool: pool quarantined after worker progress watchdog timeout");
        }
        if (n_tasks == 0u) return;
        if (n_tasks == 1u) {
            std::unique_lock<std::mutex> run_lk(run_mu_);
            if (poisoned_.load(std::memory_order_acquire)) {
                throw std::runtime_error("TpWorkerPool: pool quarantined after worker progress watchdog timeout");
            }
            const uint64_t wd_ms = watchdog_ms_.load(std::memory_order_acquire);
            if (wd_ms > 0u) {
                ensure_supervisor_locked();
            }
            const uint64_t gen = ++dispatch_gen_;
            const auto     t0  = std::chrono::steady_clock::now();
            caller_running_.store(true, std::memory_order_release);
            SupervisorGuard sup_guard(*this, gen, 1u, wd_ms, t0);
            try {
                fn(0u);
            } catch (...) {
                caller_running_.store(false, std::memory_order_release);
                sup_guard.finish();
                throw;
            }
            caller_running_.store(false, std::memory_order_release);
            const bool sup_timed_out = sup_guard.finish();
            if (wd_ms > 0u) {
                const uint64_t elapsed_ms = tp_pool_elapsed_ms(t0, std::chrono::steady_clock::now());
                if (sup_timed_out || elapsed_ms >= wd_ms) {
                    poisoned_.store(true, std::memory_order_release);
                    const bool already_fired = sup_guard.escalated_fired();
                    run_lk.unlock();
                    if (!already_fired) {
                        fire_escalation_unlocked(0u, gen, elapsed_ms);
                    }
                    throw std::runtime_error("TpWorkerPool: watchdog timeout in inline rank 0");
                }
            }
            return;
        }
        auto job = std::make_shared<Job>(Job{std::forward<Fn>(fn), /*owned_state=*/false});
        dispatch_job(n_tasks, std::move(job));
    }

    // Owned-state dispatch: workers receive (size_t rank, State & state) backed by shared_ptr<State>
    // captured by value inside the Job. On watchdog timeout, poisons the pool without allocation and
    // retains the Job (and State) in quarantined_job_ until shutdown() joins, allowing immediate unwind
    // with zero use-after-free even when a delayed worker completes after the caller scope ends.
    template <typename State, typename Fn>
    void run_owned(size_t n_tasks, std::shared_ptr<State> state, Fn &&fn) {
        if (poisoned_.load(std::memory_order_acquire)) {
            throw std::runtime_error("TpWorkerPool: pool quarantined after worker progress watchdog timeout");
        }
        if (!state) {
            throw std::invalid_argument("TpWorkerPool::run_owned: null shared state");
        }
        if (n_tasks == 0u) return;
        auto bound_fn = [st = std::move(state), f = std::forward<Fn>(fn)](size_t rank) mutable {
            f(rank, *st);
        };
        if (n_tasks == 1u) {
            std::unique_lock<std::mutex> run_lk(run_mu_);
            if (poisoned_.load(std::memory_order_acquire)) {
                throw std::runtime_error("TpWorkerPool: pool quarantined after worker progress watchdog timeout");
            }
            const uint64_t wd_ms = watchdog_ms_.load(std::memory_order_acquire);
            if (wd_ms > 0u) {
                ensure_supervisor_locked();
            }
            const uint64_t gen = ++dispatch_gen_;
            const auto     t0  = std::chrono::steady_clock::now();
            caller_running_.store(true, std::memory_order_release);
            SupervisorGuard sup_guard(*this, gen, 1u, wd_ms, t0);
            try {
                bound_fn(0u);
            } catch (...) {
                caller_running_.store(false, std::memory_order_release);
                sup_guard.finish();
                throw;
            }
            caller_running_.store(false, std::memory_order_release);
            const bool sup_timed_out = sup_guard.finish();
            if (wd_ms > 0u) {
                const uint64_t elapsed_ms = tp_pool_elapsed_ms(t0, std::chrono::steady_clock::now());
                if (sup_timed_out || elapsed_ms >= wd_ms) {
                    poisoned_.store(true, std::memory_order_release);
                    const bool already_fired = sup_guard.escalated_fired();
                    run_lk.unlock();
                    if (!already_fired) {
                        fire_escalation_unlocked(0u, gen, elapsed_ms);
                    }
                    throw std::runtime_error("TpWorkerPool: watchdog timeout in inline rank 0");
                }
            }
            return;
        }
        auto job = std::make_shared<Job>(Job{std::move(bound_fn), /*owned_state=*/true});
        dispatch_job(n_tasks, std::move(job));
    }

    void shutdown() noexcept {
        std::lock_guard<std::mutex> run_lk(run_mu_);
        stop_supervisor_locked();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        slots_.clear();
        worker_count_.store(0u, std::memory_order_release);
        slot_count_.store(0u, std::memory_order_release);
        quarantined_job_.reset();
        stop_.store(false, std::memory_order_release);
        poisoned_.store(false, std::memory_order_release);
        last_fired_gen_.store(0u, std::memory_order_release);
    }

private:
    struct EscalationConfig {
        EscalationPolicy policy   = EscalationPolicy::LogAndWait;
        uint64_t         grace_ms = 0u;
        EscalationHook   hook;
    };
    enum SlotExecState : uint8_t {
        kSlotIdle      = 0u,
        kSlotPending   = 1u,
        kSlotRunning   = 2u,
        kSlotCancelled = 3u,
        kSlotDone      = 4u,
    };

    struct Job {
        std::function<void(size_t)> fn;
        bool                        owned_state = false;
        std::atomic<bool>           cancelled{false};

        Job(std::function<void(size_t)> f, bool owned)
            : fn(std::move(f)), owned_state(owned), cancelled(false) {}
        Job(Job && other) noexcept
            : fn(std::move(other.fn)),
              owned_state(other.owned_state),
              cancelled(other.cancelled.load(std::memory_order_relaxed)) {}
    };

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
    struct alignas(64) WorkerSlot {
        std::atomic<uint64_t>      req_gen{0u};
        std::atomic<uint64_t>      ack_gen{0u};
        std::atomic<uint8_t>       exec_state{kSlotIdle};
        std::shared_ptr<Job>       job;
        std::exception_ptr         err;
    };
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    void dispatch_job(size_t n_tasks, std::shared_ptr<Job> job) {
        std::unique_lock<std::mutex> run_lk(run_mu_);
        if (poisoned_.load(std::memory_order_acquire)) {
            throw std::runtime_error("TpWorkerPool: pool quarantined after worker progress watchdog timeout");
        }
        ensure_workers(n_tasks - 1u);

        const uint64_t wd_ms = watchdog_ms_.load(std::memory_order_acquire);
        // A01: Construct/start all fallible supervisor resources BEFORE publishing jobs or waking workers!
        if (wd_ms > 0u) {
            ensure_supervisor_locked();
        }

        const uint64_t gen              = ++dispatch_gen_;
        const size_t   n_workers_active = n_tasks - 1u;
        const auto     wait_start       = std::chrono::steady_clock::now();

        // A01: Rollback guard guarantees published borrowed jobs are NEVER abandoned if anything throws.
        struct PublishRollbackGuard {
            TpWorkerPool &       pool;
            std::shared_ptr<Job> job;
            size_t               n_active = 0u;
            uint64_t             gen      = 0u;
            bool                 armed    = false;
            ~PublishRollbackGuard() noexcept {
                if (!armed) return;
                pool.poisoned_.store(true, std::memory_order_release);
                pool.quarantined_job_ = job;
                if (job && !job->owned_state) {
                    job->cancelled.store(true, std::memory_order_release);
                    for (size_t wi = 0u; wi < n_active; ++wi) {
                        WorkerSlot & ws       = *pool.slots_[wi];
                        uint8_t      expected = kSlotPending;
                        if (ws.exec_state.compare_exchange_strong(expected, kSlotCancelled,
                                                                  std::memory_order_acq_rel)) {
                            continue;
                        }
                        if (expected == kSlotRunning) {
                            while (ws.ack_gen.load(std::memory_order_acquire) != gen) {
                                std::this_thread::sleep_for(std::chrono::microseconds(100));
                            }
                        }
                    }
                }
            }
        } rollback_guard{ *this, job, n_workers_active, gen, false };

        // Publish immutable typed job reference exclusively to participating workers 0 .. n_workers_active - 1
        // under the predicate mutex, then notify after unlock so no sleep transition can miss a generation.
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t wi = 0u; wi < n_workers_active; ++wi) {
                WorkerSlot &ws = *slots_[wi];
                ws.err         = nullptr;
                ws.job         = job;
                ws.exec_state.store(kSlotPending, std::memory_order_release);
                ws.req_gen.store(gen, std::memory_order_release);
            }
            rollback_guard.armed = true;
        }
        cv_.notify_all();

        // A01: Arm already-running supervisor (noexcept) BEFORE caller rank 0 executes.
        SupervisorGuard sup_guard(*this, gen, n_tasks, wd_ms, wait_start);

        // Execute rank 0 inline on the caller thread (monitored by the independent supervisor).
        std::exception_ptr caller_err = nullptr;
        caller_running_.store(true, std::memory_order_release);
        try {
            job->fn(0u);
        } catch (...) {
            caller_err = std::current_exception();
        }
        caller_running_.store(false, std::memory_order_release);

        // Wait for every participating worker to acknowledge this exact generation BEFORE releasing
        // job ownership or returning.
        bool   timed_out      = false;
        size_t timed_out_rank = 0u;
        for (size_t wi = 0u; wi < n_workers_active; ++wi) {
            WorkerSlot &ws = *slots_[wi];
            int spin = 0;
            while (ws.ack_gen.load(std::memory_order_acquire) != gen) {
                if (wd_ms > 0u) {
                    const uint64_t elapsed_ms = tp_pool_elapsed_ms(wait_start, std::chrono::steady_clock::now());
                    if (elapsed_ms >= wd_ms) {
                        timed_out      = true;
                        timed_out_rank = wi + 1u;
                        break;
                    }
                }
                if (spin < 2000) {
                    tp_pool_cpu_pause();
                    ++spin;
                } else {
                    std::this_thread::yield();
                    if (wd_ms > 0u) {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                }
            }
            if (timed_out) {
                break;
            }
        }

        if (!timed_out && wd_ms > 0u) {
            const uint64_t elapsed_ms = tp_pool_elapsed_ms(wait_start, std::chrono::steady_clock::now());
            if (elapsed_ms >= wd_ms || sup_guard.timed_out_observed()) {
                timed_out      = true;
                timed_out_rank = 0u;
            }
        }

        if (timed_out) {
            // A01: Poison FIRST without any heap allocation; retain job in fixed noexcept slot.
            poisoned_.store(true, std::memory_order_release);
            quarantined_job_ = job;
            if (!job->owned_state) {
                job->cancelled.store(true, std::memory_order_release);
                // Cancel unstarted workers atomically so they never enter fn after caller unwind;
                // keep borrowed storage pinned while any running worker remains in kSlotRunning.
                // The independent supervisor stays armed across this join to fire escalation cleanly.
                for (size_t wi = 0u; wi < n_workers_active; ++wi) {
                    WorkerSlot &ws = *slots_[wi];
                    uint8_t expected = kSlotPending;
                    if (ws.exec_state.compare_exchange_strong(expected, kSlotCancelled, std::memory_order_acq_rel)) {
                        continue;
                    }
                    if (expected == kSlotRunning) {
                        while (ws.exec_state.load(std::memory_order_acquire) == kSlotRunning) {
                            std::this_thread::sleep_for(std::chrono::microseconds(100));
                        }
                    }
                }
            }
            rollback_guard.armed = false;
            (void) sup_guard.finish();
            throw std::runtime_error("TpWorkerPool: watchdog timeout waiting for rank " +
                                     std::to_string(timed_out_rank) + " on gen " + std::to_string(gen));
        }

        rollback_guard.armed = false;
        (void) sup_guard.finish();
        for (size_t wi = 0u; wi < n_workers_active; ++wi) {
            slots_[wi]->job.reset();
        }

        std::exception_ptr worker_err = nullptr;
        for (size_t wi = 0u; wi < n_workers_active; ++wi) {
            if (slots_[wi]->err) {
                if (!worker_err) worker_err = slots_[wi]->err;
                slots_[wi]->err = nullptr;
            }
        }
        if (caller_err) std::rethrow_exception(caller_err);
        if (worker_err) std::rethrow_exception(worker_err);
    }

    void ensure_workers(size_t need) {
        if (workers_.size() >= need) return;
        std::lock_guard<std::mutex> lk(mu_);
        slots_.reserve(need);
        workers_.reserve(need);
        while (workers_.size() < need) {
            const size_t wi   = workers_.size();
            const size_t rank = wi + 1u;
            slots_.push_back(std::make_unique<WorkerSlot>());
            slot_count_.store(slots_.size(), std::memory_order_release);
            WorkerSlot *ws = slots_.back().get();
            try {
                if (test_fail_spawn_at_ >= 0 && static_cast<size_t>(test_fail_spawn_at_) == wi) {
                    test_fail_spawn_at_ = -1;
                    throw std::runtime_error("TpWorkerPool: injected worker thread creation failure at slot " +
                                             std::to_string(wi));
                }
                std::thread t([this, ws, rank]() { worker_loop(ws, rank); });
                workers_.push_back(std::move(t));
                worker_count_.store(workers_.size(), std::memory_order_release);
            } catch (...) {
                slots_.pop_back();
                slot_count_.store(slots_.size(), std::memory_order_release);
                throw;
            }
        }
    }

    void worker_loop(WorkerSlot *ws, size_t rank) {
        uint64_t seen_gen = 0u;
        for (;;) {
            uint64_t req = ws->req_gen.load(std::memory_order_acquire);
            if (req == seen_gen) {
                int              spin_limit      = 2000;
                bool             spin_overridden = false;
                TestPreSleepHook pre_sleep_copy;
                TestPreSleepHook wait_lock_copy;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    spin_limit      = test_spin_iters_;
                    spin_overridden = test_spin_iters_overridden_;
                    pre_sleep_copy  = test_pre_sleep_hook_;
                    wait_lock_copy  = test_wait_lock_hook_;
                }
                const uint32_t spin_us = spin_us_.load(std::memory_order_acquire);
                const bool use_timed_spin =
                    !spin_overridden && !pre_sleep_copy && !wait_lock_copy && spin_us > 0u;
                if (use_timed_spin) {
                    // Fast initial pause spin without clock overhead, then bounded steady_clock window
                    // (default 2000 us) so TP workers stay warm across inter-layer gaps without futex
                    // wake storms while still sleeping cleanly with 0% idle CPU once work ends.
                    for (int spin = 0; spin < 256; ++spin) {
                        if (stop_.load(std::memory_order_acquire)) return;
                        req = ws->req_gen.load(std::memory_order_acquire);
                        if (req != seen_gen) break;
                        tp_pool_cpu_pause();
                    }
                    if (req == seen_gen) {
                        const auto t_spin0 = std::chrono::steady_clock::now();
                        uint32_t   iters   = 0u;
                        while (!stop_.load(std::memory_order_acquire)) {
                            req = ws->req_gen.load(std::memory_order_acquire);
                            if (req != seen_gen) break;
                            tp_pool_cpu_pause();
                            if ((++iters & 255u) == 0u) {
                                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                                    std::chrono::steady_clock::now() - t_spin0)
                                                    .count();
                                if (us >= static_cast<int64_t>(spin_us)) break;
                            }
                        }
                        if (stop_.load(std::memory_order_acquire)) return;
                    }
                } else {
                    const int eff_spin_limit =
                        (spin_overridden || pre_sleep_copy || wait_lock_copy) ? spin_limit : 0;
                    for (int spin = 0; spin < eff_spin_limit; ++spin) {
                        if (stop_.load(std::memory_order_acquire)) return;
                        req = ws->req_gen.load(std::memory_order_acquire);
                        if (req != seen_gen) break;
                        tp_pool_cpu_pause();
                    }
                }
                if (req == seen_gen) {
                    if (pre_sleep_copy) {
                        pre_sleep_copy(rank, seen_gen);
                    }
                    std::unique_lock<std::mutex> lk(mu_);
                    if (wait_lock_copy) {
                        wait_lock_copy(rank, seen_gen);
                    }
                    cv_.wait(lk, [&]() {
                        return stop_.load(std::memory_order_acquire) ||
                               ws->req_gen.load(std::memory_order_acquire) != seen_gen;
                    });
                    if (stop_.load(std::memory_order_acquire)) return;
                    req = ws->req_gen.load(std::memory_order_acquire);
                    if (req == seen_gen) continue;
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen_gen = req;
            try {
                TestPauseHook hook_copy;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    hook_copy = test_pause_hook_;
                }
                if (hook_copy) {
                    hook_copy(rank, req);
                }
                const std::shared_ptr<Job> job = ws->job;
                if (job && job->fn) {
                    if (job->owned_state) {
                        ws->exec_state.store(kSlotRunning, std::memory_order_release);
                        try {
                            job->fn(rank);
                        } catch (...) {
                            ws->err = std::current_exception();
                        }
                        ws->exec_state.store(kSlotDone, std::memory_order_release);
                    } else {
                        uint8_t expected = kSlotPending;
                        if (!job->cancelled.load(std::memory_order_acquire) &&
                            ws->exec_state.compare_exchange_strong(expected, kSlotRunning, std::memory_order_acq_rel)) {
                            try {
                                job->fn(rank);
                            } catch (...) {
                                ws->err = std::current_exception();
                            }
                            ws->exec_state.store(kSlotDone, std::memory_order_release);
                        } else {
                            ws->exec_state.store(kSlotDone, std::memory_order_release);
                        }
                    }
                } else {
                    ws->exec_state.store(kSlotDone, std::memory_order_release);
                }
            } catch (...) {
                // R37: Capture any infrastructure/hook exception BEFORE ack_gen so dispatch never succeeds silently.
                ws->err = std::current_exception();
                poisoned_.store(true, std::memory_order_release);
                ws->exec_state.store(kSlotDone, std::memory_order_release);
            }
            ws->ack_gen.store(req, std::memory_order_release);
        }
    }

    struct SupervisorGuard {
        TpWorkerPool & pool;
        bool           armed         = false;
        bool           was_escalated = false;

        SupervisorGuard(TpWorkerPool & p, uint64_t gen, size_t n_tasks, uint64_t wd_ms,
                        std::chrono::steady_clock::time_point t0) noexcept
            : pool(p) {
            if (wd_ms == 0u) return;
            uint64_t grace_ms = 0u;
            {
                std::lock_guard<std::mutex> clk(pool.cfg_mu_);
                if (pool.escalation_cfg_) grace_ms = pool.escalation_cfg_->grace_ms;
            }
            {
                std::lock_guard<std::mutex> slk(pool.sup_mu_);
                pool.sup_active_              = true;
                pool.sup_gen_                 = gen;
                pool.sup_n_tasks_             = n_tasks;
                pool.sup_start_               = t0;
                pool.sup_deadline_            = tp_pool_safe_deadline(t0, wd_ms);
                pool.sup_escalation_deadline_ = tp_pool_safe_deadline(pool.sup_deadline_, grace_ms);
                pool.sup_timed_out_           = false;
                pool.sup_escalated_           = false;
            }
            pool.sup_cv_.notify_one();
            armed = true;
        }

        bool timed_out_observed() const noexcept {
            if (!armed) return false;
            std::lock_guard<std::mutex> slk(pool.sup_mu_);
            return pool.sup_timed_out_;
        }

        // A01: Preserves escalated_fired() across finish() disarm!
        bool escalated_fired() const noexcept {
            if (!armed) return was_escalated;
            std::lock_guard<std::mutex> slk(pool.sup_mu_);
            return pool.sup_escalated_;
        }

        bool finish() noexcept {
            if (!armed) return false;
            bool was_timed_out = false;
            {
                std::unique_lock<std::mutex> slk(pool.sup_mu_);
                pool.sup_active_ = false;
                // Wait for any in-flight escalation hook on the supervisor thread to return before moving on.
                pool.sup_cv_.notify_one();
                pool.sup_cv_.wait(slk, [&]() { return !pool.sup_in_hook_; });
                was_timed_out = pool.sup_timed_out_;
                was_escalated = pool.sup_escalated_;
            }
            armed = false;
            return was_timed_out;
        }

        ~SupervisorGuard() noexcept { (void) finish(); }
    };

    void ensure_supervisor_locked() {
        if (supervisor_thread_.joinable()) return;
        if (test_fail_supervisor_spawn_.exchange(false, std::memory_order_acq_rel)) {
            throw std::runtime_error("TpWorkerPool: injected supervisor thread creation failure");
        }
        {
            std::lock_guard<std::mutex> slk(sup_mu_);
            sup_stop_   = false;
            sup_active_ = false;
        }
        supervisor_thread_ = std::thread([this]() noexcept { supervisor_loop(); });
    }

    void stop_supervisor_locked() noexcept {
        if (!supervisor_thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> slk(sup_mu_);
            sup_active_ = false;
            sup_stop_   = true;
        }
        sup_cv_.notify_all();
        supervisor_thread_.join();
    }

    size_t detect_stuck_rank_locked(size_t n_tasks, uint64_t gen) const noexcept {
        if (caller_running_.load(std::memory_order_acquire)) return 0u;
        const size_t nw = (n_tasks > 1u) ? (n_tasks - 1u) : 0u;
        for (size_t wi = 0u; wi < nw && wi < slots_.size(); ++wi) {
            const WorkerSlot & ws = *slots_[wi];
            if (ws.ack_gen.load(std::memory_order_acquire) != gen) {
                return wi + 1u;
            }
        }
        return 0u;
    }

    void supervisor_loop() noexcept {
        std::unique_lock<std::mutex> slk(sup_mu_);
        for (;;) {
            sup_cv_.wait(slk, [&]() { return sup_stop_ || sup_active_; });
            if (sup_stop_) return;
            while (sup_active_ && !sup_stop_) {
                const auto next_tp = !sup_timed_out_ ? sup_deadline_ : sup_escalation_deadline_;
                if (sup_escalated_) {
                    sup_cv_.wait(slk, [&]() { return sup_stop_ || !sup_active_; });
                    break;
                }
                if (next_tp == std::chrono::steady_clock::time_point::max()) {
                    sup_cv_.wait(slk, [&]() { return sup_stop_ || !sup_active_; });
                    if (sup_stop_ || !sup_active_) break;
                    continue;
                }
                (void) sup_cv_.wait_until(slk, next_tp);
                if (sup_stop_ || !sup_active_) break;
                const auto now = std::chrono::steady_clock::now();
                if (!sup_timed_out_ && now >= sup_deadline_) {
                    sup_timed_out_ = true;
                    poisoned_.store(true, std::memory_order_release);
                }
                if (sup_timed_out_ && !sup_escalated_ && now >= sup_escalation_deadline_) {
                    sup_escalated_        = true;
                    sup_in_hook_          = true;
                    const uint64_t gen    = sup_gen_;
                    const size_t   nt     = sup_n_tasks_;
                    const uint64_t waited = tp_pool_elapsed_ms(sup_start_, now);
                    const size_t stuck_r  = detect_stuck_rank_locked(nt, gen);
                    slk.unlock();
                    fire_escalation_unlocked(stuck_r, gen, waited);
                    slk.lock();
                    sup_in_hook_ = false;
                    sup_cv_.notify_all();
                }
            }
        }
    }

    // A01: Always invoked with ZERO dispatch/supervisor/config locks held, at most ONCE per generation,
    // copying only a noexcept shared_ptr<const EscalationConfig> (never copying std::function inside noexcept).
    void fire_escalation_unlocked(size_t rank, uint64_t gen, uint64_t waited_ms) noexcept {
        uint64_t prev_gen = last_fired_gen_.load(std::memory_order_acquire);
        while (gen > prev_gen) {
            if (last_fired_gen_.compare_exchange_weak(prev_gen, gen, std::memory_order_acq_rel,
                                                      std::memory_order_acquire)) {
                break;
            }
        }
        if (gen <= prev_gen) return;

        std::shared_ptr<const EscalationConfig> cfg;
        {
            std::lock_guard<std::mutex> clk(cfg_mu_);
            cfg = escalation_cfg_;
        }
        const EscalationPolicy policy = cfg ? cfg->policy : EscalationPolicy::LogAndWait;
        last_escalated_rank_.store(static_cast<uint64_t>(rank), std::memory_order_release);
        last_escalated_gen_.store(gen, std::memory_order_release);
        escalation_count_.fetch_add(1u, std::memory_order_release);
        if (policy == EscalationPolicy::Terminate) {
            std::fprintf(stderr,
                         "TpWorkerPool: fatal watchdog escalation (Terminate) on rank %zu gen %llu after %llu ms\n",
                         rank, static_cast<unsigned long long>(gen), static_cast<unsigned long long>(waited_ms));
            std::fflush(stderr);
            std::terminate();
        }
        if (policy == EscalationPolicy::LogAndWait) {
            std::fprintf(stderr,
                         "TpWorkerPool: watchdog escalation on rank %zu gen %llu after %llu ms (holding borrowed frames)\n",
                         rank, static_cast<unsigned long long>(gen), static_cast<unsigned long long>(waited_ms));
        }
        if (cfg && cfg->hook) {
            try {
                cfg->hook(rank, gen, waited_ms);
            } catch (...) {
            }
        }
    }

    mutable std::mutex                       mu_;
    mutable std::mutex                       run_mu_;
    mutable std::mutex                       cfg_mu_;
    mutable std::mutex                       sup_mu_;
    std::condition_variable                  cv_;
    std::condition_variable                  sup_cv_;
    std::vector<std::unique_ptr<WorkerSlot>> slots_;
    std::vector<std::thread>                 workers_;
    std::atomic<size_t>                      worker_count_{0u};
    std::atomic<size_t>                      slot_count_{0u};
    std::thread                              supervisor_thread_;
    std::shared_ptr<Job>                     quarantined_job_;
    std::atomic<bool>                        stop_{false};
    std::atomic<bool>                        poisoned_{false};
    std::atomic<bool>                        caller_running_{false};
    std::atomic<uint64_t>                    escalation_count_{0u};
    std::atomic<uint64_t>                    last_escalated_rank_{0u};
    std::atomic<uint64_t>                    last_escalated_gen_{0u};
    std::atomic<uint64_t>                    last_fired_gen_{0u};
    std::atomic<uint64_t>                    watchdog_ms_{30000u};
    std::atomic<uint32_t>                    spin_us_{2000u};
    std::atomic<bool>                        test_fail_supervisor_spawn_{false};
    uint64_t                                 dispatch_gen_       = 0u;
    std::shared_ptr<const EscalationConfig>  escalation_cfg_;
    bool                                     sup_stop_           = false;
    bool                                     sup_active_         = false;
    bool                                     sup_timed_out_      = false;
    bool                                     sup_escalated_      = false;
    bool                                     sup_in_hook_        = false;
    uint64_t                                 sup_gen_            = 0u;
    size_t                                   sup_n_tasks_        = 0u;
    std::chrono::steady_clock::time_point    sup_start_{};
    std::chrono::steady_clock::time_point    sup_deadline_{};
    std::chrono::steady_clock::time_point    sup_escalation_deadline_{};
    int                                      test_fail_spawn_at_         = -1;
    int                                      test_spin_iters_            = 2000;
    bool                                     test_spin_iters_overridden_ = false;
    TestPauseHook                            test_pause_hook_;
    TestPreSleepHook                         test_pre_sleep_hook_;
    TestPreSleepHook                         test_wait_lock_hook_;
};

}  // namespace maya::exec
