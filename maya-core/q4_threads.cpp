// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// Thread pool of the CPU reference engine (see q4_threads.h): the physical-core thread count, the per-node pinning of
// the threads (q4_numa.h) and the chunk queue they share.

#include "q4_threads.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#    include <immintrin.h>  // _mm_pause
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#    include <windows.h>
#elif defined(__linux__)
#    include <sched.h>
#endif

namespace q4 {

int physical_core_count() {
    const int logical = std::max(1, os::cpu_count_online());
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        return logical;
    }
    std::vector<char> buf(len);
    auto *            info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) {
        return logical;
    }
    // As in os::cpu_count(), a process mask describes all allowed CPUs
    // only on single-group hosts. Count each usable SMT pair once across all groups.
    DWORD_PTR allowed = 0, system_mask = 0;
    const bool restricted = GetActiveProcessorGroupCount() == 1 &&
                            GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system_mask) &&
                            allowed != 0 && allowed != system_mask;
    int cores = 0;
    for (DWORD off = 0; off < len;) {
        auto * rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (rec->Size == 0) {
            break;
        }
        if (rec->Relationship == RelationProcessorCore && rec->Processor.GroupCount > 0) {
            if (!restricted || (rec->Processor.GroupMask[0].Mask & allowed) != 0) {
                ++cores;
            }
        }
        off += rec->Size;
    }
    return cores > 0 ? std::min(cores, logical) : logical;
#elif defined(__linux__)
    os::cpu_list allowed;
    if (!os::thread_affinity(allowed) || allowed.empty()) {
        return logical;
    }
    std::set<std::pair<int, int>> cores;
    for (int c : allowed) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::ifstream     fc(base + "core_id"), fp(base + "physical_package_id");
        int               core = -1, pkg = -1;
        if (!(fc >> core) || !(fp >> pkg)) {
            continue;
        }
        cores.insert({pkg, core});
    }
    // A CPU whose topology cannot be read must not turn the count into the hyperthreads: the distinct (package, core)
    // pairs of the CPUs that could be read are the floor, which undercounts at worst. Only a machine with no readable
    // topology at all (a container without /sys) falls back to the logical CPUs.
    return cores.empty() ? (int) allowed.size() : (int) cores.size();
#else
    return logical;
#endif
}

struct thread_pool::impl {
    struct active_pool_frame {
        const impl *        pool = nullptr;
        active_pool_frame * prev = nullptr;
    };

    static active_pool_frame *& tls_head() noexcept {
        thread_local active_pool_frame * head = nullptr;
        return head;
    }

    static bool is_active_on_this_thread(const impl * pool) noexcept {
        for (const active_pool_frame * f = tls_head(); f != nullptr; f = f->prev) {
            if (f->pool == pool) {
                return true;
            }
        }
        return false;
    }

    struct active_pool_guard {
        active_pool_frame frame;

        explicit active_pool_guard(const impl * pool) noexcept {
            active_pool_frame *& head = tls_head();
            frame.pool                = pool;
            frame.prev                = head;
            head                      = &frame;
        }

        ~active_pool_guard() noexcept { tls_head() = frame.prev; }

        active_pool_guard(const active_pool_guard &)             = delete;
        active_pool_guard & operator=(const active_pool_guard &) = delete;
    };

    std::vector<std::thread> workers;

    numa::plan plan;
    // the calling thread's affinity, put back when the pool goes away (same thread, as documented)
    std::unique_ptr<os::affinity_guard> caller_guard;

    std::mutex              submit_mtx;  // #2113: serialize concurrent callers (parallel_for / async)
    std::mutex              mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    // written under mtx (so a sleeper's wait sees them), read without it by a thread that spins
    std::atomic<uint64_t>   generation{0};
    std::atomic<bool>       stop{false};
    std::atomic<int>        active{0};  // workers that have not finished the current job
    // how long a thread polls for the next job (a worker) or for the job's end (the caller) before sleeping:
    // MAYA_Q4_POOL_SPIN_US, opt-in (0 by default: sleep at once). Past the spin nothing polls.
    std::atomic<int64_t>    spin_ns{0};

    // the current job
    const std::function<void(int64_t, int64_t)> * fn = nullptr;
    std::function<void(int64_t, int64_t)>         async_fn;
    bool                                          async_live = false;
    int64_t              n        = 0;
    int64_t              chunk    = 1;
    int64_t              n_chunks = 0;
    std::atomic<int64_t> next{0};

    std::mutex         err_mtx;
    std::exception_ptr err;

    // Pins a thread to its slot of the plan; leaves it to the system when the system refused.
    void pin(int i) {
        if ((size_t) i >= plan.cpus.size() || plan.cpus[(size_t) i].empty()) {
            return;
        }
        std::string why;
        os::set_thread_affinity(plan.cpus[(size_t) i], &why);
    }

    void run_chunks() {
        active_pool_guard active_guard(this);
        for (;;) {
            const int64_t c = next.fetch_add(1);
            if (c >= n_chunks) {
                break;
            }
            const int64_t b = c * chunk;
            const int64_t e = std::min(n, b + chunk);
            try {
                (*fn)(b, e);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!err) {
                    err = std::current_exception();
                }
            }
        }
    }

    // a polling loop's pause: the CPU's spin hint where there is one
    static void relax() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    // polls cond for up to spin_ns; true when it held
    template <class F> bool spin_for(F cond) const {
        const int64_t lim = spin_ns.load(std::memory_order_relaxed);
        if (lim <= 0) {
            return cond();
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0;; ++i) {
            if (cond()) {
                return true;
            }
            if ((i & 63) == 63 && std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - t0)
                                          .count() > lim) {
                return cond();
            }
            relax();
        }
    }

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            if (!spin_for([&] {
                    return stop.load(std::memory_order_acquire) || generation.load(std::memory_order_acquire) != seen;
                })) {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&] { return stop.load() || generation.load() != seen; });
            }
            if (stop.load(std::memory_order_acquire)) {
                return;
            }
            seen = generation.load(std::memory_order_acquire);
            run_chunks();
            // only the last worker takes the lock: to wake a caller that sleeps (it checks `active` under the lock,
            // so the notify cannot fall between its check and its wait)
            if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mtx);
                cv_done.notify_one();
            }
        }
    }
};

thread_pool::thread_pool(int n_threads) : thread_pool(n_threads, numa::mode_from_env()) {}

thread_pool::thread_pool(int n_threads, numa::mode pin) : p_(new impl) {
    if (n_threads <= 0) {
        n_threads = physical_core_count();
    }
    n_threads_ = std::max(1, n_threads);
    if (const char * e = std::getenv("MAYA_Q4_POOL_SPIN_US")) {
        char *     end = nullptr;
        const long v   = std::strtol(e, &end, 10);
        if (end != e && *end == '\0' && v >= 0 && v <= 1000000) {
            p_->spin_ns.store((int64_t) v * 1000, std::memory_order_relaxed);
        }
    }

    const numa::mode thread_pin = pin == numa::mode::interleave ? numa::mode::nodes : pin;
    p_->plan                    = numa::make_plan(n_threads_, thread_pin);

    placement_ = p_->plan.note.empty() ? std::to_string(n_threads_) + " threads, not pinned" : p_->plan.note;
    for (const os::cpu_list & c : p_->plan.cpus) {
        if (!c.empty()) {
            ++pinned_;
        }
    }

    // the caller takes slot 0: pin it now, for as long as the pool lives (the pool's constructor runs on the thread
    // that calls parallel_for: q4_ref and the bench do)
    if (pinned_ > 0 && !p_->plan.cpus.empty() && !p_->plan.cpus[0].empty()) {
        p_->caller_guard = std::make_unique<os::affinity_guard>();
        p_->pin(0);
    }

    p_->workers.reserve((size_t) n_threads_ - 1);
    for (int i = 1; i < n_threads_; ++i) {
        p_->workers.emplace_back([this, i] {
            p_->pin(i);
            p_->worker_loop();
        });
    }
}

thread_pool::~thread_pool() {
    if (p_->async_live) {
        try {
            wait_async();
        } catch (...) {
        }
    }
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->stop.store(true, std::memory_order_release);
    }
    p_->cv_start.notify_all();
    for (auto & t : p_->workers) {
        t.join();
    }
}

int thread_pool::worker_cpu(int i) const {
    if (i < 0 || (size_t) i >= p_->plan.cpus.size() || p_->plan.cpus[(size_t) i].empty()) {
        return -1;
    }
    return p_->plan.cpus[(size_t) i].front();
}

void thread_pool::parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk) {
    if (impl::is_active_on_this_thread(p_.get())) {
        if (n > 0) {
            impl::active_pool_guard active_guard(p_.get());
            fn(0, n);
        }
        return;
    }
    std::lock_guard<std::mutex> submit_lk(p_->submit_mtx);
    if (p_->async_live) {
        // Inline wait without re-locking submit_mtx.
        if (!p_->workers.empty()) {
            p_->run_chunks();
            if (!p_->spin_for([&] { return p_->active.load(std::memory_order_acquire) == 0; })) {
                std::unique_lock<std::mutex> lk(p_->mtx);
                p_->cv_done.wait(lk, [&] { return p_->active.load() == 0; });
            }
            p_->fn         = nullptr;
            p_->async_fn   = nullptr;
            p_->async_live = false;
        } else {
            p_->async_live = false;
        }
        if (p_->err) {
            std::exception_ptr e = p_->err;
            p_->err              = nullptr;
            std::rethrow_exception(e);
        }
    }
    if (n <= 0) {
        return;
    }
    min_chunk = std::max<int64_t>(1, min_chunk);
    if (p_->workers.empty() || n <= min_chunk) {
        impl::active_pool_guard active_guard(p_.get());
        fn(0, n);
        return;
    }
    // a few chunks per thread keeps the threads busy when the chunks cost different amounts, and lets a thread whose
    // CPUs are busy leave work to the others (one queue, no per-thread share)
    const int64_t target = (n + (int64_t) n_threads_ * 4 - 1) / ((int64_t) n_threads_ * 4);
    const int64_t chunk  = std::max(min_chunk, target);
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->fn       = &fn;
        p_->n        = n;
        p_->chunk    = chunk;
        p_->n_chunks = (n + chunk - 1) / chunk;
        p_->next.store(0);
        p_->active.store((int) p_->workers.size(), std::memory_order_release);
        p_->err = nullptr;
        p_->generation.fetch_add(1, std::memory_order_release);
    }
    p_->cv_start.notify_all();
    p_->run_chunks();
    if (!p_->spin_for([&] { return p_->active.load(std::memory_order_acquire) == 0; })) {
        std::unique_lock<std::mutex> lk(p_->mtx);
        p_->cv_done.wait(lk, [&] { return p_->active.load() == 0; });
    }
    p_->fn = nullptr;
    if (p_->err) {
        std::exception_ptr e = p_->err;
        p_->err = nullptr;
        std::rethrow_exception(e);
    }
}

void thread_pool::start_async(int64_t n, std::function<void(int64_t, int64_t)> fn, int64_t min_chunk) {
    if (impl::is_active_on_this_thread(p_.get())) {
        if (n > 0) {
            impl::active_pool_guard active_guard(p_.get());
            fn(0, n);
        }
        return;
    }
    std::lock_guard<std::mutex> submit_lk(p_->submit_mtx);
    if (p_->async_live) {
        if (!p_->workers.empty()) {
            p_->run_chunks();
            if (!p_->spin_for([&] { return p_->active.load(std::memory_order_acquire) == 0; })) {
                std::unique_lock<std::mutex> lk(p_->mtx);
                p_->cv_done.wait(lk, [&] { return p_->active.load() == 0; });
            }
            p_->fn         = nullptr;
            p_->async_fn   = nullptr;
            p_->async_live = false;
        } else {
            p_->async_live = false;
        }
        if (p_->err) {
            std::exception_ptr e = p_->err;
            p_->err              = nullptr;
            std::rethrow_exception(e);
        }
    }
    if (n <= 0) {
        return;
    }
    min_chunk = std::max<int64_t>(1, min_chunk);
    if (p_->workers.empty()) {
        p_->err = nullptr;
        try {
            impl::active_pool_guard active_guard(p_.get());
            fn(0, n);
        } catch (...) {
            p_->err = std::current_exception();
        }
        p_->async_live = true;
        return;
    }
    const int64_t nw     = (int64_t) p_->workers.size();
    const int64_t target = (n + nw * 4 - 1) / (nw * 4);
    const int64_t chunk  = std::max(min_chunk, target);
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->async_fn   = std::move(fn);
        p_->fn         = &p_->async_fn;
        p_->n          = n;
        p_->chunk      = chunk;
        p_->n_chunks   = (n + chunk - 1) / chunk;
        p_->next.store(0);
        p_->active.store((int) p_->workers.size(), std::memory_order_release);
        p_->err        = nullptr;
        p_->async_live = true;
        p_->generation.fetch_add(1, std::memory_order_release);
    }
    p_->cv_start.notify_all();
}

void thread_pool::wait_async() {
    if (impl::is_active_on_this_thread(p_.get())) {
        // Guard against self-wait deadlock when called from an active pool worker or inline callback.
        return;
    }
    std::lock_guard<std::mutex> submit_lk(p_->submit_mtx);
    if (!p_->async_live) {
        return;
    }
    if (!p_->workers.empty()) {
        p_->run_chunks();
        if (!p_->spin_for([&] { return p_->active.load(std::memory_order_acquire) == 0; })) {
            std::unique_lock<std::mutex> lk(p_->mtx);
            p_->cv_done.wait(lk, [&] { return p_->active.load() == 0; });
        }
        p_->fn         = nullptr;
        p_->async_fn   = nullptr;
        p_->async_live = false;
    } else {
        p_->async_live = false;
    }
    if (p_->err) {
        std::exception_ptr e = p_->err;
        p_->err              = nullptr;
        std::rethrow_exception(e);
    }
}

}  // namespace q4
