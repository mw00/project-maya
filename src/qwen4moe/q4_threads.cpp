// Project Maya - qwen4moe
//
// Thread pool of the CPU reference engine (see q4_threads.h): the physical-core thread count, the per-node pinning of
// the threads (q4_numa.h) and the chunk queue they share.

#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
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
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#    include <immintrin.h>
#    define Q4_CPU_PAUSE() _mm_pause()
#else
#    define Q4_CPU_PAUSE() ((void) 0)
#endif

namespace q4 {

int physical_core_count() {
    const int logical = (int) std::max(1u, std::thread::hardware_concurrency());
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
    int cores = 0;
    for (DWORD off = 0; off < len;) {
        auto * rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (rec->Size == 0) {
            break;
        }
        ++cores;
        off += rec->Size;
    }
    return cores > 0 ? std::min(cores, logical) : logical;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        return logical;
    }
    std::set<std::pair<int, int>> cores;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set)) {
            continue;
        }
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
    return cores.empty() ? logical : (int) cores.size();
#else
    return logical;
#endif
}

struct thread_pool::impl {
    std::vector<std::thread> workers;

    numa::plan plan;
    // the calling thread's affinity, put back when the pool goes away (same thread, as documented)
    std::unique_ptr<os::affinity_guard> caller_guard;

    struct alignas(64) worker_slot {
        std::atomic<uint64_t> done{0};
    };
    std::unique_ptr<worker_slot[]> slots;

    std::mutex              mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    alignas(64) std::atomic<uint64_t> generation{0};
    std::atomic<bool>                 stop{false};
    alignas(64) std::atomic<int>      n_sleeping{0};       // workers parked on cv_start
    alignas(64) std::atomic<bool>     caller_sleeping{false};

    // the current job (read-only by workers after generation release)
    alignas(64) const std::function<void(int64_t, int64_t)> * fn = nullptr;
    int64_t                           n        = 0;
    int64_t                           chunk    = 1;
    int64_t                           n_chunks = 0;
    int64_t                           n_static = 0;
    alignas(64) std::atomic<int64_t>  next{0};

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

    void run_chunks(int tid) {
        // Static first chunk avoids atomic fetch_add contention across NUMA sockets when n_chunks <= n_threads.
        if ((int64_t) tid < n_static) {
            const int64_t b = (int64_t) tid * chunk;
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
        if (n_static >= n_chunks) {
            return;
        }
        for (;;) {
            const int64_t c = next.fetch_add(1, std::memory_order_relaxed);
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

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            // Brief spin (~300-600 us) catches consecutive layer calls in ~1 us without futex wake latency,
            // then parks cleanly on cv_start so idle servers use 0% CPU.
            uint64_t g = generation.load(std::memory_order_acquire);
            if (g == seen && !stop.load(std::memory_order_relaxed)) {
                for (int sp = 0; sp < 16384; ++sp) {
                    Q4_CPU_PAUSE();
                    g = generation.load(std::memory_order_acquire);
                    if (g != seen || stop.load(std::memory_order_relaxed)) {
                        break;
                    }
                }
            }
            if (g == seen && !stop.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mtx);
                n_sleeping.fetch_add(1, std::memory_order_seq_cst);
                cv_start.wait(lk, [&] {
                    return stop.load(std::memory_order_seq_cst) ||
                           generation.load(std::memory_order_seq_cst) != seen;
                });
                n_sleeping.fetch_sub(1, std::memory_order_relaxed);
                g = generation.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire)) {
                return;
            }
            seen = g;
            run_chunks(tid);
            slots[(size_t) tid].done.store(seen, std::memory_order_seq_cst);
            if (caller_sleeping.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mtx);
                cv_done.notify_one();
            }
        }
    }
};

thread_pool::thread_pool(int n_threads) : thread_pool(n_threads, numa::mode_from_env()) {}

thread_pool::thread_pool(int n_threads, numa::mode pin, bool pin_caller) : p_(new impl) {
    if (n_threads <= 0) {
        n_threads = physical_core_count();
    }
    n_threads_ = std::max(1, n_threads);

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
    if (pin_caller && pinned_ > 0 && !p_->plan.cpus.empty() && !p_->plan.cpus[0].empty()) {
        p_->caller_guard = std::make_unique<os::affinity_guard>();
        p_->pin(0);
    }

    p_->slots.reset(new impl::worker_slot[(size_t) n_threads_]);
    p_->workers.reserve((size_t) n_threads_ - 1);
    for (int i = 1; i < n_threads_; ++i) {
        p_->workers.emplace_back([this, i] {
            p_->pin(i);
            p_->worker_loop(i);
        });
    }
}

thread_pool::~thread_pool() {
    p_->stop.store(true, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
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
    if (n <= 0) {
        return;
    }
    min_chunk = std::max<int64_t>(1, min_chunk);
    if (p_->workers.empty() || n <= min_chunk) {
        fn(0, n);
        return;
    }
    // a few chunks per thread keeps the threads busy when the chunks cost different amounts, and lets a thread whose
    // CPUs are busy leave work to the others (one queue, no per-thread share)
    const int64_t target = (n + (int64_t) n_threads_ * 4 - 1) / ((int64_t) n_threads_ * 4);
    const int64_t chunk  = std::max(min_chunk, target);
    p_->fn       = &fn;
    p_->n        = n;
    p_->chunk    = chunk;
    p_->n_chunks = (n + chunk - 1) / chunk;
    p_->n_static = std::min<int64_t>((int64_t) n_threads_, p_->n_chunks);
    p_->next.store(p_->n_static, std::memory_order_relaxed);
    p_->err = nullptr;
    const uint64_t g = p_->generation.fetch_add(1, std::memory_order_seq_cst) + 1u;
    if (p_->n_sleeping.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->cv_start.notify_all();
    }
    p_->run_chunks(0);
    auto all_done = [&](std::memory_order mo) {
        for (int i = 1; i < n_threads_; ++i) {
            if (p_->slots[(size_t) i].done.load(mo) != g) {
                return false;
            }
        }
        return true;
    };
    if (!all_done(std::memory_order_acquire)) {
        for (int sp = 0; sp < 16384; ++sp) {
            if (all_done(std::memory_order_acquire)) {
                break;
            }
            Q4_CPU_PAUSE();
        }
    }
    if (!all_done(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lk(p_->mtx);
        p_->caller_sleeping.store(true, std::memory_order_seq_cst);
        p_->cv_done.wait(lk, [&] { return all_done(std::memory_order_seq_cst); });
        p_->caller_sleeping.store(false, std::memory_order_relaxed);
    }
    p_->fn = nullptr;
    if (p_->err) {
        std::exception_ptr e = p_->err;
        p_->err = nullptr;
        std::rethrow_exception(e);
    }
}

}  // namespace q4
