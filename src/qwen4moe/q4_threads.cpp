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

    std::mutex              mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    uint64_t                generation = 0;
    bool                    stop       = false;
    int                     active     = 0;  // workers that have not finished the current job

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

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&] { return stop || generation != seen; });
                if (stop) {
                    return;
                }
                seen = generation;
            }
            run_chunks();
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (--active == 0) {
                    cv_done.notify_one();
                }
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
        p_->stop = true;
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
    if (p_->async_live) {
        wait_async();
    }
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
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->fn       = &fn;
        p_->n        = n;
        p_->chunk    = chunk;
        p_->n_chunks = (n + chunk - 1) / chunk;
        p_->next.store(0);
        p_->active = (int) p_->workers.size();
        p_->err    = nullptr;
        ++p_->generation;
    }
    p_->cv_start.notify_all();
    p_->run_chunks();
    {
        std::unique_lock<std::mutex> lk(p_->mtx);
        p_->cv_done.wait(lk, [&] { return p_->active == 0; });
        p_->fn = nullptr;
    }
    if (p_->err) {
        std::exception_ptr e = p_->err;
        p_->err = nullptr;
        std::rethrow_exception(e);
    }
}

void thread_pool::start_async(int64_t n, std::function<void(int64_t, int64_t)> fn, int64_t min_chunk) {
    if (p_->async_live) {
        wait_async();
    }
    if (n <= 0) {
        return;
    }
    min_chunk = std::max<int64_t>(1, min_chunk);
    if (p_->workers.empty()) {
        p_->err = nullptr;
        try {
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
        p_->active     = (int) p_->workers.size();
        p_->err        = nullptr;
        p_->async_live = true;
        ++p_->generation;
    }
    p_->cv_start.notify_all();
}

void thread_pool::wait_async() {
    if (!p_->async_live) {
        return;
    }
    if (!p_->workers.empty()) {
        p_->run_chunks();
        std::unique_lock<std::mutex> lk(p_->mtx);
        p_->cv_done.wait(lk, [&] { return p_->active == 0; });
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
