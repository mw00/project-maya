#include "nc_threads.h"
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
namespace nc {
int physical_core_count() {
    const int logical = (int) std::max(1u, std::thread::hardware_concurrency());
#if defined(__linux__)
    std::ifstream fc("/sys/devices/system/cpu/online");
    std::set<std::pair<int, int>> cores;
    const int n = (int) std::max(1u, std::thread::hardware_concurrency());
    for (int c = 0; c < n; ++c) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::ifstream f1(base + "core_id"), f2(base + "physical_package_id");
        int core = -1, pkg = -1;
        if ((f1 >> core) && (f2 >> pkg)) { cores.insert({pkg, core}); }
    }
    if (!cores.empty()) { return std::min(logical, (int) cores.size()); }
#endif
    return logical;
}
struct thread_pool::impl {
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_start, cv_done;
    uint64_t generation = 0;
    bool stop = false;
    int active = 0;
    const std::function<void(int64_t, int64_t)> * fn = nullptr;
    int64_t n = 0, chunk = 1, n_chunks = 0;
    std::atomic<int64_t> next{0};
    std::mutex err_mtx;
    std::exception_ptr err;
    void run_chunks() {
        for (;;) {
            const int64_t c = next.fetch_add(1);
            if (c >= n_chunks) { break; }
            const int64_t b = c * chunk;
            const int64_t e = std::min(n, b + chunk);
            try { (*fn)(b, e); }
            catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!err) { err = std::current_exception(); }
            }
        }
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&] { return stop || generation != seen; });
                if (stop) { return; }
                seen = generation;
            }
            run_chunks();
            { std::lock_guard<std::mutex> lk(mtx); if (--active == 0) { cv_done.notify_one(); } }
        }
    }
};
thread_pool::thread_pool(int n_threads) : p_(new impl) {
    if (n_threads <= 0) { n_threads = physical_core_count(); }
    n_threads_ = std::max(1, n_threads);
    p_->workers.reserve((size_t) n_threads_ - 1);
    for (int i = 1; i < n_threads_; ++i) { p_->workers.emplace_back([this] { p_->loop(); }); }
}
thread_pool::~thread_pool() {
    { std::lock_guard<std::mutex> lk(p_->mtx); p_->stop = true; }
    p_->cv_start.notify_all();
    for (auto & t : p_->workers) { t.join(); }
}
void thread_pool::parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk) {
    if (n <= 0) { return; }
    min_chunk = std::max<int64_t>(1, min_chunk);
    if (p_->workers.empty() || n <= min_chunk) { fn(0, n); return; }
    const int64_t target = (n + (int64_t) n_threads_ * 4 - 1) / ((int64_t) n_threads_ * 4);
    const int64_t chunk = std::max(min_chunk, target);
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->fn = &fn; p_->n = n; p_->chunk = chunk; p_->n_chunks = (n + chunk - 1) / chunk;
        p_->next.store(0); p_->active = (int) p_->workers.size(); p_->err = nullptr; ++p_->generation;
    }
    p_->cv_start.notify_all();
    p_->run_chunks();
    {
        std::unique_lock<std::mutex> lk(p_->mtx);
        p_->cv_done.wait(lk, [&] { return p_->active == 0; });
        p_->fn = nullptr;
    }
    if (p_->err) { std::exception_ptr e = p_->err; p_->err = nullptr; std::rethrow_exception(e); }
}
}  // namespace nc
