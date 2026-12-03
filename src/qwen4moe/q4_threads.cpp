// Project Maya - qwen4moe
//
// Thread pool of the CPU reference engine (see q4_threads.h).

#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace q4 {

struct thread_pool::impl {
    std::vector<std::thread> workers;

    std::mutex              mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    uint64_t                generation = 0;
    bool                    stop       = false;
    int                     active     = 0;  // workers that have not finished the current job

    // the current job
    const std::function<void(int64_t, int64_t)> * fn = nullptr;
    int64_t              n        = 0;
    int64_t              chunk    = 1;
    int64_t              n_chunks = 0;
    std::atomic<int64_t> next{0};

    std::mutex         err_mtx;
    std::exception_ptr err;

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

thread_pool::thread_pool(int n_threads) : p_(new impl) {
    if (n_threads <= 0) {
        n_threads = (int) std::thread::hardware_concurrency();
    }
    n_threads_ = std::max(1, n_threads);
    p_->workers.reserve((size_t) n_threads_ - 1);
    for (int i = 1; i < n_threads_; ++i) {
        p_->workers.emplace_back([this] { p_->worker_loop(); });
    }
}

thread_pool::~thread_pool() {
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->stop = true;
    }
    p_->cv_start.notify_all();
    for (auto & t : p_->workers) {
        t.join();
    }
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
    // a few chunks per thread keeps the threads busy when the chunks cost different amounts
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

}  // namespace q4
