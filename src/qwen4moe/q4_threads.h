// Project Maya - qwen4moe
//
// A small fixed-size thread pool for the CPU reference engine. parallel_for cuts a range into contiguous chunks and
// runs every chunk exactly once, on the calling thread or on a worker. The callers write each result to its own
// output slot and never reduce across chunks, so a result does not depend on the number of threads.
//
// Portable C++17: std::thread, std::mutex, std::condition_variable.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace q4 {

class thread_pool {
public:
    // n_threads counts the calling thread; 0 picks std::thread::hardware_concurrency()
    explicit thread_pool(int n_threads = 0);
    ~thread_pool();

    thread_pool(const thread_pool &) = delete;
    thread_pool & operator=(const thread_pool &) = delete;

    int size() const { return n_threads_; }

    // Calls fn(begin, end) over [0, n) in chunks of at least min_chunk indices. Returns when every chunk is done.
    // fn must not call parallel_for on the same pool. An exception thrown by fn is rethrown here (the first one).
    void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk = 1);

private:
    struct impl;
    std::unique_ptr<impl> p_;
    int                   n_threads_ = 1;
};

}  // namespace q4
