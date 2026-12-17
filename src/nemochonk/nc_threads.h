// Project Maya - nemochonk
// A small fixed-size thread pool: parallel_for cuts [0,n) into contiguous chunks run once each.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
namespace nc {
int physical_core_count();
class thread_pool {
  public:
    explicit thread_pool(int n_threads = 0);
    ~thread_pool();
    thread_pool(const thread_pool &) = delete;
    thread_pool & operator=(const thread_pool &) = delete;
    int size() const { return n_threads_; }
    void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk = 1);
  private:
    struct impl;
    std::unique_ptr<impl> p_;
    int n_threads_ = 1;
};
}  // namespace nc
