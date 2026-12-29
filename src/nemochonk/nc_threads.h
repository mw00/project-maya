// Project Maya - nemochonk
// Spin-then-park lock-free ticket thread pool with optional CPU pinning & NUMA topology helpers.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
namespace nc {
int physical_core_count();
// Returns one list of physical CPU IDs per active NUMA node (1 entry on single-socket or non-Linux systems).
// Interleaves physical CPUs across L3/CCD groups on Linux so partial thread counts use every chiplet's memory BW.
// Respects process CPU affinity, MAYA_NC_NUMA=0 (forces single node), and MAYA_NC_CPU_LANE_SPREAD=0.
std::vector<std::vector<int>> numa_physical_cpus();

// Reorders `allowed` CPU IDs according to a comma-separated list (MAYA_NC_CPU_LANE_CPUS):
// keeps only allowed IDs, ignores duplicates/disallowed entries, and appends unlisted allowed CPUs in order.
std::vector<int> apply_cpu_lane_order(const std::vector<int> & allowed, const char * env_list);

class thread_pool {
  public:
    explicit thread_pool(int n_threads = 0, const std::vector<int> & pin_cpus = {}, int spin_us = 200,
                         bool caller_helps = true);
    ~thread_pool();
    thread_pool(const thread_pool &) = delete;
    thread_pool & operator=(const thread_pool &) = delete;
    int size() const { return n_threads_; }
    void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk = 1);
    // Split start/help/wait for launching multiple per-NUMA-node pools concurrently without extra threads.
    // Pass min_chunk == 0 for dynamic 1-item-per-ticket scheduling (best for uneven MoE job costs).
    void start(int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk = 1);
    void help();
    void wait();
  private:
    struct impl;
    std::unique_ptr<impl> p_;
    int n_threads_ = 1;
};
// Parallel CPU FP16 AllReduce sum (out[i] = clamp_f16(sum_d ins[d][i])), runtime-dispatched AVX2+F16C with portable fallback.
void f16_allreduce_sum_cpu(thread_pool & pool, const uint16_t * const * ins, int n_devs, uint16_t * out, size_t n);
// Parallel CPU block-256 INT8 AllReduce sum (each block has 256 int8 q + 1 float scale).
void i8_blk256_allreduce_sum_cpu(thread_pool & pool, const int8_t * const * q_ins, const float * const * s_ins,
                                 int n_devs, int8_t * q_out, float * s_out, size_t blk0, size_t n_blks);
}  // namespace nc
