// Project Maya - qwen4moe
//
// A small fixed-size thread pool for the CPU reference engine. parallel_for cuts a range into contiguous chunks and
// runs every chunk exactly once, on the calling thread or on a worker. The callers write each result to its own
// output slot and never reduce across chunks, so a result does not depend on the number of threads.
//
// Placement (docs/QWEN4MOE_PLAN.md, 3A "NUMA placement"): the default thread count is the machine's physical cores,
// not its hyperthreads, and on a machine with two or more NUMA nodes every thread of the pool is pinned to the CPUs of
// one node (q4_numa.h: MAYA_Q4_NUMA=off|nodes|cores|interleave). The chunks stay in one shared queue that every thread
// pulls from, so a thread whose CPUs another process has taken leaves its chunks to the threads that still run: the
// split is fair under load. The workers sleep on a condition variable between jobs; nothing spins.
//
// Portable C++17: std::thread, std::mutex, std::condition_variable.

#pragma once

#include "q4_numa.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace q4 {

// The physical cores the calling thread may run on: Linux, one per (package, core) of the sysfs topology inside the
// process's affinity; Windows, one per RelationProcessorCore record; elsewhere the logical CPUs.
int physical_core_count();

class thread_pool {
public:
    // n_threads counts the calling thread; 0 picks physical_core_count(). The pinning follows MAYA_Q4_NUMA, read now:
    // on a machine with two or more NUMA nodes the threads are pinned per node, otherwise they are left to the system.
    explicit thread_pool(int n_threads = 0);
    // A pool whose placement is given (the tests and q4_bench_cpu_lane; numa::mode::interleave pins per node).
    thread_pool(int n_threads, numa::mode pin);
    // A pool whose workers are pinned exclusively to the physical cores of a single NUMA node (Linux).
    static std::shared_ptr<thread_pool> for_numa_node(int node, int max_threads = 0);

    ~thread_pool();

    thread_pool(const thread_pool &) = delete;
    thread_pool & operator=(const thread_pool &) = delete;

    int size() const { return n_threads_; }

    // Calls fn(begin, end) over [0, n) in chunks of at least min_chunk indices. Returns when every chunk is done.
    // fn must not call parallel_for on the same pool. An exception thrown by fn is rethrown here (the first one).
    void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk = 1);

    // Asynchronous variant: starts worker threads on fn(begin, end) over [0, n) without blocking the caller.
    // Must be matched with wait_async() before the next parallel_for / start_async call or pool destruction.
    void start_async(int64_t n, std::function<void(int64_t, int64_t)> fn, int64_t min_chunk = 1);
    void wait_async();

    // How the threads are placed, one line ("40 threads, pinned one per physical core over 2 nodes (20/20)"; "8
    // threads, not pinned").
    const std::string & placement() const { return placement_; }

    // The first CPU of the slot of thread i (0 is the calling thread), -1 when that thread is not pinned.
    int worker_cpu(int i) const;

    // Threads the system agreed to pin (0: none).
    int pinned() const { return pinned_; }

private:
    struct impl;
    std::unique_ptr<impl> p_;
    int                   n_threads_ = 1;
    std::string           placement_;
    int                   pinned_     = 0;
};

}  // namespace q4
