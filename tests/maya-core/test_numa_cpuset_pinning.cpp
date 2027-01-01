// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
#include "src/exec/numa_cpuset_policy.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <numeric>
#include <utility>
#include <vector>

#if defined(__linux__)
#include "q4_os.h"
#include "src/exec/expert_pool.h"

#include <cerrno>
#include <memory>
#include <sched.h>
#include <thread>
#endif

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

// Two sockets with 40 cores each. Siblings are 40 IDs apart within a socket.
std::pair<int, int> topology(int cpu) {
    return {cpu / 80, cpu % 40};
}

#if defined(__linux__)
int check_worker(int requested, int expected_cpu) {
    maya::exec::ExpertWorkerPool pool(requested, true);
    CHECK(pool.size() == 2);
    CHECK(pool.pinned_workers() == 1);
    q4::os::cpu_list pinned;
    pool.run_workers([&](int wid, int) {
        if (wid == 1) q4::os::thread_affinity(pinned);
    });
    CHECK(pinned == std::vector<int>{expected_cpu});
    return 0;
}

int check_restricted(const maya::exec::NumaCoreLayout &initial, int last, std::size_t bytes, cpu_set_t *mask) {
    CPU_ZERO_S(bytes, mask);
    CPU_SET_S(last, bytes, mask);
    if (::sched_setaffinity(0, bytes, mask) != 0) {
        CHECK(errno == EPERM || errno == EACCES);
        std::printf("Affinity changes denied, skipping restricted worker checks\n");
        return 0;
    }

    const auto one = maya::exec::discover_numa_physical_cores();
    CHECK(one.physical_cpus.size() == 1);
    CHECK(one.slot(0).cpu_id == last);
    maya::exec::ExpertWorkerPool single(0, true);
    CHECK(single.size() == 1);
    CHECK(single.pinned_workers() == 0);
    int caller = -1;
    single.run_workers([&](int wid, int) { caller = wid; });
    CHECK(caller == 0);
    CHECK(check_worker(2, last) == 0);  // Explicit count wraps to the only allowed CPU.

    if (initial.physical_cpus.size() >= 2) {
        CPU_ZERO_S(bytes, mask);
        CPU_SET_S(initial.slot(0).cpu_id, bytes, mask);
        CPU_SET_S(initial.slot(1).cpu_id, bytes, mask);
        CHECK(::sched_setaffinity(0, bytes, mask) == 0);
        CHECK(check_worker(0, initial.slot(1).cpu_id) == 0);
    }
    return 0;
}

int check_live_affinity() {
    auto release = [](cpu_set_t *set) { CPU_FREE(set); };
    std::unique_ptr<cpu_set_t, decltype(release)> mask(nullptr, release);
    int count = CPU_SETSIZE;
    std::size_t bytes = 0;
    for (;;) {
        bytes = CPU_ALLOC_SIZE(count);
        mask.reset(CPU_ALLOC(count));
        CHECK(mask);
        CPU_ZERO_S(bytes, mask.get());
        if (::sched_getaffinity(0, bytes, mask.get()) == 0) break;
        CHECK(errno == EINVAL && count < (1 << 22));
        count *= 2;
    }

    std::vector<int> allowed;
    for (int cpu = 0; cpu < count; ++cpu) {
        if (CPU_ISSET_S(cpu, bytes, mask.get())) allowed.push_back(cpu);
    }
    CHECK(!allowed.empty());
    const auto layout = maya::exec::discover_numa_physical_cores();
    CHECK(!layout.physical_cpus.empty());
    for (const auto &target : layout.physical_cpus) {
        CHECK(std::binary_search(allowed.begin(), allowed.end(), target.cpu_id));
    }

    // On Linux pid 0 targets only the calling thread. Leave the runner's mask intact.
    int result = 1;
    std::thread probe([&] { result = check_restricted(layout, allowed.back(), bytes, mask.get()); });
    probe.join();
    CHECK(result == 0);
    q4::os::cpu_list after;
    CHECK(q4::os::thread_affinity(after) && after == allowed);
    return 0;
}
#endif

}  // namespace

int main() {
    using maya::exec::select_numa_physical_cores;
    std::vector<int> cpus(160);
    std::iota(cpus.begin(), cpus.end(), 0);
    const auto full = select_numa_physical_cores(cpus, topology);
    CHECK(full.numa_nodes == 2);
    CHECK(full.physical_cpus.size() == 80);
    CHECK(full.auto_threads(16) == 64);
    for (int core = 0; core < 40; ++core) {
        const auto i = static_cast<std::size_t>(2 * core);
        CHECK(full.slot(i).cpu_id == core && full.slot(i).node == 0);
        CHECK(full.slot(i + 1).cpu_id == 80 + core && full.slot(i + 1).node == 1);
    }

    const std::vector<int> upper(cpus.begin() + 80, cpus.end());
    const auto socket = select_numa_physical_cores(upper, topology);
    CHECK(socket.numa_nodes == 1);
    CHECK(socket.physical_cpus.size() == 40);
    CHECK(socket.auto_threads(16) == 40);
    for (std::size_t i = 0; i < socket.physical_cpus.size(); ++i) {
        CHECK(socket.slot(i).cpu_id == 80 + static_cast<int>(i));
        CHECK(socket.slot(i).node == 1);
    }

    const auto siblings = select_numa_physical_cores({40, 41, 120, 121}, topology);
    CHECK(siblings.physical_cpus.size() == 4);
    CHECK(siblings.slot(0).cpu_id == 40 && siblings.slot(1).cpu_id == 120);
    CHECK(siblings.slot(2).cpu_id == 41 && siblings.slot(3).cpu_id == 121);

    const std::vector<int> sparse{2, 6, 42, 53, 88, 128, 131};
    const auto uneven = select_numa_physical_cores(sparse, topology);
    const std::vector<int> expected{2, 88, 6, 131, 53};
    CHECK(uneven.physical_cpus.size() == expected.size());
    CHECK(uneven.slot(0).cpu_id == expected.front());
    for (std::size_t i = 0; i < 63; ++i) {
        const auto worker = uneven.slot(1 + i);
        CHECK(worker.cpu_id == expected[(1 + i) % expected.size()]);
        CHECK(worker.node == topology(worker.cpu_id).first);
        CHECK(std::binary_search(sparse.begin(), sparse.end(), worker.cpu_id));
    }

    const auto high = select_numa_physical_cores({1024, 4097}, [](int cpu) { return std::make_pair(0, cpu); });
    CHECK(high.physical_cpus.size() == 2);
    CHECK(high.slot(0).cpu_id == 1024 && high.slot(1).cpu_id == 4097);
    const auto one = select_numa_physical_cores({159}, topology);
    CHECK(one.physical_cpus.size() == 1);
    CHECK(one.auto_threads(16) == 1);
    CHECK(one.slot(0).cpu_id == 159 && one.slot(1).cpu_id == 159);
    const auto empty = select_numa_physical_cores({}, topology);
    CHECK(empty.physical_cpus.empty());
    CHECK(empty.auto_threads(16) == 16);
    CHECK(empty.slot(0).cpu_id == -1 && empty.slot(1).cpu_id == -1);

#if defined(__linux__)
    CHECK(check_live_affinity() == 0);
#endif
    return 0;
}
