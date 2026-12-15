// tests/hy4_lane_concurrent_test.cpp - verify hy4::Lane::parallel_for is thread-safe across concurrent callers
// (regression test for multi-GPU stage_worker threads concurrently staging unpinned experts).
#include "hy4_lane.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

// HY4_LANE_SPLIT: a list of items a core - every thread of the lane takes part, whatever the number of its list.  As many
// items as threads, one named to each list, and an item ends only when all are taken: a thread that sits a job out (its
// list taken for a NUMA node, say) leaves one waiting until the time is up.  With every item in one list as well: the
// others have to come and help
static int split_lists() {
#if defined(__linux__)
    setenv("HY4_LANE_SPLIT", "1", 1);
    setenv("HY4_LANE_RESERVE", "0", 1);   // (no core left to other programs)
    const int want = std::max(1, std::min(32, hy4::Lane::cpus() / 2));
    hy4::Lane lane(want - 1);
    const int n = lane.slots();
    if (n < 2) {
        std::printf("hy4_lane_concurrent_test: no list a core with %d threads here, skipped\n", want);
        return 0;
    }
    int bad = 0;
    for (int kind = 0; kind < 2; ++kind) {
        std::vector<int> list((size_t) n, 0);
        for (int i = 0; kind == 0 && i < n; ++i) list[(size_t) i] = i;
        size_t least = (size_t) n;
        for (int r = 0; r < 20 && least == (size_t) n; ++r) {
            std::mutex mu;
            std::set<std::thread::id> who;
            std::atomic<int> in{0};
            std::atomic<bool> late{false};
            const auto t0 = std::chrono::steady_clock::now();
            lane.parallel_for(n, [&](int) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    who.insert(std::this_thread::get_id());
                }
                in.fetch_add(1);
                while (in.load() < n && !late.load()) {
                    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) late.store(true);
                    std::this_thread::yield();
                }
            }, &list);
            least = std::min(least, who.size());
        }
        std::printf("hy4_lane_concurrent_test: HY4_LANE_SPLIT, %d lists, the items %s: %zu of %d threads take part\n", n,
                    kind == 0 ? "one a list" : "all in one", least, n);
        bad += least != (size_t) n;
    }
    return bad;
#else
    return 0;
#endif
}

int main() {
    if (split_lists() != 0) {
        std::fprintf(stderr, "hy4_lane_concurrent_test: FAIL (threads of the lane sit out a job with HY4_LANE_SPLIT)\n");
        return 1;
    }
    hy4::Lane lane(4);
    constexpr int kCallers = 4;
    constexpr int kRounds = 400;
    constexpr int kItems = 32;

    std::atomic<int> failures{0};
    std::vector<std::thread> callers;
    callers.reserve(kCallers);
    for (int c = 0; c < kCallers; ++c) {
        callers.emplace_back([&, c]() {
            std::vector<int> seen(kItems, 0);
            for (int r = 0; r < kRounds; ++r) {
                std::fill(seen.begin(), seen.end(), 0);
                const int tag = (c + 1) * 100000 + r;
                lane.parallel_for(kItems, [&](int i) {
                    seen[(size_t) i] = tag + i;
                });
                for (int i = 0; i < kItems; ++i) {
                    if (seen[(size_t) i] != tag + i) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        });
    }
    for (auto& t : callers) t.join();

    if (failures.load() != 0) {
        std::fprintf(stderr, "hy4_lane_concurrent_test: FAIL (%d mismatches)\n", failures.load());
        return 1;
    }
    std::printf("hy4_lane_concurrent_test: PASS (%d callers x %d rounds x %d items)\n", kCallers, kRounds, kItems);
    return 0;
}
