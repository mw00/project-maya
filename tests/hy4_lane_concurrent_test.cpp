// tests/hy4_lane_concurrent_test.cpp - verify hy4::Lane::parallel_for is thread-safe across concurrent callers
// (regression test for multi-GPU stage_worker threads concurrently staging unpinned experts).
#include "hy4_lane.hpp"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

int main() {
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
