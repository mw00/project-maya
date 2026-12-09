// tests/ds4_pool_test.cpp - maya::ds4::Pool (src/ds4/ds4_pool.hpp): every job of a batch runs once, with its own
// caller's fn, and run() returns only when they are done - one caller, and two threads on one pool at once (#1421).
// No GPU.  Build with -fsanitize=thread (or address) to have the sanitizer watch it too.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <thread>
#include <vector>

#include "../src/ds4/ds4_pool.hpp"

namespace {

std::atomic<int> failures{0};

void fail(const char* what, int a, int b) {
    if (failures.fetch_add(1) < 10) std::fprintf(stderr, "FAIL: %s (%d, %d)\n", what, a, b);
}

// `rounds` batches of 1..64 jobs on the pool: each job's slot in this caller's own array counted once, checked when
// run() returns (a job still running then, or another caller's, shows as a count that is not 1)
void caller(maya::ds4::Pool& pool, int rounds, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<std::atomic<int>> hit(64);
    for (int r = 0; r < rounds && failures.load() == 0; ++r) {
        const int n = 1 + (int) (rng() % 64);
        for (int i = 0; i < 64; ++i) hit[(size_t) i].store(0);
        pool.run(n, [&](int i) {
            if (i < 0 || i >= n) {
                fail("job index out of the batch", i, n);
                return;
            }
            if ((i & 7) == 0) std::this_thread::yield();   // (some jobs slower: the batch's end is not the order)
            hit[(size_t) i].fetch_add(1);
        });
        for (int i = 0; i < 64; ++i) {
            const int h = hit[(size_t) i].load();
            if (h != (i < n ? 1 : 0)) fail("a job ran not exactly once (job, count)", i, h);
        }
    }
}

bool within(std::thread& t, std::atomic<bool>& done, int seconds) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!done.load() && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (!done.load()) return false;
    t.join();
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 20000;
    {   // one caller, short spins (the workers sleep and wake between batches) and long ones
        for (int spin : {0, 50, 200}) {
            maya::ds4::Pool pool(7, {}, spin);
            caller(pool, rounds, 1u + (unsigned) spin);
        }
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: one caller ok\n");
    }
    {   // two threads on one pool at once, as two GPU threads' copies could
        maya::ds4::Pool pool(7, {}, 50);
        std::atomic<bool> d0{false}, d1{false};
        std::thread a([&] { caller(pool, rounds, 7u); d0 = true; });
        std::thread b([&] { caller(pool, rounds, 11u); d1 = true; });
        if (!within(a, d0, 120) || !within(b, d1, 120)) {
            std::fprintf(stderr, "FAIL: two callers on one pool did not finish in 120 s (a batch never ended)\n");
            std::fflush(stderr);
            std::_Exit(2);
        }
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: two callers ok\n");
    }
    return 0;
}
