// Regression test for hy4::Summer startup race (src/hy4/hy4_tp.cpp):
// A helper thread that initializes `seen` from `gen_.load()` after thread creation misses the first job when the
// constructor returns and the caller dispatches immediately, deadlocking in the `done_` wait loop.
#include "../src/hy4/hy4_tp.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);  \
            return 1;                                                             \
        }                                                                         \
    } while (0)

namespace hy4 {
void unpin_this_thread() {}
}  // namespace hy4

int main() {
    std::atomic<bool> done{false};
    std::thread watchdog([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (!done.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "FAIL: hy4::Summer deadlocked on immediate first dispatch after construction\n");
                std::abort();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });

    // Large enough to trigger multi-helper dispatch (kPerThread default is 2048).
    constexpr size_t kN = 16384;
    constexpr int kParts = 4;
    std::vector<float> parts((size_t) kParts * kN);
    for (int p = 0; p < kParts; ++p)
        for (size_t i = 0; i < kN; ++i)
            parts[(size_t) p * kN + i] = (float) (p + 1) * 0.25f + (float) (i & 31) * 0.01f;
    std::vector<float> dst(kN, 0.0f);

    // 250 rapid construct + immediate sum() cycles without sleeping between constructor and first job.
    for (int iter = 0; iter < 250; ++iter) {
        hy4::Summer s(3, {});
        s.sum(dst.data(), parts.data(), kParts, kN, kN);
        if (iter == 0 || iter == 249) {
            for (size_t i = 0; i < kN; ++i) {
                float ref = 0.0f;
                for (int p = 0; p < kParts; ++p) ref += parts[(size_t) p * kN + i];
                CHECK(std::memcmp(&dst[i], &ref, sizeof(float)) == 0);
            }
        }
    }

    // Immediate add() dispatch (kAddTeam = 65536 triggers helpers).
    constexpr size_t kAddN = 65536;
    std::vector<float> a(kAddN, 1.5f), b(kAddN, 2.25f), out(kAddN, 0.0f);
    for (int iter = 0; iter < 20; ++iter) {
        hy4::Summer s(2, {});
        s.add(out.data(), a.data(), kAddN, true);
        s.add(out.data(), b.data(), kAddN, false);
        CHECK(out[0] == 3.75f && out[kAddN - 1] == 3.75f);
    }

    // Immediate stream() dispatch with pre-ready flags.
    {
        hy4::Summer s(3, {});
        volatile unsigned flags[kParts] = {1u, 1u, 1u, 1u};
        const bool ok = s.stream(dst.data(), parts.data(), kParts, kN, kN, 0, 0, flags, 1, 1u, [] { return false; });
        CHECK(ok);
        for (size_t i = 0; i < kN; ++i) {
            float ref = 0.0f;
            for (int p = 0; p < kParts; ++p) ref += parts[(size_t) p * kN + i];
            CHECK(std::memcmp(&dst[i], &ref, sizeof(float)) == 0);
        }
    }

    done.store(true, std::memory_order_release);
    watchdog.join();
    std::printf("hy4_tp_summer_test: PASS\n");
    return 0;
}
