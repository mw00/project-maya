// Regression test for hy4::Summer startup race (src/hy4/hy4_tp.cpp):
// A helper thread that initializes `seen` from `gen_.load()` after thread creation misses the first job when the
// constructor returns and the caller dispatches immediately, deadlocking in the `done_` wait loop.
#include "../src/hy4/hy4_tp.hpp"
#include "../src/hy4/hy4_tp_summer_plan.hpp"
#include "../src/hy4/hy4_kv_quant.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <new>
#include <random>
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

namespace {
std::atomic<size_t> allocations{0};
}  // namespace

// Count the ordinary allocations used by the scratch vectors, including those on helper threads.
// Keep replaceable operator new/delete out-of-line so GCC 14 does not inline std::free()
// against an out-of-line operator new() and trip -Werror=mismatched-new-delete.
#if defined(__GNUC__) || defined(__clang__)
#define HY4_TEST_NOINLINE __attribute__((noinline))
#else
#define HY4_TEST_NOINLINE
#endif

HY4_TEST_NOINLINE void* operator new(size_t n) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
HY4_TEST_NOINLINE void* operator new[](size_t n) { return ::operator new(n); }
HY4_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
HY4_TEST_NOINLINE void operator delete[](void* p) noexcept { ::operator delete(p); }
HY4_TEST_NOINLINE void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
HY4_TEST_NOINLINE void operator delete[](void* p, size_t) noexcept { ::operator delete(p); }

namespace {
constexpr int kThreads = 4;
struct Visit {
    size_t first, last;
    bool f16c;
    std::thread::id thread;
};
Visit visits[kThreads];
std::atomic<int> n_visits{0};

// Each visit is published by Summer's completion barrier. No timers or assumptions about core affinity.
void observe_rows(size_t first, size_t last, bool f16c) {
    const int i = n_visits.fetch_add(1, std::memory_order_relaxed);
    if (i < kThreads) visits[i] = {first, last, f16c, std::this_thread::get_id()};
}

int check_plan() {
    for (int threads = 1; threads <= 32; ++threads) {
        for (size_t rows = 0; rows <= 512; ++rows) {
            const auto p = hy4::plan_sum16(rows, threads);
            CHECK(p.active >= 1 && p.active <= threads);
            CHECK(p.per == (rows < 4 ? rows : (rows + threads - 1) / threads));
            CHECK((size_t) p.active * p.per >= rows);
            CHECK(rows == 0 || (size_t) (p.active - 1) * p.per < rows);
        }
    }
    const auto big = hy4::plan_sum16(SIZE_MAX, 4);
    CHECK(big.per == SIZE_MAX / 4 + 1 && big.active == 4);
    return 0;
}

int check_visits(size_t rows, int threads, bool f16c) {
    const auto plan = hy4::plan_sum16(rows, threads);
    const int n = n_visits.load(std::memory_order_relaxed);
    if (!rows) {
        CHECK(n == 0);
        return 0;
    }
    CHECK(n == plan.active && n <= kThreads);
    if (threads == kThreads && rows >= 16) CHECK(n > 2);   // caller and at least two distinct helpers
    for (int i = 0; i < n; ++i) {
        const auto& v = visits[i];
        CHECK(v.first < v.last && v.first % plan.per == 0);
        CHECK(v.last == std::min(rows, v.first + plan.per));
        CHECK((v.first == 0) == (v.thread == std::this_thread::get_id()));
        CHECK(v.f16c == f16c);
        for (int j = 0; j < i; ++j) {
            CHECK(visits[j].thread != v.thread);
            CHECK(visits[j].last <= v.first || v.last <= visits[j].first);
        }
    }
    return 0;
}

// Padded part strides, distinct row scales and finite binary16 inputs. Include both signs of zero, subnormals,
// halfway cases, cancellation and the 32768 scale boundary. Poison the gaps and both ends of each output.
int check_sum16(hy4::Summer& s, int threads, size_t rows, int cols, int tp, bool hw, bool repeat = false) {
    using namespace hy4::kv_quant;
    constexpr uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0xbc00, 0x3c00, 0x3c01};
    constexpr float scale[] = {1.0f, 0x1p-20f, 0x1p20f, 0.75f, 3.50091f, 0.5f, 16.0f, 0.1f};
    const size_t n = rows * cols, stride = n + 13, sstride = rows + 3;
    std::vector<uint16_t> parts(tp * stride, 0x7e00), out(n + 2, 0x7e00), ref = out;
    std::vector<float> scales(tp * sstride, -123.0f), osc(rows + 2, -1.0f), sref = osc, acc(cols);
    std::mt19937 rng(0x16c);
    for (size_t r = 0; r < rows; ++r) {
        for (int j = 0; j < tp; ++j) {
            float f = scale[(r + 3 * j) % std::size(scale)];
            if (r % 8 <= 3 || r % 8 == 6) f = 1.0f;
            if (r % 8 == 4) f = 0x1p20f;
            if (r % 8 == 5) f = 0x1p-20f;
            scales[j * sstride + r] = f;
            for (int k = 0; k < cols; ++k) {
                const auto bits = rng();
                uint16_t h = (uint16_t) (((bits >> 16) % 0x7c00u) | (bits & 0x8000u));
                switch (r % 8) {
                    case 0:
                        h = j == 0 ? edge[k % std::size(edge)] : (k % std::size(edge) == 1 ? 0x8000 : 0);
                        if (j == 1 && k % std::size(edge) >= 7) h = 0x1000;   // 2^-11
                        break;
                    case 1: h = (k & 1) ? 0x8000 : 0; break;
                    case 2: h = j == 0 ? 0x7800 : 0; break;
                    case 3: h = j == 0 ? 0xf801 : 0; break;
                    case 4: h = (k & 1) ? 0x7bff : 0xfbff; break;
                    case 6: h = j == 0 ? 0x7bff : j == 1 ? 0xfbff : j == 2 ? 1 : 0; break;
                }
                parts[j * stride + r * cols + k] = h;
            }
        }
        // Independent scalar FP32 oracle, using the KV codec's host conversions. Start with part 0 to keep -0.
        float peak = 0.0f;
        for (int k = 0; k < cols; ++k) {
            float a = half_to_float(parts[r * cols + k]) * scales[r];
            for (int j = 1; j < tp; ++j)
                a += half_to_float(parts[j * stride + r * cols + k]) * scales[j * sstride + r];
            acc[k] = a;
            peak = std::max(peak, std::fabs(a));
        }
        float f = 1.0f;
        while (peak > 32768.0f * f) f *= 2.0f;
        sref[r + 1] = f;
        for (int k = 0; k < cols; ++k) ref[1 + r * cols + k] = float_to_half_rn(acc[k] / f);
    }

    if (rows && cols >= 9) {
        CHECK(ref[2] == 0x8000 && ref[3] == 1);
        CHECK(ref[8] == 0x3c00 && ref[9] == 0x3c02);   // ties down and up to even
    }
    if (rows >= 4) CHECK(sref[3] == 1.0f && sref[4] == 2.0f);
    if (rows >= 7 && tp > 2) CHECK(ref[1 + 6 * cols] == 1);   // (+65504 - 65504) + 2^-24

    for (bool scalar : {false, true}) {
        hy4::summer_test::force_scalar = scalar;
        const auto run = [&] {
            std::fill(out.begin() + 1, out.end() - 1, 0x7e00);
            std::fill(osc.begin() + 1, osc.end() - 1, -1.0f);
            n_visits.store(0, std::memory_order_relaxed);
            s.sum16(out.data() + 1, osc.data() + 1, parts.data(), scales.data(), tp, stride, sstride, rows, cols);
        };
        run();   // grow this team's scratch before the measured calls
        const size_t before = allocations.load(std::memory_order_relaxed);
        for (int i = 0; i <= (repeat ? 200 : 0); ++i) {
            if (i) run();
            CHECK(check_visits(rows, threads, hw && !scalar && cols % 8 == 0) == 0);
            CHECK(std::memcmp(out.data(), ref.data(), out.size() * sizeof(uint16_t)) == 0);
            CHECK(std::memcmp(osc.data(), sref.data(), osc.size() * sizeof(float)) == 0);
        }
        CHECK(allocations.load(std::memory_order_relaxed) == before);
    }
    return 0;
}

int test_sum16() {
    CHECK(check_plan() == 0);
    bool hw = false;
#if defined(__x86_64__) && !defined(_MSC_VER)
    hw = __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx2");
#endif
    hy4::summer_test::observe_rows = observe_rows;
    hy4::Summer team(kThreads - 1, {});
    for (int rows : {1, 2, 7, 15, 16, 31, 64, 128, 256})
        for (int cols : {256, 3072})
            for (int tp : {2, 4, 8}) {
                if (check_sum16(team, kThreads, rows, cols, tp, hw, rows == 16 && cols == 3072 && tp == 8)) {
                    std::fprintf(stderr, "sum16: rows=%d cols=%d tp=%d\n", rows, cols, tp);
                    return 1;
                }
            }
    team.windows_solo(true);   // applies only to streaming windows
    for (int rows : {0, 3, 4, 5, 17, 3071, 3072, 3073})
        for (int cols : {7, 8, 9}) CHECK(check_sum16(team, kThreads, rows, cols, 4, hw) == 0);
    CHECK(check_sum16(team, kThreads, 4, 257, 17, hw) == 0);   // natural scalar fallback, more parts than TP8
    hy4::Summer caller(0, {});
    CHECK(check_sum16(caller, 1, 31, 256, 4, hw) == 0);
    std::printf("sum16: 54 shapes, 200 allocation-free repeats per path, native=%s, forced scalar OK\n",
                hw ? "AVX2/F16C" : "scalar");
    return 0;
}
}  // namespace

int main() {
    std::jthread watchdog([](std::stop_token stop) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!stop.stop_requested()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "FAIL: hy4::Summer timed out during dispatch\n");
                std::abort();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });

    // Large enough to trigger multi-helper dispatch (kPerThread default is 3072).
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

    CHECK(test_sum16() == 0);
    std::printf("hy4_tp_summer_test: PASS\n");
    return 0;
}
