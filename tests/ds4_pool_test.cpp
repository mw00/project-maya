// tests/ds4_pool_test.cpp - maya::ds4::Pool (src/ds4/ds4_pool.hpp): every job of a batch runs once, with its own
// caller's fn, and run() returns only when they are done - one caller, and two threads on one pool at once (#1421).
// No GPU.  Build with -fsanitize=thread (or address) to have the sanitizer watch it too.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../src/ds4/ds4_pool.hpp"

namespace {

std::atomic<int> failures{0};

void fail(const char* what, int a, int b) {
    if (failures.fetch_add(1) < 10) std::fprintf(stderr, "FAIL: %s (%d, %d)\n", what, a, b);
}

uint8_t pat_byte(size_t i) {
    uint64_t x = (uint64_t) (i + 1) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    return (uint8_t) ((x * 0xBF58476D1CE4E5B9ull) >> 56);
}

void test_io_queue(bool iocp_direct) {
    namespace os = maya::ds4::os;
    const size_t file_sz = 131072 + 777;
    std::vector<uint8_t> data(file_sz);
    for (size_t i = 0; i < file_sz; ++i) data[i] = pat_byte(i);

    const std::string tag = std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string path = "ds4_pool_test_io." + tag + (iocp_direct ? ".iocp" : ".std") + ".bin";
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) { fail("fopen test file", iocp_direct ? 1 : 0, 0); return; }
        const size_t w = std::fwrite(data.data(), 1, data.size(), f);
        std::fclose(f);
        if (w != data.size()) { std::remove(path.c_str()); fail("fwrite test file", (int) w, (int) data.size()); return; }
    }

    const os::fd_t fd = os::open_par(path);
    const os::fd_t dfd = os::open_direct_par(path);
    if (fd == os::kBadFd) {
        if (dfd != os::kBadFd) os::close_fd(dfd);
        std::remove(path.c_str());
        fail("open_par", iocp_direct ? 1 : 0, 0);
        return;
    }

    // Direct overlapped unbuffered read check (misaligned offset + multi-page span) when dfd is available.
    if (dfd != os::kBadFd) {
        const uint64_t off = 517, len = 17003;
        const uint64_t span = os::direct_span(off, len);
        std::vector<uint8_t> raw((size_t) span + os::kDirectAlign);
        uint8_t* aligned = (uint8_t*) (((uintptr_t) raw.data() + os::kDirectAlign - 1) & ~(uintptr_t) (os::kDirectAlign - 1));
        if (!os::pread_direct(dfd, aligned, len, off)) {
            fail("pread_direct failed", (int) off, (int) len);
        } else if (std::memcmp(aligned + off % os::kDirectAlign, data.data() + off, (size_t) len) != 0) {
            fail("pread_direct byte mismatch", (int) off, (int) len);
        }
    }

    {
        maya::ds4::IoQueue io(4, iocp_direct);
#if defined(_WIN32)
        if (iocp_direct && !io.iocp_active()) fail("expected Windows IOCP active", 1, 0);
#endif
        constexpr int kJobs = 12;
        std::vector<std::vector<uint8_t>> raws(kJobs);
        std::vector<uint8_t*> dsts(kJobs, nullptr);
        std::vector<uint64_t> offs(kJobs), lens(kJobs);
        std::vector<bool> is_mem(kJobs, false);
        std::vector<maya::ds4::IoQueue::Job> jobs(kJobs);
        std::atomic<int> left{kJobs};
        std::atomic<bool> bad{false};
        for (int i = 0; i < kJobs; ++i) {
            offs[i] = (uint64_t) (313 + i * 7919);
            lens[i] = (uint64_t) (4321 + (i % 5) * 2048);
            is_mem[i] = (i % 3 == 0);   // mix memory copies (routed to mem_loop under IOCP) and file reads
            const uint64_t span = os::direct_span(offs[i], lens[i]);
            raws[i].resize((size_t) span + os::kDirectAlign);
            dsts[i] = (uint8_t*) (((uintptr_t) raws[i].data() + os::kDirectAlign - 1) & ~(uintptr_t) (os::kDirectAlign - 1));
            auto& j = jobs[i];
            j.fd = fd;
            j.dfd = dfd;
            j.off = offs[i];
            j.len = lens[i];
            j.dst = dsts[i];
            j.left = &left;
            j.bad = &bad;
            if (is_mem[i]) j.mem = data.data() + offs[i];
        }
        // Push first half as demand and second half as prefetch.
        io.push(jobs.data(), kJobs / 2);
        io.push_prefetch(jobs.data() + kJobs / 2, kJobs - kJobs / 2);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (left.load(std::memory_order_acquire) > 0 && std::chrono::steady_clock::now() < deadline)
            io.wait_any(200);
        if (left.load() != 0 || bad.load()) fail("IoQueue jobs did not complete cleanly", left.load(), bad.load() ? 1 : 0);
        for (int i = 0; i < kJobs; ++i) {
            const uint64_t lead = is_mem[i] ? 0 : (offs[i] % os::kDirectAlign);
            if (std::memcmp(dsts[i] + lead, data.data() + offs[i], (size_t) lens[i]) != 0)
                fail("IoQueue byte mismatch", i, is_mem[i] ? 1 : 0);
        }
#if defined(_WIN32)
        if (iocp_direct && dfd != os::kBadFd && io.direct_bytes() == 0)
            fail("expected direct_bytes > 0 under Windows IOCP", 0, 0);
#endif
        io.clear_prefetch();
    }

    if (dfd != os::kBadFd) os::close_fd(dfd);
    os::close_fd(fd);
    std::remove(path.c_str());
}

enum class CallMode { kRun, kStartHelpWait, kStartWaitOnly, kMixed };

// `rounds` batches of 0..64 jobs on the pool: each job's slot in this caller's own array counted once, checked when
// the batch finishes (a job still running then, or another caller's, shows as a count that is not 1).
// Stack-allocated std::function goes out of scope immediately after each batch to catch UAF under ASan/TSan.
void caller_mode(maya::ds4::Pool& pool, int rounds, unsigned seed, CallMode mode) {
    std::mt19937 rng(seed);
    std::vector<std::atomic<int>> hit(64);
    for (int r = 0; r < rounds && failures.load() == 0; ++r) {
        const bool allow_zero = (mode != CallMode::kRun);
        const int n = (allow_zero && (r & 15) == 0) ? 0 : (1 + (int) (rng() % 64));
        for (int i = 0; i < 64; ++i) hit[(size_t) i].store(0, std::memory_order_relaxed);
        const int expected_tag = (int) (seed * 131u + (unsigned) r * 17u + 1u);
        {
            auto guard = std::make_unique<int>(expected_tag);
            std::function<void(int)> fn = [&, tag_ptr = guard.get(), expected_tag, n](int i) {
                if (*tag_ptr != expected_tag) {
                    fail("captured state mismatch or UAF", *tag_ptr, expected_tag);
                    return;
                }
                if (i < 0 || i >= n) {
                    fail("job index out of the batch", i, n);
                    return;
                }
                if ((i & 7) == 0) std::this_thread::yield();
                hit[(size_t) i].fetch_add(1, std::memory_order_relaxed);
            };
            const CallMode m = mode == CallMode::kMixed
                                   ? (r % 3 == 0 ? CallMode::kRun
                                                 : (r % 3 == 1 ? CallMode::kStartHelpWait : CallMode::kStartWaitOnly))
                                   : mode;
            if (m == CallMode::kRun) {
                pool.run(n, fn);
            } else if (m == CallMode::kStartHelpWait) {
                pool.start(n, fn);
                pool.help();
                pool.wait();
            } else {
                pool.start(n, fn);
                pool.wait();
            }
            // Poison captured heap block right before releasing it to surface any late worker access under ASan.
            *guard = -1;
        }
        for (int i = 0; i < 64; ++i) {
            const int h = hit[(size_t) i].load(std::memory_order_acquire);
            if (h != (i < n ? 1 : 0)) fail("a job ran not exactly once (job, count)", i, h);
        }
    }
}

void caller(maya::ds4::Pool& pool, int rounds, unsigned seed) {
    caller_mode(pool, rounds, seed, CallMode::kRun);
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
    {   // single-job batches across many workers with rapid generation turnover (catches late-worker fn_ races)
        maya::ds4::Pool pool(8, {}, 20);
        const int single_rounds = std::min(rounds, 8000);
        for (int r = 0; r < single_rounds && failures.load() == 0; ++r) {
            std::atomic<int> hits{0};
            const int expect = r * 3 + 7;
            int got = 0;
            {
                std::function<void(int)> fn = [&](int i) {
                    if (i != 0) fail("single-job index out of range", i, r);
                    got = expect;
                    hits.fetch_add(1, std::memory_order_relaxed);
                };
                pool.run(1, fn);
            }
            if (hits.load() != 1 || got != expect) fail("single-job mismatch", hits.load(), got);
            if ((r & 255) == 0) std::this_thread::yield();
        }
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: single-job turnover ok\n");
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
    {   // #2113: concurrent start()/help()/wait(), start()/wait(), and run() on one pool
        maya::ds4::Pool pool(7, {}, 20);
        const int mix_rounds = std::min(rounds, 4000);
        std::atomic<bool> d0{false}, d1{false}, d2{false}, d3{false};
        std::thread t0([&] { caller_mode(pool, mix_rounds, 101u, CallMode::kRun); d0 = true; });
        std::thread t1([&] { caller_mode(pool, mix_rounds, 202u, CallMode::kStartHelpWait); d1 = true; });
        std::thread t2([&] { caller_mode(pool, mix_rounds, 303u, CallMode::kStartWaitOnly); d2 = true; });
        std::thread t3([&] { caller_mode(pool, mix_rounds, 404u, CallMode::kMixed); d3 = true; });
        if (!within(t0, d0, 120) || !within(t1, d1, 120) || !within(t2, d2, 120) || !within(t3, d3, 120)) {
            std::fprintf(stderr, "FAIL: concurrent start/help/wait + run did not finish in 120 s\n");
            std::fflush(stderr);
            std::_Exit(2);
        }
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: concurrent start/help/wait + run ok\n");
    }
    {   // #2113: two-pool NUMA pattern (start both in ascending order, help pool 0, wait both) + concurrent run() on pool 0
        maya::ds4::Pool p0(4, {}, 20);
        maya::ds4::Pool p1(4, {}, 20);
        const int numa_rounds = std::min(rounds, 2000);
        auto numa_caller = [&](unsigned seed) {
            std::mt19937 rng(seed);
            std::vector<std::atomic<int>> h0(32), h1(32);
            for (int r = 0; r < numa_rounds && failures.load() == 0; ++r) {
                const int n0 = (r & 7) == 0 ? 0 : (1 + (int) (rng() % 32));
                const int n1 = (r & 11) == 0 ? 0 : (1 + (int) (rng() % 32));
                for (int i = 0; i < 32; ++i) {
                    h0[(size_t) i].store(0, std::memory_order_relaxed);
                    h1[(size_t) i].store(0, std::memory_order_relaxed);
                }
                {
                    std::function<void(int)> f0 = [&](int i) {
                        if (i < 0 || i >= n0) fail("numa p0 index out of range", i, n0);
                        else h0[(size_t) i].fetch_add(1, std::memory_order_relaxed);
                    };
                    std::function<void(int)> f1 = [&](int i) {
                        if (i < 0 || i >= n1) fail("numa p1 index out of range", i, n1);
                        else h1[(size_t) i].fetch_add(1, std::memory_order_relaxed);
                    };
                    p0.start(n0, f0);
                    p1.start(n1, f1);
                    p0.help();
                    p0.wait();
                    p1.wait();
                }
                for (int i = 0; i < 32; ++i) {
                    if (h0[(size_t) i].load(std::memory_order_acquire) != (i < n0 ? 1 : 0))
                        fail("numa p0 count mismatch", i, h0[(size_t) i].load());
                    if (h1[(size_t) i].load(std::memory_order_acquire) != (i < n1 ? 1 : 0))
                        fail("numa p1 count mismatch", i, h1[(size_t) i].load());
                }
            }
        };
        std::atomic<bool> d0{false}, d1{false}, d2{false};
        std::thread a([&] { numa_caller(501u); d0 = true; });
        std::thread b([&] { numa_caller(602u); d1 = true; });
        std::thread c([&] { caller_mode(p0, numa_rounds, 703u, CallMode::kRun); d2 = true; });
        if (!within(a, d0, 120) || !within(b, d1, 120) || !within(c, d2, 120)) {
            std::fprintf(stderr, "FAIL: two-pool NUMA concurrent callers did not finish in 120 s\n");
            std::fflush(stderr);
            std::_Exit(2);
        }
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: two-pool NUMA pattern ok\n");
    }
    {   // IoQueue: standard workers + prefetch + direct I/O (+ Windows IOCP with decoupled mem_loop)
        test_io_queue(false);
        test_io_queue(true);
        if (failures.load()) return 1;
        std::printf("ds4_pool_test: io_queue ok\n");
    }
    return 0;
}
