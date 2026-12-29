// CPU unit test for src/core/ablate_capture.hpp (#1760):
// 1. Proves cudaStreamSynchronize and cudaMemcpy run BEFORE taking the capture file mutex (two threads whose mock
//    stream syncs depend on each other cannot deadlock on the file mutex).
// 2. Verifies record format (int32 T, int32 dim, float[dim] from the LAST row T - 1), non-interleaved concurrent
//    writes, and error-path silence (failed sync/copy or invalid arguments write no partial record).
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#    define _CRT_SECURE_NO_WARNINGS
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Minimal CUDA runtime mock for CPU-only testing of ablate_capture.hpp.
namespace {

using cudaStream_t = void*;
enum cudaError_t { cudaSuccess = 0, cudaErrorUnknown = 1 };
enum cudaMemcpyKind { cudaMemcpyDefault = 4 };

struct MockState {
    std::mutex mu;
    std::condition_variable cv;
    int barrier_need = 0;
    int barrier_arrived = 0;
    bool barrier_timed_out = false;
    std::atomic<int> sync_calls{0};
    std::atomic<int> copy_calls{0};
    std::atomic<bool> fail_sync{false};
    std::atomic<bool> fail_copy{false};
    std::atomic<int> in_copy{0};
    std::atomic<int> max_in_copy{0};
};

MockState g_mock;

cudaError_t cudaStreamSynchronize(cudaStream_t) {
    g_mock.sync_calls.fetch_add(1, std::memory_order_relaxed);
    if (g_mock.fail_sync.load(std::memory_order_acquire)) return cudaErrorUnknown;
    std::unique_lock<std::mutex> lk(g_mock.mu);
    if (g_mock.barrier_need > 1) {
        ++g_mock.barrier_arrived;
        if (g_mock.barrier_arrived >= g_mock.barrier_need) {
            g_mock.cv.notify_all();
        } else {
            const bool ok = g_mock.cv.wait_for(
                lk, std::chrono::seconds(5),
                [] { return g_mock.barrier_arrived >= g_mock.barrier_need; });
            if (!ok) {
                g_mock.barrier_timed_out = true;
                return cudaErrorUnknown;
            }
        }
    }
    return cudaSuccess;
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    g_mock.copy_calls.fetch_add(1, std::memory_order_relaxed);
    if (kind != cudaMemcpyDefault || g_mock.fail_copy.load(std::memory_order_acquire)) return cudaErrorUnknown;
    const int cur = g_mock.in_copy.fetch_add(1, std::memory_order_acq_rel) + 1;
    int prev = g_mock.max_in_copy.load(std::memory_order_relaxed);
    while (cur > prev && !g_mock.max_in_copy.compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {}
    std::memcpy(dst, src, count);
    g_mock.in_copy.fetch_sub(1, std::memory_order_acq_rel);
    return cudaSuccess;
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

}  // namespace

#include "../src/core/ablate_capture.hpp"

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

std::vector<uint8_t> read_all(const std::filesystem::path& p) {
    std::FILE* f = std::fopen(p.string().c_str(), "rb");
    if (f == nullptr) return {};
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> out(sz > 0 ? (size_t) sz : 0);
    if (!out.empty()) {
        const size_t n = std::fread(out.data(), 1, out.size(), f);
        out.resize(n);
    }
    std::fclose(f);
    return out;
}

}  // namespace

int main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path cap_path =
        std::filesystem::temp_directory_path() / ("maya_ablate_capture_test_" + std::to_string(stamp) + ".bin");
    std::error_code ec;
    std::filesystem::remove(cap_path, ec);

    const std::string cap_str = cap_path.string();
    set_env_var("MAYA_ABLATE_CAPTURE", cap_str.c_str());
    check(maya::ablcap::on(), "ablcap::on() should be true when MAYA_ABLATE_CAPTURE is set");

    // 1. Cross-stream sync barrier across two threads: would deadlock if put() held its mutex during sync.
    constexpr int kDim = 8;
    constexpr int kT0 = 3, kT1 = 5;
    std::vector<float> buf0((size_t) kT0 * kDim, -1.0f);
    std::vector<float> buf1((size_t) kT1 * kDim, -2.0f);
    for (int i = 0; i < kDim; ++i) {
        buf0[(size_t) (kT0 - 1) * kDim + i] = 100.0f + (float) i;
        buf1[(size_t) (kT1 - 1) * kDim + i] = 200.0f + (float) i;
    }

    {
        std::lock_guard<std::mutex> lk(g_mock.mu);
        g_mock.barrier_need = 2;
        g_mock.barrier_arrived = 0;
        g_mock.barrier_timed_out = false;
    }

    int s0_tag = 0, s1_tag = 1;
    std::thread t0([&] { maya::ablcap::put(buf0.data(), kT0, kDim, &s0_tag); });
    std::thread t1([&] { maya::ablcap::put(buf1.data(), kT1, kDim, &s1_tag); });
    t0.join();
    t1.join();

    check(!g_mock.barrier_timed_out, "two concurrent put() calls must not deadlock on cross-stream sync");
    check(g_mock.sync_calls.load() == 2, "both threads should synchronize their stream");
    check(g_mock.copy_calls.load() == 2, "both threads should copy their last row");

    {
        std::lock_guard<std::mutex> lk(g_mock.mu);
        g_mock.barrier_need = 0;
    }

    const size_t rec_bytes = 2 * sizeof(int32_t) + (size_t) kDim * sizeof(float);
    auto bytes = read_all(cap_path);
    check(bytes.size() == 2 * rec_bytes, "file should contain exactly 2 complete records");

    bool saw0 = false, saw1 = false;
    if (bytes.size() == 2 * rec_bytes) {
        for (size_t r = 0; r < 2; ++r) {
            const uint8_t* p = bytes.data() + r * rec_bytes;
            int32_t h[2] = {};
            float row[kDim] = {};
            std::memcpy(h, p, sizeof(h));
            std::memcpy(row, p + sizeof(h), sizeof(row));
            check(h[1] == kDim, "record dim must match");
            if (h[0] == kT0) {
                saw0 = true;
                for (int i = 0; i < kDim; ++i) check(row[i] == 100.0f + (float) i, "record 0 last row mismatch");
            } else if (h[0] == kT1) {
                saw1 = true;
                for (int i = 0; i < kDim; ++i) check(row[i] == 200.0f + (float) i, "record 1 last row mismatch");
            } else {
                check(false, "unexpected record T value (possible interleaved write)");
            }
        }
    }
    check(saw0 && saw1, "both records must be present without interleaving");

    // 2. Error paths and invalid inputs write no partial records.
    const size_t size_before = read_all(cap_path).size();
    maya::ablcap::put(nullptr, kT0, kDim, &s0_tag);
    maya::ablcap::put(buf0.data(), 0, kDim, &s0_tag);
    maya::ablcap::put(buf0.data(), kT0, 0, &s0_tag);

    g_mock.fail_sync.store(true, std::memory_order_release);
    maya::ablcap::put(buf0.data(), kT0, kDim, &s0_tag);
    g_mock.fail_sync.store(false, std::memory_order_release);

    g_mock.fail_copy.store(true, std::memory_order_release);
    maya::ablcap::put(buf0.data(), kT0, kDim, &s0_tag);
    g_mock.fail_copy.store(false, std::memory_order_release);

    check(read_all(cap_path).size() == size_before, "invalid or failed calls must not append bytes");

    if (std::FILE* f = maya::ablcap::file()) std::fclose(f);
    std::filesystem::remove(cap_path, ec);

    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_ablate_capture_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds4_ablate_capture_test: ALL OK\n");
    return 0;
}
