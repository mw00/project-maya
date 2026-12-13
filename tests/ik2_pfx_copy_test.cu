#include "ik2_pfx_copy.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace pfx = ik2::pfx_copy;
using Clock = std::chrono::steady_clock;

constexpr size_t kMiB = 1u << 20;
constexpr size_t kGuard = 32;
constexpr size_t kReuseBytes = 9 * kMiB + 53;
constexpr int kReuses = 5;
constexpr unsigned char kSentinel = 0xcd;
constexpr std::array<int, 4> kSweep{1, 4, 8, 16};

static void check(cudaError_t err, const char* call) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(err));
        std::exit(1);
    }
}

#define CU(call) check((call), #call)

static void require(bool good, const char* reason) {
    if (!good) {
        std::fprintf(stderr, "FAIL: %s\n", reason);
        std::exit(1);
    }
}

struct Fixture {
    int source, target;
    unsigned char *src = nullptr, *dst = nullptr, *bounce = nullptr, *snapshots = nullptr;
    cudaStream_t tx = nullptr, rx = nullptr, consume = nullptr;
    std::array<cudaEvent_t, kSweep.back()> ready{};
    cudaEvent_t uploaded = nullptr, consumed = nullptr;

    Fixture(int from, int to, size_t max_bytes) : source(from), target(to) {
        CU(cudaSetDevice(source));
        CU(cudaMalloc(&src, max_bytes + 2 * kGuard));
        CU(cudaStreamCreateWithFlags(&tx, cudaStreamNonBlocking));
        for (auto& event : ready) CU(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        CU(cudaHostAlloc(&bounce, max_bytes + 2 * kGuard, cudaHostAllocPortable));
        CU(cudaHostAlloc(&snapshots, kReuses * (kReuseBytes + 2 * kGuard), cudaHostAllocPortable));
        CU(cudaSetDevice(target));
        CU(cudaMalloc(&dst, max_bytes + 2 * kGuard));
        CU(cudaStreamCreateWithFlags(&rx, cudaStreamNonBlocking));
        CU(cudaStreamCreateWithFlags(&consume, cudaStreamNonBlocking));
        CU(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
    }

    ~Fixture() {
        CU(cudaSetDevice(target));
        CU(cudaEventDestroy(consumed));
        CU(cudaEventDestroy(uploaded));
        CU(cudaStreamDestroy(consume));
        CU(cudaStreamDestroy(rx));
        CU(cudaFree(dst));
        CU(cudaSetDevice(source));
        for (auto event : ready) CU(cudaEventDestroy(event));
        CU(cudaStreamDestroy(tx));
        CU(cudaFree(src));
        CU(cudaFreeHost(snapshots));
        CU(cudaFreeHost(bounce));
    }

    void transfer(size_t bytes, int pieces) {
        CU(cudaSetDevice(source));
        CU(pfx::download(bounce + kGuard, src + kGuard, bytes, pieces, ready.data(), tx));
        CU(cudaSetDevice(target));
        CU(pfx::upload(dst + kGuard, bounce + kGuard, bytes, pieces, ready.data(), rx));
    }

    double time(size_t bytes, int pieces) {
        const auto start = Clock::now();
        transfer(bytes, pieces);
        CU(cudaStreamSynchronize(rx));
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    static void check_guards(const unsigned char* data, size_t bytes) {
        require(std::all_of(data, data + kGuard, [](unsigned char b) { return b == kSentinel; }),
                "transfer overwrote the leading guard");
        const auto* tail = data + kGuard + bytes;
        require(std::all_of(tail, tail + kGuard, [](unsigned char b) { return b == kSentinel; }),
                "transfer overwrote the trailing guard");
    }

    void verify(size_t bytes, int pieces) {
        const size_t guarded = bytes + 2 * kGuard;
        std::vector<unsigned char> expected(bytes), result(guarded);
        for (size_t i = 0; i < bytes; ++i) expected[i] = (i * 37 + (i >> 10) * 89 + 11) & 255;
        std::memset(bounce, kSentinel, guarded);
        CU(cudaSetDevice(source));
        CU(cudaMemcpyAsync(src + kGuard, expected.data(), bytes, cudaMemcpyHostToDevice, tx));
        CU(cudaSetDevice(target));
        CU(cudaMemsetAsync(dst, kSentinel, guarded, rx));
        transfer(bytes, pieces);
        CU(cudaMemcpyAsync(result.data(), dst, guarded, cudaMemcpyDeviceToHost, rx));
        CU(cudaStreamSynchronize(rx));
        check_guards(bounce, bytes);
        check_guards(result.data(), bytes);
        require(std::memcmp(bounce + kGuard, expected.data(), bytes) == 0, "pinned copy differs from source");
        require(std::memcmp(result.data() + kGuard, expected.data(), bytes) == 0, "device copy differs from source");
    }

    void verify_reuse() {
        const size_t guarded = kReuseBytes + 2 * kGuard;
        std::memset(bounce, kSentinel, guarded);
        CU(cudaSetDevice(target));
        CU(cudaMemsetAsync(dst, kSentinel, guarded, rx));
        for (int i = 0; i < kReuses; ++i) {
            CU(cudaSetDevice(source));
            // The engine's next route waits for GPU 0 to consume the previous result. Model that dependency
            // asynchronously here so old cross-device waits and newly recorded events coexist in flight.
            if (i) CU(cudaStreamWaitEvent(tx, consumed, 0));
            CU(cudaMemsetAsync(src + kGuard, 17 + i, kReuseBytes, tx));
            transfer(kReuseBytes, pfx::pieces(kReuseBytes, true));
            CU(cudaEventRecord(uploaded, rx));
            CU(cudaStreamWaitEvent(consume, uploaded, 0));
            CU(cudaMemcpyAsync(snapshots + i * guarded, dst, guarded, cudaMemcpyDeviceToHost, consume));
            CU(cudaEventRecord(consumed, consume));
        }
        CU(cudaStreamSynchronize(consume));
        check_guards(bounce, kReuseBytes);
        for (int i = 0; i < kReuses; ++i) {
            const auto* snapshot = snapshots + i * guarded;
            check_guards(snapshot, kReuseBytes);
            const auto* payload = snapshot + kGuard;
            require(std::all_of(payload, payload + kReuseBytes, [i](unsigned char b) { return b == 17 + i; }),
                    "buffer or event reuse corrupted a payload");
        }
    }

    void sweep(size_t bytes) {
        constexpr int repetitions = 11;
        std::array<std::array<double, repetitions>, kSweep.size()> timing{};
        for (const int pieces : kSweep) time(bytes, pieces);
        for (int rep = 0; rep < repetitions; ++rep) {
            for (size_t i = 0; i < kSweep.size(); ++i) {
                const size_t arm = (i + rep) % kSweep.size();
                timing[arm][rep] = time(bytes, kSweep[arm]);
            }
        }
        for (auto& times : timing) std::sort(times.begin(), times.end());
        std::printf("GPU %d->%d %zu MiB medians:", source, target, bytes / kMiB);
        for (size_t i = 0; i < kSweep.size(); ++i) {
            const double baseline = timing[0][repetitions / 2];
            const double current = timing[i][repetitions / 2];
            std::printf(" %d=%0.3f ms (%+.1f%%)", kSweep[i], current, 100 * (current / baseline - 1));
        }
        std::putchar('\n');
    }
};

static void run(int source, int target, size_t large_bytes, bool bench) {
    Fixture fixture(source, target, large_bytes);
    require(pfx::pieces(pfx::kPipelineMinBytes - 1, true) == 1, "small payload did not use fallback");
    require(pfx::pieces(pfx::kPipelineMinBytes, true) == pfx::kPipelinePieces, "threshold did not enable pipeline");
    require(pfx::pieces(large_bytes, false) == 1, "disabled pipeline did not use fallback");
    fixture.verify(2049, pfx::pieces(2049, true));
    fixture.verify(kReuseBytes, pfx::pieces(kReuseBytes, true));
    for (const int pieces : kSweep) fixture.verify(large_bytes, pieces);
    fixture.verify_reuse();
    if (bench)
        for (const size_t bytes : {kMiB, 2 * kMiB, 4 * kMiB, 8 * kMiB, 16 * kMiB, large_bytes}) fixture.sweep(bytes);
    std::printf("GPU %d->%d bitwise copies, guards, fallback, partial pieces and repeated reuse passed\n", source, target);
}

int main(int argc, char** argv) {
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    require(argc == 1 || bench, "usage: ik2_pfx_copy_test [--bench]");
    int devices = 0;
    const cudaError_t status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || devices < 2) {
        std::printf("skip: copy test requires two visible CUDA GPUs (%d found, %s)\n", devices,
                    cudaGetErrorString(status));
        return 77;
    }
    run(0, 1, 36 * kMiB, bench);
    run(1, 0, 72 * kMiB, bench);
}
