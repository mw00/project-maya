// tests/ds4_smcopy_test.cu - DS4_SMCOPY_IN's copy kernel (src/ds4/ds4_smcopy.cuh), no model.
//
// Default: the SM copy against the runtime's copy from the same pinned host bytes, bit for bit - cudaMemcpyAsync for
// 1 B .. 256 KB at every source / destination offset 0..15 (small sizes; a set of them for the large),
// cudaMemcpy2DAsync for the engine's 2-D shapes (the Engram rows and scales) and odd ones; the bytes around each
// destination (64 a side, a sentinel) must be untouched; grids of 1, 2, 16 and 128 blocks.  Exit 0: PASS.
// --bench [--blocks N] [--trials N]: does the SM copy bypass a busy copy engine?  A small input's latency (an event
// before it -> an event after it, on its own idle stream) while a train of 6,673,152 B H2D copies (a recent-slot fill's
// size) runs on another stream of the same GPU: the runtime's copy against the SM copy, and with the GPU idle; and the
// train's own rate with and without the SM copies beside it.
//   cmake --build build --target ds4_smcopy_test && build/ds4_smcopy_test [--bench]   (one GPU: --dev N, default 0)
// Memory: < 16 MB of VRAM for its buffers (plus the CUDA context), < 32 MB pinned host.
#include "../src/ds4/ds4_smcopy.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace sm = maya::ds4::smcopy;

#define CHECK(call)                                                                                        \
    do {                                                                                                   \
        cudaError_t e_ = (call);                                                                           \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e_));     \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

constexpr size_t kMax = 256 * 1024;   // the largest 1-D copy
constexpr size_t kGuard = 64;         // sentinel bytes a side
constexpr unsigned char kSent = 0xA5;

// first index where a and b differ (~0ull: none)
__global__ void diff_kernel(const unsigned char* a, const unsigned char* b, size_t n, unsigned long long* first) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        if (a[i] != b[i]) atomicMin(first, (unsigned long long) i);
}

struct Bufs {
    unsigned char* h = nullptr;   // pinned source (cudaHostAlloc, as the engine's halloc: portable)
    unsigned char* a = nullptr;   // device: the runtime's copy lands here
    unsigned char* b = nullptr;   // device: the SM copy
    unsigned long long* first = nullptr;
    unsigned long long* h_first = nullptr;
    size_t cap = 0;
    cudaStream_t s = nullptr;
};

// one case: [region of `span` bytes from the guard's start] compared after both copies
bool compare(Bufs& B, size_t span, const char* what) {
    CHECK(cudaMemsetAsync(B.first, 0xFF, 8, B.s));
    diff_kernel<<<64, 256, 0, B.s>>>(B.a, B.b, span, B.first);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(B.h_first, B.first, 8, cudaMemcpyDeviceToHost, B.s));
    CHECK(cudaStreamSynchronize(B.s));
    if (*B.h_first != ~0ull) {
        std::fprintf(stderr, "FAIL %s: first difference at byte %llu of the %zu compared (guard %zu)\n", what,
                     *B.h_first, span, kGuard);
        return false;
    }
    return true;
}

bool case_1d(Bufs& B, size_t n, size_t so, size_t doff, int blocks, long long& ncases) {
    const size_t span = kGuard + doff + n + kGuard;
    CHECK(cudaMemsetAsync(B.a, kSent, span, B.s));
    CHECK(cudaMemsetAsync(B.b, kSent, span, B.s));
    CHECK(cudaMemcpyAsync(B.a + kGuard + doff, B.h + so, n, cudaMemcpyHostToDevice, B.s));
    CHECK(sm::copy(B.b + kGuard + doff, B.h + so, n, B.s, blocks));
    char what[128];
    std::snprintf(what, sizeof what, "1-D %zu B, src +%zu, dst +%zu, %d blocks", n, so, doff, blocks);
    ++ncases;
    return compare(B, span, what);
}

bool case_2d(Bufs& B, size_t rows, size_t width, size_t spitch, size_t dpitch, size_t so, size_t doff, int blocks,
             long long& ncases) {
    const size_t span = kGuard + doff + (rows - 1) * dpitch + width + kGuard;
    if (span > B.cap || so + (rows - 1) * spitch + width > kMax + 64) {
        std::fprintf(stderr, "case too large\n");
        std::exit(2);
    }
    CHECK(cudaMemsetAsync(B.a, kSent, span, B.s));
    CHECK(cudaMemsetAsync(B.b, kSent, span, B.s));
    CHECK(cudaMemcpy2DAsync(B.a + kGuard + doff, dpitch, B.h + so, spitch, width, rows, cudaMemcpyHostToDevice, B.s));
    CHECK(sm::copy2d(B.b + kGuard + doff, dpitch, B.h + so, spitch, width, rows, B.s, blocks));
    char what[160];
    std::snprintf(what, sizeof what, "2-D %zu x %zu B (pitch src %zu dst %zu), src +%zu, dst +%zu, %d blocks", rows,
                  width, spitch, dpitch, so, doff, blocks);
    ++ncases;
    return compare(B, span, what);
}

int run_test(int dev) {
    Bufs B;
    B.cap = kMax + 4 * kGuard + 64;
    CHECK(cudaHostAlloc((void**) &B.h, kMax + 64, cudaHostAllocPortable));
    CHECK(cudaHostAlloc((void**) &B.h_first, 8, cudaHostAllocPortable));
    CHECK(cudaMalloc((void**) &B.a, B.cap));
    CHECK(cudaMalloc((void**) &B.b, B.cap));
    CHECK(cudaMalloc((void**) &B.first, 8));
    CHECK(cudaStreamCreateWithFlags(&B.s, cudaStreamNonBlocking));
    uint64_t x = 0x9E3779B97F4A7C15ull;   // (xorshift64 source bytes; the runtime's copy is the reference)
    for (size_t i = 0; i < kMax + 64; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        B.h[i] = (unsigned char) (x >> 32);
    }
    // the engine's reach check on this allocation
    const bool reach = sm::host_reachable(B.h, dev);
    std::printf("device %d: pinned host memory (cudaHostAllocPortable) reached at its own address: %s\n", dev,
                reach ? "yes" : "NO");
    if (!reach) return 1;

    long long n1 = 0, n2 = 0;
    bool ok = true;
    const size_t small[] = {1,   2,   3,   4,   5,   7,   8,   9,   12,  15,  16,   17,   24,   31,   32,   33,   48,
                            63,  64,  65,  100, 127, 128, 129, 160, 192, 255, 256, 257, 511, 512, 513, 1000, 1023,
                            1024, 1025, 4095, 4096};
    for (size_t n : small)
        for (size_t so = 0; so < 16 && ok; ++so)
            for (size_t doff : {0, 1, 2, 3, 4, 8, 12, 15}) ok = ok && case_1d(B, n, so, doff, sm::kMaxBlocks, n1);
    const size_t large[] = {4097,  6144,   6336,   10240,  20480,  51200,  61440,  65535,  65536,  65537,
                            102400, 122880, 131071, 131072, 200003, 245760, 262143, 262144};
    for (size_t n : large)
        for (size_t so : {0, 1, 4, 8, 12})
            for (size_t doff : {0, 1, 4, 8}) ok = ok && case_1d(B, n, so, doff, sm::kMaxBlocks, n1);
    for (int blocks : {1, 2, 16, 128})   // (the grid-stride loop and the unroll's edges)
        for (size_t n : {1, 15, 16, 4096, 4111, 65536, 65552, 262144})
            for (size_t so : {0, 4}) ok = ok && case_1d(B, n, so, 0, blocks, n1);
    // the engine's shapes: Engram rows (T x 6144 of a 6336 B row) and scales (T x 192 at +6144); odd 2-D ones
    for (size_t rows : {1, 2, 5, 6, 16}) {
        ok = ok && case_2d(B, rows, 6144, 6336, 6144, 0, 0, sm::kMaxBlocks, n2);
        ok = ok && case_2d(B, rows, 192, 6336, 192, 6144, 0, sm::kMaxBlocks, n2);
    }
    for (int blocks : {1, 16, 128}) {
        ok = ok && case_2d(B, 7, 33, 50, 41, 3, 5, blocks, n2);
        ok = ok && case_2d(B, 3, 1000, 1003, 1000, 1, 0, blocks, n2);
        ok = ok && case_2d(B, 4, 20480, 61440, 20480, 0, 0, blocks, n2);   // (a tap's rows' shape, reversed)
        ok = ok && case_2d(B, 64, 1, 3, 2, 0, 1, blocks, n2);
        ok = ok && case_2d(B, 4, 4096, 4096, 4100, 16, 4, blocks, n2);
    }
    // the runtime's copy itself against the host bytes, once: the reference is right
    if (ok) {
        std::vector<unsigned char> back(kMax);
        CHECK(cudaMemcpyAsync(B.a + kGuard, B.h + 3, kMax, cudaMemcpyHostToDevice, B.s));
        CHECK(cudaMemcpyAsync(back.data(), B.a + kGuard, kMax, cudaMemcpyDeviceToHost, B.s));
        CHECK(cudaStreamSynchronize(B.s));
        if (std::memcmp(back.data(), B.h + 3, kMax) != 0) {
            std::fprintf(stderr, "FAIL: the runtime's copy differs from the host bytes\n");
            ok = false;
        }
    }
    std::printf("ds4_smcopy_test: %lld 1-D cases (1 B .. 256 KB, src / dst offsets 0..15, 1-128 blocks), %lld 2-D "
                "cases (Engram rows / scales, odd pitches): %s\n",
                n1, n2, ok ? "all bit for bit with the runtime's copies, guards untouched - PASS" : "FAIL");
    cudaFree(B.a);
    cudaFree(B.b);
    cudaFree(B.first);
    cudaFreeHost(B.h);
    cudaFreeHost(B.h_first);
    cudaStreamDestroy(B.s);
    return ok ? 0 : 1;
}

// ---- --bench
double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[(size_t) std::min<double>((double) v.size() - 1, p * (double) (v.size() - 1) + 0.5)];
}

int run_bench(int dev, int blocks, int trials) {
    constexpr size_t kFill = 6673152;   // a recent-slot fill (a 6.67 MB member part)
    constexpr int kTrain = 24;          // fills in a train (~6 ms at 26 GB/s; a TP2 trace: ~27 a pass, 38 at most)
    unsigned char *hb = nullptr, *db = nullptr, *hs = nullptr, *ds = nullptr;
    CHECK(cudaHostAlloc((void**) &hb, kFill, cudaHostAllocPortable));
    CHECK(cudaMalloc((void**) &db, kFill));
    CHECK(cudaHostAlloc((void**) &hs, 512 * 1024, cudaHostAllocPortable));
    CHECK(cudaMalloc((void**) &ds, 512 * 1024));
    std::memset(hb, 1, kFill);
    std::memset(hs, 2, 512 * 1024);
    cudaStream_t sa, sb;
    CHECK(cudaStreamCreateWithFlags(&sa, cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking));
    cudaEvent_t t0, t1, first, e0, e1;
    for (cudaEvent_t* e : {&t0, &t1, &first, &e0, &e1}) CHECK(cudaEventCreate(e));
    cudaDeviceProp pr{};
    CHECK(cudaGetDeviceProperties(&pr, dev));
    std::printf("device %d (%s, %d SMs, %d async engines): a small input on its own stream; a train of %d x %zu B H2D "
                "(pinned -> VRAM) on another; SM copy at most %d blocks of %d; %d trials a cell (median / p90, us)\n",
                dev, pr.name, pr.multiProcessorCount, pr.asyncEngineCount, kTrain, kFill, blocks, sm::kThreads, trials);
    // the train alone: its rate
    auto train = [&] {
        CHECK(cudaEventRecord(t0, sa));
        for (int i = 0; i < kTrain; ++i) {
            CHECK(cudaMemcpyAsync(db, hb, kFill, cudaMemcpyHostToDevice, sa));
            if (i == 0) CHECK(cudaEventRecord(first, sa));
        }
        CHECK(cudaEventRecord(t1, sa));
    };
    std::vector<double> alone;
    for (int r = 0; r < 5; ++r) {
        train();
        CHECK(cudaStreamSynchronize(sa));
        float ms = 0;
        CHECK(cudaEventElapsedTime(&ms, t0, t1));
        alone.push_back(ms);
    }
    const double train_ms = pct(alone, 0.5);
    std::printf("train alone: %.2f ms (%.1f GB/s)\n", train_ms, kTrain * kFill / (train_ms * 1e6));
    const size_t sizes[] = {4, 512, 6144, 51200, 61440, 102400, 368640, 409600};
    std::printf("%9s | %-27s | %-27s | %-27s | %s\n", "bytes", "idle: runtime / SM", "train: runtime / SM",
                "train: runtime done / SM done", "train ms beside: runtime / SM");
    bool bypass = true;
    int queued = 0;
    for (size_t n : sizes) {
        std::vector<double> lat[2][2], tr_ms[2], left[2];   // [busy][how]
        for (int how = 0; how < 2; ++how)
            for (int busy = 0; busy < 2; ++busy)
                for (int r = 0; r < trials; ++r) {
                    if (busy) {   // the train under way: its first fill done, the rest queued
                        train();
                        while (cudaEventQuery(first) == cudaErrorNotReady) {
                        }
                    }
                    CHECK(cudaEventRecord(e0, sb));
                    if (how == 0) CHECK(cudaMemcpyAsync(ds, hs, n, cudaMemcpyHostToDevice, sb));
                    else CHECK(sm::copy(ds, hs, n, sb, blocks));
                    CHECK(cudaEventRecord(e1, sb));
                    CHECK(cudaDeviceSynchronize());
                    float ms = 0;
                    CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    lat[busy][how].push_back(ms * 1e3);
                    if (busy) {
                        float tm = 0, lt = 0;
                        CHECK(cudaEventElapsedTime(&tm, t0, t1));
                        CHECK(cudaEventElapsedTime(&lt, e1, t1));   // (> 0: the input was done before the train)
                        tr_ms[how].push_back(tm);
                        left[how].push_back(lt);
                    }
                }
        std::printf("%9zu | %12.1f / %12.1f | %12.1f / %12.1f | %8.2f / %8.2f ms before end | %.2f / %.2f\n", n,
                    pct(lat[0][0], 0.5), pct(lat[0][1], 0.5), pct(lat[1][0], 0.5), pct(lat[1][1], 0.5),
                    pct(left[0], 0.5), pct(left[1], 0.5), pct(tr_ms[0], 0.5), pct(tr_ms[1], 0.5));
        std::printf("%9s   p90: %8.1f / %8.1f   |   p90: %8.1f / %8.1f\n", "", pct(lat[0][0], 0.9), pct(lat[0][1], 0.9),
                    pct(lat[1][0], 0.9), pct(lat[1][1], 0.9));
        // (bypass: the SM copy under the train within 10x its idle time + 50 us, and done well before the train;
        //  the runtime's copy queued: done less than 0.5 ms before the train's end)
        if (!(pct(lat[1][1], 0.5) < 10.0 * pct(lat[0][1], 0.5) + 50.0 && pct(left[1], 0.5) > 0.5)) bypass = false;
        if (pct(left[0], 0.5) < 0.5) ++queued;
    }
    std::printf("ds4_smcopy_test --bench: the runtime's copy waited for the train at %d of %d sizes; the SM copy %s "
                "the busy copy engine\n",
                queued, (int) (sizeof sizes / sizeof sizes[0]), bypass ? "bypasses" : "does NOT clearly bypass");
    for (cudaEvent_t e : {t0, t1, first, e0, e1}) cudaEventDestroy(e);
    cudaStreamDestroy(sa);
    cudaStreamDestroy(sb);
    cudaFree(db);
    cudaFree(ds);
    cudaFreeHost(hb);
    cudaFreeHost(hs);
    return bypass ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0, blocks = sm::kMaxBlocks, trials = 20;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") bench = true;
        else if (a == "--dev" && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (a == "--blocks" && i + 1 < argc) blocks = std::max(1, std::atoi(argv[++i]));
        else if (a == "--trials" && i + 1 < argc) trials = std::max(3, std::atoi(argv[++i]));
        else {
            std::fprintf(stderr, "usage: %s [--dev N] [--bench [--blocks N] [--trials N]]\n", argv[0]);
            return 2;
        }
    }
    CHECK(cudaSetDevice(dev));
    const auto w0 = std::chrono::steady_clock::now();
    const int rc = bench ? run_bench(dev, blocks, trials) : run_test(dev);
    std::printf("(%.1f s)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count());
    return rc;
}
