// tests/sycl_copy_stream_test.cpp - the prompt's copy stream's records through the CUDA-shaped calls
// (include/maya/sycl_compat/copy_stream.hpp, MAYA_GLM_INTEL_COPY_RECORDS).  Run it with the setting on and with it off:
// it reads which one it was and checks that one's behaviour.
//
// A stream is made and attached as the prompt's copy stream, as the engine's line makes it.  Checked with the setting on:
//   - a timed record behind a kernel of about half a second returns at once: the event is not complete when the call is
//     back, and its span from a record made before the kernel is the kernel's own time (the host's clock at the two calls
//     is a fraction of a millisecond);
//   - a span read right after its record is given, once the record is complete;
//   - the span between a record of the copy stream and a timed record of another stream is given;
//   - a kernel of the stream behind a record reads what was copied before it;
//   - after three thousand records and a span read, the watcher has ended; a record starts it again;
//   - an event destroyed while its record is open is not touched afterwards.
// With the setting off: a timed record on the stream stops the thread - the event is complete when the call is back -
// and no watcher runs.  It needs a GPU and no model.
#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "maya/sycl_compat/cuda_runtime.h"

namespace {
constexpr size_t kWords = size_t {1} << 16;   // a copy's words of four bytes (256 KB)
constexpr size_t kBig = size_t {16} << 20;    // the long kernel's words (64 MB)
int failures = 0;

__global__ void spin_fill(uint32_t* out, size_t n, int steps, uint32_t v) {
    float x = 1e-9f;
    for (int i = 0; i < steps; ++i) x = sycl::fma(x, 0.9999999f, 1e-9f);
    if (x == 12345.f) out[0] = 0;
    for (size_t i = threadIdx.x + (size_t) blockDim.x * blockIdx.x; i < n; i += (size_t) blockDim.x * gridDim.x)
        out[i] = v;
}

__global__ void add_words(uint32_t* out, const uint32_t* a, size_t n) {
    for (size_t i = threadIdx.x + (size_t) blockDim.x * blockIdx.x; i < n; i += (size_t) blockDim.x * gridDim.x)
        out[i] += a[i];
}

__global__ void sum_words(const uint32_t* a, size_t n, uint32_t* out) {
    uint32_t s = 0;
    for (size_t i = 0; i < n; ++i) s += a[i];
    out[0] = s;
}

void check(bool ok, const char* what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

int main() {
    using namespace maya::sycl_compat;
    sycl::device d;
    try {
        d = sycl::device(sycl::default_selector_v);
    } catch (const std::exception& x) {
        std::printf("no GPU for the test (%s)\n", x.what());
        return 77;
    }
    int rc = 1;
    cudaStream_t copy = nullptr, other = nullptr;
    uint32_t* big = nullptr;      // the long kernel fills it (kBig)
    uint32_t* moved = nullptr;    // a copy carries it to here
    uint32_t* words = nullptr;    // a copy from host memory lands here (kWords)
    uint32_t* added = nullptr;    // a kernel of the stream behind a record adds to it
    uint32_t* total = nullptr;    // a sum
    uint32_t* host_held = nullptr;
    uint32_t* result = nullptr;
    try {
        std::printf("device: %s\n", d.get_info<sycl::info::device::name>().c_str());
        const cudaError_t made = copy_stream_attach(&copy, cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        cudaStreamCreate(&other);
        if (made != cudaSuccess) {
            std::printf("the stream did not make (%d)\n", made);
            cudaStreamDestroy(copy);
            cudaStreamDestroy(other);
            return 1;
        }
        const bool on = copy_records_now();
        std::printf("the setting is %s\n", on ? "on: a timed record on the copy stream does not stop the thread"
                                              : "off: a timed record on the copy stream stops the thread");
        check(copy_stream_is(copy) && !copy_stream_is(other) && !copy_stream_watching(),
              "the copy stream is the one attached, and no watcher runs before a record");
        cudaMalloc(&big, kBig * 4);
        cudaMalloc(&moved, kBig * 4);
        cudaMalloc(&words, kWords * 4);
        cudaMalloc(&added, kWords * 4);
        cudaMalloc(&total, 4);
        cudaMallocHost(&host_held, kWords * 4);
        cudaMallocHost(&result, 4);
        cudaEvent_t a = nullptr, b = nullptr, c = nullptr, e = nullptr;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventCreate(&c);
        cudaEventCreate(&e);

        // 1. A record behind a kernel of about half a second.
        cudaEventRecord(a, copy);
        MAYA_LAUNCH(dim3(1), dim3(32), copy, spin_fill)(big, kBig, 20000000, 7u);
        const auto t0 = std::chrono::steady_clock::now();
        cudaEventRecord(b, copy);
        const double call_ms = ms_since(t0);
        const cudaError_t state = cudaEventQuery(b);
        cudaEventSynchronize(b);
        float span = -1.0f;
        const cudaError_t asked = cudaEventElapsedTime(&span, a, b);
        if (on)
            check(state == cudaErrorNotReady && call_ms < 50.0, "a timed record behind a running kernel returns at once");
        else
            check(state == cudaSuccess && call_ms > 300.0, "a timed record behind a running kernel stops for it");
        check(asked == cudaSuccess && span > 300.0f && span < 3000.0f,
              "the span from the record before the kernel to the one after it is the kernel's time");

        // 2. A span read right after its record.
        cudaEventRecord(a, copy);
        cudaMemcpyAsync(moved, big, kBig * 4, cudaMemcpyDeviceToDevice, copy);
        cudaEventRecord(c, copy);
        float soon = -1.0f;
        check(cudaEventElapsedTime(&soon, a, c) == cudaSuccess && soon >= 0.0f && soon < 500.0f,
              "a span read right after its record is given");

        // 3. A record of another stream beside one of the copy stream.
        cudaEventRecord(e, other);
        check(cudaEventElapsedTime(&soon, c, e) == cudaSuccess && soon > -50.0f && soon < 5000.0f,
              "the span from a record of the copy stream to a timed record of another stream is given");

        // 4. A kernel of the stream behind a record reads what was copied before it.
        std::vector<uint32_t> pattern(kWords), second(kWords);
        std::mt19937 r(11);
        for (auto& x : pattern) x = r();
        r.seed(23);
        for (auto& x : second) x = r();
        std::memcpy(host_held, second.data(), kWords * 4);
        cudaMemcpyAsync(added, pattern.data(), kWords * 4, cudaMemcpyHostToDevice, copy);
        cudaEventRecord(a, copy);
        cudaMemcpyAsync(words, host_held, kWords * 4, cudaMemcpyHostToDevice, copy);
        cudaEventRecord(b, copy);
        MAYA_LAUNCH(dim3(64), dim3(256), copy, add_words)(added, (const uint32_t*) words, kWords);
        cudaEventRecord(c, copy);
        cudaStreamWaitEvent(other, c, 0);
        MAYA_LAUNCH(dim3(1), dim3(32), other, sum_words)((const uint32_t*) added, kWords, total);
        cudaStreamSynchronize(other);
        cudaMemcpy(result, total, 4, cudaMemcpyDeviceToHost);
        uint32_t want = 0;
        for (size_t i = 0; i < kWords; ++i) want += pattern[i] + second[i];
        check(result[0] == want, "a kernel of the stream behind its records reads what was copied before it");

        // 5. Many records; then the watcher ends, and a record starts it again.
        for (int i = 0; i < 3000; ++i) cudaEventRecord(a, copy);
        cudaEventRecord(b, copy);
        cudaEventSynchronize(b);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const bool watching_after = copy_stream_watching();
        cudaEventRecord(c, copy);
        const bool watching_new = copy_stream_watching();
        check(cudaEventElapsedTime(&span, b, c) == cudaSuccess && span >= 0.0f && span < 2000.0f,
              "a span between two records after three thousand more is given");
        if (on)
            check(!watching_after && watching_new, "the watcher has ended when nothing is open, and a record starts it");
        else
            check(!watching_after && !watching_new, "no watcher runs with the setting off");
        cudaEventSynchronize(c);

        // 6. An event destroyed while its record is open.
        cudaEvent_t gone = nullptr;
        cudaEventCreate(&gone);
        MAYA_LAUNCH(dim3(1), dim3(32), copy, spin_fill)(big, kBig, 2000000, 9u);
        cudaEventRecord(gone, copy);
        const size_t open_before = copy_stream_open();
        cudaEventDestroy(gone);
        if (on)
            check(open_before == 1 && copy_stream_open() == 0,
                  "an event destroyed while its record is open is not watched any more");
        else
            check(open_before == 0 && copy_stream_open() == 0, "no record is open with the setting off");
        cudaStreamSynchronize(copy);
        cudaEventRecord(a, copy);
        cudaEventRecord(b, copy);
        cudaEventSynchronize(b);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        if (on) check(!copy_stream_watching(), "the watcher has ended after the last record");

        rc = failures ? 1 : 0;
        std::printf("%s\n", rc ? "copy_stream_test: FAILED" : "copy_stream_test: passed");
    } catch (const sycl::exception& x) {
        std::printf("copy_stream_test: FAILED: %s\n", x.what());
        rc = 1;
    }
    cudaFreeHost(result);
    cudaFreeHost(host_held);
    cudaFree(total);
    cudaFree(added);
    cudaFree(words);
    cudaFree(moved);
    cudaFree(big);
    cudaStreamDestroy(copy);
    cudaStreamDestroy(other);
    return rc;
}
