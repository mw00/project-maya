// tests/sycl_two_devices.cpp - the devices the route offers the engine in one context (MAYA_GLM_INTEL_DEVICES,
// include/maya/sycl_compat/cuda_runtime.h): what crosses from one card to another on this runtime.  It needs two GPUs
// named by the setting and no model.  The first device named carries every copy that crosses and every wait on the
// other's event: on a machine where a card drives the desktop, that card is named second.
//
// Each step stands in front of the next; a wrong byte, a count on the wrong card or a call that throws fails the test
// (exit 1):
//   - the devices offered (cudaGetDeviceCount) and each one's name and memory; a stream made after cudaSetDevice is on
//     the card that was current (cudaStreamCreate), both in one context; memory taken on a card (cudaMalloc) is counted
//     on that card only; a device that is not offered is refused and the current one stays;
//   - whether each card may read the other's memory where it lies (cudaDeviceCanAccessPeer); the engine's call for it
//     (cudaDeviceEnablePeerAccess) is made only where the runtime says it can be had;
//   - the hop between the cards, each way: card 1 fills its buffer from the host and records an event; card 0's stream
//     waits for it (cudaStreamWaitEvent) in front of a copy of card 1's buffer into card 0's (cudaMemcpyPeerAsync), so
//     the copy must bring every byte; then card 0's stream copies its buffer into card 1's and records an event, and
//     card 1's stream waits for it in front of reading its buffer back.  The time of six copies is printed;
//   - where the runtime lets the cards read each other's memory where it lies: a kernel on card 0 sums card 1's buffer
//     there and a kernel on card 1 sums card 0's, the second only if the first answered right.  Where it does not, these
//     are not asked and the test says so.
// With one device offered the test says so and passes (nothing of two cards is asked).
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <vector>

namespace {

namespace sc = maya::sycl_compat;
using Clock = std::chrono::steady_clock;
constexpr size_t kBytes = size_t{64} << 20;
constexpr int kPerItem = 256;
constexpr int kWords = int(kBytes / sizeof(std::uint32_t));
constexpr int kItems = kWords / kPerItem;
int g_fails = 0;

std::uint32_t word(int i) { return (std::uint32_t) i * 2654435761u + 12345u; }

void check(bool ok, const char* what) {
    if (!ok) ++g_fails;
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
}

void sum_words(sycl::queue& q, const std::uint32_t* src, std::uint32_t* out) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(kItems), [=](sycl::item<1> it) {
            std::uint32_t s = 0;
            const std::uint32_t* p = src + it.get_id(0) * kPerItem;
            for (int j = 0; j < kPerItem; ++j) s += p[j];
            out[it.get_id(0)] = s;
        });
    });
}

bool sums_where_it_lies(sycl::queue& q, const std::uint32_t* peer, std::uint32_t* out, std::uint32_t* back,
                        const std::vector<std::uint32_t>& expect) {
    sum_words(q, peer, out);
    q.memcpy(back, out, kItems * sizeof back[0]).wait();
    return std::equal(back, back + kItems, expect.begin());
}

double six_copies_median(const std::function<void()>& copy) {
    std::vector<double> ms;
    for (int r = 0; r < 6; ++r) {
        const auto t0 = Clock::now();
        copy();
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    return ms[3];
}

}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* named = std::getenv("MAYA_GLM_INTEL_DEVICES");
    int n = 0, cur = -1;
    if (cudaGetDeviceCount(&n) != cudaSuccess) n = 0;
    std::printf("devices offered: %d (MAYA_GLM_INTEL_DEVICES=%s)\n", n, named ? named : "");
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, d);
        std::printf("  device %d: %s, %.2f GB\n", d, p.name, p.totalGlobalMem / 1073741824.0);
    }
    if (n < 2) {
        std::printf("one device offered: nothing of two cards is asked\n");
        std::printf(g_fails ? "FAIL\n" : "PASS\n");
        return g_fails ? 1 : 0;
    }

    const size_t sums_bytes = kItems * sizeof(std::uint32_t);
    std::vector<std::uint32_t> expect(kItems);
    std::uint32_t *host = nullptr, *got = nullptr, *back = nullptr;
    check(cudaMallocHost(&host, kBytes) == cudaSuccess && cudaMallocHost(&got, kBytes) == cudaSuccess &&
              cudaMallocHost(&back, sums_bytes) == cudaSuccess,
          "the host's buffers are pinned host memory");
    if (!host || !got || !back) {
        std::printf("FAIL\n");
        return 1;
    }
    for (int i = 0; i < kWords; ++i) host[i] = word(i);
    for (int it = 0; it < kItems; ++it) {
        std::uint32_t s = 0;
        for (int j = 0; j < kPerItem; ++j) s += host[it * kPerItem + j];
        expect[it] = s;
    }

    std::uint32_t *a0 = nullptr, *c0 = nullptr, *o0 = nullptr, *b1 = nullptr, *o1 = nullptr;
    cudaSetDevice(0);
    cudaGetDevice(&cur);
    check(cur == 0, "cudaSetDevice(0), then cudaGetDevice answers 0");
    check(cudaMalloc(&a0, kBytes) == cudaSuccess && cudaMalloc(&c0, kBytes) == cudaSuccess &&
              cudaMalloc(&o0, sums_bytes) == cudaSuccess,
          "card 0's buffers are taken");
    cudaSetDevice(1);
    cudaGetDevice(&cur);
    check(cur == 1, "cudaSetDevice(1), then cudaGetDevice answers 1");
    check(cudaMalloc(&b1, kBytes) == cudaSuccess && cudaMalloc(&o1, sums_bytes) == cudaSuccess, "card 1's buffers are taken");
    check(sc::device_bytes().held_on(0) == 2 * kBytes + sums_bytes && sc::device_bytes().held_on(1) == kBytes + sums_bytes,
          "each card's memory is counted on that card");
    check(cudaSetDevice(-1) == cudaErrorInvalidDevice && cudaSetDevice(2) == cudaErrorInvalidDevice,
          "a device that is not offered is refused");
    cudaGetDevice(&cur);
    check(cur == 1, "and the current device stays");

    cudaStream_t s0 = nullptr, s1 = nullptr;
    cudaSetDevice(0);
    cudaStreamCreate(&s0);
    cudaSetDevice(1);
    cudaStreamCreate(&s1);
    check(s0 && s1 && s0->get_device() == sc::sycl_device(0) && s1->get_device() == sc::sycl_device(1) &&
              s0->get_context() == s1->get_context(),
          "each stream is on the card that was current, and both are in one context");
    if (!s0 || !s1) {
        std::printf("FAIL\n");
        return 1;
    }

    int c01 = -1, c10 = -1, p01 = -1, p10 = -1;
    cudaDeviceCanAccessPeer(&c01, 0, 1);
    cudaDeviceCanAccessPeer(&c10, 1, 0);
    cudaSetDevice(0);
    const int e01 = c01 ? cudaDeviceEnablePeerAccess(1, 0) : (int) cudaErrorNotSupported;
    cudaSetDevice(1);
    const int e10 = c10 ? cudaDeviceEnablePeerAccess(0, 0) : (int) cudaErrorNotSupported;
    cudaDeviceCanAccessPeer(&p01, 0, 1);
    cudaDeviceCanAccessPeer(&p10, 1, 0);
    std::printf("may card 0 read card 1 where it lies: %d; may card 1 read card 0: %d\n", c01, c10);
    std::printf("the engine's call for it answers %d and %d (%d: not to be had); then the runtime answers %d and %d\n", e01,
                e10, (int) cudaErrorNotSupported, p01, p10);
    const bool peers = p01 == 1 && p10 == 1;

    cudaEvent_t e1 = nullptr, e0 = nullptr;
    cudaEventCreateWithFlags(&e1, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&e0, cudaEventDisableTiming);
    try {
        cudaMemcpyAsync(b1, host, kBytes, cudaMemcpyHostToDevice, s1);
        cudaEventRecord(e1, s1);
        cudaMemsetAsync(c0, 0, kBytes, s0);
        cudaStreamWaitEvent(s0, e1, 0);
        cudaMemcpyPeerAsync(c0, 0, b1, 1, kBytes, s0);
        cudaStreamSynchronize(s0);
        cudaMemcpyAsync(got, c0, kBytes, cudaMemcpyDeviceToHost, s0);
        cudaStreamSynchronize(s0);
        const bool hop10 = std::equal(host, host + kWords, got);
        check(hop10, "card 0's stream waited for card 1's event, and the copy behind the wait brought every byte");
        if (hop10) {
            const double ms = six_copies_median([&] {
                cudaMemcpyPeerAsync(c0, 0, b1, 1, kBytes, s0);
                cudaStreamSynchronize(s0);
            });
            std::printf("a copy of %zu MiB out of card 1's memory into card 0's, on card 0's stream: median %.2f ms of six "
                        "(%.1f GB/s)\n",
                        kBytes >> 20, ms, kBytes / ms / 1e6);
            cudaMemsetAsync(b1, 0, kBytes, s1);
            cudaStreamSynchronize(s1);
            cudaMemcpyAsync(a0, host, kBytes, cudaMemcpyHostToDevice, s0);
            cudaMemcpyPeerAsync(b1, 1, a0, 0, kBytes, s0);
            cudaEventRecord(e0, s0);
            cudaStreamWaitEvent(s1, e0, 0);
            cudaMemcpyAsync(got, b1, kBytes, cudaMemcpyDeviceToHost, s1);
            cudaStreamSynchronize(s1);
            check(std::equal(host, host + kWords, got),
                  "card 1's stream waited for card 0's event, and what it read behind the wait was every byte");
        }
    } catch (const std::exception& e) {
        std::printf("FAIL: the hop between the cards threw: %s\n", e.what());
        ++g_fails;
    }

    if (peers) {
        const bool first = sums_where_it_lies(*s0, b1, o0, back, expect);
        check(first, "a kernel on card 0 summed card 1's buffer where it lies");
        if (first)
            check(sums_where_it_lies(*s1, a0, o1, back, expect),
                  "a kernel on card 1 summed card 0's buffer where it lies");
    } else {
        std::printf("the runtime does not let these cards read each other's memory where it lies: the reads in place are "
                    "not asked\n");
    }

    cudaEventDestroy(e1);
    cudaEventDestroy(e0);
    cudaStreamDestroy(s0);
    cudaStreamDestroy(s1);
    cudaSetDevice(0);
    cudaFree(a0), cudaFree(c0), cudaFree(o0);
    cudaSetDevice(1);
    cudaFree(b1), cudaFree(o1);
    cudaFreeHost(host), cudaFreeHost(got), cudaFreeHost(back);
    check(sc::device_bytes().held_on(0) == 0 && sc::device_bytes().held_on(1) == 0, "everything is freed");
    std::printf(g_fails ? "FAIL\n" : "PASS\n");
    return g_fails ? 1 : 0;
}
