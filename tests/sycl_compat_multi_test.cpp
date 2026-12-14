// tests/sycl_compat_multi_test.cpp - the Intel build's CUDA names on several cards, as maya-ds4's layer pipeline uses
// them: device numbers in PCI order, a thread-local current device, memory and free memory a
// card, a kernel on each card writing its own memory, a card's result handed to the next card through pinned host
// memory with the next card's stream waiting for the first card's event (ds4_model.cu:18706-18711), threads each on
// its own card launching at once, and a kernel on a card other than 0 waiting for a flag the host writes in pinned
// memory made while card 0 was current.  Needs two cards or more; every visible card takes part.
#include "maya/gpu_kernel.h"
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    std::fflush(stdout);
    if (!ok) fails++;
}

// a value that takes a while to compute (the first card's kernel is still running when the host submits the next
// card's work, so a missing wait shows as stale data)
__device__ __host__ inline float slow_value(unsigned seed, unsigned i, int rounds) {
    unsigned h = seed * 2654435761u ^ i;
    for (int r = 0; r < rounds; ++r) h = h * 1664525u + 1013904223u + (h >> 13);
    return (float) (h & 0xffffu);
}
__global__ void fill_kernel(float* out, unsigned n, unsigned seed, int rounds) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = slow_value(seed, i, rounds);
}
__global__ void twice_plus_one_kernel(float* x, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * 2.0f + 1.0f;
}
__global__ void count_kernel(unsigned* c) {
    if (threadIdx.x == 0) c[0] += 1u;
}
// polls a host-written flag, at most `limit` times (no unbounded spin: xe resets an engine after 5 s)
__global__ void flag_wait_kernel(const unsigned* flag, unsigned want, unsigned limit, unsigned* out) {
    if (threadIdx.x != 0) return;
    unsigned v = 0, n = 0;
    for (; n < limit; ++n) {
        __nanosleep(100);
        v = *(const volatile unsigned*) flag;
        if (v == want) break;
    }
    out[0] = v, out[1] = n;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

int main() {
    namespace sc = maya::sycl_compat;
    int n = 0;
    cudaGetDeviceCount(&n);
    std::printf("devices: %d\n", n);
    bool order = true;
    for (int d = 0; d < n; ++d) {
        std::printf("  %d: %s %s\n", d, sc::device(d).pci.c_str(),
                    sc::device(d).dev.get_info<sycl::info::device::name>().c_str());
        if (d > 0) order = order && sc::device(d - 1).pci < sc::device(d).pci;
        char bus[32];
        order = order && cudaDeviceGetPCIBusId(bus, sizeof bus, d) == cudaSuccess && sc::device(d).pci == bus;
    }
    if (n < 2) {
        std::printf("FAIL needs two cards or more\n");
        return 1;
    }
    check(order, "device numbers in ascending PCI address order; cudaDeviceGetPCIBusId gives each one's");

    {   // the current device: the thread's own; a new thread starts on device 0
        cudaSetDevice(n - 1);
        int here = -1, there = -1;
        cudaGetDevice(&here);
        std::thread([&] { cudaGetDevice(&there); }).join();
        check(here == n - 1 && there == 0 && cudaSetDevice(n) != cudaSuccess,
              "cudaSetDevice / cudaGetDevice: thread-local, a new thread on 0, an unknown device refused");
        cudaSetDevice(0);
    }

    {   // memory a card: an allocation counts on the current card alone; freed with another card current
        const size_t big = size_t(1) << 30;
        std::vector<size_t> f0(n), f1(n), f2(n);
        size_t tot = 0;
        for (int d = 0; d < n; ++d) cudaSetDevice(d), cudaMemGetInfo(&f0[d], &tot);
        cudaSetDevice(n - 1);
        void* p = nullptr;
        const bool got = cudaMalloc(&p, big) == cudaSuccess;
        for (int d = 0; d < n; ++d) cudaSetDevice(d), cudaMemGetInfo(&f1[d], &tot);
        cudaSetDevice(0);
        cudaFree(p);
        for (int d = 0; d < n; ++d) cudaSetDevice(d), cudaMemGetInfo(&f2[d], &tot);
        bool ok = got && sc::device_of(p) == -1;   // (freed: none of ours)
        for (int d = 0; d < n; ++d) {
            const long long drop = (long long) f0[d] - (long long) f1[d], back = (long long) f2[d] - (long long) f1[d];
            std::printf("  card %d: free %.3f -> %.3f -> %.3f GiB\n", d, f0[d] / 1073741824.0, f1[d] / 1073741824.0,
                        f2[d] / 1073741824.0);
            if (d == n - 1) ok = ok && drop >= (long long) big && back >= (long long) big;
            else ok = ok && drop < (long long) (64 << 20) && drop > -(long long) (64 << 20);
        }
        check(ok, "cudaMalloc / cudaMemGetInfo a card; cudaFree with another card current");
    }

    const unsigned N = 16u << 20;   // 64 MiB of floats
    const int rounds = 400;
    std::vector<float*> buf(n);
    std::vector<cudaStream_t> st(n);
    for (int d = 0; d < n; ++d) {
        cudaSetDevice(d);
        cudaMalloc(&buf[d], (size_t) N * sizeof(float));
        cudaStreamCreateWithFlags(&st[d], cudaStreamNonBlocking);
    }
    std::vector<float> want(N), got(N);

    {   // a kernel on each card writing its own memory
        bool ok = true;
        for (int d = 0; d < n; ++d) {
            cudaSetDevice(d);
            ok = ok && sc::device_of(*st[d]) == d && sc::device_of(buf[d]) == d;
            MAYA_LAUNCH((N + 255) / 256, 256, st[d], fill_kernel)(buf[d], N, 100u + d, 4);
        }
        for (int d = 0; d < n; ++d) {
            cudaSetDevice(d);
            cudaStreamSynchronize(st[d]);
            cudaMemcpy(got.data(), buf[d], (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
            for (unsigned i = 0; i < N; i += 997) ok = ok && got[i] == slow_value(100u + d, i, 4);
        }
        check(ok, "a stream belongs to the card current at creation; a kernel on each card writes its own memory");
    }

    {   // card A -> pinned host -> card B, B's stream waiting for A's event (ds4_model.cu:18706-18711), every pair
        // in a ring; the pinned buffer made while the LAST card was current
        cudaSetDevice(n - 1);
        float* pin = nullptr;
        cudaMallocHost(&pin, (size_t) N * sizeof(float));
        cudaSetDevice(0);
        cudaEvent_t ev = nullptr;
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        int bad_rounds = 0, unsafe_bad = 0;
        double t_wait = 0;
        for (int pass = 0; pass < 2; ++pass) {   // pass 0: with the wait; pass 1: without (shows the test sees a race)
            for (int a = 0; a < n; ++a) {
                const int b = (a + 1) % n;
                const unsigned seed = 1000u + 17u * a + 7u * pass;
                cudaSetDevice(a);
                MAYA_LAUNCH((N + 255) / 256, 256, st[a], fill_kernel)(buf[a], N, seed, rounds);
                cudaMemcpyAsync(pin, buf[a], (size_t) N * sizeof(float), cudaMemcpyDeviceToHost, st[a]);
                cudaEventRecord(ev, st[a]);
                cudaSetDevice(b);
                const double t0 = now();
                if (pass == 0) cudaStreamWaitEvent(st[b], ev, 0);
                t_wait += now() - t0;
                cudaMemcpyAsync(buf[b], pin, (size_t) N * sizeof(float), cudaMemcpyHostToDevice, st[b]);
                MAYA_LAUNCH((N + 255) / 256, 256, st[b], twice_plus_one_kernel)(buf[b], N);
                cudaStreamSynchronize(st[b]);
                cudaStreamSynchronize(st[a]);
                cudaMemcpy(got.data(), buf[b], (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
                unsigned off = 0;
                for (unsigned i = 0; i < N; i += 991) off += got[i] != slow_value(seed, i, rounds) * 2.0f + 1.0f;
                if (pass == 0) bad_rounds += off != 0;
                else unsafe_bad += off != 0;
                std::printf("  %s %d -> %d: %u of %u sampled values off\n", pass ? "no wait" : "wait   ", a, b, off,
                            (N + 990) / 991);
            }
        }
        std::printf("  host time in the cross-card cudaStreamWaitEvent: %.3f ms over %d calls (MAYA_SYCL_XWAIT=%s)\n",
                    t_wait * 1e3, n, sc::cross_wait_on_host() ? "host" : "card");
        check(bad_rounds == 0, "card A's result to card B through pinned host memory, B's stream waiting for A's "
                               "event: every pair right");
        std::printf("  (without the wait %d of %d pairs were off: the test %s a missing wait)\n", unsafe_bad, n,
                    unsafe_bad ? "sees" : "did not see");
        cudaEventDestroy(ev);
        cudaFreeHost(pin);
    }

    {   // a copy between two cards' memory, sync and async, both kinds the source uses
        bool ok = true;
        for (int k = 0; k < 3; ++k) {
            cudaSetDevice(0);
            MAYA_LAUNCH((N + 255) / 256, 256, st[0], fill_kernel)(buf[0], N, 555u + k, 4);
            cudaStreamSynchronize(st[0]);
            cudaSetDevice(n - 1);
            cudaMemset(buf[1], 0, (size_t) N * sizeof(float));
            if (k == 0) cudaMemcpy(buf[1], buf[0], (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice);
            if (k == 1) cudaMemcpy(buf[1], buf[0], (size_t) N * sizeof(float), cudaMemcpyDefault);
            if (k == 2) {
                cudaMemcpyAsync(buf[1], buf[0], (size_t) N * sizeof(float), cudaMemcpyDefault, nullptr);
                cudaDeviceSynchronize();
                cudaSetDevice(1), cudaDeviceSynchronize();
            }
            cudaMemcpy(got.data(), buf[1], (size_t) N * sizeof(float), cudaMemcpyDeviceToHost);
            unsigned off = 0;
            for (unsigned i = 0; i < N; ++i) off += got[i] != slow_value(555u + k, i, 4);
            std::printf("  card 0 -> card 1 copy (%s): %u of %u values off\n",
                        k == 0 ? "cudaMemcpy D2D" : k == 1 ? "cudaMemcpy Default" : "cudaMemcpyAsync Default, no stream",
                        off, N);
            ok = ok && off == 0;
        }
        check(ok, "a copy from one card's memory to another's (no current-device rule needed)");
    }

    {   // threads, each on its own card, launching at once
        const int L = 4000;
        std::vector<unsigned*> cnt(n);
        std::vector<double> us(n);
        std::vector<unsigned> res(n);
        std::vector<int> start_dev(n, -1);
        for (int d = 0; d < n; ++d) cudaSetDevice(d), cudaMalloc(&cnt[d], 4), cudaMemset(cnt[d], 0, 4);
        std::atomic<int> ready{0};
        std::vector<std::thread> th;
        for (int d = 0; d < n; ++d)
            th.emplace_back([&, d] {
                cudaGetDevice(&start_dev[d]);
                cudaSetDevice(d);
                cudaStream_t s = nullptr;
                cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                MAYA_LAUNCH(1, 32, s, count_kernel)(cnt[d]);   // (the first launch: JIT, not timed)
                cudaStreamSynchronize(s);
                ++ready;
                while (ready.load() < n) {
                }
                const double t0 = now();
                for (int i = 0; i < L; ++i) MAYA_LAUNCH(1, 32, s, count_kernel)(cnt[d]);
                us[d] = (now() - t0) / L * 1e6;
                cudaStreamSynchronize(s);
                cudaMemcpy(&res[d], cnt[d], 4, cudaMemcpyDeviceToHost);
                cudaStreamDestroy(s);
            });
        for (auto& t : th) t.join();
        bool ok = true;
        for (int d = 0; d < n; ++d) {
            std::printf("  thread on card %d: %.2f us a launch, count %u\n", d, us[d], res[d]);
            ok = ok && res[d] == (unsigned) L + 1 && start_dev[d] == 0;
        }
        check(ok, "threads each on its own card launching at once: every launch ran on its card");
        for (int d = 0; d < n; ++d) cudaFree(cnt[d]);
    }

    {   // measured, not checked: host memory over many launches alternating cards in the one context (another port saw
        // one SYCL context over several B70s grow host RAM on every launch), and the host's time in a stream wait for
        // an event of its own card against another card's
        const auto rss = [] {
            long pages = 0, res = 0;
            if (std::FILE* f = std::fopen("/proc/self/statm", "r")) {
                if (std::fscanf(f, "%ld %ld", &pages, &res) != 2) res = 0;
                std::fclose(f);
            }
            return (double) res * 4096.0;
        };
        std::vector<unsigned*> c(n);
        for (int d = 0; d < n; ++d) cudaSetDevice(d), cudaMalloc(&c[d], 4);
        cudaSetDevice(0);
        cudaStream_t s0b = nullptr;   // (a second stream on card 0)
        cudaStreamCreateWithFlags(&s0b, cudaStreamNonBlocking);
        // cards: 1 = card 0 alone, n = alternating every launch, -1 = two streams of card 0 alternating;
        // burst: launches on one card before the next
        const auto loop = [&](int L, int cards, int burst = 1) {
            for (int i = 0; i < L; ++i) {
                const int d = cards < 0 ? 0 : (i / burst) % cards;
                cudaSetDevice(d);
                cudaStream_t q = cards < 0 && (i & 1) ? s0b : st[d];
                MAYA_LAUNCH(1, 32, q, count_kernel)(c[d]);
                if (i % 2000 == 1999)
                    for (int e = 0; e < n; ++e) cudaStreamSynchronize(st[e]);
            }
            for (int e = 0; e < n; ++e) cudaStreamSynchronize(st[e]);
            cudaStreamSynchronize(s0b);
        };
        loop(20000, n);   // (warm)
        const int L = 200000;
        const int runs[][2] = {{1, 1}, {n, 1}, {1, 1}, {n, 1}, {-1, 1}, {n, 500}};
        for (const auto& r : runs) {   // (card 0 alone, alternating cards twice, then two streams of card 0, bursts)
            const double r0 = rss(), t0 = now();
            loop(L, r[0], r[1]);
            const double r1 = rss(), dt = now() - t0;
            std::printf("  %d launches, %s: host RSS %.1f -> %.1f MiB, %.2f bytes a launch, %.2f us a launch\n", L,
                        r[0] == 1    ? "card 0 alone"
                        : r[0] < 0   ? "two streams of card 0 alternating"
                        : r[1] == 1  ? "cards alternating every launch"
                                     : "cards alternating every 500 launches",
                        r0 / 1048576.0, r1 / 1048576.0, (r1 - r0) / L, dt / L * 1e6);
        }
        cudaStreamDestroy(s0b);
        cudaEvent_t ev = nullptr;
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        double same = 0, cross = 0;
        const int W = 200;
        for (int i = 0; i < W; ++i)
            for (int k = 0; k < 2; ++k) {
                cudaSetDevice(0);
                MAYA_LAUNCH((N + 255) / 256, 256, st[0], fill_kernel)(buf[0], N, 7u, 4);
                cudaEventRecord(ev, st[0]);
                const int b = k ? 1 : 0;
                cudaSetDevice(b);
                cudaStream_t s = b ? st[1] : nullptr;   // (card 0's default stream: same card, another queue)
                const double w0 = now();
                cudaStreamWaitEvent(s, ev, 0);
                (k ? cross : same) += now() - w0;
                cudaStreamSynchronize(s);
                cudaStreamSynchronize(st[0]);
            }
        std::printf("  host time a cudaStreamWaitEvent on a pending event: same card %.1f us, another card %.1f us "
                    "(%d each)\n", same / W * 1e6, cross / W * 1e6, W);
        cudaEventDestroy(ev);
        for (int d = 0; d < n; ++d) cudaFree(c[d]);
    }

    {   // on the last card: a kernel polls a host-written flag in pinned memory made while card 0 was current
        cudaSetDevice(0);
        unsigned* flag = nullptr;
        cudaHostAlloc(&flag, 64, cudaHostAllocMapped);
        unsigned* dflag = nullptr;
        cudaHostGetDevicePointer(&dflag, flag, 0);
        cudaSetDevice(n - 1);
        unsigned* out = nullptr;
        cudaMalloc(&out, 8);
        flag[0] = 0;
        MAYA_LAUNCH(1, 32, st[n - 1], flag_wait_kernel)(dflag, 0xC0FFEEu, 400000u, out);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        std::atomic_ref<unsigned>(flag[0]).store(0xC0FFEEu);
        const double t0 = now();
        cudaStreamSynchronize(st[n - 1]);
        const double dt = now() - t0;
        unsigned o[2] = {0, 0};
        cudaMemcpy(o, out, 8, cudaMemcpyDeviceToHost);
        std::printf("  card %d saw %#x after %u polls, %.3f ms after the host's write\n", n - 1, o[0], o[1], dt * 1e3);
        check(o[0] == 0xC0FFEEu && o[1] < 400000u, "a kernel on the last card sees the host's write to pinned memory "
                                                    "made with card 0 current");
        cudaFree(out);
        cudaFreeHost(flag);
    }

    for (int d = 0; d < n; ++d) cudaSetDevice(d), cudaStreamDestroy(st[d]), cudaFree(buf[d]);
    std::printf("%s\n", fails ? "sycl_compat_multi_test: FAILED" : "sycl_compat_multi_test: all passed");
    return fails ? 1 : 0;
}
