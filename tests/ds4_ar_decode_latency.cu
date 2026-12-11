// tests/ds4_ar_decode_latency.cu - a TP2 decode window's all-reduce (T x 5120 floats, as G.ar's) on three transports:
//   host  : allreduce() over host-mapped rows (xfer_put + ar_sum_kernel) - the decode default
//   ar2   : allreduce() with ar2 = 1 (DS4_AR2_DECODE=1: one pipelined launch, the sums bit for bit)
//   peer  : allreduce_peer() into the partner's VRAM (the prompt path's transport, MAYA_DS4_PEER_VMM's buffers)
// Each member's host thread enqueues `reps` all-reduces back to back on its own stream (steady state, launches
// included), best of 3 trials. Then one all-reduce per transport on the same inputs: peer and ar2 must equal host bit
// for bit. Needs two GPUs with peer access and ~200 MiB free on each. Local test (2026-12-01), not upstream.
#include "../src/ds4/ds4_kernels.cuh"
#include "../src/ds4/ds4_peer_cuda_compat.cuh"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
using namespace maya::ds4;
#define CK(x) do { const auto status_ = (x); if (status_ != hipSuccess) { \
    std::fprintf(stderr, "line %d %s: %s\n", __LINE__, #x, hipGetErrorString(status_)); std::exit(2); } } while (0)

constexpr int D = 5120, kStride = kWin * D;

__global__ void fill(float* x, int n, int rank, unsigned seed) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const unsigned h = unsigned(i) * 2654435761u ^ (seed * 2246822519u + unsigned(rank) * 3266489917u);
        x[i] = float(int(h % 200001u) - 100000) * 1e-3f;
    }
}
__global__ void diff(const float* a, const float* b, int n, unsigned* bad) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (__float_as_uint(a[i]) != __float_as_uint(b[i])) atomicAdd(bad, 1u);
}

struct Rank {
    float *x = nullptr, *ref = nullptr;
    unsigned *cnt = nullptr, *bad = nullptr;
    PeerAr peer;
    hipStream_t st{};
};

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 2000;
    int count = 0;
    CK(hipGetDeviceCount(&count));
    if (count < 2) { std::puts("SKIP: two GPUs needed"); return 77; }
    std::array<Rank, 2> r;
    for (int i = 0; i < 2; ++i) {
        CK(hipSetDevice(i));
        int capable = 0;
        CK(hipDeviceCanAccessPeer(&capable, i, 1 - i));
        if (!capable) { std::puts("SKIP: no peer access"); return 77; }
        const auto s = hipDeviceEnablePeerAccess(1 - i, 0);
        if (s != hipErrorPeerAccessAlreadyEnabled) CK(s);
        (void) hipGetLastError();
    }
    ArGroup host;                       // G.ar's shape: 2 members, 4 slots, a window's rows
    host.nm = 2; host.slots = 4; host.stride = kStride;
    CK(hipHostMalloc(&host.data, (size_t) 2 * 4 * kStride * sizeof(float), hipHostMallocMapped | hipHostMallocPortable));
    CK(hipHostMalloc(&host.flags, (size_t) 2 * 4 * 32 * sizeof(unsigned), hipHostMallocMapped | hipHostMallocPortable));
    std::memset(host.flags, 0, (size_t) 2 * 4 * 32 * sizeof(unsigned));
    ArGroup ar2 = host;                 // its own rows and progress words
    CK(hipHostMalloc(&ar2.data, (size_t) 2 * 4 * kStride * sizeof(float), hipHostMallocMapped | hipHostMallocPortable));
    CK(hipHostMalloc(&ar2.pflags, (size_t) 2 * 4 * kAr2Blocks * 16 * sizeof(unsigned), hipHostMallocMapped | hipHostMallocPortable));
    std::memset(ar2.pflags, 0, (size_t) 2 * 4 * kAr2Blocks * 16 * sizeof(unsigned));
    ar2.flags = nullptr; ar2.ar2 = 1;
    const int flag_count = 2 * kPeerArBlocks * kPeerArFlagStride;
    for (int i = 0; i < 2; ++i) {
        CK(hipSetDevice(i));
        auto& q = r[i];
        int khz = 0;
        CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, i));
        CK(hipStreamCreateWithFlags(&q.st, hipStreamNonBlocking));
        CK(hipMalloc(&q.x, (size_t) kStride * sizeof(float)));
        CK(hipMalloc(&q.ref, (size_t) kStride * sizeof(float)));
        CK(hipMalloc(&q.cnt, 64));
        CK(hipMemset(q.cnt, 0, 64));
        CK(hipMalloc(&q.bad, sizeof(unsigned)));
        CK(hipMalloc(&q.peer.error, 4 * sizeof(unsigned)));
        CK(hipMemset(q.peer.error, 0, 4 * sizeof(unsigned)));
        CK(hipMalloc(&q.peer.failure, sizeof(PeerArFailure)));
        CK(hipExtMallocWithFlags((void**) &q.peer.recv, 2ull * kStride * sizeof(float), hipDeviceMallocUncached));
        CK(hipExtMallocWithFlags((void**) &q.peer.flags, flag_count * sizeof(unsigned), hipDeviceMallocUncached));
        CK(hipMemset(q.peer.flags, 0, flag_count * sizeof(unsigned)));
        q.peer.stride = kStride;
        q.peer.timeout_ticks = uint64_t(khz) * 10000;   // 10 s
        peer_ar_preload();
        CK(hipDeviceSynchronize());
    }
    for (int i = 0; i < 2; ++i) { r[i].peer.peer_recv = r[1 - i].peer.recv; r[i].peer.peer_flags = r[1 - i].peer.flags; }
    unsigned seq[3] = {0, 0, 0};        // each transport's own running sequence (its flags start at 0)
    auto run = [&](int tp, int n, int count_) {
        std::vector<std::thread> th;
        const unsigned s0 = seq[tp];
        for (int m = 0; m < 2; ++m)
            th.emplace_back([&, m] {
                CK(hipSetDevice(m));
                auto& q = r[m];
                for (int k = 0; k < count_; ++k) {
                    const unsigned sq = s0 + 1 + (unsigned) k;
                    if (tp == 0) allreduce(q.x, n, host, m, sq, q.cnt, q.st);
                    else if (tp == 1) allreduce(q.x, n, ar2, m, sq, q.cnt, q.st);
                    else if (!allreduce_peer(q.x, n, q.peer, m, sq, q.st)) { std::fprintf(stderr, "peer launch failed\n"); std::exit(4); }
                }
                CK(hipStreamSynchronize(q.st));
            });
        for (auto& t : th) t.join();
        seq[tp] = s0 + (unsigned) count_;
    };
    const char* names[3] = {"host", "ar2", "peer"};
    std::printf("decode all-reduce, 2 members, D=%d, %d back to back per trial, best of 3 (us each)\n", D, reps);
    std::printf("%4s %8s %8s %8s %8s\n", "T", "host", "ar2", "peer", "peer/host");
    for (int T : {1, 2, 3, 4, 5, 6, 8, 12, 16}) {
        const int n = T * D;
        double best[3] = {1e30, 1e30, 1e30};
        for (int tp = 0; tp < 3; ++tp) {
            run(tp, n, 50);   // warm-up
            for (int trial = 0; trial < 3; ++trial) {
                const auto t0 = std::chrono::steady_clock::now();
                run(tp, n, reps);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                best[tp] = std::min(best[tp], us / reps);
            }
        }
        std::printf("%4d %8.2f %8.2f %8.2f %8.2f\n", T, best[0], best[1], best[2], best[2] / best[0]);
    }
    // exactness: one all-reduce each on the same inputs; peer and ar2 against host, bit for bit
    unsigned bad_total = 0;
    for (int T : {1, 5, 16}) {
        const int n = T * D;
        for (int tp = 0; tp < 3; ++tp) {
            for (int m = 0; m < 2; ++m) { CK(hipSetDevice(m)); fill<<<64, 256, 0, r[m].st>>>(r[m].x, n, m, 7u + (unsigned) T); }
            run(tp, n, 1);
            for (int m = 0; m < 2; ++m) {
                CK(hipSetDevice(m));
                if (tp == 0) CK(hipMemcpyAsync(r[m].ref, r[m].x, (size_t) n * 4, hipMemcpyDeviceToDevice, r[m].st));
                else {
                    CK(hipMemsetAsync(r[m].bad, 0, 4, r[m].st));
                    diff<<<64, 256, 0, r[m].st>>>(r[m].x, r[m].ref, n, r[m].bad);
                    unsigned b = 0;
                    CK(hipMemcpyAsync(&b, r[m].bad, 4, hipMemcpyDeviceToHost, r[m].st));
                    CK(hipStreamSynchronize(r[m].st));
                    if (b) std::printf("MISMATCH T=%d %s member %d: %u values\n", T, names[tp], m, b);
                    bad_total += b;
                }
            }
        }
    }
    unsigned e[2] = {0, 0};
    for (int m = 0; m < 2; ++m) { CK(hipSetDevice(m)); CK(hipMemcpy(&e[m], r[m].peer.error, 4, hipMemcpyDeviceToHost)); }
    std::printf("exactness: %s (peer and ar2 against host, T = 1, 5, 16); peer error words %u %u\n",
                bad_total == 0 ? "bit for bit" : "MISMATCH", e[0], e[1]);
    return bad_total == 0 && e[0] == 0 && e[1] == 0 ? 0 : 1;
}
