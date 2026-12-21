// Compare both stored tensors with allreduce_peer + wait_seq + late_post on a real peer pair.
// Pass --bench to time the two paths after the bitwise checks.
#include <cstdio>

#if !defined(MAYA_USE_HIP) && !defined(DS4_CUDA_PEER_AR)
int main() {
    std::puts("SKIP: DS4 peer all-reduce is disabled");
    return 77;
}
#else
#include "../src/ds4/ds4_kernels.cuh"
#include "../src/ds4/ds4_peer_cuda_compat.cuh"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace maya::ds4;

#define CK(call) do { const auto status = (call); if (status != hipSuccess) { \
    std::fprintf(stderr, "line %d: %s: %s\n", __LINE__, #call, hipGetErrorString(status)); \
    std::exit(1); \
} } while (0)
#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (0)

namespace {
constexpr int D = 5120, H = 4;
constexpr size_t stride = size_t(kWin) * D;

struct Rank {
    int id = -1;
    hipStream_t stream{};
    PeerAr peer;
    float *x[2]{}, *out[2]{}, *res = nullptr, *post = nullptr, *comb = nullptr;
};

bool same(const float* a, const float* b, size_t n) {
    std::vector<float> ref(n), fused(n);
    CK(hipMemcpy(ref.data(), a, n * sizeof(float), hipMemcpyDeviceToHost));
    CK(hipMemcpy(fused.data(), b, n * sizeof(float), hipMemcpyDeviceToHost));
    return std::memcmp(ref.data(), fused.data(), n * sizeof(float)) == 0;
}
}  // namespace

int main(int argc, char** argv) {
    Rank ranks[2];
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 2) {
        std::puts("SKIP: need two GPUs");
        return 77;
    }
    for (int i = 0; i < count && ranks[0].id < 0; ++i) {
        for (int j = i + 1; j < count; ++j) {
            int ij = 0, ji = 0;
            CK(hipDeviceCanAccessPeer(&ij, i, j));
            CK(hipDeviceCanAccessPeer(&ji, j, i));
            if (ij && ji) {
                ranks[0].id = i;
                ranks[1].id = j;
                break;
            }
        }
    }
    if (ranks[0].id < 0) {
        std::puts("SKIP: no bidirectional GPU peer pair");
        return 77;
    }

    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dist(-1.25f, 1.25f);
    auto random_rows = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& f : v) f = dist(rng);
        return v;
    };
    const auto res = random_rows(stride * H), post = random_rows(kWin * 8), comb = random_rows(kWin * 64);
    const std::vector<float> input[] = {random_rows(stride), random_rows(stride)};
    Resp* answer = nullptr;
    CK(hipHostMalloc(&answer, sizeof(Resp), hipHostMallocMapped | hipHostMallocPortable));
    std::memset(answer, 0, sizeof(Resp));
    for (auto& row : answer->part)
        for (float& f : row) f = dist(rng);
    unsigned seq = 0xfffffff0u, sq = 100;  // cross the wrap while alternating slots
    const std::vector<unsigned> flags(2 * kPeerArBlocks * kPeerArFlagStride, seq);
    for (int mi = 0; mi < 2; ++mi) {
        auto& r = ranks[mi];
        CK(hipSetDevice(r.id));
        const auto pe = hipDeviceEnablePeerAccess(ranks[1 - mi].id, 0);
        if (pe != hipErrorPeerAccessAlreadyEnabled) CK(pe);
        (void) hipGetLastError();
        peer_ar_preload();
        CK(hipStreamCreate(&r.stream));
        int khz = 0;
        CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, r.id));
        CHECK(khz > 0);
        r.peer.timeout_ticks = uint64_t(khz) * 2000;
        r.peer.stride = stride;
        CK(hipExtMallocWithFlags((void**) &r.peer.recv, 2 * stride * sizeof(float), hipDeviceMallocUncached));
        CK(hipExtMallocWithFlags((void**) &r.peer.flags, flags.size() * sizeof(unsigned), hipDeviceMallocUncached));
        CK(hipMemcpy(r.peer.flags, flags.data(), flags.size() * sizeof(unsigned), hipMemcpyHostToDevice));
        CK(hipMalloc(&r.peer.error, sizeof(unsigned)));
        CK(hipMemset(r.peer.error, 0, sizeof(unsigned)));
        for (int path = 0; path < 2; ++path) {
            CK(hipMalloc(&r.x[path], stride * sizeof(float)));
            CK(hipMalloc(&r.out[path], stride * H * sizeof(float)));
        }
        auto upload = [](float*& p, const std::vector<float>& v) {
            CK(hipMalloc(&p, v.size() * sizeof(float)));
            CK(hipMemcpy(p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
        };
        upload(r.res, res);
        upload(r.post, post);
        upload(r.comb, comb);
        // Load the reference kernels before either rank can be spinning for its peer.
        CK(hipMemset(r.x[0], 0, D * sizeof(float)));
        wait_seq(&answer->seq, 0, r.stream);
        CHECK(late_post(r.x[0], 1, D, answer->part[0], kMaxDim, answer->cpu,
                        {r.res, r.post, r.comb, D, H, r.out[0]}, r.stream));
        CK(hipStreamSynchronize(r.stream));
    }
    for (int mi = 0; mi < 2; ++mi) {
        ranks[mi].peer.peer_recv = ranks[1 - mi].peer.recv;
        ranks[mi].peer.peer_flags = ranks[1 - mi].peer.flags;
    }
    auto launch = [&](bool fused, int T, int dim) {
        ++seq;
        for (int mi = 0; mi < 2; ++mi) {
            auto& r = ranks[mi];
            CK(hipSetDevice(r.id));
            const HcPost hp{r.res, r.post, r.comb, dim, H, r.out[fused]};
            if (fused) {
                CHECK(allreduce_peer_late_post(r.x[1], T, dim, r.peer, mi, seq, &answer->seq, sq,
                                               answer->part[0], kMaxDim, answer->cpu, r.stream, hp));
            } else {
                CHECK(allreduce_peer(r.x[0], T * dim, r.peer, mi, seq, r.stream));
                wait_seq(&answer->seq, sq, r.stream);
                CHECK(late_post(r.x[0], T, dim, answer->part[0], kMaxDim, answer->cpu, hp, r.stream));
            }
        }
    };
    auto sync = [&] {
        for (const auto& r : ranks) {
            CK(hipSetDevice(r.id));
            CK(hipStreamSynchronize(r.stream));
            unsigned error = 0;
            CK(hipMemcpy(&error, r.peer.error, sizeof(error), hipMemcpyDeviceToHost));
            CHECK(error == 0);
        }
    };

    // One block, partial rows, five blocks per row and a grid capped at kPeerArBlocks.
    for (int dim : {D, 260}) {
        for (int T = 1; T <= kWin; ++T) {
            const size_t n = size_t(T) * dim;
            for (int pat = 0; pat < 4; ++pat) {
                for (int mi = 0; mi < 2; ++mi) {
                    auto& r = ranks[mi];
                    CK(hipSetDevice(r.id));
                    for (int p = 0; p < 2; ++p) {
                        CK(hipMemcpy(r.x[p], input[mi].data(), n * sizeof(float), hipMemcpyHostToDevice));
                        CK(hipMemset(r.out[p], p ? 0xa5 : 0x5a, n * H * sizeof(float)));
                    }
                }
                for (int pass = 0; pass < 2; ++pass) {
                    const bool fused = pass == (pat & 1);  // exercise both slots
                    const bool delay = fused && pat == 3;
                    ++sq;
                    auto publish = [&] {
                        for (int t = 0; t < T; ++t)
                            answer->cpu[t] = pat == 0 ? 0 : pat == 1 ? 1 : pat == 2 ? t % 2 : t % 3 == 0;
                        std::atomic_thread_fence(std::memory_order_release);
                        *reinterpret_cast<volatile unsigned*>(&answer->seq) = sq;
                    };
                    if (!delay) publish();
                    else std::memset(answer->cpu, 0, sizeof(answer->cpu));
                    launch(fused, T, dim);
                    if (delay) {
                        std::this_thread::sleep_for(std::chrono::microseconds(60));
                        publish();
                    }
                    sync();
                }
                for (const auto& r : ranks) {
                    CK(hipSetDevice(r.id));
                    if (!same(r.x[0], r.x[1], n) || !same(r.out[0], r.out[1], n * H)) {
                        std::fprintf(stderr, "FAIL: GPU%d dim=%d T=%d pattern=%d\n", r.id, dim, T, pat);
                        return 1;
                    }
                }
            }
        }
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        // Keep repeated in-place sums finite. Read a host part for the first token.
        std::memset(answer->part, 0, sizeof(answer->part));
        std::memset(answer->cpu, 0, sizeof(answer->cpu));
        answer->cpu[0] = 1;
        std::atomic_thread_fence(std::memory_order_release);
        *reinterpret_cast<volatile unsigned*>(&answer->seq) = ++sq;
        for (const auto& r : ranks) {
            CK(hipSetDevice(r.id));
            for (float* x : r.x) CK(hipMemset(x, 0, stride * sizeof(float)));
        }
        for (int T : {1, 6}) {
            auto time_us = [&](bool fused) {
                for (int i = 0; i < 200; ++i) launch(fused, T, D);
                sync();
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < 2000; ++i) launch(fused, T, D);
                sync();
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 2000;
            };
            const double ref = time_us(false), fused = time_us(true);
            std::printf("BENCH T=%d: 3-kernel=%.2f us vs fused=%.2f us (%.2fx)\n", T, ref, fused, ref / fused);
        }
    }
    for (const auto& r : ranks) {
        CK(hipSetDevice(r.id));
        CK(hipStreamDestroy(r.stream));
        for (float* x : r.x) CK(hipFree(x));
        for (float* out : r.out) CK(hipFree(out));
        CK(hipFree(r.res));
        CK(hipFree(r.post));
        CK(hipFree(r.comb));
        CK(hipFree(r.peer.recv));
        CK(hipFree(r.peer.flags));
        CK(hipFree(r.peer.error));
    }
    CK(hipHostFree(answer));
    std::printf("ds4_fused_peer_post_test: PASS (GPU%d<->GPU%d, 0 ULP)\n", ranks[0].id, ranks[1].id);
    return 0;
}
#endif
