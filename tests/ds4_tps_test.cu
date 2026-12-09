// tests/ds4_tps_test.cu - MAYA_DS4_TPS without a model, on one GPU:
//  1. a window's experts with some of them streamed - the plan's entries the host left to the CPU lane patched by
//     tps::take with the addresses of the same blobs' copies in pinned host memory (cudaHostRegister, as the CPU lane's
//     experts are pinned), then grouped and computed as the engine does (glmf::moe_win_group + exl3::win_experts) -
//     give the same outputs, bit for bit, as the same experts all read from VRAM (T 1, 4 and 16 tokens, mixed bitrates);
//  2. the take's protocol with the service thread: no wait when every pick is in VRAM; only the entries left to the host
//     (plan 0, pick < k) take an address, a VRAM entry or a pick past k never does; a publication after the take
//     started is waited for; a ring slot still holding an older request is never read; and when nothing is published
//     the take gives up after its wait, raises the flag and leaves the plan as it was.
// Below sm_80 it skips (a SKIP line, exit 0).
//
//   cmake --build build --target ds4_tps_test && build/ds4_tps_test
#include "../src/ds4/ds4_tps.cuh"
#include "maya/kernels/exl3.hpp"
#include "maya/kernels/glm_fast.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace ex = maya::kernels::exl3;
namespace gf = maya::kernels::glmf;
namespace tps = maya::ds4::tps;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

int g_fail = 0;
std::mt19937_64 g_rng(4242);

void report(const std::string& what, bool ok, const std::string& detail = "") {
    std::printf("  %-74s %s%s\n", what.c_str(), ok ? "ok" : "FAIL", detail.empty() ? "" : ("  (" + detail + ")").c_str());
    if (!ok) ++g_fail;
}

size_t a256(size_t v) { return (v + 255) & ~(size_t) 255; }

// one expert's blob (gate, up: E -> F; down: F -> E), each part at bitrate k2[r]: random trellis words (any pattern is
// a valid encoding), +-1 scales
constexpr int E = 512, F = 384;
struct Blob {
    std::vector<uint8_t> bytes;
    ex::ExpertLayout lay;
};
Blob make_blob(const int k2[3]) {
    Blob b;
    b.lay.cb = 2;
    size_t at = 0;
    for (int r = 0; r < 3; ++r) {
        const int k = r < 2 ? E : F, n = r < 2 ? F : E;
        b.lay.trellis[r] = at;
        at = a256(at + (size_t) (k / 16) * (n / 16) * 16 * k2[r]);
        b.lay.suh[r] = at;
        at = a256(at + (size_t) k * 2);
        b.lay.svh[r] = at;
        at = a256(at + (size_t) n * 2);
        b.lay.k2[r] = k2[r];
    }
    b.bytes.assign(at, 0);
    for (int r = 0; r < 3; ++r) {
        const int k = r < 2 ? E : F, n = r < 2 ? F : E;
        uint64_t* t = (uint64_t*) (b.bytes.data() + b.lay.trellis[r]);
        for (size_t i = 0; i < (size_t) (k / 16) * (n / 16) * 16 * k2[r] / 8; ++i) t[i] = g_rng();
        uint16_t* su = (uint16_t*) (b.bytes.data() + b.lay.suh[r]);
        for (int i = 0; i < k; ++i) su[i] = (g_rng() & 1) ? 0x3C00 : 0xBC00;
        uint16_t* sv = (uint16_t*) (b.bytes.data() + b.lay.svh[r]);
        for (int i = 0; i < n; ++i) sv[i] = (g_rng() & 1) ? 0x3C00 : 0xBC00;
    }
    return b;
}

template <class T>
T* dev_copy(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// a window through the engine's grouping and expert kernels: plan [T][8] (device), its output [T][E]
std::vector<float> run_window(const unsigned long long* d_plan, int T, int k, const ex::ExpertLayout& lay,
                              const float* d_w, const float* d_x, const float* d_sh) {
    const int NE = T * 8;
    unsigned long long* grp_ptr = nullptr;
    int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
    float *h = nullptr, *part = nullptr, *out = nullptr;
    CK(cudaMalloc(&grp_ptr, NE * 8));
    CK(cudaMalloc(&grp_start, (NE + 1) * 4));
    CK(cudaMalloc(&grp_ent, NE * 4));
    CK(cudaMalloc(&n_groups, 4));
    CK(cudaMalloc(&h, (size_t) NE * F * 4));
    CK(cudaMalloc(&part, (size_t) NE * E * 4));
    CK(cudaMalloc(&out, (size_t) T * E * 4));
    gf::MoeWin mw;
    mw.plan_ptr = d_plan;
    mw.T = T;
    mw.k = k;
    mw.grp_ptr = grp_ptr;
    mw.grp_start = grp_start;
    mw.grp_ent = grp_ent;
    mw.n_groups = n_groups;
    gf::moe_win_group(mw, 0);
    ex::WinArgs wa;
    wa.grp_ptr = grp_ptr;
    wa.grp_start = grp_start;
    wa.grp_ent = grp_ent;
    wa.n_groups = n_groups;
    wa.plan_ptr = d_plan;
    wa.plan_w = d_w;
    wa.x = d_x;
    wa.x_stride = E;
    wa.h = h;
    wa.part = part;
    wa.sh_out = d_sh;
    wa.out = out;
    wa.out_stride = E;
    wa.lay = lay;
    wa.T = T;
    wa.k = k;
    wa.n_embd = E;
    wa.n_ff = F;
    wa.limit = 7.0f;
    if (!ex::win_experts(wa, 0)) {
        std::fprintf(stderr, "win_experts refused\n");
        std::exit(2);
    }
    CK(cudaDeviceSynchronize());
    std::vector<float> o((size_t) T * E);
    CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
    for (void* p : {(void*) grp_ptr, (void*) grp_start, (void*) grp_ent, (void*) n_groups, (void*) h, (void*) part,
                    (void*) out})
        CK(cudaFree(p));
    return o;
}

// 1. a window's sums with some experts streamed from pinned host memory against all of them from VRAM
void test_exact(int T, const int k2[3], tps::Pull* ring, unsigned* bad) {
    const int k = 6, NX = 24, NV = 9;   // experts; the first NV are "in VRAM", the rest the host's (streamed)
    std::vector<Blob> bl;
    for (int e = 0; e < NX; ++e) bl.push_back(make_blob(k2));
    const size_t bytes = bl[0].bytes.size();
    const ex::ExpertLayout lay = bl[0].lay;
    // the VRAM copies, and the pinned host copies (one registered region, as the CPU lane's slots)
    std::vector<uint8_t*> vram(NX);
    for (int e = 0; e < NX; ++e) vram[e] = dev_copy(bl[e].bytes);
    const size_t hb = (bytes * NX + 4095) & ~(size_t) 4095;
    uint8_t* host = (uint8_t*) std::aligned_alloc(4096, hb);
    for (int e = 0; e < NX; ++e) std::memcpy(host + (size_t) e * bytes, bl[e].bytes.data(), bytes);
    CK(cudaHostRegister(host, hb, cudaHostRegisterPortable));
    void* hdev = nullptr;
    CK(cudaHostGetDevicePointer(&hdev, host, 0));
    // the window: entry (t, i) on expert (5 t + 3 i) % NX (several tokens share experts; some picks VRAM, some host)
    const int NE = T * 8;
    std::vector<unsigned long long> ref((size_t) NE, 0ull), plan((size_t) NE, 0ull);
    std::vector<int> ex_of((size_t) NE, -1);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < k; ++i) {
            const int e = (5 * t + 3 * i) % NX;
            ex_of[(size_t) t * 8 + i] = e;
            ref[(size_t) t * 8 + i] = (unsigned long long) vram[e];
            plan[(size_t) t * 8 + i] = e < NV ? (unsigned long long) vram[e] : 0ull;
        }
    std::vector<float> w((size_t) NE), x((size_t) T * E), sh((size_t) T * E);
    std::uniform_real_distribution<float> uw(0.05f, 0.4f);
    std::normal_distribution<float> nx(0.0f, 0.05f);
    for (auto& v : w) v = uw(g_rng);
    for (auto& v : x) v = nx(g_rng);
    for (auto& v : sh) v = nx(g_rng);
    float* d_w = dev_copy(w);
    float* d_x = dev_copy(x);
    float* d_sh = dev_copy(sh);
    unsigned long long* d_ref = dev_copy(ref);
    unsigned long long* d_plan = dev_copy(plan);
    // the service thread's publication for request seq: each streamed entry's address (the host copy of its expert)
    const unsigned seq = 7;
    tps::Pull& P = ring[seq % 64];
    std::memset(&P, 0, sizeof(P));
    int streamed = 0;
    for (int e = 0; e < NE; ++e)
        if (ex_of[(size_t) e] >= NV) {
            P.src[e] = (unsigned long long) ((uint8_t*) hdev + (size_t) ex_of[(size_t) e] * bytes);
            ++streamed;
        }
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile unsigned*) &P.seq = seq;
    *bad = 0;
    tps::take(ring, 64, seq, d_plan, T, k, bad, 0, 1000000000ull);
    const std::vector<float> a = run_window(d_ref, T, k, lay, d_w, d_x, d_sh);
    const std::vector<float> b = run_window(d_plan, T, k, lay, d_w, d_x, d_sh);
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
    bool finite = true;
    for (float v : a) finite = finite && std::isfinite(v);
    char what[160];
    std::snprintf(what, sizeof what, "window of %2d, K %d/%d/%d: %3d of %3d picks streamed, outputs against all-VRAM", T,
                  k2[0] / 2, k2[1] / 2, k2[2] / 2, streamed, T * k);
    report(what, diff == 0 && *bad == 0 && finite,
           std::to_string(diff) + " of " + std::to_string(a.size()) + " differ" + (finite ? "" : ", non-finite"));
    CK(cudaHostUnregister(host));
    std::free(host);
    for (auto* p : vram) CK(cudaFree(p));
    for (void* p : {(void*) d_w, (void*) d_x, (void*) d_sh, (void*) d_ref, (void*) d_plan}) CK(cudaFree(p));
}

std::vector<unsigned long long> get(const unsigned long long* d, int n) {
    std::vector<unsigned long long> v((size_t) n);
    CK(cudaMemcpy(v.data(), d, (size_t) n * 8, cudaMemcpyDeviceToHost));
    return v;
}

// 2. the protocol
void test_protocol(tps::Pull* ring, unsigned* bad) {
    const int T = 4, k = 6, NE = T * 8, R = 64;
    std::vector<unsigned long long> plan((size_t) NE, 0ull);
    // every pick in VRAM: no wait (nothing published for this seq at all)
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < k; ++i) plan[(size_t) t * 8 + i] = 0x1000ull * (t * 8 + i + 1);
    unsigned long long* d = dev_copy(plan);
    *bad = 0;
    auto t0 = std::chrono::steady_clock::now();
    tps::take(ring, R, 101, d, T, k, bad, 0, 2000000000ull);
    CK(cudaDeviceSynchronize());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    report("every pick in VRAM: no wait, plan unchanged", ms < 500.0 && *bad == 0 && get(d, NE) == plan,
           std::to_string((int) ms) + " ms");
    // published before the take: only entries with plan 0 and pick < k take their address
    std::vector<unsigned long long> p2 = plan;
    p2[1] = 0;             // (t 0, i 1): the host's, streamed
    p2[8 + 4] = 0;         // (t 1, i 4): the host's, kept on the CPU lane (src 0)
    p2[16 + 6] = 0;        // (t 2, i 6): past k - no pick
    CK(cudaMemcpy(d, p2.data(), NE * 8, cudaMemcpyHostToDevice));
    tps::Pull& A = ring[102 % R];
    std::memset(&A, 0, sizeof(A));
    A.src[1] = 0xA1000ull;
    A.src[16 + 6] = 0xA2000ull;   // must be ignored: past k
    A.src[3] = 0xA3000ull;        // must be ignored: a VRAM entry
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile unsigned*) &A.seq = 102;
    *bad = 0;
    tps::take(ring, R, 102, d, T, k, bad, 0, 2000000000ull);
    CK(cudaDeviceSynchronize());
    std::vector<unsigned long long> want = p2;
    want[1] = 0xA1000ull;
    report("published before: only the host's entries within k take addresses", get(d, NE) == want && *bad == 0);
    // published while the take waits (and a stale slot: the ring slot still holds request 103 - 64's addresses)
    CK(cudaMemcpy(d, p2.data(), NE * 8, cudaMemcpyHostToDevice));
    tps::Pull& B = ring[103 % R];
    std::memset(&B, 0, sizeof(B));
    B.src[1] = 0xDEAD000ull;
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile unsigned*) &B.seq = 103 - R;
    *bad = 0;
    t0 = std::chrono::steady_clock::now();
    tps::take(ring, R, 103, d, T, k, bad, 0, 2000000000ull);
    std::thread pub([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        B.src[1] = 0xB1000ull;
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile unsigned*) &B.seq = 103;
    });
    CK(cudaDeviceSynchronize());
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pub.join();
    want = p2;
    want[1] = 0xB1000ull;
    report("published after the take started, over a stale slot: waited, new addresses",
           get(d, NE) == want && *bad == 0 && ms >= 30.0, std::to_string((int) ms) + " ms");
    // nothing published: the take gives up after its wait, raises the flag, leaves the plan
    CK(cudaMemcpy(d, p2.data(), NE * 8, cudaMemcpyHostToDevice));
    *bad = 0;
    t0 = std::chrono::steady_clock::now();
    tps::take(ring, R, 104, d, T, k, bad, 0, 50000000ull);
    CK(cudaDeviceSynchronize());
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    report("nothing published: gives up after its wait, flag raised, plan unchanged",
           get(d, NE) == p2 && *bad == 1 && ms >= 45.0 && ms < 2000.0, std::to_string((int) ms) + " ms");
    CK(cudaFree(d));
}

}  // namespace

int main() {
    int dev = 0, host_ptr = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&host_ptr, cudaDevAttrCanUseHostPointerForRegisteredMem, dev));
    cudaDeviceProp pr{};
    CK(cudaGetDeviceProperties(&pr, dev));
    // (below sm_80 the window's EXL3 kernels are not the ones TPS runs: this test's widths, under 4096, take v1.1.8's
    //  kernels there (exl3.cu, EXL3_LEGACY_MOE), and on a V100 they stopped with an illegal memory access in
    //  win_experts on the all-VRAM reference window - TPS is measured on sm_89 only)
    if (pr.major < 8) {
        std::printf("ds4_tps_test: SKIP - the EXL3 window kernels need sm_80 or newer (this GPU: %s, sm_%d%d)\n", pr.name,
                    pr.major, pr.minor);
        return 0;
    }
    std::printf("ds4_tps_test on %s (host pointers usable for registered pages: %d)\n", pr.name, host_ptr);
    tps::Pull* ring = nullptr;
    unsigned* bad = nullptr;
    CK(cudaHostAlloc((void**) &ring, sizeof(tps::Pull) * 64, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc((void**) &bad, 64, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(ring, 0, sizeof(tps::Pull) * 64);
    std::printf("exactness (the engine's grouping and window kernels):\n");
    const int k3[3] = {6, 6, 6}, k24[3] = {4, 4, 8}, k43[3] = {8, 8, 6};
    for (int T : {1, 4, 16}) test_exact(T, k3, ring, bad);
    test_exact(4, k24, ring, bad);
    test_exact(16, k43, ring, bad);
    std::printf("protocol (tps::take with the service thread's publications):\n");
    test_protocol(ring, bad);
    CK(cudaFreeHost(ring));
    CK(cudaFreeHost(bad));
    std::printf(g_fail == 0 ? "ds4_tps_test: all passed\n" : "ds4_tps_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
