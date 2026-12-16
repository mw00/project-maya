// tests/ik2_rdna_at_test.cu - AMD (HIP) only: the prompt's fused attention of ik2_rdna_at.inc (the relative bias read
// early; a block one head or several heads of a K / V head) against ik2_rdna.inc's attn_flash_rdna_kernel it stands
// in for, bit for bit: every split's partial rows and (max, sum), and the combined output, at Inkling 2 Small's and
// Mini's head counts and others, FP8 and FP16 caches, full and sliding layers, a ring cache, ragged chunk lengths,
// 1 .. 16 splits.  IK2_RA_TIME=1: a 512-query call's time at a few positions instead, the kernels side by side.
#include "../src/ik2/ik2_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>

namespace k = ik2::k;

#define CU(x) \
    do { \
        cudaError_t e_ = (x); \
        if (e_ != cudaSuccess) { \
            std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
            std::exit(2); \
        } \
    } while (0)

static uint64_t g_seed = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() {
    g_seed ^= g_seed << 13, g_seed ^= g_seed >> 7, g_seed ^= g_seed << 17;
    return g_seed;
}
static float frnd() { return (float) ((double) (rnd() >> 11) / (double) (1ull << 53)) * 2.0f - 1.0f; }
static uint16_t f16(float x) {
    const _Float16 hf = (_Float16) x;
    uint16_t u;
    std::memcpy(&u, &hf, 2);
    return u;
}
template <class T> static T* dev(const std::vector<T>& v) {
    T* p = nullptr;
    CU(cudaMalloc(&p, v.size() * sizeof(T)));
    CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

struct Case {
    int H, KV, Tq, qpos0, window, kv_cap, ns;
    bool f8;
};
struct Data {
    uint16_t* q16 = nullptr;
    uint8_t* kc8 = nullptr;
    uint8_t* vc8 = nullptr;
    uint16_t* kc = nullptr;
    uint16_t* vc = nullptr;
    float* bias = nullptr;
    float* sink = nullptr;
    float* out = nullptr;
    float* scratch = nullptr;
    size_t n_out = 0, n_scr = 0;
    void free_all() {
        for (void* p : {(void*) q16, (void*) kc8, (void*) vc8, (void*) kc, (void*) vc, (void*) bias, (void*) sink,
                        (void*) out, (void*) scratch})
            if (p) cudaFree(p);
    }
};
constexpr int kD = 128, kExtent = 1024;

static Data make(const Case& c) {
    Data d;
    const int HD = c.H * kD, KD = c.KV * kD;
    const size_t rows = c.kv_cap > 0 ? (size_t) c.kv_cap : (size_t) c.qpos0 + c.Tq;
    std::vector<uint16_t> q((size_t) c.Tq * HD);
    for (auto& v : q) v = f16(frnd());
    d.q16 = dev(q);
    if (c.f8) {
        std::vector<uint8_t> kb(rows * KD), vb(rows * KD);
        for (size_t i = 0; i < kb.size(); ++i) {
            const uint64_t r = rnd();
            kb[i] = (uint8_t) r, vb[i] = (uint8_t) (r >> 8);
        }
        d.kc8 = dev(kb), d.vc8 = dev(vb);
    } else {
        std::vector<uint16_t> kb(rows * KD), vb(rows * KD);
        for (size_t i = 0; i < kb.size(); ++i) kb[i] = f16(frnd()), vb[i] = f16(frnd());
        d.kc = dev(kb), d.vc = dev(vb);
    }
    std::vector<float> b((size_t) c.Tq * c.H * kExtent), sk((size_t) c.Tq * c.H);
    for (auto& v : b) v = 2.0f * frnd();
    for (auto& v : sk) v = frnd();
    d.bias = dev(b), d.sink = dev(sk);
    d.n_out = (size_t) c.Tq * HD, d.n_scr = (size_t) c.ns * c.Tq * c.H * (kD + 2);
    CU(cudaMalloc(&d.out, d.n_out * sizeof(float)));
    CU(cudaMalloc(&d.scratch, d.n_scr * sizeof(float)));
    return d;
}
static void run(const Case& c, const Data& d, int mode) {
    k::attn_flash_rdna_set(mode);
    const int HD = c.H * kD;
    if (c.f8)
        k::attn_flash_fp8(d.q16, HD, d.kc8, d.vc8, c.kv_cap, c.H, c.KV, kD, c.Tq, c.qpos0, 0.0025f, 0.5f, d.bias,
                          kExtent, c.window, d.sink, d.out, HD, d.scratch, d.n_scr, c.ns, nullptr);
    else
        k::attn_flash_f16(d.q16, HD, d.kc, d.vc, c.kv_cap, c.H, c.KV, kD, c.Tq, c.qpos0, 0.5f, d.bias, kExtent,
                          c.window, d.sink, d.out, HD, d.scratch, d.n_scr, c.ns, nullptr);
}
static std::vector<uint32_t> grab(const Data& d) {
    CU(cudaDeviceSynchronize());
    std::vector<uint32_t> v(d.n_scr + d.n_out);
    CU(cudaMemcpy(v.data(), d.scratch, d.n_scr * 4, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(v.data() + d.n_scr, d.out, d.n_out * 4, cudaMemcpyDeviceToHost));
    return v;
}

int main() {
    if (!k::attn_flash_available()) {
        std::printf("skip: no matrix-core attention on this GPU\n");
        return 0;
    }
    const int full = 1 << 30;
    if (std::getenv("IK2_RA_TIME")) {
        int n_sm = 0;
        CU(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, 0));
        std::printf("%d CUs; a 512-query call (kernel + combine), ms, best of 5\n", n_sm);
        const int shapes[2][2] = {{48, 8}, {24, 8}};
        const int at[4][2] = {{1536, 1024}, {7680, 1024}, {1536, full}, {7680, full}};
        for (auto& sh : shapes)
            for (auto& a : at) {
                Case c{sh[0], sh[1], 512, a[0], a[1], 0, 1, true};
                c.ns = k::attn_flash_splits(c.Tq, c.H, c.qpos0 + c.Tq - (a[1] == full ? 0 : std::max(0, c.qpos0 - a[1] + 1)), n_sm);
                Data d = make(c);
                std::printf("H %d KV %d at %d %s, %d split(s):", c.H, c.KV, c.qpos0, a[1] == full ? "full" : "sliding", c.ns);
                for (int mode : {0, 1, 13, 16, 0, 1}) {
                    if (mode >= 10 && (c.H / c.KV) % (mode - 10)) continue;
                    double best = 1e30;
                    for (int r = 0; r < 6; ++r) {
                        CU(cudaDeviceSynchronize());
                        const auto t0 = std::chrono::steady_clock::now();
                        run(c, d, mode);
                        CU(cudaDeviceSynchronize());
                        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        if (r) best = std::min(best, ms);
                    }
                    std::printf("  %d: %.2f", mode, best);
                }
                std::printf("\n");
                d.free_all();
            }
        return 0;
    }
    std::vector<Case> cases;
    for (int f8 = 1; f8 >= 0; --f8) {
        // Small (48 heads on 8) and Mini (24 on 8): sliding and full layers, the first chunk, later ones, ragged ends
        for (int H : {48, 24}) {
            cases.push_back({H, 8, 512, 0, 1024, 0, 1, f8 != 0});
            cases.push_back({H, 8, 512, 1536, 1024, 0, 1, f8 != 0});
            cases.push_back({H, 8, 512, 1536, full, 0, 2, f8 != 0});
            cases.push_back({H, 8, 301, 3000, full, 0, 3, f8 != 0});
            cases.push_back({H, 8, 77, 2500, 1024, 2048, 1, f8 != 0});   // (a ring cache)
            cases.push_back({H, 8, 7, 0, full, 0, 1, f8 != 0});
            cases.push_back({H, 8, 130, 5000, full, 0, 16, f8 != 0});
        }
        // other head counts: 2, 4, 6 and 8 heads a K / V head, one (the old kernel either way), 5 (no block shape)
        cases.push_back({16, 8, 200, 700, full, 0, 2, f8 != 0});
        cases.push_back({16, 4, 200, 700, 1024, 0, 1, f8 != 0});
        cases.push_back({12, 2, 100, 1100, full, 0, 4, f8 != 0});
        cases.push_back({16, 2, 100, 1100, 1024, 0, 1, f8 != 0});
        cases.push_back({8, 8, 100, 300, full, 0, 1, f8 != 0});
        cases.push_back({10, 2, 100, 300, full, 0, 1, f8 != 0});
    }
    int bad = 0, n = 0;
    for (const Case& c : cases) {
        Data d = make(c);
        const int R = c.H / c.KV;
        CU(cudaMemset(d.scratch, 0, d.n_scr * 4));
        CU(cudaMemset(d.out, 0, d.n_out * 4));
        run(c, d, 0);
        const std::vector<uint32_t> ref = grab(d);
        size_t nz = 0;
        for (size_t i = d.n_scr; i < ref.size(); ++i) nz += (ref[i] & 0x7fffffffu) != 0 && (ref[i] & 0x7f800000u) != 0x7f800000u;
        for (int mode : {1, 12, 13, 16}) {
            if (mode >= 10 && R % (mode - 10)) continue;
            CU(cudaMemset(d.scratch, 0xff, d.n_scr * 4));
            CU(cudaMemset(d.out, 0xff, d.n_out * 4));
            run(c, d, mode);
            const std::vector<uint32_t> got = grab(d);
            size_t diff = 0;
            for (size_t i = 0; i < ref.size(); ++i) diff += ref[i] != got[i];
            ++n;
            const bool ok = diff == 0 && nz * 10 >= d.n_out * 9;
            bad += !ok;
            std::printf("%s H %d KV %d Tq %d at %d %s%s %d split(s), %s: %s (%zu of %zu words differ; %zu of %zu outputs finite and not 0)\n",
                        c.f8 ? "FP8" : "FP16", c.H, c.KV, c.Tq, c.qpos0, c.window == full ? "full" : "sliding",
                        c.kv_cap ? " ring" : "", c.ns, mode == 1 ? "the default" : (std::to_string(mode - 10) + " heads a block").c_str(),
                        ok ? "the same bits" : "DIFFERENT", diff, ref.size(), nz, d.n_out);
        }
        d.free_all();
    }
    k::attn_flash_rdna_set(-1);
    std::printf("%d comparisons, %d bad\n", n, bad);
    return bad ? 1 : 0;
}
