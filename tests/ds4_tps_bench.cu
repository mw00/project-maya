// tests/ds4_tps_bench.cu - MAYA_DS4_TPS's premise: a TP2 member's half of a DeepSeek-V4.1-Flash EXL3 2.9 bpw expert
// (5120 -> 1152 -> 5120, K 3, the member layout at --tp 2) through the decode kernels with some plan entries in pinned host
// memory read in place over PCIe (zero-copy), against every entry in VRAM; and, for reference, the link's rates for a
// half-expert: a DMA copy, an SM copy kernel and a plain read.  Both GPUs at once too (each its own host blobs).
//
//   ds4_tps_bench [--reps 200] [--devs 0,1]
//
// No model: random trellis words (any bit pattern is a valid encoding), +-1 scales.  Every timed call reads blobs it
// did not read in the calls before it (VRAM and host rotate through more than the L2 holds).
#include "maya/kernels/exl3.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace ex = maya::kernels::exl3;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

constexpr int E = 5120, F = 1152, K2 = 6, KP = 6, T_WIN = 4;
constexpr int NVB = 24;   // VRAM blobs a device (160 MB: more than the 4090 D's 72 MB L2)
constexpr int NHB = 32;   // host blobs a device (213 MB)

size_t a256(size_t v) { return (v + 255) & ~(size_t) 255; }

struct Lay {
    ex::ExpertLayout lay;
    size_t bytes = 0;
};

Lay make_layout() {
    Lay L;
    L.lay.cb = 2;
    size_t at = 0;
    for (int r = 0; r < 3; ++r) {
        const int k = r < 2 ? E : F, n = r < 2 ? F : E;
        L.lay.trellis[r] = at;
        at = a256(at + (size_t) (k / 16) * (n / 16) * 16 * K2);
        L.lay.suh[r] = at;
        at = a256(at + (size_t) k * 2);
        L.lay.svh[r] = at;
        at = a256(at + (size_t) n * 2);
        L.lay.k2[r] = K2;
    }
    L.bytes = at;
    return L;
}

void fill_blob(uint8_t* b, const Lay& L, std::mt19937_64& rng) {
    std::memset(b, 0, L.bytes);
    for (int r = 0; r < 3; ++r) {
        const int k = r < 2 ? E : F, n = r < 2 ? F : E;
        uint64_t* t = (uint64_t*) (b + L.lay.trellis[r]);
        const size_t nw = (size_t) (k / 16) * (n / 16) * 16 * K2 / 8;
        for (size_t i = 0; i < nw; ++i) t[i] = rng();
        uint16_t* su = (uint16_t*) (b + L.lay.suh[r]);
        for (int i = 0; i < k; ++i) su[i] = (rng() & 1) ? 0x3C00 : 0xBC00;
        uint16_t* sv = (uint16_t*) (b + L.lay.svh[r]);
        for (int i = 0; i < n; ++i) sv[i] = (rng() & 1) ? 0x3C00 : 0xBC00;
    }
}

__global__ void sm_copy(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n16) {
    for (size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x; j < n16; j += (size_t) gridDim.x * blockDim.x)
        dst[j] = src[j];
}
__global__ void zc_read(const uint4* __restrict__ src, size_t n16, unsigned* sink) {
    unsigned a = 0;
    for (size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x; j < n16; j += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = src[j];
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x9e3779b9u) *sink = a;
}

struct Ctx {
    int dev = 0, sms = 0;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    std::vector<uint8_t*> vb;   // VRAM blobs
    std::vector<uint8_t*> hb;   // host blobs (their device addresses: the host's, unified addressing)
    float *d_w = nullptr, *d_x = nullptr, *d_h = nullptr, *d_out = nullptr, *d_sh = nullptr, *d_part = nullptr;
    uint8_t* d_dst = nullptr;
    unsigned* d_sink = nullptr;
};

Lay g_lay;
int g_reps = 200;

void ctx_init(Ctx& c, int dev, uint8_t* host_pool) {
    c.dev = dev;
    CK(cudaSetDevice(dev));
    CK(cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, dev));
    int host_ptr_ok = 0;
    CK(cudaDeviceGetAttribute(&host_ptr_ok, cudaDevAttrCanUseHostPointerForRegisteredMem, dev));
    CK(cudaStreamCreateWithFlags(&c.s, cudaStreamNonBlocking));
    CK(cudaEventCreate(&c.e0));
    CK(cudaEventCreate(&c.e1));
    std::mt19937_64 rng(1234 + dev);
    std::vector<uint8_t> tmp(g_lay.bytes);
    for (int i = 0; i < NVB; ++i) {
        uint8_t* p = nullptr;
        CK(cudaMalloc(&p, g_lay.bytes));
        fill_blob(tmp.data(), g_lay, rng);
        CK(cudaMemcpy(p, tmp.data(), g_lay.bytes, cudaMemcpyHostToDevice));
        c.vb.push_back(p);
    }
    for (int i = 0; i < NHB; ++i) {
        uint8_t* hp = host_pool + (size_t) (dev * NHB + i) * g_lay.bytes;
        void* dp = nullptr;
        CK(cudaHostGetDevicePointer(&dp, hp, 0));
        if (host_ptr_ok && dp != hp) {
            std::fprintf(stderr, "device %d: the registered pages' device address differs from the host's\n", dev);
            std::exit(1);
        }
        c.hb.push_back((uint8_t*) dp);
    }
    std::vector<float> w((size_t) T_WIN * 8, 0.125f), x((size_t) T_WIN * E);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    for (auto& v : x) v = nd(rng);
    CK(cudaMalloc(&c.d_w, w.size() * 4));
    CK(cudaMemcpy(c.d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&c.d_x, x.size() * 4));
    CK(cudaMemcpy(c.d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&c.d_h, (size_t) T_WIN * 8 * F * 4));
    CK(cudaMalloc(&c.d_out, (size_t) T_WIN * E * 4));
    CK(cudaMalloc(&c.d_sh, (size_t) T_WIN * E * 4));
    CK(cudaMemset(c.d_sh, 0, (size_t) T_WIN * E * 4));
    CK(cudaMalloc(&c.d_part, (size_t) T_WIN * 8 * E * 4));
    CK(cudaMalloc(&c.d_dst, g_lay.bytes));
    CK(cudaMalloc(&c.d_sink, 4));
    std::printf("CUDA%d: %d SMs, host pointer usable for registered pages: %d\n", dev, c.sms, host_ptr_ok);
}

// token path (T 1): KP picks, nh of them in host memory; us a call (gate_up + down)
double token_us(Ctx& c, int nh) {
    CK(cudaSetDevice(c.dev));
    const int R = g_reps;
    std::vector<unsigned long long> plan((size_t) R * 8, 0ull);
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < KP; ++i)
            plan[(size_t) r * 8 + i] = i < nh ? (unsigned long long) c.hb[(size_t) ((r * KP + i) % NHB)]
                                              : (unsigned long long) c.vb[(size_t) ((r * KP + i) % NVB)];
    unsigned long long* d_plan = nullptr;
    CK(cudaMalloc(&d_plan, plan.size() * 8));
    CK(cudaMemcpy(d_plan, plan.data(), plan.size() * 8, cudaMemcpyHostToDevice));
    ex::MoeArgs a;
    a.plan_w = c.d_w;
    a.lay = g_lay.lay;
    a.k = KP;
    a.n_embd = E;
    a.n_ff = F;
    a.limit = 10.0f;
    auto one = [&](int r) {
        a.plan_ptr = d_plan + (size_t) r * 8;
        ex::moe_gate_up(a, c.d_x, c.d_h, c.s);
        ex::moe_down(a, c.d_h, c.d_sh, c.d_out, c.s);
    };
    for (int r = 0; r < 8; ++r) one(r);   // warm
    CK(cudaStreamSynchronize(c.s));
    CK(cudaEventRecord(c.e0, c.s));
    for (int r = 0; r < R; ++r) one(r);
    CK(cudaEventRecord(c.e1, c.s));
    CK(cudaEventSynchronize(c.e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, c.e0, c.e1));
    CK(cudaFree(d_plan));
    return ms * 1000.0 / R;
}

// verify window (T_WIN tokens x KP picks): ndist distinct experts, nh of them in host memory; us a call
double win_us(Ctx& c, int ndist, int nh) {
    CK(cudaSetDevice(c.dev));
    const int R = g_reps, NE = T_WIN * 8;
    std::vector<unsigned long long> plan((size_t) R * NE, 0ull), gp((size_t) R * NE, 0ull);
    std::vector<int> gs((size_t) R * (NE + 1), 0), ge((size_t) R * NE, 0), ng((size_t) R, 0);
    for (int r = 0; r < R; ++r) {
        // expert j of the window: host for j < nh; token t pick i takes expert (t * KP + i) % ndist (each expert of the
        // window picked by about T_WIN * KP / ndist tokens)
        std::vector<unsigned long long> ex_addr((size_t) ndist);
        for (int j = 0; j < ndist; ++j)
            ex_addr[(size_t) j] = j < nh ? (unsigned long long) c.hb[(size_t) ((r * ndist + j) % NHB)]
                                         : (unsigned long long) c.vb[(size_t) ((r * ndist + j) % NVB)];
        std::vector<std::vector<int>> mem((size_t) ndist);
        for (int t = 0; t < T_WIN; ++t)
            for (int i = 0; i < KP; ++i) {
                const int j = (t * KP + i) % ndist;
                plan[(size_t) r * NE + t * 8 + i] = ex_addr[(size_t) j];
                mem[(size_t) j].push_back(t * 8 + i);
            }
        int n = 0, at = 0;
        for (int j = 0; j < ndist; ++j) {
            if (mem[(size_t) j].empty()) continue;
            gp[(size_t) r * NE + n] = ex_addr[(size_t) j];
            gs[(size_t) r * (NE + 1) + n] = at;
            for (int e : mem[(size_t) j]) ge[(size_t) r * NE + at++] = e;
            ++n;
        }
        gs[(size_t) r * (NE + 1) + n] = at;
        ng[(size_t) r] = n;
    }
    unsigned long long *d_plan = nullptr, *d_gp = nullptr;
    int *d_gs = nullptr, *d_ge = nullptr, *d_ng = nullptr;
    CK(cudaMalloc(&d_plan, plan.size() * 8));
    CK(cudaMalloc(&d_gp, gp.size() * 8));
    CK(cudaMalloc(&d_gs, gs.size() * 4));
    CK(cudaMalloc(&d_ge, ge.size() * 4));
    CK(cudaMalloc(&d_ng, ng.size() * 4));
    CK(cudaMemcpy(d_plan, plan.data(), plan.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gp, gp.data(), gp.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gs, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ge, ge.data(), ge.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, ng.data(), ng.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> wv((size_t) NE, 0.125f);
    float* d_wv = nullptr;
    CK(cudaMalloc(&d_wv, wv.size() * 4));
    CK(cudaMemcpy(d_wv, wv.data(), wv.size() * 4, cudaMemcpyHostToDevice));
    ex::WinArgs w;
    w.plan_w = d_wv;
    w.x = c.d_x;
    w.x_stride = E;
    w.h = c.d_h;
    w.part = c.d_part;
    w.sh_out = c.d_sh;
    w.out = c.d_out;
    w.out_stride = E;
    w.lay = g_lay.lay;
    w.T = T_WIN;
    w.k = KP;
    w.n_embd = E;
    w.n_ff = F;
    w.limit = 10.0f;
    auto one = [&](int r) {
        w.plan_ptr = d_plan + (size_t) r * NE;
        w.grp_ptr = d_gp + (size_t) r * NE;
        w.grp_start = d_gs + (size_t) r * (NE + 1);
        w.grp_ent = d_ge + (size_t) r * NE;
        w.n_groups = d_ng + r;
        if (!ex::win_experts(w, c.s)) {
            std::fprintf(stderr, "win_experts refused\n");
            std::exit(1);
        }
    };
    for (int r = 0; r < 8; ++r) one(r);
    CK(cudaStreamSynchronize(c.s));
    CK(cudaEventRecord(c.e0, c.s));
    for (int r = 0; r < R; ++r) one(r);
    CK(cudaEventRecord(c.e1, c.s));
    CK(cudaEventSynchronize(c.e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, c.e0, c.e1));
    for (void* p : {(void*) d_plan, (void*) d_gp, (void*) d_gs, (void*) d_ge, (void*) d_ng, (void*) d_wv}) CK(cudaFree(p));
    return ms * 1000.0 / R;
}

// one half-expert over the link: 0 DMA copy, 1 SM copy kernel, 2 a plain read in place; GB/s
double link_gbs(Ctx& c, int how, int blocks_per_sm) {
    CK(cudaSetDevice(c.dev));
    const int R = 64;
    const size_t n16 = g_lay.bytes / 16;
    auto one = [&](int r) {
        const uint8_t* src = c.hb[(size_t) (r % NHB)];
        if (how == 0) CK(cudaMemcpyAsync(c.d_dst, src, g_lay.bytes, cudaMemcpyHostToDevice, c.s));
        else if (how == 1) sm_copy<<<c.sms * blocks_per_sm, 256, 0, c.s>>>((const uint4*) src, (uint4*) c.d_dst, n16);
        else zc_read<<<c.sms * blocks_per_sm, 256, 0, c.s>>>((const uint4*) src, n16, c.d_sink);
    };
    for (int r = 0; r < 4; ++r) one(r);
    CK(cudaStreamSynchronize(c.s));
    CK(cudaEventRecord(c.e0, c.s));
    for (int r = 0; r < R; ++r) one(r);
    CK(cudaEventRecord(c.e1, c.s));
    CK(cudaEventSynchronize(c.e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, c.e0, c.e1));
    return (double) g_lay.bytes * R / (ms * 1e-3) / 1e9;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> devs = {0, 1};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) g_reps = std::max(16, std::atoi(argv[++i]));
        else if (a == "--devs" && i + 1 < argc) {
            devs.clear();
            for (const char* p = argv[++i]; *p;) {
                devs.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        } else {
            std::fprintf(stderr, "usage: ds4_tps_bench [--reps 200] [--devs 0,1]\n");
            return 2;
        }
    }
    g_lay = make_layout();
    std::printf("a member's half-expert: %d -> %d -> %d, K %d: %zu bytes (the engine's hblob: 6673152 + alignment)\n", E,
                F, E, K2 / 2, g_lay.bytes);
    const size_t pool_b = (size_t) 2 * NHB * g_lay.bytes;
    uint8_t* pool = (uint8_t*) std::aligned_alloc(4096, (pool_b + 4095) & ~(size_t) 4095);
    if (pool == nullptr) return 1;
    {
        std::mt19937_64 rng(99);
        for (int i = 0; i < 2 * NHB; ++i) fill_blob(pool + (size_t) i * g_lay.bytes, g_lay, rng);
    }
    CK(cudaHostRegister(pool, pool_b, cudaHostRegisterPortable));   // (as the engine pins the CPU lane's experts)
    std::vector<Ctx> cs(devs.size());
    for (size_t i = 0; i < devs.size(); ++i) ctx_init(cs[i], devs[i], pool);
    for (auto& c : cs) {
        std::printf("\nCUDA%d alone\n", c.dev);
        std::printf("  link, one half-expert (%.2f MB): DMA %.1f GB/s; SM copy x1 %.1f, x4 %.1f GB/s; read in place x1 %.1f, "
                    "x4 %.1f GB/s\n",
                    g_lay.bytes / 1e6, link_gbs(c, 0, 1), link_gbs(c, 1, 1), link_gbs(c, 1, 4), link_gbs(c, 2, 1),
                    link_gbs(c, 2, 4));
        const double t0 = token_us(c, 0);
        std::printf("  token path, %d picks:", KP);
        for (int nh = 0; nh <= 3; ++nh) {
            const double t = nh == 0 ? t0 : token_us(c, nh);
            std::printf("  %d in host %.1f us%s", nh, t,
                        nh == 0 ? "" : (" (+" + std::to_string((int) (t - t0)) + ")").c_str());
        }
        std::printf("\n");
        for (int ndist : {12, 20}) {
            const double w0 = win_us(c, ndist, 0);
            std::printf("  window %d tokens, %2d experts:", T_WIN, ndist);
            for (int nh = 0; nh <= 4; ++nh) {
                const double t = nh == 0 ? w0 : win_us(c, ndist, nh);
                std::printf("  %d in host %.1f us%s", nh, t,
                            nh == 0 ? "" : (" (+" + std::to_string((int) (t - w0)) + ")").c_str());
            }
            std::printf("\n");
        }
    }
    if (cs.size() >= 2) {
        std::printf("\nboth GPUs at once (each its own host blobs)\n");
        for (int nh : {0, 1, 2}) {
            std::vector<double> r(cs.size());
            std::atomic<int> ready{0};
            std::vector<std::thread> th;
            for (size_t i = 0; i < cs.size(); ++i)
                th.emplace_back([&, i] {
                    CK(cudaSetDevice(cs[i].dev));
                    ++ready;
                    while (ready.load() < (int) cs.size()) {
                    }
                    r[i] = token_us(cs[i], nh);
                });
            for (auto& t : th) t.join();
            std::printf("  token path, %d in host:", nh);
            for (size_t i = 0; i < cs.size(); ++i) std::printf("  CUDA%d %.1f us", cs[i].dev, r[i]);
            std::printf("\n");
        }
        {
            std::vector<double> r(cs.size());
            std::atomic<int> ready{0};
            std::vector<std::thread> th;
            for (size_t i = 0; i < cs.size(); ++i)
                th.emplace_back([&, i] {
                    CK(cudaSetDevice(cs[i].dev));
                    ++ready;
                    while (ready.load() < (int) cs.size()) {
                    }
                    r[i] = link_gbs(cs[i], 2, 4);
                });
            for (auto& t : th) t.join();
            std::printf("  read in place x4:");
            for (size_t i = 0; i < cs.size(); ++i) std::printf("  CUDA%d %.1f GB/s", cs[i].dev, r[i]);
            std::printf("\n");
        }
    }
    CK(cudaHostUnregister(pool));
    std::free(pool);
    return 0;
}
