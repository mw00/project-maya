// tests/ik2_off_test.cu - maya-ik2's offload path (src/ik2/ik2_off.cuh, ik2_exact.h, ik2_lane.hpp):
//   * the exact lane: the GPU's off_gate_up_x / off_down_x against ik2_exact.h's reference and every CPU form this
//     machine runs (AVX-512, AVX2, scalar) - bit for bit, on random NVFP4 and Q8_0 experts at Mini's sizes, random
//     IQ2_XXS / IQ2_XS / IQ1_S / IQ1_M experts at Small's, and real ones (IK2_OFF_TEST_EXPERTS);
//   * ik2_exact.h's exp / tanh / swiglu / FP16 rounding: the GPU's bits against the host's over a sweep;
//   * the GPU fetch: off_fetch_plan + off_fetch_copy fill staging with the host bytes, reuse a staged expert, and
//     never evict a slot the visit uses;
//   * the parts (IK2_PART, IK2_SPLIT_TP): the gather of h and the take of y with parts of unequal widths, from VRAM
//     and from mapped host memory, part_push, and off_part_plan's resident parts;
//   * EXL3 experts (an NVIDIA build's, IK2_EXL3): the GPU's off_gate_up_x3 / off_down_x3 and the CPU's x3_expert in
//     every form this machine runs against ik2_exact_x3.h's reference, bit for bit, on random trellises.
#include "ik2_exact.h"
#ifdef IK2_EXL3
#include "ik2_exact_x3.h"
#endif
#include "ik2_lane.hpp"
#include "ik2_off.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace k = ik2::k;
namespace x = ik2::x;

static int g_ok = 0, g_fail = 0;
static void check(bool c, const char* what) {
    if (c) {
        ++g_ok;
    } else {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}
#define CK(e)                                                                              \
    do {                                                                                   \
        cudaError_t r_ = (e);                                                              \
        if (r_ != cudaSuccess) {                                                           \
            std::printf("FAIL cuda %s: %s\n", #e, cudaGetErrorString(r_));                 \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

__global__ void math_kernel(const float* in, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[5 * i + 0] = x::exp(in[i]);
    out[5 * i + 1] = x::tanh(in[i]);
    out[5 * i + 2] = x::sigmoid(in[i]);
    out[5 * i + 3] = x::round_f16(in[i] * 1000.0f);
    out[5 * i + 4] = x::swiglu(in[i] * 3.0f, in[(i * 7) % n] * 9.0f, 4.0f, 25.0f);
}

static std::vector<uint8_t> random_rows(int ty, int rows, int K, std::mt19937& g) {
    const size_t rb = x::row_bytes(ty, K);
    std::vector<uint8_t> b((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : b) v = (uint8_t) byte(g);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = b.data() + (size_t) r * rb;
        if (ty == x::kNVFP4) {
            for (int i = 0; i < K / 64; ++i)   // (scales: small E4M3 values, a zero now and then)
                for (int c = 0; c < 4; ++c) row[i * 36 + c] = (uint8_t) (byte(g) % 23 == 0 ? 0 : 0x20 + byte(g) % 40);
        } else if (x::iq_type(ty)) {   // (an IQ block's F16 scale: small, now and then negative)
            std::uniform_real_distribution<float> d(1e-5f, 3e-2f);
            const size_t bb = x::row_bytes(ty, 256);
            for (int i = 0; i < K / 256; ++i) {
                const uint16_t h = x::f2h(d(g) * (byte(g) % 7 == 0 ? -1.0f : 1.0f));
                uint8_t* blk = row + i * bb;
                if (ty == x::kIQ1_M) {   // (in the top nibbles of its 4 scale words)
                    for (int n = 0; n < 4; ++n)
                        blk[49 + 2 * n] = (uint8_t) ((blk[49 + 2 * n] & 0x0F) | (((h >> (4 * n)) & 0xF) << 4));
                } else {
                    blk[0] = (uint8_t) (h & 0xFF), blk[1] = (uint8_t) (h >> 8);
                }
            }
        } else {
            std::uniform_real_distribution<float> d(1e-4f, 4e-2f);
            for (int i = 0; i < K / 32; ++i) {
                const uint16_t h = x::f2h(d(g) * (byte(g) & 1 ? -1.0f : 1.0f));
                row[i * 34] = (uint8_t) (h & 0xFF), row[i * 34 + 1] = (uint8_t) (h >> 8);
            }
        }
    }
    return b;
}

// one expert format at C x F (gate and up of type ty, down of ty_d): K slots of random experts - or real ones (a
// model's bytes, gate | up | down an expert) - through the GPU and every CPU form
static void test_experts(int ty, int ty_d, int C, int F, int K, unsigned seed,
                         const std::vector<std::vector<uint8_t>>* real = nullptr) {
    std::mt19937 g(seed);
    const size_t gb = x::row_bytes(ty, C) * F, db = x::row_bytes(ty_d, F) * C, eb = 2 * gb + db;
    std::vector<std::vector<uint8_t>> ex(K);
    for (int s = 0; s < K; ++s) {
        if (real) {
            ex[s] = (*real)[(size_t) s];
            continue;
        }
        auto gu = random_rows(ty, 2 * F, C, g), dn = random_rows(ty_d, C, F, g);
        ex[s] = gu;
        ex[s].insert(ex[s].end(), dn.begin(), dn.end());
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> xv(C), sg(K), su(K);
    for (int i = 0; i < C; ++i) xv[i] = (i % 97 == 0) ? 0.0f : nd(g) * (i % 13 == 0 ? 8.0f : 1.0f);
    for (int s = 0; s < K; ++s) sg[s] = 0.5f + 0.1f * s, su[s] = 1.5f - 0.05f * s;
    const float gcap = 4.0f, ucap = 25.0f;
    // the reference
    std::vector<float> h_ref((size_t) K * F), y_ref((size_t) K * C);
    for (int s = 0; s < K; ++s) {
        const uint8_t* e = ex[s].data();
        for (int r = 0; r < F; ++r) {
            const float gd = x::row_dot(ty, e + r * x::row_bytes(ty, C), C, xv.data());
            const float ud = x::row_dot(ty, e + gb + r * x::row_bytes(ty, C), C, xv.data());
            h_ref[(size_t) s * F + r] = x::swiglu(x::mul(gd, sg[s]), x::mul(ud, su[s]), gcap, ucap);
        }
        for (int r = 0; r < C; ++r)
            y_ref[(size_t) s * C + r] = x::row_dot(ty_d, e + 2 * gb + r * x::row_bytes(ty_d, F), F, h_ref.data() + (size_t) s * F);
    }
    char what[160];
    // the CPU's forms
    for (const char* f : {"scalar", "avx2", "avx512"}) {
        if (!ik2::lane::rows_force(f)) {
            std::printf("  (%s: not on this CPU)\n", f);
            continue;
        }
        int bad = 0;
        std::vector<float> o(std::max(C, F));
        for (int s = 0; s < K && !bad; ++s) {
            ik2::lane::rows(ty, ex[s].data(), C, 0, F, xv.data(), o.data());
            for (int r = 0; r < F; ++r) {
                const float ref = x::row_dot(ty, ex[s].data() + r * x::row_bytes(ty, C), C, xv.data());
                bad += std::memcmp(&o[r], &ref, 4) != 0;
            }
            ik2::lane::rows(ty_d, ex[s].data() + 2 * gb, F, 0, C, h_ref.data() + (size_t) s * F, o.data());
            bad += std::memcmp(o.data(), y_ref.data() + (size_t) s * C, (size_t) C * 4) != 0;
        }
        std::snprintf(what, sizeof what, "CPU %s rows = the reference (ty %d / %d, %d x %d%s)", f, ty, ty_d, C, F,
                      real ? ", real experts" : "");
        check(bad == 0, what);
    }
    ik2::lane::rows_force("avx512") || ik2::lane::rows_force("avx2");
    // the GPU
    std::vector<const uint8_t*> blob(K);
    uint8_t* dex = nullptr;
    CK(cudaMalloc(&dex, eb * K));
    for (int s = 0; s < K; ++s) {
        CK(cudaMemcpy(dex + eb * s, ex[s].data(), eb, cudaMemcpyHostToDevice));
        blob[s] = dex + eb * s;
    }
    const uint8_t** dblob;
    int* dcls;
    float *dx, *dsg, *dsu, *dh, *dy;
    CK(cudaMalloc(&dblob, K * sizeof(void*)));
    CK(cudaMalloc(&dcls, K * 4));
    CK(cudaMalloc(&dx, C * 4));
    CK(cudaMalloc(&dsg, K * 4));
    CK(cudaMalloc(&dsu, K * 4));
    CK(cudaMalloc(&dh, (size_t) K * F * 4));
    CK(cudaMalloc(&dy, (size_t) K * C * 4));
    std::vector<int> cls(K, 0);
    cls[K - 1] = 1;   // (a slot of the CPU's: left alone)
    CK(cudaMemcpy(dblob, blob.data(), K * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dcls, cls.data(), K * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, xv.data(), C * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsg, sg.data(), K * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsu, su.data(), K * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dh, 0x7f, (size_t) K * F * 4));
    CK(cudaMemset(dy, 0x7f, (size_t) K * C * 4));
    k::off_gate_up_x(dblob, dcls, K, ty, gb, dx, C, F, dsg, dsu, gcap, ucap, dh, nullptr);
    k::off_down_x(dblob, dcls, K, ty_d, 2 * gb, dh, C, F, dy, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> h((size_t) K * F), y((size_t) K * C);
    CK(cudaMemcpy(h.data(), dh, h.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    const size_t nh = (size_t) (K - 1) * F, ny = (size_t) (K - 1) * C;
    int dh_n = 0, dy_n = 0;
    for (size_t i = 0; i < nh; ++i) dh_n += std::memcmp(&h[i], &h_ref[i], 4) != 0;
    for (size_t i = 0; i < ny; ++i) dy_n += std::memcmp(&y[i], &y_ref[i], 4) != 0;
    std::snprintf(what, sizeof what, "GPU gate/up/SwiGLU = the reference bit for bit (ty %d: %d of %zu differ)", ty, dh_n, nh);
    check(dh_n == 0, what);
    std::snprintf(what, sizeof what, "GPU down = the reference bit for bit (ty %d: %d of %zu differ)", ty_d, dy_n, ny);
    check(dy_n == 0, what);
    uint32_t u;
    std::memcpy(&u, &y[ny], 4);
    check(u == 0x7f7f7f7fu, "GPU leaves the CPU's slot alone");
    cudaFree(dex), cudaFree(dblob), cudaFree(dcls), cudaFree(dx), cudaFree(dsg), cudaFree(dsu), cudaFree(dh), cudaFree(dy);
}

static void test_math() {
    std::vector<float> in;
    for (int i = -4000; i <= 4000; ++i) in.push_back(i * 0.0237f);
    for (float v : {0.0f, -0.0f, 1e-30f, -1e-30f, 1e-7f, 0.0624999f, 0.0625f, -0.0625f, 87.0f, -87.0f, 88.5f, -100.0f,
                    65519.0f / 1000.0f, 65520.0f / 1000.0f, 6.1e-8f, 3.0e-8f})
        in.push_back(v);
    const int n = (int) in.size();
    float *din, *dout;
    CK(cudaMalloc(&din, n * 4));
    CK(cudaMalloc(&dout, (size_t) n * 5 * 4));
    CK(cudaMemcpy(din, in.data(), n * 4, cudaMemcpyHostToDevice));
    MAYA_LAUNCH0((n + 127) / 128, 128, math_kernel)(din, n, dout);
    std::vector<float> out((size_t) n * 5);
    CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    double max_rel = 0;
    for (int i = 0; i < n; ++i) {
        const float h[5] = {x::exp(in[i]), x::tanh(in[i]), x::sigmoid(in[i]), x::round_f16(in[i] * 1000.0f),
                            x::swiglu(in[i] * 3.0f, in[(i * 7) % n] * 9.0f, 4.0f, 25.0f)};
        bad += std::memcmp(h, &out[(size_t) 5 * i], 20) != 0;
        if (in[i] > -80 && in[i] < 80) max_rel = std::max(max_rel, std::fabs(h[0] / std::exp((double) in[i]) - 1.0));
    }
    char what[128];
    std::snprintf(what, sizeof what, "exact math: GPU = host on %d inputs (%d differ)", n, bad);
    check(bad == 0, what);
    std::snprintf(what, sizeof what, "exact exp within 4e-7 of exp() (%.2e)", max_rel);
    check(max_rel < 4e-7, what);
    int tb = 0;
    for (float v = -12.0f; v < 12.0f; v += 0.01f) tb += std::fabs(x::tanh(v) - std::tanh((double) v)) > 3e-7;
    check(tb == 0, "exact tanh within 3e-7 of tanh()");
    int hb = 0;
    for (int i = 0; i < 65536; ++i) {   // every half: back and forth unchanged (NaNs: still NaNs)
        const float f = x::h2f((uint16_t) i);
        const uint16_t b = x::f2h(f);
        hb += (f == f) ? b != (uint16_t) i : !((b & 0x7c00) == 0x7c00 && (b & 0x3ff));
    }
    check(hb == 0, "FP16 round trip of every half");
    cudaFree(din), cudaFree(dout);
}

static void test_fetch() {
    const int E = 32, K = 8, NST = 12;
    const size_t sb = 4096;
    std::vector<uint8_t> host((size_t) E * sb);
    for (size_t i = 0; i < host.size(); ++i) host[i] = (uint8_t) (i * 131 + (i >> 12) * 7);
    uint8_t* hp = nullptr;
    CK(cudaHostAlloc(&hp, host.size(), cudaHostAllocMapped));
    std::memcpy(hp, host.data(), host.size());
    uint8_t* hdev = nullptr;
    CK(cudaHostGetDevicePointer((void**) &hdev, hp, 0));
    k::OffStage st;
    st.sb = sb, st.n = NST;
    CK(cudaMalloc(&st.data, NST * sb));
    CK(cudaMalloc(&st.tag, NST * 4));
    CK(cudaMalloc(&st.used, NST * 4));
    CK(cudaMalloc(&st.hand, 4));
    CK(cudaMemset(st.tag, 0xff, NST * 4));
    CK(cudaMemset(st.used, 0, NST * 4));
    CK(cudaMemset(st.hand, 0, 4));
    k::OffFetch* fl;
    k::OffCount* cnt;
    const uint8_t** blob;
    int* top;
    CK(cudaMalloc(&fl, sizeof(k::OffFetch)));
    CK(cudaMalloc(&cnt, sizeof(k::OffCount)));
    CK(cudaMemset(cnt, 0, sizeof(k::OffCount)));
    CK(cudaMalloc(&blob, K * sizeof(void*)));
    CK(cudaMalloc(&top, K * 4));
    uint8_t* tier = nullptr;
    CK(cudaMalloc(&tier, sb));
    int bad = 0;
    for (int v = 0; v < 6; ++v) {   // visits: picks overlapping the visit before
        int t[K];
        std::vector<const uint8_t*> b(K, nullptr);
        for (int i = 0; i < K; ++i) t[i] = (v * 2 + i) % E;
        b[0] = tier;   // (slot 0: "in the tier")
        CK(cudaMemcpy(top, t, K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(blob, b.data(), K * sizeof(void*), cudaMemcpyHostToDevice));
        k::off_fetch_plan(blob, top, K, 0, hdev, sb, st, fl, cnt, nullptr, nullptr);
        k::off_fetch_copy(fl, sb, 8, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(b.data(), blob, K * sizeof(void*), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> got(sb);
        for (int i = 1; i < K; ++i) {
            for (int j = 1; j < i; ++j) bad += b[i] == b[j];   // (two picks never share a slot)
            CK(cudaMemcpy(got.data(), b[i], sb, cudaMemcpyDeviceToHost));
            bad += std::memcmp(got.data(), host.data() + (size_t) t[i] * sb, sb) != 0;
        }
        bad += b[0] != tier;
    }
    k::OffCount c{};
    CK(cudaMemcpy(&c, cnt, sizeof c, cudaMemcpyDeviceToHost));
    check(bad == 0, "GPU fetch: staging holds each pick's host bytes, the tier's slot kept, no slot shared");
    check(c.picks == 48 && c.tier == 6 && c.stage > 0 && c.stage + c.fetched == 42, "GPU fetch: the counters");
    cudaFreeHost(hp), cudaFree(st.data), cudaFree(st.tag), cudaFree(st.used), cudaFree(st.hand), cudaFree(fl);
    cudaFree(cnt), cudaFree(blob), cudaFree(top), cudaFree(tier);
}

// `ik2_off_test bench [threads ...]`: the figures the offload path's ceiling rests on (no checks) - the CPU lane's rows
// per thread on rows in cache (compute) and streamed from memory (a 2 GiB buffer, every thread on its own experts),
// NVFP4 and Q8_0; the bus: cudaMemcpy from pinned memory and off_fetch_copy from mapped memory at a few grid sizes.
static double bench_rows(int ty, int K, const uint8_t* buf, size_t n_rows, int threads, bool hot, double secs) {
    const size_t rb = x::row_bytes(ty, K);
    const int chunk = 256;   // (rows a piece: hot - the same 256 rows again and again, ~330 KiB at 2304 NVFP4)
    std::vector<float> xv((size_t) K);
    for (int i = 0; i < K; ++i) xv[(size_t) i] = std::sin(0.37f * (float) i);
    std::atomic<bool> go{false}, stop{false};
    std::atomic<unsigned long long> rows_done{0};
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t)
        th.emplace_back([&, t] {
            std::vector<float> out(chunk);
            unsigned long long n = 0;
            size_t r = hot ? (size_t) t * chunk % (n_rows - chunk) : (size_t) t * (n_rows / threads);
            while (!go.load()) {}
            while (!stop.load(std::memory_order_relaxed)) {
                if (!hot && r + chunk > n_rows) r = 0;
                ik2::lane::rows(ty, buf + r * rb, K, 0, chunk, xv.data(), out.data());
                n += chunk;
                if (!hot) r += chunk;
            }
            rows_done.fetch_add(n);
        });
    const auto t0 = std::chrono::steady_clock::now();
    go.store(true);
    std::this_thread::sleep_for(std::chrono::duration<double>(secs));
    stop.store(true);
    for (auto& t : th) t.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return (double) rows_done.load() * rb / s / 1e9;
}

static int bench(int argc, char** argv) {
    std::vector<int> tc;
    for (int i = 2; i < argc; ++i) tc.push_back(std::atoi(argv[i]));
    if (tc.empty()) tc = {1, (int) std::thread::hardware_concurrency() / 2};
    const size_t bytes = (size_t) 2 << 30;
    std::vector<uint8_t> buf(bytes);
    for (size_t i = 0; i < bytes; i += 4096) buf[i] = (uint8_t) i;   // (touched: on this process's node)
    {   // (scales and bytes: plausible values, 64 MiB of random bytes repeated)
        std::mt19937 g(7);
        auto blk = random_rows(x::kNVFP4, 64 * 1024 * 1024 / 1296, 2304, g);
        for (size_t o = 0; o < bytes; o += blk.size()) std::memcpy(buf.data() + o, blk.data(), std::min(blk.size(), bytes - o));
    }
    std::printf("bench: rows form %s\n", ik2::lane::rows_form());
    for (int ty : {x::kNVFP4, x::kQ8_0}) {
        const size_t rb = x::row_bytes(ty, 2304), n_rows = bytes / rb;
        for (int t : tc) {
            const double hot = bench_rows(ty, 2304, buf.data(), n_rows, t, true, 1.0);
            const double cold = bench_rows(ty, 2304, buf.data(), n_rows, t, false, 1.5);
            std::printf("bench: %s rows K 2304, %2d threads: in cache %6.1f GB/s (%.2f a thread), from memory %6.1f GB/s "
                        "(%.2f a thread)\n", ty == x::kNVFP4 ? "NVFP4" : "Q8_0", t, hot, hot / t, cold, cold / t);
        }
    }
    // the bus
    const size_t eb = 4478976, nb = 64;   // (an NVFP4 expert of Mini's: 4.48 MB; 64 of them)
    uint8_t* hp = nullptr;
    CK(cudaHostAlloc(&hp, eb * nb, cudaHostAllocMapped));
    std::memset(hp, 1, eb * nb);
    uint8_t *hd = nullptr, *dd = nullptr;
    CK(cudaHostGetDevicePointer((void**) &hd, hp, 0));
    CK(cudaMalloc(&dd, eb * 8));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    float ms = 0;
    for (int r = 0; r < 2; ++r) {
        CK(cudaEventRecord(e0));
        for (size_t j = 0; j < nb; ++j) CK(cudaMemcpyAsync(dd + (j % 8) * eb, hp + j * eb, eb, cudaMemcpyHostToDevice));
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms, e0, e1));
    }
    std::printf("bench: cudaMemcpy pinned -> VRAM, 4.48 MB copies: %.1f GB/s\n", eb * nb / (ms * 1e-3) / 1e9);
    k::OffFetch fh{};
    k::OffFetch* fl = nullptr;
    CK(cudaMalloc(&fl, sizeof fh));
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    for (int n : {1, 2, 8}) {
        for (int mul : {1, 2, 4, 8}) {
            const int blocks = std::max(8, mul * sms);
            double best = 0;
            for (int r = 0; r < 4; ++r) {
                fh.n = n;
                for (int i = 0; i < n; ++i) fh.src[i] = hd + (size_t) ((r * 8 + i) % nb) * eb, fh.dst[i] = dd + (size_t) i * eb;
                CK(cudaMemcpy(fl, &fh, sizeof fh, cudaMemcpyHostToDevice));
                CK(cudaEventRecord(e0));
                k::off_fetch_copy(fl, eb, blocks, nullptr);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms, e0, e1));
                best = std::max(best, n * eb / (ms * 1e-3) / 1e9);
            }
            std::printf("bench: off_fetch_copy, %d experts a launch, %4d blocks: %.1f GB/s (%.0f us an expert)\n", n,
                        blocks, best, eb / best / 1e3);
        }
    }
    cudaFreeHost(hp), cudaFree(dd), cudaFree(fl);
    return 0;
}

// The parts (IK2_PART / IK2_SPLIT_TP): part_gather_h and part_take_y with parts of unequal widths, read from VRAM and
// from host memory the GPU maps; part_push; off_part_plan's resident parts beside the misses it fetches.
static void test_parts() {
    const int nf = 3, K = 8, F = 256, C = 320;
    const int fo[4] = {0, 64, 192, 256}, co[4] = {0, 128, 192, 320};
    std::mt19937 g(77);
    std::uniform_int_distribution<int> bits(0, 65535);
    k::OffPtrs hs{}, ys{}, whole{};
    std::vector<std::vector<uint16_t>> hp(nf);
    std::vector<std::vector<float>> yp(nf);
    std::vector<void*> frees, hfrees;
    for (int j = 0; j < nf; ++j) {
        const int w = fo[j + 1] - fo[j], wc = co[j + 1] - co[j];
        hp[j].resize((size_t) K * w), yp[j].resize((size_t) K * wc);
        for (auto& v : hp[j]) v = (uint16_t) bits(g);
        for (auto& v : yp[j]) v = (float) bits(g) - 30000.0f;
        void *hd = nullptr, *yd = nullptr;
        if (j == 0) {   // (part 0 in VRAM, the others in host memory the GPU maps - IK2_SPLIT_TP's exchange)
            CK(cudaMalloc(&hd, hp[j].size() * 2));
            CK(cudaMalloc(&yd, yp[j].size() * 4));
            CK(cudaMemcpy(hd, hp[j].data(), hp[j].size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(yd, yp[j].data(), yp[j].size() * 4, cudaMemcpyHostToDevice));
            frees.push_back(hd), frees.push_back(yd);
        } else {
            CK(cudaHostAlloc(&hd, hp[j].size() * 2, cudaHostAllocMapped | cudaHostAllocPortable));
            CK(cudaHostAlloc(&yd, yp[j].size() * 4, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memcpy(hd, hp[j].data(), hp[j].size() * 2), std::memcpy(yd, yp[j].data(), yp[j].size() * 4);
            hfrees.push_back(hd), hfrees.push_back(yd);
        }
        hs.p[j] = hd, ys.p[j] = yd;
    }
    for (int j = 0; j <= nf; ++j) hs.o[j] = fo[j], ys.o[j] = co[j];
    uint16_t* h = nullptr;
    CK(cudaMalloc(&h, (size_t) K * F * 2));
    k::part_gather_h(hs, nf, K, F, h, nullptr);
    std::vector<uint16_t> hg((size_t) K * F);
    CK(cudaMemcpy(hg.data(), h, hg.size() * 2, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int r = 0; r < K; ++r)
        for (int j = 0; j < nf; ++j)
            for (int f = fo[j]; f < fo[j + 1]; ++f)
                bad += hg[(size_t) r * F + f] != hp[j][(size_t) r * (fo[j + 1] - fo[j]) + f - fo[j]];
    check(bad == 0, "parts: part_gather_h, parts of unequal widths from VRAM and mapped host memory");
    // the take: picks 0, 3, 5 in parts (hold mark), pick 6 a peer's whole rows (hold 1 + 0), the rest left alone
    const int mark = 0xFE;
    std::vector<const uint8_t*> bl(K, (const uint8_t*) (uintptr_t) 1);
    bl[7] = (const uint8_t*) (uintptr_t) 0x1000;
    std::vector<int> top(K);
    std::vector<uint8_t> hold(16, 0);
    for (int s = 0; s < K; ++s) top[s] = s;
    for (int s : {0, 3, 5}) hold[s] = mark;
    hold[6] = 1;
    std::vector<float> wh((size_t) K * C);
    for (auto& v : wh) v = (float) bits(g);
    float *wd = nullptr, *y = nullptr;
    CK(cudaMalloc(&wd, wh.size() * 4));
    CK(cudaMalloc(&y, wh.size() * 4));
    CK(cudaMemcpy(wd, wh.data(), wh.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(y, 0, wh.size() * 4));
    whole.p[0] = wd;
    const uint8_t** bd = nullptr;
    int* td = nullptr;
    uint8_t* hd = nullptr;
    CK(cudaMalloc(&bd, K * sizeof(void*)));
    CK(cudaMalloc(&td, K * 4));
    CK(cudaMalloc(&hd, hold.size()));
    CK(cudaMemcpy(bd, bl.data(), K * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(td, top.data(), K * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(hd, hold.data(), hold.size(), cudaMemcpyHostToDevice));
    k::part_take_y(ys, whole, nf, K, C, bd, td, hd, mark, y, nullptr);
    std::vector<float> yg((size_t) K * C);
    CK(cudaMemcpy(yg.data(), y, yg.size() * 4, cudaMemcpyDeviceToHost));
    bad = 0;
    for (int s = 0; s < K; ++s)
        for (int i = 0; i < C; ++i) {
            float want = 0.0f;
            if (hold[s] == mark) {
                int j = 0;
                while (j + 1 < nf && i >= co[j + 1]) ++j;
                want = yp[j][(size_t) s * (co[j + 1] - co[j]) + i - co[j]];
            } else if (s == 6) {
                want = wh[(size_t) s * C + i];
            }
            bad += yg[(size_t) s * C + i] != want;
        }
    check(bad == 0, "parts: part_take_y, parts of unequal widths and a peer's whole rows; the others' rows left");
    // part_take_y with blob == nullptr (IK2_SPLIT_TP all_res): every pick taken from parts
    CK(cudaMemset(y, 0, wh.size() * 4));
    k::part_take_y(ys, whole, nf, K, C, nullptr, td, hd, mark, y, nullptr);
    CK(cudaMemcpy(yg.data(), y, yg.size() * 4, cudaMemcpyDeviceToHost));
    bad = 0;
    for (int s = 0; s < K; ++s)
        for (int i = 0; i < C; ++i) {
            int j = 0;
            while (j + 1 < nf && i >= co[j + 1]) ++j;
            bad += yg[(size_t) s * C + i] != yp[j][(size_t) s * (co[j + 1] - co[j]) + i - co[j]];
        }
    check(bad == 0, "parts: part_take_y all-resident (blob=null) takes every pick from parts");
    // part_reassemble: inverse of off_fetch_copy_part across unequal-width parts (IK2_SPLIT_TP prefill)
    {
        const size_t rb[3] = {64, 64, 48};   // bytes per row (gate, up, down)
        const size_t eb[3] = {(size_t) F * rb[0], (size_t) F * rb[1], (size_t) C * rb[2]};
        const size_t tot = eb[0] + eb[1] + eb[2];
        std::vector<uint8_t> exp_ref(tot);
        for (size_t i = 0; i < tot; ++i) exp_ref[i] = (uint8_t) (bits(g) & 0xff);
        k::OffPtrs rsrc{};
        k::OffParts rparts{};
        std::vector<void*> rfrees;
        for (int j = 0; j < nf; ++j) {
            const size_t len[3] = {(size_t) (fo[j + 1] - fo[j]) * rb[0], (size_t) (fo[j + 1] - fo[j]) * rb[1],
                                   (size_t) (co[j + 1] - co[j]) * rb[2]};
            const size_t so[3] = {(size_t) fo[j] * rb[0], eb[0] + (size_t) fo[j] * rb[1],
                                  eb[0] + eb[1] + (size_t) co[j] * rb[2]};
            const size_t doff[3] = {0, len[0], len[0] + len[1]};
            const size_t pb = len[0] + len[1] + len[2];
            std::vector<uint8_t> part_h(pb);
            for (int r = 0; r < 3; ++r) {
                std::memcpy(part_h.data() + doff[r], exp_ref.data() + so[r], len[r]);
                rparts.p[j].so[r] = so[r];
                rparts.p[j].doff[r] = doff[r];
                rparts.p[j].n16[r] = len[r] / 16;
            }
            void* pd = nullptr;
            CK(cudaMalloc(&pd, pb));
            CK(cudaMemcpy(pd, part_h.data(), pb, cudaMemcpyHostToDevice));
            rsrc.p[j] = pd;
            rfrees.push_back(pd);
        }
        uint8_t* rdst = nullptr;
        CK(cudaMalloc(&rdst, tot));
        CK(cudaMemset(rdst, 0, tot));
        k::part_reassemble(rsrc, rparts, nf, rdst, 16, nullptr);
        std::vector<uint8_t> exp_got(tot);
        CK(cudaMemcpy(exp_got.data(), rdst, tot, cudaMemcpyDeviceToHost));
        check(exp_got == exp_ref, "parts: part_reassemble reconstructs whole expert byte-for-byte");
        cudaFree(rdst);
        for (void* p : rfrees) cudaFree(p);
    }
    // part_push: VRAM to host memory the GPU maps, 16 bytes at a time
    uint8_t* pm = nullptr;
    CK(cudaHostAlloc(&pm, (size_t) K * F * 2, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(pm, 0, (size_t) K * F * 2);
    k::part_push(h, pm, (size_t) K * F * 2 / 16, nullptr);
    CK(cudaDeviceSynchronize());
    check(!std::memcmp(pm, hg.data(), hg.size() * 2), "parts: part_push copies every 16-byte word");
    // off_part_plan, resident: its own parts as they are (pblob the block, blob kHeldElsewhere), a mark fetched into
    // staging, a null (not its) left; the counters count only the misses
    const size_t sb = 4096;
    const int NST = 4;
    std::vector<uint8_t> hostb((size_t) 16 * sb, 7);
    uint8_t *hpin = nullptr, *hdev = nullptr;
    CK(cudaHostAlloc(&hpin, hostb.size(), cudaHostAllocMapped));
    std::memcpy(hpin, hostb.data(), hostb.size());
    CK(cudaHostGetDevicePointer((void**) &hdev, hpin, 0));
    k::OffStage st;
    st.sb = sb, st.n = NST;
    CK(cudaMalloc(&st.data, NST * sb));
    CK(cudaMalloc(&st.tag, NST * 4));
    CK(cudaMalloc(&st.used, NST * 4));
    CK(cudaMalloc(&st.hand, 4));
    CK(cudaMemset(st.tag, 0xff, NST * 4));
    CK(cudaMemset(st.used, 0, NST * 4));
    CK(cudaMemset(st.hand, 0, 4));
    k::OffFetch* fl = nullptr;
    k::OffCount* cnt = nullptr;
    const uint8_t** pb = nullptr;
    CK(cudaMalloc(&fl, sizeof(k::OffFetch)));
    CK(cudaMalloc(&cnt, sizeof(k::OffCount)));
    CK(cudaMemset(cnt, 0, sizeof(k::OffCount)));
    CK(cudaMalloc(&pb, K * sizeof(void*)));
    const uint8_t* fetch_here = (const uint8_t*) (uintptr_t) 2;
    std::vector<const uint8_t*> b2(K, nullptr);
    for (int s = 0; s < K; ++s)
        b2[s] = s % 3 == 0 ? fetch_here : s % 3 == 1 ? (const uint8_t*) (uintptr_t) (0x10000 + s * 256) : nullptr;
    CK(cudaMemcpy(bd, b2.data(), K * sizeof(void*), cudaMemcpyHostToDevice));
    k::off_part_plan(bd, td, K, 0, hdev, sb, st, fl, cnt, fetch_here, pb, 1024, nullptr, nullptr, true);
    std::vector<const uint8_t*> bo(K), po(K);
    CK(cudaMemcpy(bo.data(), bd, K * sizeof(void*), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(po.data(), pb, K * sizeof(void*), cudaMemcpyDeviceToHost));
    k::OffFetch flh{};
    k::OffCount ch{};
    CK(cudaMemcpy(&flh, fl, sizeof flh, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&ch, cnt, sizeof ch, cudaMemcpyDeviceToHost));
    bad = 0;
    for (int s = 0; s < K; ++s) {
        if (s % 3 == 1) bad += po[s] != b2[s] || (uintptr_t) bo[s] != 1u;   // (resident: its block, kHeldElsewhere)
        else if (s % 3 == 0) bad += !po[s] || (uintptr_t) bo[s] != 1u;       // (a miss: a staging slot)
        else bad += po[s] != nullptr || bo[s] != nullptr;                    // (not its: left)
    }
    check(bad == 0 && flh.n == 3 && ch.picks == 3 && ch.fetched == 3,
          "parts: off_part_plan's resident parts beside its misses");
    for (void* p : frees) cudaFree(p);
    for (void* p : hfrees) cudaFreeHost(p);
    cudaFree(h), cudaFree(wd), cudaFree(y), cudaFree(bd), cudaFree(td), cudaFree(hd), cudaFreeHost(pm);
    cudaFreeHost(hpin), cudaFree(st.data), cudaFree(st.tag), cudaFree(st.used), cudaFree(st.hand), cudaFree(fl);
    cudaFree(cnt), cudaFree(pb);
}

#ifdef IK2_EXL3
// EXL3 experts in a pack's layout (each role - gate, up, down - its FP16 suh | FP16 svh | trellis, each part on a 256-byte
// boundary): random signs and scales, random trellis words; K slots, the last one the CPU's (left alone by the GPU)
static void test_x3(int C, int F, int K, int k2_gu, int k2_dn, unsigned seed) {
    namespace x3 = ik2::x3x;
    std::mt19937 g(seed);
    auto up = [](size_t v) { return (v + 255) / 256 * 256; };
    ik2::lane::LayerW lw{};
    k::OffX3 lay{};
    size_t eb = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t kk = r < 2 ? C : F, nn = r < 2 ? F : C;
        const int k2 = r < 2 ? k2_gu : k2_dn;
        lw.x3_suh[r] = lay.suh[r] = eb;
        lw.x3_svh[r] = lay.svh[r] = eb + up(kk * 2);
        lw.x3_tr[r] = lay.tr[r] = eb + up(kk * 2) + up(nn * 2);
        lw.x3_k2[r] = lay.k2[r] = k2;
        eb += up(kk * 2) + up(nn * 2) + up(kk / 16 * (nn / 16) * 16 * (size_t) k2);
    }
    lw.x3 = true;
    std::vector<std::vector<uint8_t>> ex(K, std::vector<uint8_t>(eb, 0));
    for (auto& e : ex)
        for (int r = 0; r < 3; ++r) {
            const size_t kk = r < 2 ? C : F, nn = r < 2 ? F : C, tw = kk / 16 * (nn / 16) * 4 * (size_t) lay.k2[r];
            uint16_t* su_ = (uint16_t*) (e.data() + lay.suh[r]);
            uint16_t* sv_ = (uint16_t*) (e.data() + lay.svh[r]);
            uint32_t* tr = (uint32_t*) (e.data() + lay.tr[r]);
            for (size_t i = 0; i < kk; ++i) su_[i] = (uint16_t) ((g() & 1) << 15 | (0x3800 + g() % 0x800));   // (+-[0.5, 2))
            for (size_t i = 0; i < nn; ++i) sv_[i] = (uint16_t) ((g() & 1) << 15 | (0x2000 + g() % 0x800));   // (+-[2^-7, 2^-6))
            for (size_t i = 0; i < tw; ++i) tr[i] = (uint32_t) g();
        }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> xv(C), sg(K, 1.0f), su(K, 1.0f);
    for (int i = 0; i < C; ++i) xv[i] = (i % 97 == 0) ? 0.0f : nd(g) * (i % 13 == 0 ? 8.0f : 1.0f);
    const float gcap = 4.0f, ucap = 25.0f;
    // the reference (ik2_exact_x3.h's mat_ref; the expert scales 1, as an EXL3 pack's)
    auto ref = [&](const std::vector<float>& sgv, const std::vector<float>& suv, std::vector<float>& h, std::vector<float>& y) {
        h.assign((size_t) K * F, 0.0f), y.assign((size_t) K * C, 0.0f);
        std::vector<float> xr(std::max(C, F)), gg(F), uu(F);
        for (int s = 0; s < K; ++s) {
            const uint8_t* e = ex[s].data();
            auto mat = [&](int r, const float* in, int kin, int nout, float* out) {
                x3::mat_ref((const uint32_t*) (e + lay.tr[r]), (const uint16_t*) (e + lay.suh[r]),
                            (const uint16_t*) (e + lay.svh[r]), kin, nout, lay.k2[r], in, xr.data(), out);
            };
            mat(0, xv.data(), C, F, gg.data());
            mat(1, xv.data(), C, F, uu.data());
            for (int f = 0; f < F; ++f) h[(size_t) s * F + f] = x::swiglu(x::mul(gg[f], sgv[s]), x::mul(uu[f], suv[s]), gcap, ucap);
            mat(2, h.data() + (size_t) s * F, F, C, y.data() + (size_t) s * C);
        }
    };
    std::vector<float> h_ref, y_ref;
    ref(sg, su, h_ref, y_ref);
    char what[200];
    for (const char* f : {"scalar", "avx2", "avx512"}) {   // (x3_expert: AVX-512 where the CPU has it and K2 <= 8)
        if (!ik2::lane::rows_force(f)) {
            std::printf("  (%s: not on this CPU)\n", f);
            continue;
        }
        int bad = 0;
        std::vector<float> h(F), y(C);
        for (int s = 0; s < K; ++s) {
            ik2::lane::x3_expert(lw, ex[s].data(), xv.data(), C, F, gcap, ucap, h.data(), y.data());
            bad += std::memcmp(h.data(), h_ref.data() + (size_t) s * F, (size_t) F * 4) != 0;
            bad += std::memcmp(y.data(), y_ref.data() + (size_t) s * C, (size_t) C * 4) != 0;
        }
        std::snprintf(what, sizeof what, "CPU %s x3_expert = the reference (EXL3 K2 %d / %d, %d x %d)", f, k2_gu, k2_dn, C, F);
        check(bad == 0, what);
    }
    ik2::lane::rows_force("avx512") || ik2::lane::rows_force("avx2");
    // the GPU: the scales 1 (an EXL3 pack's), then others (the kernels' own multiplies)
    uint8_t* dex = nullptr;
    CK(cudaMalloc(&dex, eb * K));
    std::vector<const uint8_t*> blob(K);
    for (int s = 0; s < K; ++s) {
        CK(cudaMemcpy(dex + eb * s, ex[s].data(), eb, cudaMemcpyHostToDevice));
        blob[s] = dex + eb * s;
    }
    const uint8_t** dblob;
    int* dcls;
    float *dx, *dsg, *dsu, *dh, *dy;
    CK(cudaMalloc(&dblob, K * sizeof(void*)));
    CK(cudaMalloc(&dcls, K * 4));
    CK(cudaMalloc(&dx, C * 4));
    CK(cudaMalloc(&dsg, K * 4));
    CK(cudaMalloc(&dsu, K * 4));
    CK(cudaMalloc(&dh, (size_t) K * F * 4));
    CK(cudaMalloc(&dy, (size_t) K * C * 4));
    std::vector<int> cls(K, 0);
    cls[K - 1] = 1;
    CK(cudaMemcpy(dblob, blob.data(), K * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dcls, cls.data(), K * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, xv.data(), C * 4, cudaMemcpyHostToDevice));
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            for (int s = 0; s < K; ++s) sg[s] = 0.5f + 0.1f * s, su[s] = 1.5f - 0.05f * s;
            ref(sg, su, h_ref, y_ref);
        }
        CK(cudaMemcpy(dsg, sg.data(), K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsu, su.data(), K * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dh, 0x7f, (size_t) K * F * 4));
        CK(cudaMemset(dy, 0x7f, (size_t) K * C * 4));
        k::off_gate_up_x3(dblob, dcls, K, lay, dx, C, F, dsg, dsu, gcap, ucap, dh, nullptr);
        k::off_down_x3(dblob, dcls, K, lay, dh, C, F, dy, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> h((size_t) K * F), y((size_t) K * C);
        CK(cudaMemcpy(h.data(), dh, h.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        const size_t nh = (size_t) (K - 1) * F, ny = (size_t) (K - 1) * C;
        int dh_n = 0, dy_n = 0;
        for (size_t i = 0; i < nh; ++i) dh_n += std::memcmp(&h[i], &h_ref[i], 4) != 0;
        for (size_t i = 0; i < ny; ++i) dy_n += std::memcmp(&y[i], &y_ref[i], 4) != 0;
        std::snprintf(what, sizeof what, "GPU EXL3 gate/up/SwiGLU = the reference bit for bit (K2 %d, %s: %d of %zu differ)",
                      k2_gu, pass ? "scales" : "scales 1", dh_n, nh);
        check(dh_n == 0, what);
        std::snprintf(what, sizeof what, "GPU EXL3 down = the reference bit for bit (K2 %d, %s: %d of %zu differ)", k2_dn,
                      pass ? "scales" : "scales 1", dy_n, ny);
        check(dy_n == 0, what);
        uint32_t u;
        std::memcpy(&u, &y[ny], 4);
        check(u == 0x7f7f7f7fu, "GPU EXL3: the CPU's slot left alone");
    }
    cudaFree(dex), cudaFree(dblob), cudaFree(dcls), cudaFree(dx), cudaFree(dsg), cudaFree(dsu), cudaFree(dh), cudaFree(dy);
}
#endif
int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "bench")) return bench(argc, argv);
    std::printf("ik2_off_test: the CPU's rows here: %s\n", ik2::lane::rows_form());
    test_math();
    test_experts(x::kNVFP4, x::kNVFP4, 2304, 1152, 8, 1);
    test_experts(x::kQ8_0, x::kQ8_0, 2304, 1152, 8, 2);
    test_experts(x::kNVFP4, x::kNVFP4, 256, 128, 3, 3);
    // Inkling 2 Small's types at its sizes (gate / up IQ2_XXS; down IQ1_S, IQ2_XXS, IQ2_XS or IQ1_M), and small ones
    for (int td : {x::kIQ1_S, x::kIQ2_XXS, x::kIQ2_XS, x::kIQ1_M}) test_experts(x::kIQ2_XXS, td, 4608, 2304, 4, 10 + td);
    for (int t : {x::kIQ2_XS, x::kIQ1_S, x::kIQ1_M}) test_experts(t, t, 512, 256, 3, 40 + t);
    // real experts (IK2_OFF_TEST_EXPERTS: a file of records - int32 ty, ty_d, C, F, then the expert's gate | up |
    // down bytes - the records of one shape in a row: each run of them one test, at most 8 a run)
    if (const char* rf = getenv("IK2_OFF_TEST_EXPERTS"); rf && *rf) {
        FILE* fp = std::fopen(rf, "rb");
        check(fp != nullptr, "IK2_OFF_TEST_EXPERTS opens");
        std::vector<std::vector<uint8_t>> run;
        int cur[4] = {-1, -1, -1, -1}, n_real = 0;
        auto flush = [&] {
            if (run.size() >= 2) test_experts(cur[0], cur[1], cur[2], cur[3], (int) run.size(), 99, &run);
            n_real += (int) run.size();
            run.clear();
        };
        for (int32_t h[4]; fp && std::fread(h, 4, 4, fp) == 4;) {
            if (std::memcmp(h, cur, 16) || run.size() == 8) flush();
            std::memcpy(cur, h, 16);
            std::vector<uint8_t> e(x::row_bytes(h[0], h[2]) * h[3] * 2 + x::row_bytes(h[1], h[3]) * h[2]);
            if (std::fread(e.data(), 1, e.size(), fp) != e.size()) break;
            run.push_back(std::move(e));
        }
        flush();
        if (fp) std::fclose(fp);
        std::printf("  (real experts: %d read)\n", n_real);
    }
    test_fetch();
    test_parts();
#ifdef IK2_EXL3
    test_x3(2304, 1152, 4, 8, 8, 7);    // (Inkling-2-Mini's experts at 4 bits, the AVX-512 form's K2)
    test_x3(256, 256, 3, 5, 16, 8);     // (2.5 bits - the odd K2's extra bit - and 8 bits: the scalar form's)
#endif
    std::printf("ik2_off_test: %d ok, %d FAIL\n", g_ok, g_fail);
    return g_fail ? 1 : 0;
}
