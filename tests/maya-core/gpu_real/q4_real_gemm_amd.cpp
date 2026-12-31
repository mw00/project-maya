// Project Maya - qwen4moe
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the qwen4exp graph.
//
// tests/maya-core/gpu_real/q4_real_gemm_amd.cpp - the AMD matrix-unit body of the prompt's dense projections
// (gpu/q4k_mma_amd.h's 64 x 64 tile and gpu/q4k_mma_amd_w.h's 64 x 256 one) against the canonical GEMM of the same
// launch, at the shapes of the real model, twice (bit identity run to run) - and, with --time, the device time of the
// same launch so the two bodies compare on one shape. MAYA_Q4_GPU_GEMMW=0 selects the 64 x 64 body.
//
// usage: q4_real_gemm_amd [--time N] [--slots T] [--types q4k,q5k,q6k,q8_0,iq1s,iq2xxs]

#include "gpu/q4k_gemm.h"

#include <hip/hip_runtime.h>

#include "q4_quant.h"

// G4's activation-column scales (gpu/q4g_gemm.cu; no header declares it)
void q4g_csx(q4g_stream_t s, const q4a_mm & a);

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void ck(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "q4_real_gemm_amd: %s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}

uint32_t g_seed = 0x9e3779b9u;
uint32_t rnd() {
    g_seed ^= g_seed << 13, g_seed ^= g_seed >> 17, g_seed ^= g_seed << 5;
    return g_seed;
}

uint16_t sane_f16() {
    return (uint16_t) (((rnd() & 1u) << 15) | ((uint32_t) (7 + rnd() % 3u) << 10) | (rnd() & 0x3ffu));
}

std::vector<int> f16_fields(uint32_t t) {
    switch (t) {
        case q4::T_Q4_1: case q4::T_Q5_1: case q4::T_Q4_K: case q4::T_Q5_K: return {0, 2};
        case q4::T_Q2_K: return {80, 82};
        case q4::T_Q3_K: return {108};
        case q4::T_Q6_K: return {208};
        default: return {0};
    }
}

// n_out rows of n_in values: random codes, finite scales
std::vector<uint8_t> sane_weights(uint32_t t, int64_t n_in, int64_t n_out) {
    const uint64_t       rb = q4::row_bytes(t, n_in);
    std::vector<uint8_t> b((size_t) (rb * (uint64_t) n_out));
    for (auto & x : b) {
        x = (uint8_t) rnd();
    }
    int qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    for (size_t k = 0; k < b.size() / (size_t) bytes; ++k) {
        for (int off : f16_fields(t)) {
            put16(b.data() + k * (size_t) bytes + off, sane_f16());
        }
    }
    return b;
}

double worst_of(const std::vector<float> & y, const std::vector<float> & ref, double & l2) {
    double nd = 0.0, nr = 0.0, mr = 0.0, mx = 0.0;
    for (size_t i = 0; i < y.size(); ++i) {
        const double d = (double) y[i] - (double) ref[i];
        nd += d * d;
        nr += (double) ref[i] * (double) ref[i];
        mr = std::fmax(mr, std::fabs((double) ref[i]));
        mx = std::fmax(mx, std::fabs(d));
    }
    l2 = nr > 0.0 ? std::sqrt(nd / nr) : 0.0;
    return mr > 0.0 ? mx / mr : 0.0;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool one(uint32_t t, int64_t n_in, int64_t n_out, int T, int n_time) {
    const uint64_t rb = q4::row_bytes(t, n_in);
    auto           wb = sane_weights(t, n_in, n_out);
    std::vector<float> x((size_t) T * (size_t) n_in);
    for (auto & v : x) {
        v = (float) (int32_t) (rnd() % 2001) / 1000.0f - 1.0f;
    }
    std::vector<float> y((size_t) T * (size_t) n_out, 0.0f), yc(y.size()), y2(y.size()), y3(y.size());
    void * dw = nullptr, *dx = nullptr, *dy = nullptr, *dcx = nullptr;
    ck(hipMalloc(&dw, wb.size()), "malloc w");
    ck(hipMalloc(&dx, x.size() * sizeof(float)), "malloc x");
    ck(hipMalloc(&dy, y.size() * sizeof(float)), "malloc y");
    ck(hipMalloc(&dcx, (size_t) T * sizeof(float)), "malloc csx");
    ck(hipMemcpy(dw, wb.data(), wb.size(), hipMemcpyHostToDevice), "copy w");
    ck(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice), "copy x");

    q4_wdesc w{};
    w.data      = static_cast<const uint8_t *>(dw);
    w.row_bytes = rb;
    w.type      = t;
    w.n_in      = n_in;
    w.n_out     = n_out;
    q4a_mm a{};
    a.w   = w;
    a.x   = static_cast<const float *>(dx);
    a.ldx = (int32_t) n_in;
    a.y   = static_cast<float *>(dy);
    a.ldy = (int32_t) n_out;
    a.T   = T;

    q4g_gemm((q4g_stream_t) 0, a);
    ck(hipDeviceSynchronize(), "sync");
    ck(hipMemcpy(yc.data(), dy, yc.size() * sizeof(float), hipMemcpyDeviceToHost), "copy yc");

    q4g_gemm_mma((q4g_stream_t) 0, a);
    ck(hipDeviceSynchronize(), "sync");
    ck(hipMemcpy(y.data(), dy, y.size() * sizeof(float), hipMemcpyDeviceToHost), "copy y");
    q4g_gemm_mma((q4g_stream_t) 0, a);
    ck(hipDeviceSynchronize(), "sync");
    ck(hipMemcpy(y2.data(), dy, y2.size() * sizeof(float), hipMemcpyDeviceToHost), "copy y2");

    q4a_mm cx   = a;  // the same launch with the caller's column scales (q4g_csx), the backend's fast path
    q4a_mm qcx  = a;
    cx.csx      = static_cast<float *>(dcx);
    qcx.y       = static_cast<float *>(dcx);
    qcx.ldy     = 1;
    q4g_csx((q4g_stream_t) 0, qcx);
    q4g_gemm_mma((q4g_stream_t) 0, cx);
    ck(hipDeviceSynchronize(), "sync");
    ck(hipMemcpy(y3.data(), dy, y3.size() * sizeof(float), hipMemcpyDeviceToHost), "copy y3");

    double       l2 = 0.0, l2run = 0.0, l2cx = 0.0;
    const double mx = worst_of(y, yc, l2);
    worst_of(y2, y, l2run);
    worst_of(y3, y, l2cx);
    std::printf("%-8s n_in %5lld -> n_out %5lld, T %4d   max %.3e, L2 %.3e, run to run %.3e, csx %.3e", q4::type_name(t),
                (long long) n_in, (long long) n_out, T, mx, l2, l2run, l2cx);
    if (n_time > 0) {
        q4g_gemm_mma((q4g_stream_t) 0, a);
        ck(hipDeviceSynchronize(), "sync");
        const double t0 = now_s();
        for (int i = 0; i < n_time; ++i) {
            q4g_csx((q4g_stream_t) 0, qcx);
            q4g_gemm_mma((q4g_stream_t) 0, cx);
        }
        ck(hipDeviceSynchronize(), "sync");
        const double dt = (now_s() - t0) / (double) n_time;
        std::printf("   %7.3f ms %7.1f GFLOP/s", 1e3 * dt, 2.0 * (double) T * (double) n_in * (double) n_out / dt / 1e9);
    }
    std::printf("\n");
    ck(hipFree(dw), "free");
    ck(hipFree(dx), "free");
    ck(hipFree(dy), "free");
    ck(hipFree(dcx), "free");
    return mx <= 2e-3 && l2 <= 2e-3 && l2run == 0.0 && l2cx == 0.0;
}

}  // namespace

int main(int argc, char ** argv) {
    int         n_time = 0, T = 512;
    const char * types = "q4k,q5k,q6k,q8_0,iq1s,iq2xxs";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--time") == 0 && i + 1 < argc) {
            n_time = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--slots") == 0 && i + 1 < argc) {
            T = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--types") == 0 && i + 1 < argc) {
            types = argv[++i];
        } else {
            std::fprintf(stderr, "q4_real_gemm_amd: unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    // the dense projections of one layer of the real model, at a chunk of T inputs
    struct shape {
        int64_t n_in, n_out;
    };
    const shape shapes[] = {{2048, 12288}, {4096, 2048}, {8192, 256}, {256, 8192}, {2048, 512}, {512, 2048}, {2048, 2048}};
    const char * env = std::getenv("MAYA_Q4_GPU_GEMMW");
    std::printf("q4_real_gemm_amd: MAYA_Q4_GPU_GEMMW=%s\n", env != nullptr ? env : "(default: the wide 64 x 256 body)");
    int fails = 0, n = 0;
    std::string s(types);
    size_t      i0 = 0;
    while (i0 <= s.size()) {
        size_t j = s.find(',', i0);
        if (j == std::string::npos) {
            j = s.size();
        }
        const std::string name = s.substr(i0, j - i0);
        i0                     = j + 1;
        if (name.empty()) {
            continue;
        }
        uint32_t t = q4::T_Q4_K;
        if (name == "q4k") {
            t = q4::T_Q4_K;
        } else if (name == "q5k") {
            t = q4::T_Q5_K;
        } else if (name == "q6k") {
            t = q4::T_Q6_K;
        } else if (name == "q8_0" || name == "q80") {
            t = q4::T_Q8_0;
        } else if (name == "iq1s") {
            t = q4::T_IQ1_S;
        } else if (name == "iq2xxs") {
            t = q4::T_IQ2_XXS;
        } else {
            std::fprintf(stderr, "q4_real_gemm_amd: unknown type %s\n", name.c_str());
            return 2;
        }
        for (const shape & sh : shapes) {
            ++n;
            if (!one(t, sh.n_in, sh.n_out, T, n_time)) {
                ++fails;
            }
        }
    }
    std::printf("q4_real_gemm_amd: %d checks, %d failed (bar F(2e-3) against the canonical GEMM, bit identity run to run)\n",
                n, fails);
    return fails == 0 ? 0 : 1;
}
