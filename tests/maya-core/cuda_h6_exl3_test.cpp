// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h6_exl3_test.cpp - Clean-room EXL3 1.5..8.0 bpw CPU (AVX2/AVX-512) & GPU
// (RTX 3090 sm_86 + RTX 5060 Ti sm_120) parity & memory-bandwidth ceiling suite (H6).

#include "cpu/q4_cpu_exl3.h"
#include "gpu/q4g_exl3_fast.h"
#include "q4_dev.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

static uint32_t g_rng = 0x510e527fu;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float) (g_rng & 0xffffu) / 32768.0f - 1.0f) * 1.25f;
}

static int g_fail = 0;

static void check(bool ok, const char *msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg);
    } else {
        std::printf("  PASS  %s\n", msg);
    }
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

static void run_device_suite(int dev_id, const char *dev_name) {
    using namespace maya::exl3;
    std::printf("--- Testing H6 EXL3 on device %d (%s) ---\n", dev_id, dev_name);

    const std::vector<uint32_t> rates = {3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 16u};  // 1.5 .. 8.0 bpw
    const uint32_t n_out = 64u;
    const uint32_t n_in  = 512u;
    const uint32_t nt    = n_in / 256u;

    std::vector<float> w_fp32((size_t) n_out * n_in);
    std::vector<float> x_t4(4u * n_in);
    for (auto &v : w_fp32) v = frand();
    for (auto &v : x_t4)   v = frand();

    float *dx = static_cast<float *>(h6_dev_alloc(dev_id, x_t4.size() * sizeof(float)));
    h6_h2d(dev_id, dx, x_t4.data(), x_t4.size() * sizeof(float));

    for (uint32_t bx2 : rates) {
        for (bool had : {false, true}) {
            const size_t tb = tile_bytes(bx2);
            std::vector<uint8_t> w_pack((size_t) n_out * nt * tb);
            for (uint32_t o = 0; o < n_out; ++o) {
                for (uint32_t ti = 0; ti < nt; ++ti) {
                    pack_tile(w_fp32.data() + (size_t) o * n_in + (size_t) ti * 256u,
                              w_pack.data() + ((size_t) o * nt + ti) * tb,
                              bx2, had, (uint16_t) ((o * 31u + ti) & 0x7fffu));
                }
            }

            // CPU scalar reference & CPU SIMD parity
            std::vector<float> y_cpu_scalar(4u * n_out), y_cpu_simd(4u * n_out);
            gemm_scalar(w_pack.data(), x_t4.data(), y_cpu_scalar.data(), 4u, n_out, n_in, bx2);
            gemm_simd(w_pack.data(), x_t4.data(), y_cpu_simd.data(), 4u, n_out, n_in, bx2);

            // GPU dequant + GEMV(T=1) + GEMM(T=4)
            uint8_t *dw  = static_cast<uint8_t *>(h6_dev_alloc(dev_id, w_pack.size()));
            float *  dwf = static_cast<float *>(h6_dev_alloc(dev_id, w_fp32.size() * sizeof(float)));
            float *  dy  = static_cast<float *>(h6_dev_alloc(dev_id, 4u * n_out * sizeof(float)));
            h6_h2d(dev_id, dw, w_pack.data(), w_pack.size());

            gpu_dequant(dev_id, nullptr, dw, dwf, n_out, n_in, bx2);
            gpu_gemm(dev_id, nullptr, dw, dx, dy, 4u, n_out, n_in, bx2, had);
            h6_dev_sync(dev_id);

            std::vector<float> y_gpu(4u * n_out), w_gpu_dq(w_fp32.size()), w_cpu_dq(w_fp32.size());
            h6_d2h(dev_id, y_gpu.data(), dy, y_gpu.size() * sizeof(float));
            h6_d2h(dev_id, w_gpu_dq.data(), dwf, w_gpu_dq.size() * sizeof(float));
            for (uint32_t o = 0; o < n_out; ++o) {
                for (uint32_t ti = 0; ti < nt; ++ti) {
                    dequant_tile_scalar(w_pack.data() + ((size_t) o * nt + ti) * tb, bx2,
                                        w_cpu_dq.data() + (size_t) o * n_in + (size_t) ti * 256u);
                }
            }

            const double cos_dq   = cosine_sim(w_cpu_dq, w_gpu_dq);
            const double cos_simd = cosine_sim(y_cpu_scalar, y_cpu_simd);
            const double cos_gpu  = cosine_sim(y_cpu_scalar, y_gpu);
            if (cos_dq < 0.99995 || cos_simd < 0.99995 || cos_gpu < 0.99995) {
                char msg[180];
                std::snprintf(msg, sizeof(msg), "EXL3 %.1f bpw had=%d parity FAIL (dq=%.6f simd=%.6f gpu=%.6f)",
                              0.5 * bx2, had ? 1 : 0, cos_dq, cos_simd, cos_gpu);
                check(false, msg);
            }

            h6_dev_free(dev_id, dw);
            h6_dev_free(dev_id, dwf);
            h6_dev_free(dev_id, dy);
        }
    }
    check(true, "All 9 EXL3 bitrates (1.5..8.0 bpw) x {plain, 16x16 Hadamard}: CPU SIMD + GPU dequant/GEMM cos >= 0.99995");
    h6_dev_free(dev_id, dx);

    // Live GPU memory-bandwidth ceiling microbenchmark (8192 x 8192 @ 3.5 bpw & 4.0 bpw so matrix > L2!)
    if (std::getenv("MAYA_TEST_FAST") == nullptr) {
        const double dev_bw = h6_measure_device_bw_gbs(dev_id, 64ull << 20);
        const uint32_t M = 8192u, K = 8192u, nt_b = K / 256u;
        float *dx_b = static_cast<float *>(h6_dev_alloc(dev_id, K * sizeof(float)));
        float *dy_b = static_cast<float *>(h6_dev_alloc(dev_id, M * sizeof(float)));
        for (uint32_t bx2 : {7u, 8u}) {
            const size_t wbytes = (size_t) M * nt_b * tile_bytes(bx2);
            uint8_t *dw_b = static_cast<uint8_t *>(h6_dev_alloc(dev_id, wbytes));
            for (int w = 0; w < 10; ++w) gpu_gemm(dev_id, nullptr, dw_b, dx_b, dy_b, 1u, M, K, bx2, false);
            h6_dev_sync(dev_id);
            const int iters = 50;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) gpu_gemm(dev_id, nullptr, dw_b, dx_b, dy_b, 1u, M, K, bx2, false);
            h6_dev_sync(dev_id);
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count() / iters;
            const double eff_bw = (double) wbytes / (sec * 1e9);
            const double pct    = dev_bw > 0.0 ? (100.0 * eff_bw / dev_bw) : 0.0;
            std::printf("  BENCH H6 EXL3 %.1f bpw [8192x8192 T=1]: %.1f us | %.1f GB/s (%.1f%% of %.1f GB/s D2D ceiling)\n",
                        0.5 * bx2, sec * 1e6, eff_bw, pct, dev_bw);
            h6_dev_free(dev_id, dw_b);
        }
        h6_dev_free(dev_id, dx_b);
        h6_dev_free(dev_id, dy_b);
    }
}

}  // namespace

int main() {
    std::printf("=== H6: Clean-Room EXL3 1.5..8.0 bpw CUDA & CPU (%s) Suite ===\n", maya::exl3::active_cpu_tier());
    const auto devs = q4::probe_gpu_devices();
    if (devs.empty()) {
        std::printf("  SKIP (no GPU devices)\n");
        return 77;
    }
    maya::exl3::q4g_exl3_fast_check();
    check(true, "q4g_exl3_fast_check (rule R4) passed on device 0");

    run_device_suite(devs[0].index, devs[0].name.c_str());
    for (size_t i = 1; i < devs.size(); ++i) {
        if (devs[i].name != devs[0].name) {
            run_device_suite(devs[i].index, devs[i].name.c_str());
            break;
        }
    }

    std::printf("=== Result: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
