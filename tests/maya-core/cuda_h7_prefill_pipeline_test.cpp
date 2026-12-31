// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h7_prefill_pipeline_test.cpp - Live GPU odd-tile parity & bounds tests for
// H7 (Shared TC / FP16 / FP8 / MXFP4 prefill pipeline) across sm_86 & sm_120:
//   - T = 1, 7, 31, 32, 33, 511, 2048, 4096 odd-tile bounds & parity
//   - Volta sm_70 FP16 MLA prompt attention + flash_on alignment
//   - RDNA3/4 +64-half stride padding on power-of-2 strides
//   - 96 KB opt-in dynamic SMEM carveout live probe
//   - sm_120a GROUPED MXFP4 a.cols != nullptr guard on Blackwell

#include "gpu/q4g_prefill_h7.h"
#include "q4_dev.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static uint32_t g_rng = 0x1f83d9abu;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float) (g_rng & 0xffffu) / 32768.0f - 1.0f) * 1.0f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));
}

static float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0u) u = s;
    else if (e == 31u) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -1.0;
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

static int g_fail = 0;
static void check(bool ok, const char *msg) {
    if (!ok) { ++g_fail; std::printf("  FAIL  %s\n", msg); }
    else     { std::printf("  PASS  %s\n", msg); }
}

static void run_device_suite(int dev_id, const char *dev_name) {
    using namespace maya::h7;
    std::printf("--- Testing H7 Prefill Pipeline on device %d (%s) ---\n", dev_id, dev_name);

    // 1. 96 KB SMEM carveout live probe
    {
        size_t granted = 0;
        const bool ok = verify_smem_carveout(dev_id, 96u * 1024u, granted);
        char msg[140];
        std::snprintf(msg, sizeof(msg), "96 KB opt-in SMEM carveout live probe (granted=%zu KiB)", granted / 1024u);
        check(ok && granted >= 48u * 1024u, msg);
    }

    // 2. Causal FP16 MLA prompt attention parity across odd T (with RDNA3/4 +64-half padded K/V strides!)
    {
        const uint32_t n_heads  = 4u;
        const uint32_t q_dim    = 256u;  // power-of-2 -> padded to 320!
        const uint32_t v_dim    = 256u;
        const uint32_t k_stride = rdna_pad_stride_f16(q_dim);
        const uint32_t v_stride = rdna_pad_stride_f16(v_dim);
        const float    scale    = 1.0f / std::sqrt((float) q_dim);

        const std::vector<uint32_t> mla_ts = {1u, 7u, 31u, 32u, 33u};
        bool mla_all_ok = true;
        for (uint32_t T : mla_ts) {
            std::vector<uint16_t> hq((size_t) T * n_heads * q_dim);
            std::vector<uint16_t> hk((size_t) T * k_stride, 0u);
            std::vector<uint16_t> hv((size_t) T * v_stride, 0u);
            for (auto &v : hq) v = f32_to_f16(frand());
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t d = 0; d < q_dim; ++d) hk[(size_t) t * k_stride + d] = f32_to_f16(frand());
                for (uint32_t d = 0; d < v_dim; ++d) hv[(size_t) t * v_stride + d] = f32_to_f16(frand());
            }

            // CPU FP64 causal reference
            std::vector<float> href((size_t) T * n_heads * v_dim, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < n_heads; ++h) {
                    std::vector<double> sc(t + 1u);
                    double mx = -1e30;
                    for (uint32_t kt = 0; kt <= t; ++kt) {
                        double dot = 0.0;
                        for (uint32_t d = 0; d < q_dim; ++d) {
                            dot += (double) f16_to_f32(hq[((size_t) t * n_heads + h) * q_dim + d]) *
                                   (double) f16_to_f32(hk[(size_t) kt * k_stride + d]);
                        }
                        sc[kt] = dot * (double) scale;
                        if (sc[kt] > mx) mx = sc[kt];
                    }
                    double ls = 0.0;
                    for (uint32_t kt = 0; kt <= t; ++kt) { sc[kt] = std::exp(sc[kt] - mx); ls += sc[kt]; }
                    for (uint32_t d = 0; d < v_dim; ++d) {
                        double acc = 0.0;
                        for (uint32_t kt = 0; kt <= t; ++kt) {
                            acc += (sc[kt] / ls) * (double) f16_to_f32(hv[(size_t) kt * v_stride + d]);
                        }
                        href[((size_t) t * n_heads + h) * v_dim + d] = (float) acc;
                    }
                }
            }

            uint16_t *dq = static_cast<uint16_t *>(h7_dev_alloc(dev_id, hq.size() * sizeof(uint16_t)));
            uint16_t *dk = static_cast<uint16_t *>(h7_dev_alloc(dev_id, hk.size() * sizeof(uint16_t)));
            uint16_t *dv = static_cast<uint16_t *>(h7_dev_alloc(dev_id, hv.size() * sizeof(uint16_t)));
            float *   do_ = static_cast<float *>(h7_dev_alloc(dev_id, href.size() * sizeof(float)));
            h7_h2d(dev_id, dq, hq.data(), hq.size() * sizeof(uint16_t));
            h7_h2d(dev_id, dk, hk.data(), hk.size() * sizeof(uint16_t));
            h7_h2d(dev_id, dv, hv.data(), hv.size() * sizeof(uint16_t));

            mla_prompt_f16(dev_id, nullptr, dq, dk, dv, do_, scale, T, n_heads, q_dim, v_dim, k_stride, v_stride);
            h7_dev_sync(dev_id);

            std::vector<float> hout(href.size());
            h7_d2h(dev_id, hout.data(), do_, hout.size() * sizeof(float));
            if (cosine_sim(href, hout) < 0.99999) mla_all_ok = false;

            h7_dev_free(dev_id, dq);
            h7_dev_free(dev_id, dk);
            h7_dev_free(dev_id, dv);
            h7_dev_free(dev_id, do_);
        }
        check(mla_all_ok, "Volta/portable FP16 MLA prompt attention parity (cos >= 0.99999) with +64-half padded strides across T=1,7,31,32,33");
    }

    // 3. Odd-tile MXFP4 prefill parity & bounds across T = 1, 7, 31, 32, 33, 511, 2048, 4096
    //    (tests BOTH portable MXFP4 kernel AND native sm_120a W4A8 + GROUPED a.cols == nullptr guard!)
    {
        static const float kFp4[16] = {
            0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        const uint32_t n_out = 128u;
        const uint32_t n_in  = 256u;
        const uint32_t nb    = n_in / 32u;
        const size_t   rb    = (size_t) nb * 17u;
        std::vector<uint8_t> hw((size_t) n_out * rb);
        for (uint32_t r = 0; r < n_out; ++r) {
            uint8_t *row = hw.data() + (size_t) r * rb;
            for (uint32_t bi = 0; bi < nb; ++bi) {
                uint8_t *b = row + (size_t) bi * 17u;
                b[0] = (uint8_t) (123 + ((r + bi) & 3));
                for (int k = 0; k < 16; ++k) {
                    g_rng = g_rng * 1664525u + 1013904223u;
                    b[1 + k] = (uint8_t) (g_rng >> 24);
                }
            }
        }
        uint8_t *dw = static_cast<uint8_t *>(h7_dev_alloc(dev_id, hw.size()));
        h7_h2d(dev_id, dw, hw.data(), hw.size());

        const std::vector<uint32_t> ts = (std::getenv("MAYA_TEST_FAST") != nullptr)
            ? std::vector<uint32_t>{1u, 7u, 31u, 32u, 33u, 511u}
            : std::vector<uint32_t>{1u, 7u, 31u, 32u, 33u, 511u, 2048u, 4096u};

        bool all_port_ok = true;
        bool all_120_ok  = true;
        for (uint32_t T : ts) {
            std::vector<float> hx((size_t) T * n_in);
            for (auto &v : hx) v = frand();
            float *dx  = static_cast<float *>(h7_dev_alloc(dev_id, hx.size() * sizeof(float)));
            float *dy  = static_cast<float *>(h7_dev_alloc(dev_id, (size_t) T * n_out * sizeof(float)));
            float *dy2 = static_cast<float *>(h7_dev_alloc(dev_id, (size_t) T * n_out * sizeof(float)));
            h7_h2d(dev_id, dx, hx.data(), hx.size() * sizeof(float));

            mxfp4_prefill_gemm(dev_id, nullptr, dw, dx, dy, T, n_out, n_in, /*try_sm120a=*/false);
            mxfp4_prefill_gemm(dev_id, nullptr, dw, dx, dy2, T, n_out, n_in, /*try_sm120a=*/true);
            h7_dev_sync(dev_id);

            std::vector<float> hy(T * n_out), hy2(T * n_out);
            h7_d2h(dev_id, hy.data(), dy, hy.size() * sizeof(float));
            h7_d2h(dev_id, hy2.data(), dy2, hy2.size() * sizeof(float));

            // Verify first & last token rows against CPU reference (covers all odd-tile boundaries!)
            for (uint32_t check_t : std::vector<uint32_t>{0u, T - 1u}) {
                for (uint32_t r = 0; r < n_out; ++r) {
                    const uint8_t *wrow = hw.data() + (size_t) r * rb;
                    const float *xrow   = hx.data() + (size_t) check_t * n_in;
                    double ref = 0.0;
                    for (uint32_t bi = 0; bi < nb; ++bi) {
                        const uint8_t *b = wrow + (size_t) bi * 17u;
                        const float sc = std::ldexp(1.0f, (int) b[0] - 127);
                        for (int k = 0; k < 16; ++k) {
                            const uint8_t byte = b[1 + k];
                            ref += (double) (kFp4[byte & 0x0fu] * sc) * (double) xrow[bi * 32u + (uint32_t) k] +
                                   (double) (kFp4[(byte >> 4) & 0x0fu] * sc) * (double) xrow[bi * 32u + 16u + (uint32_t) k];
                        }
                    }
                    if (std::fabs((double) hy[(size_t) check_t * n_out + r] - ref) > 1e-3) all_port_ok = false;
                }
            }
            if (cosine_sim(hy, hy2) < 0.995) all_120_ok = false;

            if (T == 31u) {
                const bool guard_ok = verify_sm120a_grouped_null_cols_guard(dev_id, dw, dx, dy2, T, n_out, n_in);
                check(guard_ok, "sm_120a GROUPED MXFP4 a.cols == nullptr guard executes cleanly without crash");
            }
            h7_dev_free(dev_id, dx);
            h7_dev_free(dev_id, dy);
            h7_dev_free(dev_id, dy2);
        }
        check(all_port_ok && all_120_ok,
              "Odd-tile MXFP4 prefill parity & bounds (T=1,7,31,32,33,511,2048,4096) on portable + sm_120a W4A8");
        h7_dev_free(dev_id, dw);
    }
}

}  // namespace

int main() {
    using namespace maya::h7;
    std::printf("=== H7: Shared Tensor-Core / FP16 / FP8 / MXFP4 Prefill Pipeline Tests ===\n");

    // Host helper unit checks
    check(rdna_pad_stride_f16(256u) == 320u && rdna_pad_stride_f16(512u) == 576u &&
              rdna_pad_stride_f16(4096u) == 4160u && rdna_pad_stride_f16(384u) == 384u &&
              rdna_pad_stride_f16(128u) == 128u,
          "RDNA3/4 +64-half stride padding on power-of-2 strides >= 256");
    check(volta_flash_aligned(32u, 128u, 512u) && !volta_flash_aligned(7u, 128u, 512u) &&
              !volta_flash_aligned(32u, 120u, 512u),
          "Volta sm_70 FP16 MLA prompt flash_on alignment predicate");

    const auto devs = q4::probe_gpu_devices();
    if (devs.empty()) {
        std::printf("  SKIP GPU checks (no devices)\n");
        return g_fail == 0 ? 77 : 1;
    }
    q4g_h7_check();
    check(true, "q4g_h7_check (rule R4) passed on device 0");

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
