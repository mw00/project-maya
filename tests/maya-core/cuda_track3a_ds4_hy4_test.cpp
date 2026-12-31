// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_track3a_ds4_hy4_test.cpp - Live GPU parity, graph-replay, and benchmark tests for
// Track 3A (v1.2.43 Hy4.1-Flash & DeepSeek-V4.1-Flash standalone kernels) across sm_86 & sm_120.

#include "gpu/q4g_v1243_ds4_hy4.h"
#include "q4_dev.h"
#include "q4_quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static uint32_t g_rng = 0x9e3779b9u;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float) (g_rng & 0xffffu) / 32768.0f - 1.0f) * 1.25f;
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

static int g_fail = 0;

static void check(bool ok, const char *msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg);
    } else {
        std::printf("  PASS  %s\n", msg);
    }
}

static void run_device_suite(int dev_id, const char *dev_name) {
    using namespace maya::v1243;
    std::printf("--- Testing device %d (%s) ---\n", dev_id, dev_name);

    // 1. Hy4 2-Stage Parallel row_top (V=152064, tie-break, NaN propagation, CUDA Graph replay)
    {
        hy4_row_top_reserve(dev_id);
        const int rows = 4;
        const int n    = 152064;
        const int i0   = 1000;
        std::vector<float> hx((size_t) rows * (size_t) n);
        for (auto &v : hx) v = frand();
        // Row 0: unique max at index 131071
        hx[0 * (size_t) n + 131071] = 42.5f;
        // Row 1: tie at indices 50000 and 120000 -> lowest index (50000) MUST win
        hx[1 * (size_t) n + 50000]  = 19.25f;
        hx[1 * (size_t) n + 120000] = 19.25f;
        // Row 2: contains NaN -> MUST return -1
        hx[2 * (size_t) n + 77777]  = std::numeric_limits<float>::quiet_NaN();
        // Row 3: all negative values, max at 0
        for (int j = 0; j < n; ++j) hx[3 * (size_t) n + j] = -10.0f - (float) (j & 255) * 0.01f;
        hx[3 * (size_t) n + 0] = -0.25f;

        float *  dx  = static_cast<float *>(v1243_dev_alloc(dev_id, hx.size() * sizeof(float)));
        int32_t *doi = static_cast<int32_t *>(v1243_dev_alloc(dev_id, rows * sizeof(int32_t)));
        float *  dov = static_cast<float *>(v1243_dev_alloc(dev_id, rows * sizeof(float)));
        v1243_h2d(dev_id, dx, hx.data(), hx.size() * sizeof(float));

        void *s = v1243_stream_create(dev_id);
        hy4_row_top_2stage(dev_id, s, dx, rows, n, (uint32_t) n, i0, doi, dov);
        v1243_stream_sync(dev_id, s);

        std::vector<int32_t> hoi(rows);
        std::vector<float>   hov(rows);
        v1243_d2h(dev_id, hoi.data(), doi, rows * sizeof(int32_t));
        v1243_d2h(dev_id, hov.data(), dov, rows * sizeof(float));
        const bool rt_ok = hoi[0] == i0 + 131071 && std::fabs(hov[0] - 42.5f) < 1e-5f &&
                           hoi[1] == i0 + 50000 && std::fabs(hov[1] - 19.25f) < 1e-5f &&
                           hoi[2] == -1 &&
                           hoi[3] == i0 + 0 && std::fabs(hov[3] - (-0.25f)) < 1e-5f;
        if (!rt_ok) {
            std::printf("    DIAG dev=%d hoi=[%d,%d,%d,%d] hov=[%g,%g,%g,%g]\n",
                        dev_id, hoi[0], hoi[1], hoi[2], hoi[3], hov[0], hov[1], hov[2], hov[3]);
        }
        check(rt_ok, "Hy4 2-stage row_top exact argmax, lowest-index tie-break, and NaN -> -1");

        // CUDA Graph capture & replay
        v1243_graph_begin(dev_id, s);
        hy4_row_top_2stage(dev_id, s, dx, rows, n, (uint32_t) n, i0, doi, dov);
        void *gexec = v1243_graph_end(dev_id, s);

        // Mutate input & replay graph
        hx[0 * (size_t) n + 99999] = 99.0f;
        v1243_h2d(dev_id, dx, hx.data(), hx.size() * sizeof(float));
        for (int it = 0; it < 20; ++it) v1243_graph_launch(dev_id, gexec, s);
        v1243_stream_sync(dev_id, s);
        v1243_d2h(dev_id, hoi.data(), doi, rows * sizeof(int32_t));
        check(hoi[0] == i0 + 99999 && hoi[1] == i0 + 50000 && hoi[2] == -1,
              "Hy4 2-stage row_top CUDA Graph capture & 20-step replay parity");

        if (std::getenv("MAYA_TEST_FAST") == nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 200; ++it) v1243_graph_launch(dev_id, gexec, s);
            v1243_stream_sync(dev_id, s);
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;
            std::printf("  BENCH Hy4 2-stage row_top (rows=%d, V=%d, Graph): %.1f us\n", rows, n, us);
        }

        v1243_graph_destroy(dev_id, gexec);
        v1243_stream_destroy(dev_id, s);
        v1243_dev_free(dev_id, dx);
        v1243_dev_free(dev_id, doi);
        v1243_dev_free(dev_id, dov);
    }

    // 2. Hy4/DS4 Compact Active-Expert light_lpr16 (Q8_0)
    {
        const int n_active = 4;
        const int n_out    = 512;
        const int n_in     = 512;  // 16 blocks -> (nsb & 31) == 16
        const int nb       = n_in / 32;
        const size_t rb    = (size_t) nb * 34u;
        const size_t wbytes = (size_t) n_out * rb;

        std::vector<std::vector<uint8_t>> hw(n_active, std::vector<uint8_t>(wbytes));
        std::vector<float> hx((size_t) n_active * (size_t) n_in);
        std::vector<float> hsc(n_active);
        for (int e = 0; e < n_active; ++e) {
            hsc[e] = 0.25f + 0.15f * (float) e;
            for (int r = 0; r < n_out; ++r) {
                uint8_t *row = hw[e].data() + (size_t) r * rb;
                for (int bi = 0; bi < nb; ++bi) {
                    uint8_t *b = row + (size_t) bi * 34u;
                    const uint16_t d = f32_to_f16(0.01f + 0.002f * (float) ((r + bi + e) & 7));
                    std::memcpy(b, &d, 2);
                    for (int k = 0; k < 32; ++k) {
                        g_rng = g_rng * 1664525u + 1013904223u;
                        b[2 + k] = (uint8_t) (int8_t) ((int) (g_rng >> 24) / 4 - 32);
                    }
                }
            }
        }
        for (auto &v : hx) v = frand();

        // CPU reference
        std::vector<float> href((size_t) n_active * (size_t) n_out, 0.0f);
        for (int e = 0; e < n_active; ++e) {
            for (int r = 0; r < n_out; ++r) {
                const uint8_t *row = hw[e].data() + (size_t) r * rb;
                const float *xrow  = hx.data() + (size_t) e * (size_t) n_in;
                double acc = 0.0;
                for (int bi = 0; bi < nb; ++bi) {
                    const uint8_t *b = row + (size_t) bi * 34u;
                    uint16_t dh = 0;
                    std::memcpy(&dh, b, 2);
                    const double d = (double) f16_to_f32(dh);
                    const int8_t *qs = reinterpret_cast<const int8_t *>(b + 2);
                    double s = 0.0;
                    for (int k = 0; k < 32; ++k) s += (double) qs[k] * (double) xrow[bi * 32 + k];
                    acc += d * s;
                }
                href[(size_t) e * (size_t) n_out + (size_t) r] = (float) (acc * (double) hsc[e]);
            }
        }

        std::vector<const uint8_t *> h_ptrs(n_active);
        std::vector<void *> dw(n_active);
        for (int e = 0; e < n_active; ++e) {
            dw[e] = v1243_dev_alloc(dev_id, wbytes);
            v1243_h2d(dev_id, dw[e], hw[e].data(), wbytes);
            h_ptrs[e] = static_cast<const uint8_t *>(dw[e]);
        }
        const uint8_t **d_ptrs = static_cast<const uint8_t **>(
            v1243_dev_alloc(dev_id, (size_t) n_active * sizeof(const uint8_t *)));
        v1243_h2d(dev_id, d_ptrs, h_ptrs.data(), (size_t) n_active * sizeof(const uint8_t *));
        float *dx  = static_cast<float *>(v1243_dev_alloc(dev_id, hx.size() * sizeof(float)));
        float *dy  = static_cast<float *>(v1243_dev_alloc(dev_id, href.size() * sizeof(float)));
        float *dsc = static_cast<float *>(v1243_dev_alloc(dev_id, hsc.size() * sizeof(float)));
        v1243_h2d(dev_id, dx, hx.data(), hx.size() * sizeof(float));
        v1243_h2d(dev_id, dsc, hsc.data(), hsc.size() * sizeof(float));

        hy4_light_lpr16_q8(dev_id, nullptr, d_ptrs, dx, dy, dsc, n_active, n_out, n_in);
        v1243_dev_sync(dev_id);

        std::vector<float> hy(href.size());
        v1243_d2h(dev_id, hy.data(), dy, hy.size() * sizeof(float));
        double max_err = 0.0;
        for (size_t i = 0; i < hy.size(); ++i) max_err = std::max(max_err, std::fabs((double) hy[i] - (double) href[i]));
        char msg[160];
        std::snprintf(msg, sizeof(msg), "Hy4/DS4 light_lpr16 Q8_0 bucketed GEMV parity (max_err=%.2e)", max_err);
        check(max_err < 1e-3, msg);

        for (void *p : dw) v1243_dev_free(dev_id, p);
        v1243_dev_free(dev_id, d_ptrs);
        v1243_dev_free(dev_id, dx);
        v1243_dev_free(dev_id, dy);
        v1243_dev_free(dev_id, dsc);
    }

    // 3. DS4 Grouped MXFP4 down-projection rows2 kernel (#2233, testing NE=2 and NE=4)
    {
        static const float kFp4[16] = {
            0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        for (int ne : {2, 4}) {
            const int n_groups = 3;
            const int n_embd   = 256;
            const int n_ff     = 256;
            const int nb       = n_ff / 32;
            const size_t rb    = (size_t) nb * 17u;
            const size_t wbytes = (size_t) n_embd * rb;
            const int n_slots  = n_groups * ne;

            std::vector<std::vector<uint8_t>> hw(n_slots, std::vector<uint8_t>(wbytes));
            std::vector<float> hx((size_t) n_slots * (size_t) n_ff);
            std::vector<float> hwts(n_slots);
            for (int s = 0; s < n_slots; ++s) {
                hwts[s] = 0.2f + 0.1f * (float) (s % ne);
                for (int r = 0; r < n_embd; ++r) {
                    uint8_t *row = hw[s].data() + (size_t) r * rb;
                    for (int bi = 0; bi < nb; ++bi) {
                        uint8_t *b = row + (size_t) bi * 17u;
                        b[0] = (uint8_t) (123 + ((s + r + bi) & 3));  // UE8M0 exponent
                        for (int k = 0; k < 16; ++k) {
                            g_rng = g_rng * 1664525u + 1013904223u;
                            b[1 + k] = (uint8_t) (g_rng >> 24);
                        }
                    }
                }
            }
            for (auto &v : hx) v = frand();

            // Exact CPU reference matching q4d<T_MXFP4>
            std::vector<float> href((size_t) n_groups * (size_t) n_embd, 0.0f);
            for (int g = 0; g < n_groups; ++g) {
                for (int r = 0; r < n_embd; ++r) {
                    double acc = 0.0;
                    for (int e = 0; e < ne; ++e) {
                        const int slot = g * ne + e;
                        const uint8_t *row = hw[slot].data() + (size_t) r * rb;
                        const float *xrow  = hx.data() + (size_t) slot * (size_t) n_ff;
                        double esum = 0.0;
                        for (int bi = 0; bi < nb; ++bi) {
                            const uint8_t *b = row + (size_t) bi * 17u;
                            const float sc = std::ldexp(1.0f, (int) b[0] - 127);
                            for (int k = 0; k < 16; ++k) {
                                const uint8_t byte = b[1 + k];
                                const float v_lo = kFp4[byte & 0x0fu] * sc;
                                const float v_hi = kFp4[(byte >> 4) & 0x0fu] * sc;
                                esum += (double) v_lo * (double) xrow[bi * 32 + k] +
                                        (double) v_hi * (double) xrow[bi * 32 + 16 + k];
                            }
                        }
                        acc += (double) hwts[slot] * esum;
                    }
                    href[(size_t) g * (size_t) n_embd + (size_t) r] = (float) acc;
                }
            }

            std::vector<const uint8_t *> h_ptrs(n_slots);
            std::vector<void *> dw(n_slots);
            for (int s = 0; s < n_slots; ++s) {
                dw[s] = v1243_dev_alloc(dev_id, wbytes);
                v1243_h2d(dev_id, dw[s], hw[s].data(), wbytes);
                h_ptrs[s] = static_cast<const uint8_t *>(dw[s]);
            }
            const uint8_t **d_ptrs = static_cast<const uint8_t **>(
                v1243_dev_alloc(dev_id, (size_t) n_slots * sizeof(const uint8_t *)));
            v1243_h2d(dev_id, d_ptrs, h_ptrs.data(), (size_t) n_slots * sizeof(const uint8_t *));
            float *dx   = static_cast<float *>(v1243_dev_alloc(dev_id, hx.size() * sizeof(float)));
            float *dwts = static_cast<float *>(v1243_dev_alloc(dev_id, hwts.size() * sizeof(float)));
            float *dy   = static_cast<float *>(v1243_dev_alloc(dev_id, href.size() * sizeof(float)));
            v1243_h2d(dev_id, dx, hx.data(), hx.size() * sizeof(float));
            v1243_h2d(dev_id, dwts, hwts.data(), hwts.size() * sizeof(float));

            ds4_mx_down_rows2(dev_id, nullptr, d_ptrs, dx, dwts, dy, n_groups, ne, n_embd, n_ff);
            v1243_dev_sync(dev_id);

            std::vector<float> hy(href.size());
            v1243_d2h(dev_id, hy.data(), dy, hy.size() * sizeof(float));
            double max_err = 0.0;
            for (size_t i = 0; i < hy.size(); ++i) max_err = std::max(max_err, std::fabs((double) hy[i] - (double) href[i]));
            char msg[160];
            std::snprintf(msg, sizeof(msg), "DS4 #2233 mx_down_rows2 NE=%d MXFP4 parity (max_err=%.2e)", ne, max_err);
            check(max_err < 1e-3, msg);

            for (void *p : dw) v1243_dev_free(dev_id, p);
            v1243_dev_free(dev_id, d_ptrs);
            v1243_dev_free(dev_id, dx);
            v1243_dev_free(dev_id, dwts);
            v1243_dev_free(dev_id, dy);
        }
    }

    // 4. DS4 #2237 Int8 sdot4 / dp4a DSA Indexer Scorer
    {
        const int n_heads  = 8;
        const int head_dim = 128;
        const int n_keys   = 2048;
        std::vector<int8_t> hq((size_t) n_heads * (size_t) head_dim);
        std::vector<int8_t> hk((size_t) n_keys * (size_t) head_dim);
        std::vector<float> hqs(n_heads), hhw(n_heads), hks(n_keys);
        for (auto &v : hq) { g_rng = g_rng * 1664525u + 1013904223u; v = (int8_t) ((int) (g_rng >> 24) - 128); }
        for (auto &v : hk) { g_rng = g_rng * 1664525u + 1013904223u; v = (int8_t) ((int) (g_rng >> 24) - 128); }
        for (int h = 0; h < n_heads; ++h) { hqs[h] = 0.01f + 0.002f * (float) h; hhw[h] = 0.5f + 0.1f * (float) h; }
        for (int k = 0; k < n_keys; ++k)  { hks[k] = 0.008f + 0.001f * (float) (k & 7); }

        std::vector<float> href(n_keys, 0.0f);
        for (int k = 0; k < n_keys; ++k) {
            float tot = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                int32_t dot = 0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += (int32_t) hq[(size_t) h * (size_t) head_dim + (size_t) d] *
                           (int32_t) hk[(size_t) k * (size_t) head_dim + (size_t) d];
                }
                const float val = (float) dot * (hqs[h] * hks[k]);
                if (val > 0.0f) tot = tot + hhw[h] * val;
            }
            href[k] = tot;
        }

        int8_t *dq  = static_cast<int8_t *>(v1243_dev_alloc(dev_id, hq.size()));
        int8_t *dk  = static_cast<int8_t *>(v1243_dev_alloc(dev_id, hk.size()));
        float * dqs = static_cast<float *>(v1243_dev_alloc(dev_id, hqs.size() * sizeof(float)));
        float * dhw = static_cast<float *>(v1243_dev_alloc(dev_id, hhw.size() * sizeof(float)));
        float * dks = static_cast<float *>(v1243_dev_alloc(dev_id, hks.size() * sizeof(float)));
        float * dsc = static_cast<float *>(v1243_dev_alloc(dev_id, (size_t) n_keys * sizeof(float)));
        v1243_h2d(dev_id, dq, hq.data(), hq.size());
        v1243_h2d(dev_id, dk, hk.data(), hk.size());
        v1243_h2d(dev_id, dqs, hqs.data(), hqs.size() * sizeof(float));
        v1243_h2d(dev_id, dhw, hhw.data(), hhw.size() * sizeof(float));
        v1243_h2d(dev_id, dks, hks.data(), hks.size() * sizeof(float));

        ds4_index_sdot4(dev_id, nullptr, dq, dqs, dhw, dk, dks, dsc, n_heads, head_dim, n_keys);
        v1243_dev_sync(dev_id);

        std::vector<float> hsc(n_keys);
        v1243_d2h(dev_id, hsc.data(), dsc, hsc.size() * sizeof(float));
        double max_err = 0.0;
        for (int k = 0; k < n_keys; ++k) max_err = std::max(max_err, std::fabs((double) hsc[k] - (double) href[k]));
        char msg[160];
        std::snprintf(msg, sizeof(msg), "DS4 #2237 int8 sdot4/dp4a DSA indexer scorer parity (max_err=%.2e)", max_err);
        check(max_err < 1e-5, msg);

        v1243_dev_free(dev_id, dq);
        v1243_dev_free(dev_id, dk);
        v1243_dev_free(dev_id, dqs);
        v1243_dev_free(dev_id, dhw);
        v1243_dev_free(dev_id, dks);
        v1243_dev_free(dev_id, dsc);
    }
}

}  // namespace

int main() {
    std::printf("=== Track 3A: v1.2.43 DS4 & Hy4 Standalone GPU Kernels Test ===\n");
    const auto devs = q4::probe_gpu_devices();
    if (devs.empty()) {
        std::printf("  SKIP (no GPU devices)\n");
        return 77;
    }
    maya::v1243::q4g_track3a_check();
    check(true, "q4g_track3a_check (rule R4) passed on device 0");

    // Test on first GPU (RTX 3090 sm_86) and first distinct-name GPU (RTX 5060 Ti sm_120) if present.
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
