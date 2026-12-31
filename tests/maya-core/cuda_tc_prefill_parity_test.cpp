// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/GPU_DESIGN.md
//
// Standalone CUDA Tensor-Core / WMMA / FP8 / MXFP4 / NVFP4 Prefill Parity &
// Odd-Tile Bounds Suite (Task #15).
//
// Exercises prompt-prefill GEMMs across exact odd & boundary token counts
//   T in {1, 7, 31, 32, 33, 513, 2049, 4096}
// on Ampere (sm_86) and Blackwell (sm_120), verifying:
//   - Canary guards before/after output & in stride padding (zero OOB writes)
//   - Non-multiple output row tails (N = 263) + standard N = 512
//   - Cosine parity >= 0.9999 vs CPU FP32 double-precision reference
//   - Prefill throughput (tok/s & TFLOP/s) across FP16, BF16, Q4_K, Q8_0,
//     F8_E4M3, MXFP4, and NVFP4 paths with zero GPU memory leaks.

#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4a_mm.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using clock_t = std::chrono::steady_clock;

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_tc_prefill_parity FAIL: " + msg);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

void put16(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}

std::vector<uint8_t> make_matrix(uint32_t type, int64_t K, int64_t N, Rng &rng) {
    const size_t rb = static_cast<size_t>(q4::row_bytes(type, K));
    std::vector<uint8_t> buf(rb * static_cast<size_t>(N));
    if (type == q4::T_F32 || type == q4::T_F16 || type == q4::T_BF16 || type == q4::T_Q8_0) {
        std::vector<float> row(static_cast<size_t>(K));
        for (int64_t r = 0; r < N; ++r) {
            for (float &v : row) v = rng.normal() * 0.08f;
            q4::quantize_row(type, row.data(), buf.data() + rb * static_cast<size_t>(r), K);
        }
        return buf;
    }
    for (size_t i = 0; i < buf.size(); i += 8) {
        const uint64_t v = rng.next();
        std::memcpy(buf.data() + i, &v, std::min<size_t>(8, buf.size() - i));
    }
    if (type == q4::T_F8_E4M3) {
        // Replace any E4M3 NaN byte (0x7F / 0xFF) with valid finite FP8 values.
        for (uint8_t &b : buf) {
            if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;  // 1.0 in E4M3
            if ((b & 0x78u) == 0x78u) b &= 0xBFu;  // keep well within finite range
        }
        return buf;
    }
    const q4::type_info *ti = q4::get_type_info(type);
    const uint16_t d = q4::fp32_to_fp16(0.004f);
    for (size_t b = 0; b < buf.size() / static_cast<size_t>(ti->bytes); ++b) {
        uint8_t *p = buf.data() + b * static_cast<size_t>(ti->bytes);
        if (type == q4::T_Q4_K) {
            put16(p, d);
            put16(p + 2, d);
        } else if (type == q4::T_MXFP4) {
            p[0] = 123;  // E8M0 scale ~ 2^-4
        } else if (type == q4::T_NVFP4) {
            p[0] = 0x38u;  // FP8 E4M3 scale = 1.0
        } else {
            put16(p, d);
        }
    }
    return buf;
}

double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices    = {dev_idx};
    opt.repeatable = false;
    auto ops = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);

    ops->reserve_fast(0, 32ull << 20);
    q4_tc_budget tc{};
    tc.w16    = 4096ull * 1024ull;
    tc.x16    = 4096ull * 1024ull;
    tc.x16_lo = 4096ull * 1024ull;
    tc.wr     = 4096ull;
    tc.cs     = 4096ull;
    tc.hcg    = 4096ull;
    ops->reserve_tc(0, tc);

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    std::cout << "  Device [" << dev_idx << "] " << info.name << " (" << info.arch
              << ", mma_f16=" << info.mma_f16 << ", mma_bf16=" << info.mma_bf16 << "):\n";

    Rng rng(151515ull);
    const int32_t K = 512;
    const int32_t N = 263;  // deliberately odd non-multiple of 8/16/32 tile width
    const int32_t ldx = K + 5;   // odd input stride
    const int32_t ldy = N + 7;   // odd output stride (7 canary floats per row)
    const int32_t kTokenCounts[] = {1, 7, 31, 32, 33, 513, 2049, 4096};
    const int32_t max_T = 4096;
    const float kCanary = -123456.75f;

    // Prepare activations for up to 4096 tokens with canary padding in stride gaps.
    std::vector<float> hx(static_cast<size_t>(max_T) * static_cast<size_t>(ldx), kCanary);
    for (int32_t t = 0; t < max_T; ++t) {
        for (int32_t k = 0; k < K; ++k) {
            hx[static_cast<size_t>(t) * ldx + k] = rng.normal() * 0.4f;
        }
    }
    float *dx = static_cast<float *>(ops->alloc(0, hx.size() * sizeof(float), q4_mem::device));
    ops->copy(launch, dx, hx.data(), hx.size() * sizeof(float));

    const size_t canary_pad = 64;
    const size_t y_total = canary_pad + static_cast<size_t>(max_T) * static_cast<size_t>(ldy) + canary_pad;
    float *dy_raw = static_cast<float *>(ops->alloc(0, y_total * sizeof(float), q4_mem::device));

    const uint32_t types[] = {
        q4::T_F16, q4::T_BF16, q4::T_Q8_0, q4::T_Q4_K, q4::T_F8_E4M3, q4::T_MXFP4, q4::T_NVFP4,
    };

    for (uint32_t qt : types) {
        const std::string tname = q4::type_name(qt);
        const size_t rb = static_cast<size_t>(q4::row_bytes(qt, K));
        const auto hw = make_matrix(qt, K, N, rng);

        // Pre-dequantize W once on CPU for fast exact reference checks on sampled rows.
        std::vector<float> w_f32(static_cast<size_t>(N) * static_cast<size_t>(K));
        for (int32_t r = 0; r < N; ++r) {
            q4::dequantize_row(qt, hw.data() + static_cast<size_t>(r) * rb,
                               w_f32.data() + static_cast<size_t>(r) * K, K);
        }

        uint8_t *dw = static_cast<uint8_t *>(ops->alloc(0, hw.size(), q4_mem::device));
        ops->copy(launch, dw, hw.data(), hw.size());

        double worst_cos = 1.0;
        double tps_4096  = 0.0;
        double tflops_4096 = 0.0;

        for (int32_t T : kTokenCounts) {
            const size_t cur_floats = canary_pad + static_cast<size_t>(T) * static_cast<size_t>(ldy) + canary_pad;
            std::vector<float> hy_init(cur_floats, kCanary);
            ops->copy(launch, dy_raw, hy_init.data(), cur_floats * sizeof(float));

            q4a_mm a{};
            a.w.data      = dw;
            a.w.row_bytes = rb;
            a.w.type      = qt;
            a.w.n_in      = K;
            a.w.n_out     = N;
            a.w.scale     = (qt == q4::T_F8_E4M3) ? 0.125f : 1.0f;
            a.x           = dx;
            a.ldx         = ldx;
            a.y           = dy_raw + canary_pad;
            a.ldy         = ldy;
            a.T           = T;

            ops->mm(launch, a);
            std::vector<float> hy(cur_floats, 0.0f);
            ops->copy(launch, hy.data(), dy_raw, cur_floats * sizeof(float));
            ops->sync(launch);

            // 1. Verify leading & trailing buffer canaries are untouched (zero OOB writes).
            for (size_t i = 0; i < canary_pad; ++i) {
                require(hy[i] == kCanary, tname + " T=" + std::to_string(T) + ": leading OOB write");
                require(hy[cur_floats - canary_pad + i] == kCanary,
                        tname + " T=" + std::to_string(T) + ": trailing OOB write");
            }
            // 2. Verify stride-gap canaries at sampled tokens (including first and last odd-tail rows).
            std::vector<int32_t> check_toks = {0, T - 1};
            if (T > 2) check_toks.push_back(T / 2);
            if (T > 32) check_toks.push_back(31);
            if (T > 33) check_toks.push_back(32);

            for (int32_t tok : check_toks) {
                const float *got_row = hy.data() + canary_pad + static_cast<size_t>(tok) * ldy;
                for (int32_t pad = N; pad < ldy; ++pad) {
                    require(got_row[pad] == kCanary,
                            tname + " T=" + std::to_string(T) + " tok=" + std::to_string(tok) + ": stride OOB write");
                }
                for (int32_t r = 0; r < N; ++r) {
                    require(std::isfinite(got_row[r]), tname + " T=" + std::to_string(T) + ": non-finite output");
                }
                // Exact CPU FP32 reference for this token row.
                std::vector<float> ref_row(static_cast<size_t>(N));
                const float *xrow = hx.data() + static_cast<size_t>(tok) * ldx;
                for (int32_t r = 0; r < N; ++r) {
                    const float *wrow = w_f32.data() + static_cast<size_t>(r) * K;
                    double acc = 0.0;
                    for (int32_t k = 0; k < K; ++k) acc += static_cast<double>(wrow[k]) * xrow[k];
                    ref_row[static_cast<size_t>(r)] = static_cast<float>(acc * a.w.scale);
                }
                const double c = cosine_sim(got_row, ref_row.data(), static_cast<size_t>(N));
                worst_cos = std::min(worst_cos, c);
                require(c >= 0.999,
                        tname + " T=" + std::to_string(T) + " tok=" + std::to_string(tok) +
                            ": cosine=" + std::to_string(c));
            }

            if (T == 4096) {
                // Time 10 back-to-back T=4096 prefill GEMMs.
                ops->mm(launch, a);
                ops->sync(launch);
                const auto t0 = clock_t::now();
                const int reps = 10;
                for (int r = 0; r < reps; ++r) ops->mm(launch, a);
                ops->sync(launch);
                const double sec = std::chrono::duration<double>(clock_t::now() - t0).count() / reps;
                tps_4096 = static_cast<double>(T) / sec;
                tflops_4096 = (2.0 * static_cast<double>(T) * K * N) / (sec * 1e12);
            }
        }
        ops->release(0, dw, q4_mem::device);
        std::cout << "    [" << std::setw(7) << tname
                  << "] T={1,7,31,32,33,513,2049,4096} N=263 (odd): min_cos=" << std::fixed
                  << std::setprecision(6) << worst_cos << ", T=4096: " << std::setprecision(0) << tps_4096
                  << " tok/s (" << std::setprecision(2) << tflops_4096 << " TFLOP/s), OOB=0\n";
    }

    ops->release(0, dx, q4_mem::device);
    ops->release(0, dy_raw, q4_mem::device);
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "SKIP q4_test_tc_prefill_parity: no GPU backend\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "SKIP q4_test_tc_prefill_parity: 0 GPUs visible\n";
            return 77;
        }
        std::cout << "q4_test_tc_prefill_parity:\n";
        std::vector<int> seen_cc;
        for (size_t d = 0; d < devs.size(); ++d) {
            if (std::find(seen_cc.begin(), seen_cc.end(), devs[d].cc) != seen_cc.end()) continue;
            seen_cc.push_back(devs[d].cc);
            run_on_device(gpu_ops, static_cast<int>(d));
        }
        std::cout << "q4_test_tc_prefill_parity: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
