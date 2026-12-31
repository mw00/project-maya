// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
//
// H29f: Hy4.1-Flash real-shape speed sprint parity & bandwidth ceiling test
// Verifies fast Q4_0 moe_gu_clamp (32 rows/blk, P=1 Q8_1 dp4a) and fast exact-FP32 Q8_0 head_mm
// (4 lanes/row k_b & 8 lanes/row v_b) against canonical mode=0 on RTX 3090 (sm_86) & RTX 5060 Ti (sm_120).

#include "gpu/q4a_hy4.h"
#include "gpu/q4a_moe.h"
#include "q4_dev.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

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

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h29f_hy4_speed FAIL: " + msg);
}

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int32_t  e = (int32_t) ((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x007fffffu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | ((m + 0x1000u) >> 13));
}

double cosine(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
}

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices = {dev_idx};
    auto ops = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    const q4_launch launch{0, q4_queue_compute};
    std::cout << "=== H29f Hy4 Speed Sprint on dev " << dev_idx << ": " << info.name << " ===\n";

    // 1. Hy4 real-shape Q4_0 MoE gate+up+clamp: top_k=16, n_in=1536, n_out=1024
    {
        constexpr int32_t T = 1, NE = 16, K = 16, NIN = 1536, NOUT = 1024;
        const size_t row_b = (size_t) (NIN / 32) * 18u;
        const size_t exp_b = (size_t) NOUT * row_b;
        const size_t tot_b = (size_t) NE * exp_b;

        std::vector<uint8_t> h_wg(tot_b), h_wu(tot_b);
        const uint16_t d16 = f32_to_f16(0.05f);
        for (size_t blk = 0; blk < tot_b / 18u; ++blk) {
            std::memcpy(&h_wg[blk * 18u], &d16, 2);
            std::memcpy(&h_wu[blk * 18u], &d16, 2);
            for (int k = 0; k < 16; ++k) {
                h_wg[blk * 18u + 2u + k] = (uint8_t) (((blk * 7 + k * 3) & 0xf) | ((((blk * 5 + k) & 0xf)) << 4));
                h_wu[blk * 18u + 2u + k] = (uint8_t) (((blk * 11 + k * 5) & 0xf) | ((((blk * 3 + k * 7) & 0xf)) << 4));
            }
        }
        std::vector<float> h_x(NIN);
        for (int i = 0; i < NIN; ++i) h_x[i] = std::sin((float) (i + 1) * 0.031f) * 0.6f;
        std::vector<int32_t> h_sel(K);
        for (int k = 0; k < K; ++k) h_sel[k] = k;

        uint8_t *d_wg = static_cast<uint8_t *>(ops->alloc(0, tot_b, q4_mem::device));
        uint8_t *d_wu = static_cast<uint8_t *>(ops->alloc(0, tot_b, q4_mem::device));
        float   *d_x  = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        int32_t *d_sel = static_cast<int32_t *>(ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device));
        float   *d_out = static_cast<float *>(ops->alloc(0, (size_t) K * NOUT * sizeof(float), q4_mem::device));
        ops->copy(launch, d_wg, h_wg.data(), tot_b);
        ops->copy(launch, d_wu, h_wu.data(), tot_b);
        ops->copy(launch, d_x, h_x.data(), h_x.size() * sizeof(float));
        ops->copy(launch, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));

        q4_wdesc wg{};
        wg.data = d_wg; wg.type = q4::T_Q4_0; wg.n_in = NIN; wg.n_out = NOUT;
        wg.row_bytes = row_b; wg.expert_stride = exp_b; wg.scale = 1.0f;
        q4_wdesc wu = wg; wu.data = d_wu;

        q4a_hy4 a{};
        a.op = q4_hy4_moe_gu_clamp; a.T = T; a.n_expert = NE; a.top_k = K;
        a.clamp_limit = 10.0f; a.x = d_x; a.sel_idx = d_sel; a.out = d_out;
        a.w_g = wg; a.w_u = wu;

        std::vector<float> y_ref((size_t) K * NOUT), y_fast((size_t) K * NOUT);
        a.mode = 0; ops->hy4_ext(launch, a);
        ops->copy(launch, y_ref.data(), d_out, y_ref.size() * sizeof(float));
        a.mode = 1; ops->hy4_ext(launch, a);
        ops->copy(launch, y_fast.data(), d_out, y_fast.size() * sizeof(float));
        ops->sync(launch);

        const double cos = cosine(y_ref, y_fast);
        require(cos >= 0.9995, "moe_gu_clamp Q4_0 fast cosine too low: " + std::to_string(cos));

        // Benchmark fast path over 30 iterations (5 warmup).
        const int iters = (std::getenv("MAYA_TEST_FAST") != nullptr) ? 4 : 30;
        for (int i = 0; i < 3; ++i) ops->hy4_ext(launch, a);
        ops->sync(launch);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) ops->hy4_ext(launch, a);
        ops->sync(launch);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        const double gbs = (2.0 * (double) K * (double) exp_b) / (us * 1e3);
        std::cout << std::fixed << std::setprecision(2)
                  << "  PASS moe_gu_clamp Q4_0 (16x1024x1536): " << us << " us, "
                  << gbs << " GB/s, cos=" << std::setprecision(6) << cos << "\n";

        ops->release(0, d_out, q4_mem::device);
        ops->release(0, d_sel, q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
        ops->release(0, d_wu, q4_mem::device);
        ops->release(0, d_wg, q4_mem::device);
    }

    // 2. Hy4 real-shape Q8_0 head_mm: k_b (H=64, n_in=192, n_out=512) & v_b (H=64, n_in=512, n_out=192)
    struct HeadCase { const char *name; int32_t H, NIN, NOUT; };
    const HeadCase cases[2] = {
        {"head_mm k_b Q8_0 (64x512x192)", 64, 192, 512},
        {"head_mm v_b Q8_0 (64x192x512)", 64, 512, 192},
    };
    for (const auto &hc : cases) {
        const size_t row_b = (size_t) (hc.NIN / 32) * 34u;
        const size_t hd_b  = (size_t) hc.NOUT * row_b;
        const size_t tot_b = (size_t) hc.H * hd_b;
        std::vector<uint8_t> h_w(tot_b);
        const uint16_t d16 = f32_to_f16(0.02f);
        for (size_t blk = 0; blk < tot_b / 34u; ++blk) {
            std::memcpy(&h_w[blk * 34u], &d16, 2);
            for (int k = 0; k < 32; ++k) h_w[blk * 34u + 2u + k] = (uint8_t) ((int8_t) (((blk * 13 + k * 7) % 127) - 63));
        }
        std::vector<float> h_x((size_t) hc.H * hc.NIN);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::cos((float) (i + 3) * 0.019f) * 0.5f;

        uint8_t *d_w = static_cast<uint8_t *>(ops->alloc(0, tot_b, q4_mem::device));
        float   *d_x = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        float   *d_y = static_cast<float *>(ops->alloc(0, (size_t) hc.H * hc.NOUT * sizeof(float), q4_mem::device));
        ops->copy(launch, d_w, h_w.data(), tot_b);
        ops->copy(launch, d_x, h_x.data(), h_x.size() * sizeof(float));

        q4_wdesc w{};
        w.data = d_w; w.type = q4::T_Q8_0; w.n_in = hc.NIN; w.n_out = hc.NOUT;
        w.row_bytes = row_b; w.expert_stride = hd_b; w.scale = 1.0f;

        q4a_hy4 a{};
        a.op = q4_hy4_head_mm; a.T = 1; a.H = hc.H; a.ldx_h = hc.NIN; a.ldy_h = hc.NOUT;
        a.w_g = w; a.x = d_x; a.out = d_y;

        std::vector<float> y_ref((size_t) hc.H * hc.NOUT), y_fast((size_t) hc.H * hc.NOUT);
        a.mode = 0; ops->hy4_ext(launch, a);
        ops->copy(launch, y_ref.data(), d_y, y_ref.size() * sizeof(float));
        a.mode = 1; ops->hy4_ext(launch, a);
        ops->copy(launch, y_fast.data(), d_y, y_fast.size() * sizeof(float));
        ops->sync(launch);

        double max_abs = 0.0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs((double) y_ref[i] - (double) y_fast[i]));
        }
        require(max_abs < 1e-4, std::string(hc.name) + " max_abs too high: " + std::to_string(max_abs));

        const int iters = (std::getenv("MAYA_TEST_FAST") != nullptr) ? 4 : 30;
        for (int i = 0; i < 3; ++i) ops->hy4_ext(launch, a);
        ops->sync(launch);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) ops->hy4_ext(launch, a);
        ops->sync(launch);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        const double gbs = (double) tot_b / (us * 1e3);
        std::cout << std::fixed << std::setprecision(2)
                  << "  PASS " << hc.name << ": " << us << " us, "
                  << gbs << " GB/s, max_abs=" << std::scientific << max_abs << "\n";

        ops->release(0, d_y, q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
        ops->release(0, d_w, q4_mem::device);
    }

    // 3. Hy4 real-shape Q4_0 moe_down: NE=16, K=16, n_ff=1024, n_embd=1536 (nsys Rank #4)
    {
        constexpr int32_t T = 1, NE = 16, K = 16, NFF = 1024, NEMB = 1536;
        const size_t row_b = (size_t) (NFF / 32) * 18u;
        const size_t exp_b = (size_t) NEMB * row_b;
        const size_t tot_b = (size_t) NE * exp_b;

        std::vector<uint8_t> h_wd(tot_b);
        const uint16_t d16 = f32_to_f16(0.03f);
        for (size_t blk = 0; blk < tot_b / 18u; ++blk) {
            std::memcpy(&h_wd[blk * 18u], &d16, 2);
            for (int k = 0; k < 16; ++k) h_wd[blk * 18u + 2u + k] = (uint8_t) (((blk * 9 + k * 7) & 0xf) | (((blk * 5 + k * 13) & 0xf) << 4));
        }
        std::vector<float> h_act((size_t) K * NFF);
        for (size_t i = 0; i < h_act.size(); ++i) h_act[i] = std::sin((float) (i + 5) * 0.023f) * 0.4f;
        std::vector<float> h_wts((size_t) K);
        std::vector<int32_t> h_sel((size_t) K);
        for (int j = 0; j < K; ++j) {
            h_sel[j] = j;
            h_wts[j] = 1.0f / (float) K;
        }

        uint8_t *d_wd  = static_cast<uint8_t *>(ops->alloc(0, tot_b, q4_mem::device));
        float   *d_act = static_cast<float *>(ops->alloc(0, h_act.size() * sizeof(float), q4_mem::device));
        float   *d_wts = static_cast<float *>(ops->alloc(0, h_wts.size() * sizeof(float), q4_mem::device));
        int32_t *d_sel = static_cast<int32_t *>(ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device));
        float   *d_out = static_cast<float *>(ops->alloc(0, (size_t) NEMB * sizeof(float), q4_mem::device));
        float   *d_sh  = static_cast<float *>(ops->alloc(0, (size_t) NEMB * sizeof(float), q4_mem::device));
        std::vector<float> h_zero((size_t) NEMB, 0.0f);
        ops->copy(launch, d_wd, h_wd.data(), tot_b);
        ops->copy(launch, d_act, h_act.data(), h_act.size() * sizeof(float));
        ops->copy(launch, d_wts, h_wts.data(), h_wts.size() * sizeof(float));
        ops->copy(launch, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
        ops->copy(launch, d_sh, h_zero.data(), h_zero.size() * sizeof(float));

        q4_wdesc wd{};
        wd.data = d_wd; wd.type = q4::T_Q4_0; wd.n_in = NFF; wd.n_out = NEMB;
        wd.row_bytes = row_b; wd.expert_stride = exp_b; wd.scale = 1.0f;

        q4_wdesc wgu = wd;
        wgu.n_in = NEMB; wgu.n_out = NFF; wgu.row_bytes = (size_t) (NEMB / 32) * 18u;
        q4a_moe m{};
        m.gate = wgu; m.up = wgu; m.down = wd; m.T = T; m.n_expert = NE; m.k0 = K; m.k_il = K; m.n_ff = NFF; m.n_embd = NEMB;
        m.cur = d_sh; m.ldx = NEMB;
        m.lane = d_sh; m.ldlane = NEMB; m.sh = d_sh; m.ldh = NEMB;
        m.sel = d_sel; m.lsel = K; m.wts = d_wts; m.lwt = K;
        m.act = d_act; m.lda = NFF; m.out = d_out; m.ldo = NEMB;

        ops->reserve_fast(0, 65536u);
        std::vector<float> y_ref((size_t) NEMB), y_fast((size_t) NEMB);
        q4_launch lref = launch;
        lref.mode.fast = false;
        ops->moe_down(lref, m);
        ops->copy(lref, y_ref.data(), d_out, y_ref.size() * sizeof(float));
        q4_launch lfast = launch;
        lfast.mode.fast = true;
        lfast.mode.fast_cls = 0xffffffffu;
        ops->moe_down(lfast, m);
        ops->copy(lfast, y_fast.data(), d_out, y_fast.size() * sizeof(float));
        ops->sync(lfast);

        const double cos = cosine(y_ref, y_fast);
        require(cos >= 0.9999, "moe_down Q4_0 fast cosine too low: " + std::to_string(cos));

        const int iters = (std::getenv("MAYA_TEST_FAST") != nullptr) ? 4 : 30;
        for (int i = 0; i < 3; ++i) ops->moe_down(lfast, m);
        ops->sync(lfast);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) ops->moe_down(lfast, m);
        ops->sync(lfast);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        const double gbs = (double) tot_b / (us * 1e3);
        std::cout << std::fixed << std::setprecision(2)
                  << "  PASS moe_down Q4_0 (16x1536x1024): " << us << " us, "
                  << gbs << " GB/s, cos=" << std::setprecision(6) << cos << "\n";

        ops->release(0, d_sh, q4_mem::device);
        ops->release(0, d_out, q4_mem::device);
        ops->release(0, d_sel, q4_mem::device);
        ops->release(0, d_wts, q4_mem::device);
        ops->release(0, d_act, q4_mem::device);
        ops->release(0, d_wd, q4_mem::device);
    }

    // 4. Hy4 real-shape Q8_0 dense projection (attn_output 8192 -> 3072, nsys Rank #1 T=1 decode)
    {
        constexpr int32_t NIN = 8192, NOUT = 3072;
        const size_t row_b = (size_t) (NIN / 32) * 34u;
        const size_t tot_b = (size_t) NOUT * row_b;
        std::vector<uint8_t> h_w(tot_b);
        const uint16_t d16 = f32_to_f16(0.015f);
        for (size_t blk = 0; blk < tot_b / 34u; ++blk) {
            std::memcpy(&h_w[blk * 34u], &d16, 2);
            for (int k = 0; k < 32; ++k) h_w[blk * 34u + 2u + k] = (uint8_t) ((int8_t) (((blk * 11 + k * 5) % 127) - 63));
        }
        std::vector<float> h_x((size_t) NIN);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin((float) (i + 1) * 0.013f) * 0.5f;

        uint8_t *d_w = static_cast<uint8_t *>(ops->alloc(0, tot_b, q4_mem::device));
        float   *d_x = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        float   *d_y = static_cast<float *>(ops->alloc(0, (size_t) NOUT * sizeof(float), q4_mem::device));
        ops->copy(launch, d_w, h_w.data(), tot_b);
        ops->copy(launch, d_x, h_x.data(), h_x.size() * sizeof(float));

        q4_wdesc w{};
        w.data = d_w; w.type = q4::T_Q8_0; w.n_in = NIN; w.n_out = NOUT;
        w.row_bytes = row_b; w.scale = 1.0f;

        q4a_mm mm{};
        mm.w = w; mm.x = d_x; mm.ldx = NIN; mm.y = d_y; mm.ldy = NOUT; mm.T = 1;

        ops->reserve_fast(0, 65536u);
        std::vector<float> y_ref((size_t) NOUT), y_fast((size_t) NOUT);
        q4_launch lref = launch; lref.mode.fast = false;
        ops->mm(lref, mm);
        ops->copy(lref, y_ref.data(), d_y, y_ref.size() * sizeof(float));
        q4_launch lfast = launch; lfast.mode.fast = true; lfast.mode.fast_cls = 0xffffffffu;
        ops->mm(lfast, mm);
        ops->copy(lfast, y_fast.data(), d_y, y_fast.size() * sizeof(float));
        ops->sync(lfast);

        const double cos = cosine(y_ref, y_fast);
        require(cos >= 0.9999, "dense Q8_0 gemvf_direct_q8_r2 cosine too low: " + std::to_string(cos));

        const int iters = (std::getenv("MAYA_TEST_FAST") != nullptr) ? 4 : 30;
        for (int i = 0; i < 3; ++i) ops->mm(lfast, mm);
        ops->sync(lfast);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) ops->mm(lfast, mm);
        ops->sync(lfast);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        const double gbs = (double) tot_b / (us * 1e3);
        std::cout << std::fixed << std::setprecision(2)
                  << "  PASS dense Q8_0 (3072x8192): " << us << " us, "
                  << gbs << " GB/s, cos=" << std::setprecision(6) << cos << "\n";

        ops->release(0, d_y, q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
        ops->release(0, d_w, q4_mem::device);
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) return 77;
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) return 77;
        const size_t n = std::min<size_t>(devs.size(), 2u);
        for (size_t i = 0; i < n; ++i) run_on_device(gpu_ops, (int) i);
        std::cout << "=== H29f Hy4 Speed Sprint: ALL PASS ===\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
