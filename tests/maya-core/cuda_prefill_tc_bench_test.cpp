// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_prefill_tc_bench_test.cpp - Parity & benchmark suite for Phase A.3 Cold Prefill & sm_120a TC:
//   1. Dense T_MXFP4 GEMM (T=512, n_in=2048, n_out=4096): sm_120a W4A8 vs canonical (cos >= 0.999)
//   2. Grouped MoE T_MXFP4 GEMM (T=512, k=4, NE=16, n_in=2048, n_out=2048): sm_120a W4A8 vs canonical
//   3. Dense T_BF16 GEMM (T=512, kernels2=0 GGUF default): direct BF16 TC vs canonical (cos >= 0.9999)
//   4. Non-multiple edge shapes (T=67, n_out=131, n_in=256) for strict compute-sanitizer memcheck.

#include "gpu/q4a_mm.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

static uint32_t g_rng = 0x12345678u;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float)(g_rng & 0xffffu) / 32768.0f - 1.0f) * 0.5f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static void fill_mxfp4(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = (size_t)cols / 32u;
    const size_t rb = nb * 17u;
    buf.resize((size_t)rows * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + (size_t)r * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 17u;
            // UE8M0 exponent around 121..126 (scale ~ 2^-6 .. 2^-1).
            b[0] = (uint8_t)(121u + (((r * 3 + (int)bi) & 5)));
            for (int k = 0; k < 16; ++k) {
                g_rng = g_rng * 1664525u + 1013904223u;
                b[1 + k] = (uint8_t)(g_rng >> 24);
            }
        }
    }
}

static void fill_bf16(std::vector<uint8_t> &buf, int rows, int cols) {
    buf.resize((size_t)rows * (size_t)cols * 2u);
    uint16_t *p = reinterpret_cast<uint16_t *>(buf.data());
    for (size_t i = 0; i < (size_t)rows * (size_t)cols; ++i) {
        p[i] = f32_to_bf16(frand());
    }
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b, double &max_abs_out) {
    double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            max_abs_out = 1e9;
            return -1.0;
        }
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
        ma = std::max(ma, std::fabs((double)a[i] - (double)b[i]));
    }
    max_abs_out = ma;
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

template <class Fn>
static double bench_us(q4_dev_ops &ops, const q4_launch &l, int warmup, int iters, Fn &&fn) {
    for (int i = 0; i < warmup; ++i) fn();
    ops.sync(l);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    ops.sync(l);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)iters;
}

struct DevMem {
    q4_dev_ops *ops = nullptr;
    q4_launch l{};
    void *ptr = nullptr;
    size_t bytes = 0;
    DevMem() = default;
    DevMem(q4_dev_ops &o, const q4_launch &launch, size_t n) : ops(&o), l(launch), bytes(n) {
        if (n > 0) ptr = ops->alloc(l.dev, n, q4_mem::device);
    }
    ~DevMem() {
        if (ptr && ops) ops->release(l.dev, ptr, q4_mem::device);
    }
    DevMem(const DevMem &) = delete;
    DevMem &operator=(const DevMem &) = delete;
    void upload(const void *src, size_t n) { ops->copy(l, ptr, src, n); }
    void download(void *dst, size_t n) { ops->copy(l, dst, ptr, n); }
};

static int g_fail = 0;

static void report(const char *name, const std::vector<float> &got, const std::vector<float> &ref,
                   double min_cos, double us, double flops) {
    double ma = 0.0;
    double cs = cosine_sim(got, ref, ma);
    bool ok = (cs >= min_cos);
    if (!ok) ++g_fail;
    double tflops = (flops * 1e-12) / (us * 1e-6);
    std::printf("  %-38s  %7.1f us  %6.2f TF/s  cos=%.6f max_abs=%.2e  [%s]\n",
                name, us, tflops, cs, ma, ok ? "PASS" : "FAIL");
}

}  // namespace

int main(int argc, char **argv) {
    int dev_idx = 0;
    int iters = 25;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) dev_idx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
    }
    q4::gpu_backend_options opt{};
    opt.devices = {dev_idx};
    std::unique_ptr<q4_dev_ops> ops;
    try {
        ops = q4::make_gpu_dev_ops(opt);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "SKIP: GPU ops unavailable on dev %d: %s\n", dev_idx, e.what());
        return 77;
    }
    q4_dev_info info = ops->info(0);
    q4_launch fast_l{};
    fast_l.dev = 0;
    fast_l.queue = q4_queue_compute;
    fast_l.mode.fast = 1;
    fast_l.mode.any_fast = 1;
    fast_l.mode.prompt_fast = 1;
    fast_l.mode.kernels2 = 0;  // GGUF auto default!
    fast_l.mode.fast_cls = q4fast_attn;

    q4_launch canon_l{};
    canon_l.dev = 0;
    canon_l.queue = q4_queue_compute;

    std::printf("=== Phase A.3 Prefill TC Bench & Parity on dev %d: %s (%s, cc=%d) ===\n",
                dev_idx, info.name.c_str(), info.arch.c_str(), info.cc);

    // -------------------------------------------------------------------------
    // 1. Dense T_MXFP4 GEMM (T=512, n_in=2048, n_out=4096) + scale_silu_lo
    // -------------------------------------------------------------------------
    {
        const int T = 512, K = 2048, N = 4096;
        std::vector<uint8_t> hw;
        fill_mxfp4(hw, N, K);
        std::vector<float> hx((size_t)T * K);
        for (auto &v : hx) v = frand();
        DevMem dw(*ops, fast_l, hw.size()), dx(*ops, fast_l, hx.size() * 4);
        DevMem dy_f(*ops, fast_l, (size_t)T * N * 4), dy_r(*ops, fast_l, (size_t)T * N * 4);
        dw.upload(hw.data(), hw.size());
        dx.upload(hx.data(), hx.size() * 4);

        q4a_mm m{};
        m.w.data = (const uint8_t *)dw.ptr;
        m.w.type = q4::T_MXFP4;
        m.w.n_in = K; m.w.n_out = N;
        m.w.row_bytes = (uint64_t)(K / 32) * 17u;
        m.x = (const float *)dx.ptr; m.ldx = K;
        m.T = T; m.ldy = N; m.epi = q4_epi_none; m.alpha = 1.0f;

        m.y = (float *)dy_r.ptr;
        ops->mm(canon_l, m);
        m.y = (float *)dy_f.ptr;
        ops->mm(fast_l, m);
        ops->sync(fast_l);

        std::vector<float> gf((size_t)T * N), gr((size_t)T * N);
        dy_f.download(gf.data(), gf.size() * 4);
        dy_r.download(gr.data(), gr.size() * 4);
        double us = bench_us(*ops, fast_l, 5, iters, [&]() { ops->mm(fast_l, m); });
        report("dense T_MXFP4 T=512 4096x2048", gf, gr, 0.999, us, 2.0 * T * K * N);

        // Edge shape: non-multiple of 128/64 for memcheck OOB coverage
        const int Te = 67, Ke = 256, Ne = 131;
        std::vector<uint8_t> hwe;
        fill_mxfp4(hwe, Ne, Ke);
        std::vector<float> hxe((size_t)Te * Ke);
        for (auto &v : hxe) v = frand();
        DevMem dwe(*ops, fast_l, hwe.size()), dxe(*ops, fast_l, hxe.size() * 4);
        DevMem dyef(*ops, fast_l, (size_t)Te * Ne * 4), dyer(*ops, fast_l, (size_t)Te * Ne * 4);
        dwe.upload(hwe.data(), hwe.size());
        dxe.upload(hxe.data(), hxe.size() * 4);

        q4a_mm me{};
        me.w.data = (const uint8_t *)dwe.ptr; me.w.type = q4::T_MXFP4;
        me.w.n_in = Ke; me.w.n_out = Ne; me.w.row_bytes = (uint64_t)(Ke / 32) * 17u;
        me.x = (const float *)dxe.ptr; me.ldx = Ke; me.T = Te; me.ldy = Ne;
        me.epi = q4_epi_scale; me.alpha = 0.5f;
        me.y = (float *)dyer.ptr; ops->mm(canon_l, me);
        me.y = (float *)dyef.ptr; ops->mm(fast_l, me);
        ops->sync(fast_l);
        std::vector<float> gef((size_t)Te * Ne), ger((size_t)Te * Ne);
        dyef.download(gef.data(), gef.size() * 4);
        dyer.download(ger.data(), ger.size() * 4);
        double use = bench_us(*ops, fast_l, 2, std::min(iters, 10), [&]() { ops->mm(fast_l, me); });
        report("dense T_MXFP4 edge 131x256 T=67", gef, ger, 0.999, use, 2.0 * Te * Ke * Ne);
    }

    // -------------------------------------------------------------------------
    // 2. Grouped MoE T_MXFP4 GEMM (T=512 slots, NE=16, n_in=2048, n_out=2048)
    // -------------------------------------------------------------------------
    {
        const int Tslots = 512, NE = 16, K = 2048, N = 2048;
        const uint64_t rb = (uint64_t)(K / 32) * 17u;
        const uint64_t eb = (uint64_t)N * rb;
        std::vector<uint8_t> hw;
        fill_mxfp4(hw, NE * N, K);
        std::vector<float> hx((size_t)Tslots * K), hcs(Tslots);
        for (auto &v : hx) v = frand();
        for (int i = 0; i < Tslots; ++i) hcs[i] = 0.25f + 0.05f * (float)(i & 7);

        // Assign 32 slots per expert -> 16 tiles of 32 cols each
        std::vector<int32_t> hcols(Tslots), htiles;
        for (int e = 0; e < NE; ++e) {
            int start = e * 32;
            for (int c = 0; c < 32; ++c) hcols[start + c] = (c * NE + e);
            htiles.push_back(e);
            htiles.push_back(start);
            htiles.push_back(32);
        }
        DevMem dw(*ops, fast_l, hw.size()), dx(*ops, fast_l, hx.size() * 4), dcs(*ops, fast_l, hcs.size() * 4);
        DevMem dcols(*ops, fast_l, hcols.size() * 4), dtiles(*ops, fast_l, htiles.size() * 4);
        DevMem dy_f(*ops, fast_l, (size_t)Tslots * N * 4), dy_r(*ops, fast_l, (size_t)Tslots * N * 4);
        dw.upload(hw.data(), hw.size());
        dx.upload(hx.data(), hx.size() * 4);
        dcs.upload(hcs.data(), hcs.size() * 4);
        dcols.upload(hcols.data(), hcols.size() * 4);
        dtiles.upload(htiles.data(), htiles.size() * 4);

        q4a_mm mg{};
        mg.w.data = (const uint8_t *)dw.ptr; mg.w.type = q4::T_MXFP4;
        mg.w.n_in = K; mg.w.n_out = N; mg.w.row_bytes = rb; mg.w.expert_stride = eb;
        mg.x = (const float *)dx.ptr; mg.ldx = K; mg.ldy = N; mg.T = Tslots;
        mg.epi = q4_epi_col; mg.col_scale = (const float *)dcs.ptr;
        mg.cols = (const int32_t *)dcols.ptr;
        mg.tiles = (const int32_t *)dtiles.ptr;
        mg.n_tiles = NE;
        mg.max_experts = NE;

        mg.y = (float *)dy_r.ptr;
        ops->mm(canon_l, mg);
        mg.y = (float *)dy_f.ptr;
        ops->mm(fast_l, mg);
        ops->sync(fast_l);

        std::vector<float> gf((size_t)Tslots * N), gr((size_t)Tslots * N);
        dy_f.download(gf.data(), gf.size() * 4);
        dy_r.download(gr.data(), gr.size() * 4);
        double us = bench_us(*ops, fast_l, 5, iters, [&]() { ops->mm(fast_l, mg); });
        report("grouped MoE T_MXFP4 512x2048x2048", gf, gr, 0.999, us, 2.0 * Tslots * K * N);
    }

    // -------------------------------------------------------------------------
    // 3. Dense T_BF16 GEMM (kernels2=0 GGUF default!)
    // -------------------------------------------------------------------------
    {
        const int T = 512, K = 2048, N = 4096;
        std::vector<uint8_t> hw;
        fill_bf16(hw, N, K);
        std::vector<float> hx((size_t)T * K);
        for (auto &v : hx) v = frand();
        DevMem dw(*ops, fast_l, hw.size()), dx(*ops, fast_l, hx.size() * 4);
        DevMem dy_f(*ops, fast_l, (size_t)T * N * 4), dy_r(*ops, fast_l, (size_t)T * N * 4);
        dw.upload(hw.data(), hw.size());
        dx.upload(hx.data(), hx.size() * 4);

        q4a_mm mb{};
        mb.w.data = (const uint8_t *)dw.ptr; mb.w.type = q4::T_BF16;
        mb.w.n_in = K; mb.w.n_out = N; mb.w.row_bytes = (uint64_t)K * 2u;
        mb.x = (const float *)dx.ptr; mb.ldx = K; mb.ldy = N; mb.T = T;
        mb.epi = q4_epi_none; mb.alpha = 1.0f;

        mb.y = (float *)dy_r.ptr;
        ops->mm(canon_l, mb);
        mb.y = (float *)dy_f.ptr;
        ops->mm(fast_l, mb);
        ops->sync(fast_l);

        std::vector<float> gf((size_t)T * N), gr((size_t)T * N);
        dy_f.download(gf.data(), gf.size() * 4);
        dy_r.download(gr.data(), gr.size() * 4);
        double us = bench_us(*ops, fast_l, 5, iters, [&]() { ops->mm(fast_l, mb); });
        report("dense T_BF16 (k2=0) T=512 4096x2048", gf, gr, 0.9999, us, 2.0 * T * K * N);

        // 3b. Unaligned BF16 w.data (+2 bytes): must fall back safely (never null-deref tb.w16 on sm_70)
        {
            const int Tu = 64, Ku = 128, Nu = 128;
            std::vector<uint8_t> hwu;
            fill_bf16(hwu, Nu, Ku);
            std::vector<uint8_t> hwu_pad(hwu.size() + 16u, 0u);
            std::memcpy(hwu_pad.data() + 2u, hwu.data(), hwu.size());
            std::vector<float> hxu((size_t)Tu * Ku);
            for (auto &v : hxu) v = frand();
            DevMem dwu(*ops, fast_l, hwu_pad.size()), dxu(*ops, fast_l, hxu.size() * 4);
            DevMem dyuf(*ops, fast_l, (size_t)Tu * Nu * 4), dyur(*ops, fast_l, (size_t)Tu * Nu * 4);
            dwu.upload(hwu_pad.data(), hwu_pad.size());
            dxu.upload(hxu.data(), hxu.size() * 4);

            q4a_mm mu{};
            mu.w.data = reinterpret_cast<const uint8_t *>(dwu.ptr) + 2u;
            mu.w.type = q4::T_BF16;
            mu.w.n_in = Ku; mu.w.n_out = Nu; mu.w.row_bytes = (uint64_t)Ku * 2u;
            mu.x = (const float *)dxu.ptr; mu.ldx = Ku; mu.ldy = Nu; mu.T = Tu;
            mu.epi = q4_epi_none; mu.alpha = 1.0f;

            mu.y = (float *)dyur.ptr;
            ops->mm(canon_l, mu);
            mu.y = (float *)dyuf.ptr;
            ops->mm(fast_l, mu);
            ops->sync(fast_l);

            std::vector<float> guf((size_t)Tu * Nu), gur((size_t)Tu * Nu);
            dyuf.download(guf.data(), guf.size() * 4);
            dyur.download(gur.data(), gur.size() * 4);
            double usu = bench_us(*ops, fast_l, 1, std::min(iters, 5), [&]() { ops->mm(fast_l, mu); });
            report("dense T_BF16 unaligned+2 T=64 128x128", guf, gur, 0.9999, usu, 2.0 * Tu * Ku * Nu);
        }
    }

    std::printf("=== Summary: %s (fail=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
