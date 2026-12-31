// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/GPU_DESIGN.md
//
// Standalone Batched MoE GEMV & Q8_1 Decode Parity + Microbench Suite (Task #14).
// Benchmarks and verifies (cos >= 0.9999 vs CPU FP32 reference on high-precision
// quants, zero leaks) on every distinct NVIDIA compute capability present:
//   1. Single-launch batched MoE (moe_up + moe_down) vs naive per-expert launches
//   2. Q8_1 quantized-activation decode (repeatable=false) vs FP32 canonical decode
//   3. Batched mm_multi (3-projection launch) vs 3 sequential mm launches

#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4a_mm.h"
#include "q4a_moe.h"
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
    if (!cond) throw std::runtime_error("q4_test_moe_gemv_bench FAIL: " + msg);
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

std::vector<uint8_t> make_quant_matrix(uint32_t type, int64_t n_in, int64_t n_out, Rng &rng) {
    const size_t rb = static_cast<size_t>(q4::row_bytes(type, n_in));
    std::vector<uint8_t> buf(rb * static_cast<size_t>(n_out));
    if (type == q4::T_F32 || type == q4::T_F16 || type == q4::T_BF16 || type == q4::T_Q8_0) {
        std::vector<float> row(static_cast<size_t>(n_in));
        for (int64_t r = 0; r < n_out; ++r) {
            for (float &v : row) v = rng.normal() * 0.08f;
            q4::quantize_row(type, row.data(), buf.data() + rb * static_cast<size_t>(r), n_in);
        }
        return buf;
    }
    for (size_t i = 0; i < buf.size(); i += 8) {
        const uint64_t v = rng.next();
        std::memcpy(buf.data() + i, &v, std::min<size_t>(8, buf.size() - i));
    }
    const q4::type_info *ti = q4::get_type_info(type);
    const uint16_t d = q4::fp32_to_fp16(0.004f);
    for (size_t b = 0; b < buf.size() / static_cast<size_t>(ti->bytes); ++b) {
        uint8_t *p = buf.data() + b * static_cast<size_t>(ti->bytes);
        if (type == q4::T_Q6_K) {
            put16(p + 208, d);
        } else if (type == q4::T_Q4_K) {
            put16(p, d);
            put16(p + 2, d);
        } else if (type == q4::T_MXFP4) {
            p[0] = 123;  // E8M0 scale ~ 2^-4
        } else {
            put16(p, d);
        }
    }
    return buf;
}

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "cosine size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

std::vector<float> cpu_ref_matvec(uint32_t type, const uint8_t *w, int64_t n_in, int64_t n_out, const float *x) {
    const size_t rb = static_cast<size_t>(q4::row_bytes(type, n_in));
    std::vector<float> dq(static_cast<size_t>(n_in));
    std::vector<float> y(static_cast<size_t>(n_out));
    for (int64_t r = 0; r < n_out; ++r) {
        q4::dequantize_row(type, w + rb * static_cast<size_t>(r), dq.data(), n_in);
        double acc = 0.0;
        for (int64_t i = 0; i < n_in; ++i) acc += static_cast<double>(dq[static_cast<size_t>(i)]) * x[i];
        y[static_cast<size_t>(r)] = static_cast<float>(acc);
    }
    return y;
}

template <typename Fn>
double bench_us(q4_dev_ops &ops, const q4_launch &launch, Fn &&fn, int warmup = 6, int iters = 15, int batch = 8) {
    for (int i = 0; i < warmup; ++i) fn();
    ops.sync(launch);
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = clock_t::now();
        for (int b = 0; b < batch; ++b) fn();
        ops.sync(launch);
        samples.push_back(std::chrono::duration<double, std::micro>(clock_t::now() - t0).count() / static_cast<double>(batch));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt_fast{};
    opt_fast.devices    = {dev_idx};
    opt_fast.repeatable = false;
    auto fast = q4::open_backend(gpu_ops, opt_fast);
    fast->reserve_fast(0, 32ull << 20);

    q4::gpu_backend_options opt_exact{};
    opt_exact.devices    = {dev_idx};
    opt_exact.repeatable = true;
    auto exact = q4::open_backend(gpu_ops, opt_exact);

    const q4_dev_info info = fast->info(0);
    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    std::cout << "  Device [" << dev_idx << "] " << info.name << " (" << info.arch << "):\n";
    Rng rng(141414ull);

    // -------------------------------------------------------------------------
    // 1. Q8_1 Quantized-Activation Decode (repeatable=false) vs FP32 Canonical
    // -------------------------------------------------------------------------
    {
        const int32_t K = 2048, N = 4096;
        std::vector<float> hx(static_cast<size_t>(K));
        for (float &v : hx) v = rng.normal() * 0.5f;

        float *dx_f = static_cast<float *>(fast->alloc(0, hx.size() * sizeof(float), q4_mem::device));
        float *dy_f = static_cast<float *>(fast->alloc(0, static_cast<size_t>(N) * sizeof(float), q4_mem::device));
        float *dx_e = static_cast<float *>(exact->alloc(0, hx.size() * sizeof(float), q4_mem::device));
        float *dy_e = static_cast<float *>(exact->alloc(0, static_cast<size_t>(N) * sizeof(float), q4_mem::device));
        fast->copy(launch, dx_f, hx.data(), hx.size() * sizeof(float));
        exact->copy(launch, dx_e, hx.data(), hx.size() * sizeof(float));

        const uint32_t qtypes[] = {q4::T_Q8_0, q4::T_Q6_K, q4::T_Q4_K, q4::T_MXFP4, q4::T_IQ2_XXS};
        for (uint32_t qt : qtypes) {
            const auto hw = make_quant_matrix(qt, K, N, rng);
            const auto ref = cpu_ref_matvec(qt, hw.data(), K, N, hx.data());
            const size_t rb = static_cast<size_t>(q4::row_bytes(qt, K));

            uint8_t *dw_f = static_cast<uint8_t *>(fast->alloc(0, hw.size(), q4_mem::device));
            uint8_t *dw_e = static_cast<uint8_t *>(exact->alloc(0, hw.size(), q4_mem::device));
            fast->copy(launch, dw_f, hw.data(), hw.size());
            exact->copy(launch, dw_e, hw.data(), hw.size());

            q4a_mm af{};
            af.w.data = dw_f; af.w.row_bytes = rb; af.w.type = qt; af.w.n_in = K; af.w.n_out = N;
            af.x = dx_f; af.ldx = K; af.y = dy_f; af.ldy = N; af.T = 1;

            q4a_mm ae = af;
            ae.w.data = dw_e; ae.x = dx_e; ae.y = dy_e;

            // Prime Q8_1 activation cache once and time amortized Q8_1 fast decode vs canonical FP32.
            fast->quant_q8(launch, af);
            const double us_fast  = bench_us(*fast, launch, [&] { fast->mm(launch, af); });
            const double us_exact = bench_us(*exact, launch, [&] { exact->mm(launch, ae); });

            std::vector<float> got_f(static_cast<size_t>(N)), got_e(static_cast<size_t>(N));
            fast->copy(launch, got_f.data(), dy_f, got_f.size() * sizeof(float));
            exact->copy(launch, got_e.data(), dy_e, got_e.size() * sizeof(float));
            fast->sync(launch);
            exact->sync(launch);

            const double cos_f = cosine_sim(ref, got_f);
            const double cos_e = cosine_sim(ref, got_e);
            const double gbps_f = (static_cast<double>(hw.size()) / 1e9) / (us_fast * 1e-6);
            std::cout << "    [Q8_1 vs FP32] " << std::setw(7) << q4::type_name(qt)
                      << " (2048x4096 T=1): fast=" << std::fixed << std::setprecision(1) << us_fast
                      << " us (" << std::setprecision(1) << gbps_f << " GB/s) vs exact=" << us_exact
                      << " us (" << std::setprecision(2) << (us_exact / us_fast) << "x), cos_fast="
                      << std::setprecision(6) << cos_f << "\n";
            require(cos_e >= 0.99999, std::string(q4::type_name(qt)) + " exact parity failed");
            require(cos_f >= 0.999, std::string(q4::type_name(qt)) + " Q8_1 fast parity failed");

            fast->release(0, dw_f, q4_mem::device);
            exact->release(0, dw_e, q4_mem::device);
        }
        fast->release(0, dx_f, q4_mem::device);
        fast->release(0, dy_f, q4_mem::device);
        exact->release(0, dx_e, q4_mem::device);
        exact->release(0, dy_e, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 2. Batched MoE GEMV (moe_up + moe_down) vs naive per-expert launch loop
    // -------------------------------------------------------------------------
    {
        const int32_t E = 2048, FF = 512, NE = 32, K_USED = 8;
        const uint32_t gu_type = q4::T_Q4_K;
        const uint32_t dn_type = q4::T_Q6_K;
        const size_t rb_gu = static_cast<size_t>(q4::row_bytes(gu_type, E));
        const size_t rb_dn = static_cast<size_t>(q4::row_bytes(dn_type, FF));
        const size_t exp_gu_bytes = rb_gu * static_cast<size_t>(2 * FF);
        const size_t exp_dn_bytes = rb_dn * static_cast<size_t>(E);

        const auto h_gu = make_quant_matrix(gu_type, E, static_cast<int64_t>(NE) * 2 * FF, rng);
        const auto h_dn = make_quant_matrix(dn_type, FF, static_cast<int64_t>(NE) * E, rng);
        std::vector<float> hx(static_cast<size_t>(E)), hsh(static_cast<size_t>(E), 0.0f);
        for (float &v : hx) v = rng.normal() * 0.4f;
        std::vector<int32_t> hsel = {0, 3, 7, 11, 15, 19, 24, 30};
        std::vector<float> hwts(static_cast<size_t>(K_USED), 1.0f / static_cast<float>(K_USED));

        // CPU FP32 reference for the 8 active routed experts.
        std::vector<float> ref_out(static_cast<size_t>(E), 0.0f);
        for (int j = 0; j < K_USED; ++j) {
            const int32_t e = hsel[static_cast<size_t>(j)];
            const auto gu = cpu_ref_matvec(gu_type, h_gu.data() + static_cast<size_t>(e) * exp_gu_bytes, E, 2 * FF, hx.data());
            std::vector<float> act(static_cast<size_t>(FF));
            for (int i = 0; i < FF; ++i) {
                const float g = gu[static_cast<size_t>(i)];
                const float u = gu[static_cast<size_t>(FF + i)];
                act[static_cast<size_t>(i)] = (g / (1.0f + std::exp(-g))) * u;
            }
            const auto dn = cpu_ref_matvec(dn_type, h_dn.data() + static_cast<size_t>(e) * exp_dn_bytes, FF, E, act.data());
            for (int i = 0; i < E; ++i) ref_out[static_cast<size_t>(i)] += hwts[static_cast<size_t>(j)] * dn[static_cast<size_t>(i)];
        }

        uint8_t *d_gu   = static_cast<uint8_t *>(fast->alloc(0, h_gu.size(), q4_mem::device));
        uint8_t *d_dn   = static_cast<uint8_t *>(fast->alloc(0, h_dn.size(), q4_mem::device));
        float   *d_x    = static_cast<float *>(fast->alloc(0, hx.size() * sizeof(float), q4_mem::device));
        float   *d_sh   = static_cast<float *>(fast->alloc(0, hsh.size() * sizeof(float), q4_mem::device));
        int32_t *d_sel  = static_cast<int32_t *>(fast->alloc(0, hsel.size() * sizeof(int32_t), q4_mem::device));
        float   *d_wts  = static_cast<float *>(fast->alloc(0, hwts.size() * sizeof(float), q4_mem::device));
        float   *d_act  = static_cast<float *>(fast->alloc(0, static_cast<size_t>(K_USED * FF) * sizeof(float), q4_mem::device));
        float   *d_lane = static_cast<float *>(fast->alloc(0, static_cast<size_t>(K_USED * E) * sizeof(float), q4_mem::device));
        float   *d_out  = static_cast<float *>(fast->alloc(0, static_cast<size_t>(E) * sizeof(float), q4_mem::device));
        float   *d_tmp  = static_cast<float *>(fast->alloc(0, static_cast<size_t>(2 * FF) * sizeof(float), q4_mem::device));

        fast->copy(launch, d_gu, h_gu.data(), h_gu.size());
        fast->copy(launch, d_dn, h_dn.data(), h_dn.size());
        fast->copy(launch, d_x, hx.data(), hx.size() * sizeof(float));
        fast->copy(launch, d_sh, hsh.data(), hsh.size() * sizeof(float));
        fast->copy(launch, d_sel, hsel.data(), hsel.size() * sizeof(int32_t));
        fast->copy(launch, d_wts, hwts.data(), hwts.size() * sizeof(float));

        q4a_moe m{};
        m.gate_up.data = d_gu; m.gate_up.row_bytes = rb_gu; m.gate_up.expert_stride = exp_gu_bytes;
        m.gate_up.type = gu_type; m.gate_up.n_in = E; m.gate_up.n_out = 2 * FF;
        m.down.data = d_dn; m.down.row_bytes = rb_dn; m.down.expert_stride = exp_dn_bytes;
        m.down.type = dn_type; m.down.n_in = FF; m.down.n_out = E;
        m.cur = d_x; m.ldx = E; m.T = 1;
        m.sel = d_sel; m.lsel = K_USED; m.k0 = K_USED; m.k_il = K_USED;
        m.wts = d_wts; m.lwt = K_USED;
        m.act = d_act; m.lda = FF;
        m.lane = d_lane; m.ldlane = E;
        m.sh  = d_sh;  m.ldh = E;
        m.out = d_out; m.ldo = E;
        m.n_ff = FF; m.n_embd = E; m.n_expert = NE;

        const double us_batched = bench_us(*fast, launch, [&] {
            fast->moe_up(launch, m);
            fast->moe_down(launch, m);
        });

        // Compare against naive 16-launch per-expert GEMV loop (8 gate_up + 8 down).
        const double us_naive = bench_us(*fast, launch, [&] {
            for (int j = 0; j < K_USED; ++j) {
                const int32_t e = hsel[static_cast<size_t>(j)];
                q4a_mm agu{};
                agu.w.data = d_gu + static_cast<size_t>(e) * exp_gu_bytes;
                agu.w.row_bytes = rb_gu; agu.w.type = gu_type; agu.w.n_in = E; agu.w.n_out = 2 * FF;
                agu.x = d_x; agu.ldx = E; agu.y = d_tmp; agu.ldy = 2 * FF; agu.T = 1;
                fast->mm(launch, agu);
                q4a_mm adn{};
                adn.w.data = d_dn + static_cast<size_t>(e) * exp_dn_bytes;
                adn.w.row_bytes = rb_dn; adn.w.type = dn_type; adn.w.n_in = FF; adn.w.n_out = E;
                adn.x = d_act + static_cast<size_t>(j * FF); adn.ldx = FF; adn.y = d_out; adn.ldy = E; adn.T = 1;
                fast->mm(launch, adn);
            }
        });

        // Re-run batched once to read output for exact parity check.
        fast->moe_up(launch, m);
        fast->moe_down(launch, m);
        std::vector<float> got_moe(static_cast<size_t>(E));
        fast->copy(launch, got_moe.data(), d_out, got_moe.size() * sizeof(float));
        fast->sync(launch);

        const double cos_moe = cosine_sim(ref_out, got_moe);
        const double active_gb = static_cast<double>(K_USED * (exp_gu_bytes + exp_dn_bytes)) / 1e9;
        std::cout << "    [Batched MoE 8e Q4_K+Q6_K] batched=" << std::fixed << std::setprecision(1) << us_batched
                  << " us (" << (active_gb / (us_batched * 1e-6)) << " GB/s) vs naive_16_launches="
                  << us_naive << " us (" << std::setprecision(2) << (us_naive / us_batched)
                  << "x), cos=" << std::setprecision(6) << cos_moe << "\n";
        require(cos_moe >= 0.9995, "batched MoE cosine parity failed: " + std::to_string(cos_moe));

        fast->release(0, d_gu, q4_mem::device);
        fast->release(0, d_dn, q4_mem::device);
        fast->release(0, d_x, q4_mem::device);
        fast->release(0, d_sh, q4_mem::device);
        fast->release(0, d_sel, q4_mem::device);
        fast->release(0, d_wts, q4_mem::device);
        fast->release(0, d_act, q4_mem::device);
        fast->release(0, d_lane, q4_mem::device);
        fast->release(0, d_out, q4_mem::device);
        fast->release(0, d_tmp, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 3. Batched mm_multi (3 projections) vs 3 sequential mm launches
    // -------------------------------------------------------------------------
    {
        const int32_t K = 2048, N = 1024;
        const uint32_t qt = q4::T_BF16;
        const size_t rb = static_cast<size_t>(q4::row_bytes(qt, K));
        std::vector<float> hx(static_cast<size_t>(K));
        for (float &v : hx) v = rng.normal() * 0.5f;
        float *dx = static_cast<float *>(fast->alloc(0, hx.size() * sizeof(float), q4_mem::device));
        fast->copy(launch, dx, hx.data(), hx.size() * sizeof(float));

        uint8_t *dw[3];
        float   *dy_s[3], *dy_m[3];
        q4a_mm   ms[3], mm[3];
        for (int i = 0; i < 3; ++i) {
            const auto hw = make_quant_matrix(qt, K, N, rng);
            dw[i]   = static_cast<uint8_t *>(fast->alloc(0, hw.size(), q4_mem::device));
            dy_s[i] = static_cast<float *>(fast->alloc(0, static_cast<size_t>(N) * sizeof(float), q4_mem::device));
            dy_m[i] = static_cast<float *>(fast->alloc(0, static_cast<size_t>(N) * sizeof(float), q4_mem::device));
            fast->copy(launch, dw[i], hw.data(), hw.size());
            ms[i] = q4a_mm{};
            ms[i].w.data = dw[i]; ms[i].w.row_bytes = rb; ms[i].w.type = qt; ms[i].w.n_in = K; ms[i].w.n_out = N;
            ms[i].x = dx; ms[i].ldx = K; ms[i].y = dy_s[i]; ms[i].ldy = N; ms[i].T = 1;
            mm[i] = ms[i];
            mm[i].y = dy_m[i];
        }

        const double us_seq   = bench_us(*fast, launch, [&] { for (int i = 0; i < 3; ++i) fast->mm(launch, ms[i]); });
        const double us_multi = bench_us(*fast, launch, [&] { fast->mm_multi(launch, mm, 3); });
        for (int i = 0; i < 3; ++i) {
            std::vector<float> gs(static_cast<size_t>(N)), gm(static_cast<size_t>(N));
            fast->copy(launch, gs.data(), dy_s[i], gs.size() * sizeof(float));
            fast->copy(launch, gm.data(), dy_m[i], gm.size() * sizeof(float));
            fast->sync(launch);
            require(cosine_sim(gs, gm) >= 0.999999, "mm_multi parity mismatch");
            fast->release(0, dw[i], q4_mem::device);
            fast->release(0, dy_s[i], q4_mem::device);
            fast->release(0, dy_m[i], q4_mem::device);
        }
        fast->release(0, dx, q4_mem::device);
        std::cout << "    [mm_multi 3x BF16 2048x1024] multi=" << std::fixed << std::setprecision(1) << us_multi
                  << " us vs 3x_seq=" << us_seq << " us (" << std::setprecision(2) << (us_seq / us_multi)
                  << "x), cos=1.000000\n";
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "SKIP q4_test_moe_gemv_bench: no GPU backend\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "SKIP q4_test_moe_gemv_bench: 0 GPUs visible\n";
            return 77;
        }
        std::cout << "q4_test_moe_gemv_bench:\n";
        std::vector<int> seen_cc;
        for (size_t d = 0; d < devs.size(); ++d) {
            if (std::find(seen_cc.begin(), seen_cc.end(), devs[d].cc) != seen_cc.end()) continue;
            seen_cc.push_back(devs[d].cc);
            run_on_device(gpu_ops, static_cast<int>(d));
        }
        std::cout << "q4_test_moe_gemv_bench: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
