// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
//
// H39a live CUDA/HIP test: fast MoE decode kernels for real shipping IQ quants
// (IQ1_S, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S) across hy4_ext, glm53_ext, and ds4_ext.
// Verifies parity vs canonical FP32 (mode=0) and measures live GB/s bandwidth.

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4a_hy4.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

static int g_fails = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

struct rng32 {
    uint64_t s = 0x517cc1b727220a95ull;
    uint32_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545f4914f6cdd1dull) >> 32);
    }
    float uniform(float lo = -0.5f, float hi = 0.5f) {
        return lo + ((float) (next() & 0xffffffu) / (float) 0x1000000u) * (hi - lo);
    }
};

// Fill valid, realistic, zero-mean super-blocks for IQ1_S, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S.
void fill_iq_weights(uint32_t type, int n_exp, int n_out, int n_in, std::vector<uint8_t> & buf, rng32 & rng) {
    const uint64_t rb  = (uint64_t) q4::row_bytes(type, n_in);
    const uint64_t es  = rb * (uint64_t) n_out;
    buf.assign((size_t) ((uint64_t) n_exp * es), 0u);
    const int      nb  = n_in / 256;
    const size_t   bsz = (size_t) (rb / (uint64_t) nb);
    const uint16_t d16 = q4::fp32_to_fp16(0.015f);
    for (int e = 0; e < n_exp; ++e) {
        for (int r = 0; r < n_out; ++r) {
            uint8_t * row = buf.data() + (size_t) ((uint64_t) e * es + (uint64_t) r * rb);
            for (int b = 0; b < nb; ++b) {
                uint8_t * blk = row + (size_t) b * bsz;
                std::memcpy(blk, &d16, 2);
                for (size_t k = 2; k < bsz; ++k) {
                    blk[k] = (uint8_t) (rng.next() & 0xffu);
                }
            }
        }
    }
}

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b, float & max_abs) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
        max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

void bench_hy4(q4_dev_ops & ops, const q4_launch & L, uint32_t type, const char * tname) {
    rng32 rng;
    const int E = 1536, FF = 1024, NE = 16, K = 8;
    std::vector<uint8_t> hg, hu;
    fill_iq_weights(type, NE, FF, E, hg, rng);
    fill_iq_weights(type, NE, FF, E, hu, rng);
    std::vector<float> hx((size_t) E);
    for (float & v : hx) v = rng.uniform(-1.0f, 1.0f);
    std::vector<int32_t> hsel(K);
    for (int i = 0; i < K; ++i) hsel[i] = (i * 2) % NE;

    const uint64_t rb = (uint64_t) q4::row_bytes(type, E);
    const uint64_t es = rb * (uint64_t) FF;
    uint8_t * dg   = static_cast<uint8_t *>(ops.alloc(0, hg.size(), q4_mem::device));
    uint8_t * du   = static_cast<uint8_t *>(ops.alloc(0, hu.size(), q4_mem::device));
    float *   dx   = static_cast<float *>(ops.alloc(0, hx.size() * sizeof(float), q4_mem::device));
    int32_t * dsel = static_cast<int32_t *>(ops.alloc(0, hsel.size() * sizeof(int32_t), q4_mem::device));
    float *   dout = static_cast<float *>(ops.alloc(0, (size_t) K * FF * sizeof(float), q4_mem::device));
    ops.copy(L, dg, hg.data(), hg.size());
    ops.copy(L, du, hu.data(), hu.size());
    ops.copy(L, dx, hx.data(), hx.size() * sizeof(float));
    ops.copy(L, dsel, hsel.data(), hsel.size() * sizeof(int32_t));

    q4a_hy4 a{};
    a.op = q4_hy4_moe_gu_clamp; a.T = 1; a.n_expert = NE; a.top_k = K; a.clamp_limit = 7.0f;
    a.x = dx; a.sel_idx = dsel; a.out = dout;
    a.w_g.data = dg; a.w_g.type = type; a.w_g.n_in = E; a.w_g.n_out = FF; a.w_g.row_bytes = rb; a.w_g.expert_stride = es; a.w_g.scale = 1.0f;
    a.w_u.data = du; a.w_u.type = type; a.w_u.n_in = E; a.w_u.n_out = FF; a.w_u.row_bytes = rb; a.w_u.expert_stride = es; a.w_u.scale = 1.0f;

    std::vector<float> ref((size_t) K * FF), got((size_t) K * FF);
    a.mode = 0; ops.hy4_ext(L, a); ops.copy(L, ref.data(), dout, ref.size() * sizeof(float)); ops.sync(L);
    a.mode = 1; ops.hy4_ext(L, a); ops.copy(L, got.data(), dout, got.size() * sizeof(float)); ops.sync(L);

    float max_abs = 0.0f;
    const double cos = cosine_sim(ref, got, max_abs);

    // Timed fast benchmark (20 iters)
    for (int i = 0; i < 3; ++i) ops.hy4_ext(L, a);
    ops.sync(L);
    const auto t0 = std::chrono::steady_clock::now();
    const int iters = 20;
    for (int i = 0; i < iters; ++i) ops.hy4_ext(L, a);
    ops.sync(L);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    const double gbps = (double) (2u * (uint64_t) K * es) / (us * 1e3);
    std::printf("  [hy4   moe_gu_clamp %-7s] %.2f us  %6.1f GB/s  cos=%.6f max_abs=%.3e\n", tname, us, gbps, cos, max_abs);
    check(cos > 0.999, "hy4 IQ moe_gu_clamp cos > 0.999");

    ops.release(0, dg, q4_mem::device); ops.release(0, du, q4_mem::device);
    ops.release(0, dx, q4_mem::device); ops.release(0, dsel, q4_mem::device); ops.release(0, dout, q4_mem::device);
}

void bench_glm53(q4_dev_ops & ops, const q4_launch & L, uint32_t type, const char * tname) {
    rng32 rng;
    const int E = 2048, FF = 1536, NE = 16, K = 8;
    std::vector<uint8_t> hg, hu;
    fill_iq_weights(type, NE, FF, E, hg, rng);
    fill_iq_weights(type, NE, FF, E, hu, rng);
    std::vector<float> hx((size_t) E);
    for (float & v : hx) v = rng.uniform(-1.0f, 1.0f);
    std::vector<int32_t> hsel(K);
    for (int i = 0; i < K; ++i) hsel[i] = (i * 2) % NE;

    const uint64_t rb = (uint64_t) q4::row_bytes(type, E);
    const uint64_t es = rb * (uint64_t) FF;
    uint8_t * dg   = static_cast<uint8_t *>(ops.alloc(0, hg.size(), q4_mem::device));
    uint8_t * du   = static_cast<uint8_t *>(ops.alloc(0, hu.size(), q4_mem::device));
    float *   dx   = static_cast<float *>(ops.alloc(0, hx.size() * sizeof(float), q4_mem::device));
    int32_t * dsel = static_cast<int32_t *>(ops.alloc(0, hsel.size() * sizeof(int32_t), q4_mem::device));
    float *   dout = static_cast<float *>(ops.alloc(0, (size_t) K * FF * sizeof(float), q4_mem::device));
    ops.copy(L, dg, hg.data(), hg.size());
    ops.copy(L, du, hu.data(), hu.size());
    ops.copy(L, dx, hx.data(), hx.size() * sizeof(float));
    ops.copy(L, dsel, hsel.data(), hsel.size() * sizeof(int32_t));

    // moe_gu_clamp
    q4a_glm53 a{};
    a.op = q4_glm53_moe_gu_clamp; a.T = 1; a.n_expert = NE; a.top_k = K; a.clamp_limit = 7.0f;
    a.x = dx; a.sel_idx = dsel; a.out = dout;
    a.w_g.data = dg; a.w_g.type = type; a.w_g.n_in = E; a.w_g.n_out = FF; a.w_g.row_bytes = rb; a.w_g.expert_stride = es; a.w_g.scale = 1.0f;
    a.w_u.data = du; a.w_u.type = type; a.w_u.n_in = E; a.w_u.n_out = FF; a.w_u.row_bytes = rb; a.w_u.expert_stride = es; a.w_u.scale = 1.0f;

    std::vector<float> ref((size_t) K * FF), got((size_t) K * FF);
    a.mode = 0; ops.glm53_ext(L, a); ops.copy(L, ref.data(), dout, ref.size() * sizeof(float)); ops.sync(L);
    a.mode = 1; ops.glm53_ext(L, a); ops.copy(L, got.data(), dout, got.size() * sizeof(float)); ops.sync(L);
    float max_abs = 0.0f;
    double cos = cosine_sim(ref, got, max_abs);
    for (int i = 0; i < 3; ++i) ops.glm53_ext(L, a);
    ops.sync(L);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) ops.glm53_ext(L, a);
    ops.sync(L);
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    double gbps = (double) (2u * (uint64_t) K * es) / (us * 1e3);
    std::printf("  [glm53 moe_gu_clamp %-7s] %.2f us  %6.1f GB/s  cos=%.6f max_abs=%.3e\n", tname, us, gbps, cos, max_abs);
    check(cos > 0.999, "glm53 IQ moe_gu_clamp cos > 0.999");

    // moe_proj
    a.op = q4_glm53_moe_proj;
    a.mode = 0; ops.glm53_ext(L, a); ops.copy(L, ref.data(), dout, ref.size() * sizeof(float)); ops.sync(L);
    a.mode = 1; ops.glm53_ext(L, a); ops.copy(L, got.data(), dout, got.size() * sizeof(float)); ops.sync(L);
    cos = cosine_sim(ref, got, max_abs);
    for (int i = 0; i < 3; ++i) ops.glm53_ext(L, a);
    ops.sync(L);
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) ops.glm53_ext(L, a);
    ops.sync(L);
    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    gbps = (double) ((uint64_t) K * es) / (us * 1e3);
    std::printf("  [glm53 moe_proj     %-7s] %.2f us  %6.1f GB/s  cos=%.6f max_abs=%.3e\n", tname, us, gbps, cos, max_abs);
    check(cos > 0.999, "glm53 IQ moe_proj cos > 0.999");

    ops.release(0, dg, q4_mem::device); ops.release(0, du, q4_mem::device);
    ops.release(0, dx, q4_mem::device); ops.release(0, dsel, q4_mem::device); ops.release(0, dout, q4_mem::device);
}

void bench_ds4(q4_dev_ops & ops, const q4_launch & L, uint32_t type, const char * tname) {
    rng32 rng;
    const int E = 2048, FF = 1536, NE = 16, K = 8;
    std::vector<uint8_t> hg, hu, hd;
    fill_iq_weights(type, NE, FF, E, hg, rng);
    fill_iq_weights(type, NE, FF, E, hu, rng);
    fill_iq_weights(type, NE, E, FF, hd, rng);
    std::vector<float> hx((size_t) E), hact((size_t) K * FF), hsc(K, 0.125f);
    for (float & v : hx) v = rng.uniform(-1.0f, 1.0f);
    for (float & v : hact) v = rng.uniform(-1.0f, 1.0f);
    std::vector<int32_t> hsel(K);
    for (int i = 0; i < K; ++i) hsel[i] = (i * 2) % NE;

    const uint64_t rb_gu = (uint64_t) q4::row_bytes(type, E);
    const uint64_t es_gu = rb_gu * (uint64_t) FF;
    const uint64_t rb_dn = (uint64_t) q4::row_bytes(type, FF);
    const uint64_t es_dn = rb_dn * (uint64_t) E;

    uint8_t * dg   = static_cast<uint8_t *>(ops.alloc(0, hg.size(), q4_mem::device));
    uint8_t * du   = static_cast<uint8_t *>(ops.alloc(0, hu.size(), q4_mem::device));
    uint8_t * dd   = static_cast<uint8_t *>(ops.alloc(0, hd.size(), q4_mem::device));
    float *   dx   = static_cast<float *>(ops.alloc(0, hx.size() * sizeof(float), q4_mem::device));
    float *   dact = static_cast<float *>(ops.alloc(0, hact.size() * sizeof(float), q4_mem::device));
    float *   dsc  = static_cast<float *>(ops.alloc(0, hsc.size() * sizeof(float), q4_mem::device));
    int32_t * dsel = static_cast<int32_t *>(ops.alloc(0, hsel.size() * sizeof(int32_t), q4_mem::device));
    float *   do1  = static_cast<float *>(ops.alloc(0, (size_t) K * FF * sizeof(float), q4_mem::device));
    float *   do2  = static_cast<float *>(ops.alloc(0, (size_t) E * sizeof(float), q4_mem::device));
    ops.copy(L, dg, hg.data(), hg.size());
    ops.copy(L, du, hu.data(), hu.size());
    ops.copy(L, dd, hd.data(), hd.size());
    ops.copy(L, dx, hx.data(), hx.size() * sizeof(float));
    ops.copy(L, dact, hact.data(), hact.size() * sizeof(float));
    ops.copy(L, dsc, hsc.data(), hsc.size() * sizeof(float));
    ops.copy(L, dsel, hsel.data(), hsel.size() * sizeof(int32_t));

    // moe_gu_clamp
    q4a_ds4 a{};
    a.op = q4_ds4_moe_gu_clamp; a.T = 1; a.n_expert = NE; a.top_k = K; a.swiglu_lim = 7.0f;
    a.x = dx; a.sel_in = dsel; a.out = do1;
    a.w_g.data = dg; a.w_g.type = type; a.w_g.n_in = E; a.w_g.n_out = FF; a.w_g.row_bytes = rb_gu; a.w_g.expert_stride = es_gu; a.w_g.scale = 1.0f;
    a.w_u.data = du; a.w_u.type = type; a.w_u.n_in = E; a.w_u.n_out = FF; a.w_u.row_bytes = rb_gu; a.w_u.expert_stride = es_gu; a.w_u.scale = 1.0f;

    std::vector<float> ref((size_t) K * FF), got((size_t) K * FF);
    a.mode = 0; ops.ds4_ext(L, a); ops.copy(L, ref.data(), do1, ref.size() * sizeof(float)); ops.sync(L);
    a.mode = 1; ops.ds4_ext(L, a); ops.copy(L, got.data(), do1, got.size() * sizeof(float)); ops.sync(L);
    float max_abs = 0.0f;
    double cos = cosine_sim(ref, got, max_abs);
    for (int i = 0; i < 3; ++i) ops.ds4_ext(L, a);
    ops.sync(L);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) ops.ds4_ext(L, a);
    ops.sync(L);
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    double gbps = (double) (2u * (uint64_t) K * es_gu) / (us * 1e3);
    std::printf("  [ds4   moe_gu_clamp %-7s] %.2f us  %6.1f GB/s  cos=%.6f max_abs=%.3e\n", tname, us, gbps, cos, max_abs);
    check(cos > 0.999, "ds4 IQ moe_gu_clamp cos > 0.999");

    // moe_proj
    a.op = q4_ds4_moe_proj;
    a.mode = 0; ops.ds4_ext(L, a); ops.copy(L, ref.data(), do1, ref.size() * sizeof(float)); ops.sync(L);
    a.mode = 1; ops.ds4_ext(L, a); ops.copy(L, got.data(), do1, got.size() * sizeof(float)); ops.sync(L);
    cos = cosine_sim(ref, got, max_abs);
    check(cos > 0.999, "ds4 IQ moe_proj cos > 0.999");

    // moe_down
    q4a_ds4 ad{};
    ad.op = q4_ds4_moe_down; ad.T = 1; ad.n_expert = NE; ad.top_k = K;
    ad.x = dact; ad.sel_in = dsel; ad.scores = dsc; ad.out = do2;
    ad.w_g.data = dd; ad.w_g.type = type; ad.w_g.n_in = FF; ad.w_g.n_out = E; ad.w_g.row_bytes = rb_dn; ad.w_g.expert_stride = es_dn; ad.w_g.scale = 1.0f;
    std::vector<float> ref2((size_t) E), got2((size_t) E);
    ad.mode = 0; ops.ds4_ext(L, ad); ops.copy(L, ref2.data(), do2, ref2.size() * sizeof(float)); ops.sync(L);
    ad.mode = 1; ops.ds4_ext(L, ad); ops.copy(L, got2.data(), do2, got2.size() * sizeof(float)); ops.sync(L);
    cos = cosine_sim(ref2, got2, max_abs);
    for (int i = 0; i < 3; ++i) ops.ds4_ext(L, ad);
    ops.sync(L);
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) ops.ds4_ext(L, ad);
    ops.sync(L);
    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    gbps = (double) ((uint64_t) K * es_dn) / (us * 1e3);
    std::printf("  [ds4   moe_down     %-7s] %.2f us  %6.1f GB/s  cos=%.6f max_abs=%.3e\n", tname, us, gbps, cos, max_abs);
    check(cos > 0.999, "ds4 IQ moe_down cos > 0.999");

    ops.release(0, dg, q4_mem::device); ops.release(0, du, q4_mem::device); ops.release(0, dd, q4_mem::device);
    ops.release(0, dx, q4_mem::device); ops.release(0, dact, q4_mem::device); ops.release(0, dsc, q4_mem::device);
    ops.release(0, dsel, q4_mem::device); ops.release(0, do1, q4_mem::device); ops.release(0, do2, q4_mem::device);
}

}  // namespace

int main() {
    const maya_backend_ops_v1 * tbl = maya_gpu_ops_v1();
    if (!tbl) return 77;
    const auto devs = q4::probe_backend(tbl);
    if (devs.empty()) return 77;
    q4::gpu_backend_options opts{};
    opts.devices = {devs[0].index};
    auto ops = q4::open_backend(tbl, opts);
    const auto di = ops->info(0);
    std::printf("H39a Real Shipping IQ MoE Decode Kernels on dev 0: %s (%s)\n", di.name.c_str(), di.arch.c_str());

    const q4_launch L{0, q4_queue_compute, {}};
    struct qentry { uint32_t t; const char * name; };
    const qentry quants[] = {
        {q4::T_IQ1_S,   "IQ1_S"},
        {q4::T_IQ2_XXS, "IQ2_XXS"},
        {q4::T_IQ2_S,   "IQ2_S"},
        {q4::T_IQ3_XXS, "IQ3_XXS"},
        {q4::T_IQ3_S,   "IQ3_S"},
    };
    for (const auto & q : quants) {
        bench_hy4(*ops, L, q.t, q.name);
        bench_glm53(*ops, L, q.t, q.name);
        bench_ds4(*ops, L, q.t, q.name);
    }

    if (g_fails == 0) {
        std::printf("PASS: all H39a IQ MoE fast decode tests passed\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
    return 1;
}
