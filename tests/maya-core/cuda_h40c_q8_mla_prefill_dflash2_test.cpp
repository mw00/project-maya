// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h40c_q8_mla_prefill_dflash2_test.cpp - Live GPU regression & speed tests for Wave-4 H40c:
//   1. GpuStore MAYA_KV_Q8 parsing, stride, and kernel_fmt_code == 3.
//   2. hy4 kv_store + fast register-resident mla_attn for kv_fmt=1 (F16) and kv_fmt=3 (Q8)
//      in both SWA (mode=0) and Indexed (mode=1) modes.
//   3. ds4 fold_ckv + fast 8-warp sparse_attn for kv_fmt=3 (Q8).
//   4. hy4 head_mm Q8_0 BT=8 tiled prefill (k_b 192->512, v_b 512->128, T=13 & T=512)
//      and glm53 head_mm Q8_0/Q4_0 BT=8 tiled prefill (T=13 & T=64) parity & speedup.
//   5. q4k_dflash2_attn op=2 (non-causal block GQA attention) parity vs CPU reference.
//   6. Live ModuleDFlash2Drafter GPU-resident vs CPU parity (with conv + selector, causal=false
//      and causal=true) + zero-leak teardown.

#include "gpu/q4a_dflash2.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4a_hy4.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/draft/module_dflash2.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h40c_q8_mla_prefill_dflash2 FAIL: " + msg);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.25f; }
};

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b, float *max_abs_out = nullptr) {
    require(a.size() == b.size() && !a.empty(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value in cosine_sim");
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    if (max_abs_out) *max_abs_out = mx;
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

uint16_t f32_to_f16_host(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

float f16_to_f32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

// Quantize f32 rows [n_out, n_in] to Q8_0 (34 bytes per 32 vals).
std::vector<uint8_t> quantize_q8_0(const std::vector<float> &w, int n_out, int n_in) {
    require((n_in & 31) == 0, "quantize_q8_0 n_in % 32 != 0");
    const int nb = n_in / 32;
    const size_t rb = static_cast<size_t>(nb) * 34u;
    std::vector<uint8_t> out(static_cast<size_t>(n_out) * rb, 0u);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float *src = w.data() + static_cast<size_t>(r) * n_in + b * 32;
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(src[k]));
            const uint16_t dh = f32_to_f16_host(amax / 127.0f);
            const float d     = f16_to_f32_host(dh);
            const float inv   = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t *dst      = out.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 34u;
            dst[0]            = static_cast<uint8_t>(dh & 0xffu);
            dst[1]            = static_cast<uint8_t>((dh >> 8) & 0xffu);
            for (int k = 0; k < 32; ++k) {
                int q = static_cast<int>(std::lround(src[k] * inv));
                q     = std::max(-127, std::min(127, q));
                dst[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
    return out;
}

struct DevMem {
    q4_dev_ops *ops = nullptr;
    int dev         = 0;
    void *ptr       = nullptr;
    DevMem() = default;
    DevMem(q4_dev_ops *o, int d, size_t bytes) : ops(o), dev(d) {
        if (bytes > 0) ptr = ops->alloc(dev, bytes, q4_mem::device);
    }
    ~DevMem() {
        if (ops && ptr) {
            try {
                ops->release(dev, ptr, q4_mem::device);
            } catch (...) {
            }
        }
    }
    DevMem(const DevMem &)            = delete;
    DevMem &operator=(const DevMem &) = delete;
    template <typename T> T *as() const { return static_cast<T *>(ptr); }
};

void test_gpu_store_q8_metadata() {
    require(maya::kv::GpuStore::parse_format("q8", false) == MAYA_KV_Q8, "parse_format(q8)");
    require(maya::kv::GpuStore::parse_format("q8_0", false) == MAYA_KV_Q8, "parse_format(q8_0)");
    require(maya::kv::GpuStore::parse_format("int8", false) == MAYA_KV_Q8, "parse_format(int8)");
    require(std::strcmp(maya::kv::GpuStore::format_name(MAYA_KV_Q8), "q8") == 0, "format_name(MAYA_KV_Q8)");
    require(maya::kv::GpuStore::elem_bytes_for(MAYA_KV_Q8, 576u) == 580u, "elem_bytes_for(MAYA_KV_Q8, 576) != 580");
    require(maya::kv::GpuStore::elem_bytes_for(MAYA_KV_Q8, 512u) == 516u, "elem_bytes_for(MAYA_KV_Q8, 512) != 516");
    maya::kv::GpuStore st;
    st.configure(MAYA_KV_Q8, 576u, 64u);
    require(st.kernel_fmt_code() == 3, "GpuStore::kernel_fmt_code() for MAYA_KV_Q8 != 3");
    require(st.row_bytes() == 580u, "GpuStore::row_bytes() != 580");
    std::printf("  PASS  GpuStore MAYA_KV_Q8 metadata (fmt=3, stride(576)=580B, stride(512)=516B)\n");
}

void test_hy4_q8_f16_mla(q4_dev_ops &ops, int dev) {
    q4_launch l{};
    l.dev   = dev;
    l.queue = q4_queue_compute;

    constexpr int H   = 32;
    constexpr int KL  = 512;
    constexpr int ROT = 64;
    constexpr int KR  = KL + ROT;
    constexpr int KM  = 192;
    constexpr int NK  = 512;
    constexpr int T   = 1;

    Rng rng(0x40c1ull);
    std::vector<float> h_kvr(static_cast<size_t>(NK) * KR);
    std::vector<float> h_norm_w(KL);
    std::vector<float> h_qcat(static_cast<size_t>(T) * H * KR);
    std::vector<float> h_sinks(H);
    for (float &v : h_kvr) v = rng.normal() * 0.5f;
    for (float &v : h_norm_w) v = 0.8f + 0.4f * rng.uniform();
    for (float &v : h_qcat) v = rng.normal() * 0.25f;
    for (float &v : h_sinks) v = -0.5f + rng.uniform();

    DevMem d_kvr(&ops, dev, h_kvr.size() * sizeof(float));
    DevMem d_nw(&ops, dev, h_norm_w.size() * sizeof(float));
    DevMem d_qcat(&ops, dev, h_qcat.size() * sizeof(float));
    DevMem d_sinks(&ops, dev, h_sinks.size() * sizeof(float));
    DevMem d_kv_f32(&ops, dev, static_cast<size_t>(NK) * KR * sizeof(float));
    DevMem d_kv_f16(&ops, dev, static_cast<size_t>(NK) * KR * sizeof(uint16_t));
    const size_t q8_stride = maya::kv::idx_i8_row_bytes(KR);
    DevMem d_kv_q8(&ops, dev, static_cast<size_t>(NK) * q8_stride);
    DevMem d_out_f32(&ops, dev, static_cast<size_t>(T) * H * KL * sizeof(float));
    DevMem d_out_f16(&ops, dev, static_cast<size_t>(T) * H * KL * sizeof(float));
    DevMem d_out_q8(&ops, dev, static_cast<size_t>(T) * H * KL * sizeof(float));

    ops.copy(l, d_kvr.ptr, h_kvr.data(), h_kvr.size() * sizeof(float));
    ops.copy(l, d_nw.ptr, h_norm_w.data(), h_norm_w.size() * sizeof(float));
    ops.copy(l, d_qcat.ptr, h_qcat.data(), h_qcat.size() * sizeof(float));
    ops.copy(l, d_sinks.ptr, h_sinks.data(), h_sinks.size() * sizeof(float));

    auto run_store = [&](int32_t fmt, void *dst) {
        q4a_hy4 a{};
        a.op            = q4_hy4_kv_store;
        a.T             = NK;
        a.KL            = KL;
        a.ROT           = ROT;
        a.pos0          = 0;
        a.kv_fmt        = fmt;
        a.kv_cap        = NK;
        a.eps           = 1e-6f;
        a.rope_log_base = std::log(10000.0f);
        a.x             = d_kvr.as<const float>();
        a.w             = d_nw.as<const float>();
        a.state         = static_cast<float *>(dst);
        ops.hy4_ext(l, a);
    };
    run_store(0, d_kv_f32.ptr);
    run_store(1, d_kv_f16.ptr);
    run_store(3, d_kv_q8.ptr);

    // Prepare indexed selection (mode=1, ldk=256) as well as SWA (mode=0).
    constexpr int LDK = 256;
    std::vector<int32_t> h_sel_idx(LDK);
    for (int i = 0; i < LDK; ++i) h_sel_idx[i] = i * 2;
    int32_t h_sel_nk = LDK;
    DevMem d_sel_idx(&ops, dev, h_sel_idx.size() * sizeof(int32_t));
    DevMem d_sel_nk(&ops, dev, sizeof(int32_t));
    ops.copy(l, d_sel_idx.ptr, h_sel_idx.data(), h_sel_idx.size() * sizeof(int32_t));
    ops.copy(l, d_sel_nk.ptr, &h_sel_nk, sizeof(int32_t));

    auto run_attn = [&](int32_t fmt, int32_t mode, void *kv, float *out) {
        q4a_hy4 a{};
        a.op         = q4_hy4_mla_attn;
        a.T          = T;
        a.H          = H;
        a.KM         = KM;
        a.KL         = KL;
        a.ROT        = ROT;
        a.N_SWA      = NK;
        a.pos0       = NK - 1;
        a.kv_fmt     = fmt;
        a.kv_cap     = NK;
        a.mode       = mode;
        a.ldk        = LDK;
        a.attn_scale = 1.0f / std::sqrt(static_cast<float>(KM));
        a.x          = d_qcat.as<const float>();
        a.state      = static_cast<float *>(kv);
        a.w          = d_sinks.as<const float>();
        a.sel_idx    = (mode == 1) ? d_sel_idx.as<int32_t>() : nullptr;
        a.sel_nk     = (mode == 1) ? d_sel_nk.as<int32_t>() : nullptr;
        a.out        = out;
        ops.hy4_ext(l, a);
    };

    for (int mode : {0, 1}) {
        run_attn(0, mode, d_kv_f32.ptr, d_out_f32.as<float>());
        run_attn(1, mode, d_kv_f16.ptr, d_out_f16.as<float>());
        run_attn(3, mode, d_kv_q8.ptr, d_out_q8.as<float>());
        ops.sync(l);

        std::vector<float> o32(H * KL), o16(H * KL), o8(H * KL);
        ops.copy(l, o32.data(), d_out_f32.ptr, o32.size() * sizeof(float));
        ops.copy(l, o16.data(), d_out_f16.ptr, o16.size() * sizeof(float));
        ops.copy(l, o8.data(), d_out_q8.ptr, o8.size() * sizeof(float));
        ops.sync(l);

        float mx16 = 0.0f, mx8 = 0.0f;
        const double cos16 = cosine_sim(o32, o16, &mx16);
        const double cos8  = cosine_sim(o32, o8, &mx8);
        require(cos16 > 0.99995, "hy4 mla_attn F16 cosine too low: " + std::to_string(cos16));
        require(cos8 > 0.9990, "hy4 mla_attn Q8 cosine too low: " + std::to_string(cos8));
        std::printf("  PASS  dev=%d hy4 mla_attn mode=%d: F16 cos=%.6f max_abs=%.3e | Q8 cos=%.6f max_abs=%.3e\n",
                    dev, mode, cos16, mx16, cos8, mx8);
    }

    // Quick timing comparison for SWA NK=512 (200 iters).
    constexpr int ITERS = 200;
    auto bench = [&](int32_t fmt, void *kv, float *out) {
        for (int i = 0; i < 10; ++i) run_attn(fmt, 0, kv, out);
        ops.sync(l);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITERS; ++i) run_attn(fmt, 0, kv, out);
        ops.sync(l);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;
    };
    const double us32 = bench(0, d_kv_f32.ptr, d_out_f32.as<float>());
    const double us16 = bench(1, d_kv_f16.ptr, d_out_f16.as<float>());
    const double us8  = bench(3, d_kv_q8.ptr, d_out_q8.as<float>());
    std::printf("  BENCH dev=%d hy4 mla_attn (H=32, NK=512): F32=%.1f us | F16=%.1f us | Q8=%.1f us\n",
                dev, us32, us16, us8);
}

void test_ds4_q8_sparse_attn(q4_dev_ops &ops, int dev) {
    q4_launch l{};
    l.dev   = dev;
    l.queue = q4_queue_compute;

    constexpr int H     = 32;
    constexpr int D     = 512;
    constexpr int WIN   = 64;
    constexpr int CLEN  = 256;
    constexpr int TOPK  = 128;
    constexpr int RATIO = 4;

    Rng rng(0x40c2ull);
    std::vector<float> h_q(H * D);
    std::vector<float> h_win((WIN + 1) * D);
    std::vector<float> h_ckv_f32(CLEN * D);
    std::vector<float> h_sinks(H);
    std::vector<int32_t> h_sel(TOPK);
    for (float &v : h_q) v = rng.normal() * 0.2f;
    for (float &v : h_win) v = rng.normal() * 0.5f;
    for (float &v : h_ckv_f32) v = rng.normal() * 0.5f;
    for (float &v : h_sinks) v = -0.3f + rng.uniform();
    for (int i = 0; i < TOPK; ++i) h_sel[i] = i * 2;

    const size_t q8_rb = maya::kv::idx_i8_row_bytes(D);
    std::vector<uint8_t> h_ckv_q8(static_cast<size_t>(CLEN) * q8_rb, 0u);
    for (int r = 0; r < CLEN; ++r) {
        maya::kv::idx_i8_encode_row_host(D, h_ckv_f32.data() + static_cast<size_t>(r) * D,
                                         h_ckv_q8.data() + static_cast<size_t>(r) * q8_rb);
    }

    DevMem d_q(&ops, dev, h_q.size() * sizeof(float));
    DevMem d_win(&ops, dev, h_win.size() * sizeof(float));
    DevMem d_ckv32(&ops, dev, h_ckv_f32.size() * sizeof(float));
    DevMem d_ckv8(&ops, dev, h_ckv_q8.size());
    DevMem d_sinks(&ops, dev, h_sinks.size() * sizeof(float));
    DevMem d_sel(&ops, dev, h_sel.size() * sizeof(int32_t));
    DevMem d_out32(&ops, dev, H * D * sizeof(float));
    DevMem d_out8(&ops, dev, H * D * sizeof(float));

    ops.copy(l, d_q.ptr, h_q.data(), h_q.size() * sizeof(float));
    ops.copy(l, d_win.ptr, h_win.data(), h_win.size() * sizeof(float));
    ops.copy(l, d_ckv32.ptr, h_ckv_f32.data(), h_ckv_f32.size() * sizeof(float));
    ops.copy(l, d_ckv8.ptr, h_ckv_q8.data(), h_ckv_q8.size());
    ops.copy(l, d_sinks.ptr, h_sinks.data(), h_sinks.size() * sizeof(float));
    ops.copy(l, d_sel.ptr, h_sel.data(), h_sel.size() * sizeof(int32_t));

    auto run_sa = [&](int32_t fmt, void *ckv, float *out) {
        q4a_ds4 sa{};
        sa.op          = q4_ds4_sparse_attn;
        sa.T           = 1;
        sa.H           = H;
        sa.D           = D;
        sa.rd          = 64;
        sa.win         = WIN;
        sa.pos0        = CLEN * RATIO - 1;
        sa.ratio       = RATIO;
        sa.top_k       = TOPK;
        sa.topk_stride = TOPK;
        sa.kv_cap      = CLEN;
        sa.kv_fmt      = fmt;
        sa.attn_scale  = 1.0f / std::sqrt(static_cast<float>(D));
        sa.x           = d_q.as<const float>();
        sa.x2          = d_win.as<const float>();
        sa.x3          = static_cast<const float *>(ckv);
        sa.w           = d_sinks.as<const float>();
        sa.sel_in      = d_sel.as<const int32_t>();
        sa.out         = out;
        ops.ds4_ext(l, sa);
    };

    run_sa(0, d_ckv32.ptr, d_out32.as<float>());
    run_sa(3, d_ckv8.ptr, d_out8.as<float>());
    ops.sync(l);

    std::vector<float> o32(H * D), o8(H * D);
    ops.copy(l, o32.data(), d_out32.ptr, o32.size() * sizeof(float));
    ops.copy(l, o8.data(), d_out8.ptr, o8.size() * sizeof(float));
    ops.sync(l);

    float mx8 = 0.0f;
    const double cos8 = cosine_sim(o32, o8, &mx8);
    require(cos8 > 0.9990, "ds4 sparse_attn Q8 cosine too low: " + std::to_string(cos8));
    std::printf("  PASS  dev=%d ds4 sparse_attn Q8 (D=512, top_k=128): cos=%.6f max_abs=%.3e\n", dev, cos8, mx8);
}

void test_hy4_and_glm53_head_mm_prefill(q4_dev_ops &ops, int dev) {
    q4_launch l{};
    l.dev   = dev;
    l.queue = q4_queue_compute;

    Rng rng(0x40c3ull);
    // Test hy4 k_b (192->512, LANES=4) and v_b (512->128, LANES=8) at both T=13 (tail) and T=256 (prefill).
    struct Shape {
        const char *name;
        int H, n_in, n_out, T;
    };
    const Shape shapes[] = {
        {"hy4_k_b_tail", 8, 192, 512, 13},
        {"hy4_v_b_tail", 8, 512, 128, 13},
        {"hy4_k_b_pf", 32, 192, 512, 256},
        {"hy4_v_b_pf", 32, 512, 128, 256},
    };
    for (const auto &sh : shapes) {
        std::vector<float> h_w(static_cast<size_t>(sh.H) * sh.n_out * sh.n_in);
        std::vector<float> h_x(static_cast<size_t>(sh.T) * sh.H * sh.n_in);
        for (float &v : h_w) v = rng.normal() * 0.1f;
        for (float &v : h_x) v = rng.normal() * 0.5f;

        const size_t rb = static_cast<size_t>(sh.n_in / 32) * 34u;
        const size_t estr = static_cast<size_t>(sh.n_out) * rb;
        std::vector<uint8_t> h_wq(static_cast<size_t>(sh.H) * estr);
        for (int h = 0; h < sh.H; ++h) {
            std::vector<float> slice(h_w.begin() + static_cast<ptrdiff_t>(h) * sh.n_out * sh.n_in,
                                     h_w.begin() + static_cast<ptrdiff_t>(h + 1) * sh.n_out * sh.n_in);
            auto q = quantize_q8_0(slice, sh.n_out, sh.n_in);
            std::memcpy(h_wq.data() + static_cast<size_t>(h) * estr, q.data(), estr);
        }

        DevMem d_w(&ops, dev, h_wq.size());
        DevMem d_x(&ops, dev, h_x.size() * sizeof(float));
        DevMem d_y_ref(&ops, dev, static_cast<size_t>(sh.T) * sh.H * sh.n_out * sizeof(float));
        DevMem d_y_pf(&ops, dev, static_cast<size_t>(sh.T) * sh.H * sh.n_out * sizeof(float));
        ops.copy(l, d_w.ptr, h_wq.data(), h_wq.size());
        ops.copy(l, d_x.ptr, h_x.data(), h_x.size() * sizeof(float));

        q4a_hy4 hm{};
        hm.op                = q4_hy4_head_mm;
        hm.T                 = sh.T;
        hm.H                 = sh.H;
        hm.ldx_h             = sh.n_in;
        hm.ldy_h             = sh.n_out;
        hm.w_g.type          = q4::T_Q8_0;
        hm.w_g.n_in          = sh.n_in;
        hm.w_g.n_out         = sh.n_out;
        hm.w_g.row_bytes     = rb;
        hm.w_g.expert_stride = estr;
        hm.w_g.data          = d_w.as<const uint8_t>();
        hm.w_g.scale         = 1.0f;
        hm.x                 = d_x.as<const float>();

        hm.mode = 0;
        hm.out  = d_y_ref.as<float>();
        ops.hy4_ext(l, hm);
        hm.mode = 1;
        hm.out  = d_y_pf.as<float>();
        ops.hy4_ext(l, hm);
        ops.sync(l);

        std::vector<float> y_ref(static_cast<size_t>(sh.T) * sh.H * sh.n_out);
        std::vector<float> y_pf(y_ref.size());
        ops.copy(l, y_ref.data(), d_y_ref.ptr, y_ref.size() * sizeof(float));
        ops.copy(l, y_pf.data(), d_y_pf.ptr, y_pf.size() * sizeof(float));
        ops.sync(l);

        float mx = 0.0f;
        const double cos = cosine_sim(y_ref, y_pf, &mx);
#if defined(Q4_WITH_HIP)
        // H41i routes hy4 head_mm mode==1 (T>=16) through FP16 RDNA WMMA (cos ~ 1.000000, max_abs ~ 5e-4).
        const float  max_tol = (sh.T >= 16) ? 2e-3f : 1e-4f;
        const double cos_tol = (sh.T >= 16) ? 0.99999 : 0.999999;
#else
        const float  max_tol = 1e-4f;
        const double cos_tol = 0.999999;
#endif
        require(cos > cos_tol && mx < max_tol,
                std::string(sh.name) + " parity fail: cos=" + std::to_string(cos) + " mx=" + std::to_string(mx));

        if (sh.T == 256) {
            constexpr int ITERS = 30;
            ops.sync(l);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < ITERS; ++i) {
                hm.mode = 0;
                hm.out  = d_y_ref.as<float>();
                ops.hy4_ext(l, hm);
            }
            ops.sync(l);
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < ITERS; ++i) {
                hm.mode = 1;
                hm.out  = d_y_pf.as<float>();
                ops.hy4_ext(l, hm);
            }
            ops.sync(l);
            const auto t2 = std::chrono::steady_clock::now();
            const double us_ref = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;
            const double us_pf  = std::chrono::duration<double, std::micro>(t2 - t1).count() / ITERS;
            std::printf("  PASS  dev=%d %-12s T=%3d cos=%.7f max_abs=%.2e | canon=%.1f us -> BT8=%.1f us (%.2fx)\n",
                        dev, sh.name, sh.T, cos, mx, us_ref, us_pf, us_ref / std::max(1e-3, us_pf));
        } else {
            std::printf("  PASS  dev=%d %-12s T=%3d cos=%.7f max_abs=%.2e\n", dev, sh.name, sh.T, cos, mx);
        }
    }

    // Also verify glm53 head_mm BT=8 tiled prefill (Q8_0, T=13 & T=64).
    for (int T : {13, 64}) {
        constexpr int H = 8, n_in = 512, n_out = 256;
        std::vector<float> h_w(static_cast<size_t>(H) * n_out * n_in);
        std::vector<float> h_x(static_cast<size_t>(T) * H * n_in);
        for (float &v : h_w) v = rng.normal() * 0.1f;
        for (float &v : h_x) v = rng.normal() * 0.5f;
        const size_t rb = static_cast<size_t>(n_in / 32) * 34u;
        const size_t estr = static_cast<size_t>(n_out) * rb;
        std::vector<uint8_t> h_wq(static_cast<size_t>(H) * estr);
        for (int h = 0; h < H; ++h) {
            std::vector<float> slice(h_w.begin() + static_cast<ptrdiff_t>(h) * n_out * n_in,
                                     h_w.begin() + static_cast<ptrdiff_t>(h + 1) * n_out * n_in);
            auto q = quantize_q8_0(slice, n_out, n_in);
            std::memcpy(h_wq.data() + static_cast<size_t>(h) * estr, q.data(), estr);
        }
        DevMem d_w(&ops, dev, h_wq.size());
        DevMem d_x(&ops, dev, h_x.size() * sizeof(float));
        DevMem d_y_ref(&ops, dev, static_cast<size_t>(T) * H * n_out * sizeof(float));
        DevMem d_y_pf(&ops, dev, static_cast<size_t>(T) * H * n_out * sizeof(float));
        ops.copy(l, d_w.ptr, h_wq.data(), h_wq.size());
        ops.copy(l, d_x.ptr, h_x.data(), h_x.size() * sizeof(float));

        q4a_glm53 gm{};
        gm.op                = q4_glm53_head_mm;
        gm.T                 = T;
        gm.H                 = H;
        gm.ldx_h             = n_in;
        gm.ldy_h             = n_out;
        gm.w_g.type          = q4::T_Q8_0;
        gm.w_g.n_in          = n_in;
        gm.w_g.n_out         = n_out;
        gm.w_g.row_bytes     = rb;
        gm.w_g.expert_stride = estr;
        gm.w_g.data          = d_w.as<const uint8_t>();
        gm.w_g.scale         = 1.0f;
        gm.x                 = d_x.as<const float>();

        gm.mode = 0;
        gm.out  = d_y_ref.as<float>();
        ops.glm53_ext(l, gm);
        gm.mode = 1;
        gm.out  = d_y_pf.as<float>();
        ops.glm53_ext(l, gm);
        ops.sync(l);

        std::vector<float> y_ref(static_cast<size_t>(T) * H * n_out);
        std::vector<float> y_pf(y_ref.size());
        ops.copy(l, y_ref.data(), d_y_ref.ptr, y_ref.size() * sizeof(float));
        ops.copy(l, y_pf.data(), d_y_pf.ptr, y_pf.size() * sizeof(float));
        ops.sync(l);

        float mx = 0.0f;
        const double cos = cosine_sim(y_ref, y_pf, &mx);
        require(cos > 0.9999 && mx < 5e-2f,
                "glm53 head_mm BT8 parity fail: cos=" + std::to_string(cos) + " mx=" + std::to_string(mx));
        std::printf("  PASS  dev=%d glm53_head_mm T=%3d cos=%.6f max_abs=%.3e\n", dev, T, cos, mx);
    }
}

void test_dflash2_attn_noncausal_op2(q4_dev_ops &ops, int dev) {
    q4_launch l{};
    l.dev   = dev;
    l.queue = q4_queue_compute;

    constexpr uint32_t CTX = 48;
    constexpr uint32_t B   = 5;
    constexpr uint32_t H   = 16;
    constexpr uint32_t KVH = 2;
    constexpr uint32_t D   = 128;
    constexpr uint32_t WIN = 64;
    constexpr uint32_t CAP = WIN + B;

    Rng rng(0x40c4ull);
    std::vector<float> h_ck(CTX * KVH * D), h_cv(CTX * KVH * D);
    std::vector<float> h_q(B * H * D), h_k(B * KVH * D), h_v(B * KVH * D);
    for (float &x : h_ck) x = rng.normal() * 0.4f;
    for (float &x : h_cv) x = rng.normal() * 0.4f;
    for (float &x : h_q) x = rng.normal() * 0.4f;
    for (float &x : h_k) x = rng.normal() * 0.4f;
    for (float &x : h_v) x = rng.normal() * 0.4f;

    DevMem d_ck(&ops, dev, h_ck.size() * sizeof(float));
    DevMem d_cv(&ops, dev, h_cv.size() * sizeof(float));
    DevMem d_q(&ops, dev, h_q.size() * sizeof(float));
    DevMem d_k(&ops, dev, h_k.size() * sizeof(float));
    DevMem d_v(&ops, dev, h_v.size() * sizeof(float));
    DevMem d_ring_k(&ops, dev, CAP * KVH * D * sizeof(uint16_t));
    DevMem d_ring_v(&ops, dev, CAP * KVH * D * sizeof(uint16_t));
    DevMem d_out_nc(&ops, dev, B * H * D * sizeof(float));
    DevMem d_out_c(&ops, dev, B * H * D * sizeof(float));

    ops.copy(l, d_ck.ptr, h_ck.data(), h_ck.size() * sizeof(float));
    ops.copy(l, d_cv.ptr, h_cv.data(), h_cv.size() * sizeof(float));
    ops.copy(l, d_q.ptr, h_q.data(), h_q.size() * sizeof(float));
    ops.copy(l, d_k.ptr, h_k.data(), h_k.size() * sizeof(float));
    ops.copy(l, d_v.ptr, h_v.data(), h_v.size() * sizeof(float));

    // Store context (op=0).
    {
        q4a_dflash2_attn a{};
        a.op        = 0u;
        a.n_tokens  = CTX;
        a.heads     = H;
        a.kv_heads  = KVH;
        a.dim       = D;
        a.window    = WIN;
        a.capacity  = CAP;
        a.start_pos = 0;
        a.base_pos  = 0;
        a.k         = d_ck.as<const float>();
        a.v         = d_cv.as<const float>();
        a.cache_k   = d_ring_k.as<uint16_t>();
        a.cache_v   = d_ring_v.as<uint16_t>();
        require(ops.dflash2_attn(l, a), "dflash2_attn op=0 returned false");
    }

    // Run op=2 (non-causal) and op=1 (causal).
    auto run_op = [&](uint32_t op, float *out) {
        q4a_dflash2_attn a{};
        a.op        = op;
        a.n_tokens  = B;
        a.heads     = H;
        a.kv_heads  = KVH;
        a.dim       = D;
        a.window    = WIN;
        a.capacity  = CAP;
        a.start_pos = 0;
        a.base_pos  = static_cast<int32_t>(CTX);
        a.q         = d_q.as<const float>();
        a.k         = d_k.as<const float>();
        a.v         = d_v.as<const float>();
        a.cache_k   = d_ring_k.as<uint16_t>();
        a.cache_v   = d_ring_v.as<uint16_t>();
        a.out       = out;
        require(ops.dflash2_attn(l, a), "dflash2_attn op returned false");
    };
    run_op(2u, d_out_nc.as<float>());
    run_op(1u, d_out_c.as<float>());
    ops.sync(l);

    std::vector<float> gpu_nc(B * H * D), gpu_c(B * H * D);
    ops.copy(l, gpu_nc.data(), d_out_nc.ptr, gpu_nc.size() * sizeof(float));
    ops.copy(l, gpu_c.data(), d_out_c.ptr, gpu_c.size() * sizeof(float));
    ops.sync(l);

    // Exact CPU reference for non-causal block attention.
    std::vector<float> ref_nc(B * H * D, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const uint32_t gqa = H / KVH;
    for (uint32_t t = 0; t < B; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t kh_i = h / gqa;
            const float *qh     = h_q.data() + (static_cast<size_t>(t) * H + h) * D;
            const uint32_t tot  = CTX + B;
            std::vector<float> sc(tot);
            float mx = -std::numeric_limits<float>::infinity();
            for (uint32_t j = 0; j < tot; ++j) {
                const float *kh = (j < CTX)
                                      ? (h_ck.data() + (static_cast<size_t>(j) * KVH + kh_i) * D)
                                      : (h_k.data() + (static_cast<size_t>(j - CTX) * KVH + kh_i) * D);
                float d = 0.0f;
                for (uint32_t e = 0; e < D; ++e) d += qh[e] * kh[e];
                sc[j] = d * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            double sum = 0.0;
            for (uint32_t j = 0; j < tot; ++j) {
                sc[j] = std::exp(sc[j] - mx);
                sum += sc[j];
            }
            float *oh = ref_nc.data() + (static_cast<size_t>(t) * H + h) * D;
            for (uint32_t j = 0; j < tot; ++j) {
                const float w   = static_cast<float>(sc[j] / sum);
                const float *vh = (j < CTX)
                                      ? (h_cv.data() + (static_cast<size_t>(j) * KVH + kh_i) * D)
                                      : (h_v.data() + (static_cast<size_t>(j - CTX) * KVH + kh_i) * D);
                for (uint32_t e = 0; e < D; ++e) oh[e] += w * vh[e];
            }
        }
    }

    float mx_nc = 0.0f, mx_diff = 0.0f;
    const double cos_nc = cosine_sim(ref_nc, gpu_nc, &mx_nc);
    (void) cosine_sim(gpu_c, gpu_nc, &mx_diff);
    require(cos_nc > 0.9999 && mx_nc < 5e-3f,
            "dflash2_attn op=2 parity fail: cos=" + std::to_string(cos_nc) + " mx=" + std::to_string(mx_nc));
    require(mx_diff > 1e-3f, "dflash2_attn op=2 unexpectedly identical to causal op=1");
    std::printf("  PASS  dev=%d dflash2_attn op=2 (non-causal): cos=%.6f max_abs=%.3e (diff_vs_causal=%.3e)\n",
                dev, cos_nc, mx_nc, mx_diff);
}

// Minimal GGUF v3 binary writer for live ModuleDFlash2Drafter GPU-vs-CPU parity test.
struct GgufKv {
    std::string key;
    uint32_t type = 0;
    std::vector<uint8_t> val;
};
struct GgufTen {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    std::vector<uint8_t> data;
};
void push_u32(std::vector<uint8_t> &b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void push_i32(std::vector<uint8_t> &b, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    push_u32(b, u);
}
void push_u64(std::vector<uint8_t> &b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void push_f32(std::vector<uint8_t> &b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    push_u32(b, u);
}
void push_str(std::vector<uint8_t> &b, const std::string &s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
void kv_str(std::vector<GgufKv> &kvs, const std::string &k, const std::string &v) {
    GgufKv e{k, 8u, {}};
    push_str(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_u32(std::vector<GgufKv> &kvs, const std::string &k, uint32_t v) {
    GgufKv e{k, 4u, {}};
    push_u32(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_i32(std::vector<GgufKv> &kvs, const std::string &k, int32_t v) {
    GgufKv e{k, 5u, {}};
    push_i32(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_f32(std::vector<GgufKv> &kvs, const std::string &k, float v) {
    GgufKv e{k, 6u, {}};
    push_f32(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_bool(std::vector<GgufKv> &kvs, const std::string &k, bool v) {
    GgufKv e{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}};
    kvs.push_back(std::move(e));
}
void kv_u32_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<uint32_t> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 4u);
    push_u64(e.val, a.size());
    for (uint32_t x : a) push_u32(e.val, x);
    kvs.push_back(std::move(e));
}
void kv_i32_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<int32_t> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 5u);
    push_u64(e.val, a.size());
    for (int32_t x : a) push_i32(e.val, x);
    kvs.push_back(std::move(e));
}
void kv_f32_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<float> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 6u);
    push_u64(e.val, a.size());
    for (float x : a) push_f32(e.val, x);
    kvs.push_back(std::move(e));
}
void kv_str_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<std::string> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 8u);
    push_u64(e.val, a.size());
    for (const auto &s : a) push_str(e.val, s);
    kvs.push_back(std::move(e));
}
void add_f32_ten(std::vector<GgufTen> &ts, const std::string &name, std::vector<uint64_t> dims,
                 const std::vector<float> &vals) {
    GgufTen t;
    t.name = name;
    t.dims = std::move(dims);
    t.type = q4::T_F32;
    t.data.resize(vals.size() * sizeof(float));
    std::memcpy(t.data.data(), vals.data(), t.data.size());
    ts.push_back(std::move(t));
}
void write_gguf(const std::string &path, const std::vector<GgufKv> &kvs, const std::vector<GgufTen> &ts) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(out, 3u);
    push_u64(out, ts.size());
    push_u64(out, kvs.size());
    for (const auto &kv : kvs) {
        push_str(out, kv.key);
        push_u32(out, kv.type);
        out.insert(out.end(), kv.val.begin(), kv.val.end());
    }
    uint64_t off = 0;
    for (const auto &t : ts) {
        push_str(out, t.name);
        push_u32(out, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) push_u64(out, d);
        push_u32(out, t.type);
        push_u64(out, off);
        off = (off + t.data.size() + 31ull) & ~31ull;
    }
    while (out.size() % 32u != 0u) out.push_back(0u);
    for (const auto &t : ts) {
        out.insert(out.end(), t.data.begin(), t.data.end());
        while (out.size() % 32u != 0u) out.push_back(0u);
    }
    std::ofstream f(path, std::ios::binary);
    require(f.good(), "failed to open " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
    require(f.good(), "failed to write " + path);
}

void build_tiny_glm53_and_dflash2(const std::string &glm_path, const std::string &df_path, bool causal) {
    constexpr uint32_t E = 256, V = 64, NL = 2, H = 4, QR = 64, KVR = 128, DK = 64, NFF = 512;
    constexpr uint32_t HC = 2, KDA_HD = 64, CK = 4, IH = 2, ID = 32, KP = 4;
    Rng rng(0x40c5ull);
    auto rand_v = [&](size_t n, float sc) {
        std::vector<float> v(n);
        for (float &x : v) x = rng.normal() * sc;
        return v;
    };
    auto ones_v = [](size_t n) { return std::vector<float>(n, 1.0f); };

    // Build minimal 2-layer glm5-next GGUF (layer 0 KDA dense, layer 1 MLA/DSA dense).
    {
        std::vector<GgufKv> kvs;
        std::vector<GgufTen> ts;
        kv_str(kvs, "general.architecture", "glm5-next");
        kv_str(kvs, "general.name", "tiny-glm53-h40c");
        kv_u32(kvs, "glm5-next.block_count", NL);
        kv_u32(kvs, "glm5-next.leading_dense_block_count", NL);
        kv_u32(kvs, "glm5-next.embedding_length", E);
        kv_u32(kvs, "glm5-next.feed_forward_length", NFF);
        kv_u32(kvs, "glm5-next.expert_feed_forward_length", NFF);
        kv_u32(kvs, "glm5-next.expert_count", 4u);
        kv_u32(kvs, "glm5-next.expert_used_count", 2u);
        kv_u32(kvs, "glm5-next.expert_shared_count", 1u);
        kv_bool(kvs, "glm5-next.expert_weights_norm", true);
        kv_u32(kvs, "glm5-next.attention.head_count", H);
        kv_u32_arr(kvs, "glm5-next.attention.head_count_kv", {0u, 1u});
        kv_u32(kvs, "glm5-next.attention.key_length", KVR);
        kv_u32(kvs, "glm5-next.attention.key_length_mla", DK);
        kv_u32(kvs, "glm5-next.attention.value_length_mla", DK);
        kv_u32(kvs, "glm5-next.attention.q_lora_rank", QR);
        kv_u32(kvs, "glm5-next.attention.kv_lora_rank", KVR);
        kv_u32(kvs, "glm5-next.attention.indexer.head_count", IH);
        kv_u32(kvs, "glm5-next.attention.indexer.key_length", ID);
        kv_u32(kvs, "glm5-next.attention.indexer.kpool", KP);
        kv_u32(kvs, "glm5-next.attention.indexer.top_k", 64u);
        kv_bool(kvs, "glm5-next.attention.indexer.kpool_select_tail", true);
        kv_f32(kvs, "glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
        kv_f32(kvs, "glm5-next.attention.layer_norm_epsilon", 1e-5f);
        kv_u32(kvs, "glm5-next.kda.head_dim", KDA_HD);
        kv_u32(kvs, "glm5-next.ssm.conv_kernel", CK);
        kv_f32(kvs, "glm5-next.kda.gate_lower_bound", -5.0f);
        kv_u32(kvs, "glm5-next.hyper_connection.count", HC);
        kv_u32(kvs, "glm5-next.hyper_connection.sinkhorn_iterations", 4u);
        kv_f32(kvs, "glm5-next.hyper_connection.epsilon", 1e-6f);
        kv_f32_arr(kvs, "glm5-next.swiglu_clamp_exp", {7.0f, 7.0f});
        kv_u32(kvs, "glm5-next.vocab_size", V);
        kv_u32(kvs, "glm5-next.context_length", 512u);
        std::vector<std::string> vocab(V);
        for (uint32_t i = 0; i < V; ++i) vocab[i] = "t" + std::to_string(i);
        kv_str_arr(kvs, "tokenizer.ggml.tokens", vocab);
        kv_str(kvs, "tokenizer.ggml.model", "gpt2");
        kv_u32(kvs, "tokenizer.ggml.eos_token_id", V - 1u);

        add_f32_ten(ts, "token_embd.weight", {E, V}, rand_v(E * V, 0.25f));
        add_f32_ten(ts, "output_norm.weight", {E}, ones_v(E));
        add_f32_ten(ts, "output.weight", {E, V}, rand_v(E * V, 0.25f));

        const uint32_t HC_OUT = HC * HC + 2u * HC;
        for (uint32_t il = 0; il < NL; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            add_f32_ten(ts, p + "attn_norm.weight", {E}, ones_v(E));
            add_f32_ten(ts, p + "ffn_norm.weight", {E}, ones_v(E));
            add_f32_ten(ts, p + "hc_attn_fn.weight", {HC * E, HC_OUT}, rand_v(HC * E * HC_OUT, 0.02f));
            add_f32_ten(ts, p + "hc_attn_base.weight", {HC_OUT}, rand_v(HC_OUT, 0.1f));
            add_f32_ten(ts, p + "hc_attn_scale.weight", {3u}, {0.1f, 0.1f, 0.1f});
            add_f32_ten(ts, p + "hc_ffn_fn.weight", {HC * E, HC_OUT}, rand_v(HC * E * HC_OUT, 0.02f));
            add_f32_ten(ts, p + "hc_ffn_base.weight", {HC_OUT}, rand_v(HC_OUT, 0.1f));
            add_f32_ten(ts, p + "hc_ffn_scale.weight", {3u}, {0.1f, 0.1f, 0.1f});
            add_f32_ten(ts, p + "ffn_gate.weight", {E, NFF}, rand_v(E * NFF, 0.05f));
            add_f32_ten(ts, p + "ffn_up.weight", {E, NFF}, rand_v(E * NFF, 0.05f));
            add_f32_ten(ts, p + "ffn_down.weight", {NFF, E}, rand_v(NFF * E, 0.05f));

            if (il == 0) {
                const uint32_t DI = H * KDA_HD;
                add_f32_ten(ts, p + "attn_q.weight", {E, DI}, rand_v(E * DI, 0.05f));
                add_f32_ten(ts, p + "attn_k.weight", {E, DI}, rand_v(E * DI, 0.05f));
                add_f32_ten(ts, p + "attn_v.weight", {E, DI}, rand_v(E * DI, 0.05f));
                add_f32_ten(ts, p + "attn_output.weight", {DI, E}, rand_v(DI * E, 0.05f));
                add_f32_ten(ts, p + "ssm_conv1d_q.weight", {CK, DI}, rand_v(CK * DI, 0.2f));
                add_f32_ten(ts, p + "ssm_conv1d_k.weight", {CK, DI}, rand_v(CK * DI, 0.2f));
                add_f32_ten(ts, p + "ssm_conv1d_v.weight", {CK, DI}, rand_v(CK * DI, 0.2f));
                add_f32_ten(ts, p + "ssm_f_a.weight", {E, KDA_HD}, rand_v(E * KDA_HD, 0.05f));
                add_f32_ten(ts, p + "ssm_f_b.weight", {KDA_HD, DI}, rand_v(KDA_HD * DI, 0.05f));
                add_f32_ten(ts, p + "ssm_beta.weight", {E, H}, rand_v(E * H, 0.05f));
                add_f32_ten(ts, p + "ssm_a", {H}, std::vector<float>(H, -0.5f));
                add_f32_ten(ts, p + "ssm_dt.bias", {DI}, rand_v(DI, 0.1f));
                add_f32_ten(ts, p + "ssm_g_a.weight", {E, KDA_HD}, rand_v(E * KDA_HD, 0.05f));
                add_f32_ten(ts, p + "ssm_g_b.weight", {KDA_HD, DI}, rand_v(KDA_HD * DI, 0.05f));
                add_f32_ten(ts, p + "ssm_norm.weight", {KDA_HD}, ones_v(KDA_HD));
            } else {
                add_f32_ten(ts, p + "attn_q_a.weight", {E, QR}, rand_v(E * QR, 0.05f));
                add_f32_ten(ts, p + "attn_q_a_norm.weight", {QR}, ones_v(QR));
                add_f32_ten(ts, p + "attn_q_b.weight", {QR, H * DK}, rand_v(QR * H * DK, 0.05f));
                add_f32_ten(ts, p + "attn_kv_a_mqa.weight", {E, KVR}, rand_v(E * KVR, 0.05f));
                add_f32_ten(ts, p + "attn_kv_a_norm.weight", {KVR}, ones_v(KVR));
                add_f32_ten(ts, p + "attn_k_b.weight", {DK, KVR, H}, rand_v(H * KVR * DK, 0.05f));
                add_f32_ten(ts, p + "attn_v_b.weight", {KVR, DK, H}, rand_v(H * DK * KVR, 0.05f));
                add_f32_ten(ts, p + "attn_output.weight", {H * DK, E}, rand_v(H * DK * E, 0.05f));
                add_f32_ten(ts, p + "indexer.k_norm.weight", {ID}, ones_v(ID));
                add_f32_ten(ts, p + "indexer.k_norm.bias", {ID}, rand_v(ID, 0.05f));
                add_f32_ten(ts, p + "indexer.proj.weight", {E, IH}, rand_v(E * IH, 0.05f));
                add_f32_ten(ts, p + "indexer.attn_k.weight", {E, ID}, rand_v(E * ID, 0.05f));
                add_f32_ten(ts, p + "indexer.attn_q_b.weight", {QR, IH * ID}, rand_v(QR * IH * ID, 0.05f));
                add_f32_ten(ts, p + "indexer_compressor_gate.weight", {E, ID}, rand_v(E * ID, 0.05f));
                add_f32_ten(ts, p + "indexer_compressor_ape.weight", {ID, KP}, rand_v(ID * KP, 0.1f));
            }
        }
        write_gguf(glm_path, kvs, ts);
    }

    // Build synthetic DFlash2 GGUF with grouped conv + candidate selector!
    {
        constexpr uint32_t DF_L = 2, DF_H = 4, DF_KV = 2, DF_HD = 64, DF_B = 5;
        constexpr uint32_t CONV_K = 2, CONV_GRP = 32, CONV_G = E / CONV_GRP, SEL_RANK = 32;
        std::vector<GgufKv> kvs;
        std::vector<GgufTen> ts;
        kv_str(kvs, "general.architecture", "dflash");
        kv_u32(kvs, "dflash.block_count", DF_L);
        kv_u32(kvs, "dflash.embedding_length", E);
        kv_u32(kvs, "dflash.feed_forward_length", NFF);
        kv_u32(kvs, "dflash.attention.head_count", DF_H);
        kv_u32(kvs, "dflash.attention.head_count_kv", DF_KV);
        kv_u32(kvs, "dflash.attention.key_length", DF_HD);
        kv_u32(kvs, "dflash.block_size", DF_B);
        kv_u32(kvs, "dflash.attention.sliding_window", 128u);
        kv_f32(kvs, "dflash.rope.freq_base", 10000.0f);
        kv_f32(kvs, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
        kv_u32(kvs, "dflash.conv_kernel_size", CONV_K);
        kv_u32(kvs, "dflash.conv_group_size", CONV_GRP);
        kv_u32(kvs, "dflash.selector_rank", SEL_RANK);
        kv_u32(kvs, "dflash.selector_top_k", 16u);
        kv_bool(kvs, "dflash.attention.causal", causal);
        kv_i32(kvs, "tokenizer.ggml.mask_token_id", 0);
        kv_i32_arr(kvs, "dflash.target_layers", {0, 1});

        add_f32_ten(ts, "fc.weight", {E * 2u, E}, rand_v(E * 2u * E, 0.08f));
        add_f32_ten(ts, "enc.output_norm.weight", {E}, ones_v(E));
        add_f32_ten(ts, "output_norm.weight", {E}, ones_v(E));
        add_f32_ten(ts, "selector_hidden.weight", {E, SEL_RANK}, rand_v(E * SEL_RANK, 0.08f));
        add_f32_ten(ts, "selector_predecessor.weight", {SEL_RANK, V}, rand_v(SEL_RANK * V, 0.08f));
        add_f32_ten(ts, "selector_successor.weight", {SEL_RANK, V}, rand_v(SEL_RANK * V, 0.08f));

        for (uint32_t il = 0; il < DF_L; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            add_f32_ten(ts, p + "attn_norm.weight", {E}, ones_v(E));
            add_f32_ten(ts, p + "ffn_norm.weight", {E}, ones_v(E));
            add_f32_ten(ts, p + "attn_q_norm.weight", {DF_HD}, ones_v(DF_HD));
            add_f32_ten(ts, p + "attn_k_norm.weight", {DF_HD}, ones_v(DF_HD));
            add_f32_ten(ts, p + "attn_conv_base", {E, CONV_K, 2u}, rand_v(2u * CONV_K * E, 0.1f));
            add_f32_ten(ts, p + "ffn_conv_base", {E, CONV_K, 2u}, rand_v(2u * CONV_K * E, 0.1f));
            add_f32_ten(ts, p + "attn_conv_proj.weight", {E, 2u * CONV_K * CONV_G},
                        rand_v(E * 2u * CONV_K * CONV_G, 0.05f));
            add_f32_ten(ts, p + "ffn_conv_proj.weight", {E, 2u * CONV_K * CONV_G},
                        rand_v(E * 2u * CONV_K * CONV_G, 0.05f));
            add_f32_ten(ts, p + "attn_q.weight", {E, DF_H * DF_HD}, rand_v(E * DF_H * DF_HD, 0.08f));
            add_f32_ten(ts, p + "attn_k.weight", {E, DF_KV * DF_HD}, rand_v(E * DF_KV * DF_HD, 0.08f));
            add_f32_ten(ts, p + "attn_v.weight", {E, DF_KV * DF_HD}, rand_v(E * DF_KV * DF_HD, 0.08f));
            add_f32_ten(ts, p + "attn_output.weight", {DF_H * DF_HD, E}, rand_v(DF_H * DF_HD * E, 0.08f));
            add_f32_ten(ts, p + "ffn_gate.weight", {E, NFF}, rand_v(E * NFF, 0.08f));
            add_f32_ten(ts, p + "ffn_up.weight", {E, NFF}, rand_v(E * NFF, 0.08f));
            add_f32_ten(ts, p + "ffn_down.weight", {NFF, E}, rand_v(NFF * E, 0.08f));
        }
        write_gguf(df_path, kvs, ts);
    }
}

void set_env_var(const char *name, const char *val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

void test_module_dflash2_gpu_vs_cpu(const maya_backend_ops_v1 *gpu_ops, int dev, const std::string &tmp_dir) {
    for (bool causal : {false, true}) {
        const std::string glm_path = tmp_dir + "/glm53_" + (causal ? "c" : "nc") + ".gguf";
        const std::string df_path  = tmp_dir + "/dflash2_" + (causal ? "c" : "nc") + ".gguf";
        build_tiny_glm53_and_dflash2(glm_path, df_path, causal);

        auto make_target = [&]() {
            maya::exec::module_backend_options mopt{};
            mopt.model_path   = glm_path;
            mopt.backend_name = "cuda";
            mopt.gpu_ops      = gpu_ops;
            mopt.device_index = dev;
            mopt.n_ctx        = 256;
            mopt.n_seq_max    = 1;
            mopt.repeatable   = true;
            return maya::exec::make_module_backend(mopt);
        };

        auto be_gpu = make_target();
        auto be_cpu = make_target();

        set_env_var("MAYA_DFLASH2_CPU", nullptr);
        maya::draft::ModuleDFlash2Drafter df_gpu(df_path, *be_gpu, 2);
        require(df_gpu.info().gpu_resident, "ModuleDFlash2Drafter expected gpu_resident == true");

        set_env_var("MAYA_DFLASH2_CPU", "1");
        maya::draft::ModuleDFlash2Drafter df_cpu(df_path, *be_cpu, 2);
        set_env_var("MAYA_DFLASH2_CPU", nullptr);
        require(!df_cpu.info().gpu_resident, "ModuleDFlash2Drafter expected gpu_resident == false under MAYA_DFLASH2_CPU=1");

        std::vector<int32_t> hist = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
        const int32_t seq_g = be_gpu->seq_new();
        const int32_t seq_c = be_cpu->seq_new();
        {
            q4::seq_input in{};
            in.tokens = hist.data();
            in.n      = hist.size();
            q4::append_options ao{};
            (void) be_gpu->append(seq_g, in, ao);
            (void) be_cpu->append(seq_c, in, ao);
        }
        df_gpu.begin(hist.data(), hist.size());
        df_cpu.begin(hist.data(), hist.size());

        // Step through 6 decode tokens and verify GPU and CPU drafters propose identical tokens!
        int matches = 0, total_toks = 0;
        double gpu_ms = 0.0, cpu_ms = 0.0;
        for (int step = 0; step < 6; ++step) {
            q4::draft_query qg{};
            qg.be     = be_gpu.get();
            qg.seq    = seq_g;
            qg.hist   = hist.data();
            qg.n_hist = hist.size();
            qg.n_max  = df_gpu.max_draft_tokens();

            q4::draft_query qc = qg;
            qc.be              = be_cpu.get();
            qc.seq             = seq_c;

            q4::draft_proposal pg{}, pc{};
            const auto t0 = std::chrono::steady_clock::now();
            df_gpu.propose(qg, pg);
            const auto t1 = std::chrono::steady_clock::now();
            df_cpu.propose(qc, pc);
            const auto t2 = std::chrono::steady_clock::now();
            gpu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            cpu_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();

            require(pg.tokens.size() == 4u && pc.tokens.size() == 4u, "expected 4 proposed draft tokens");
            for (size_t i = 0; i < pg.tokens.size(); ++i) {
                ++total_toks;
                if (pg.tokens[i] == pc.tokens[i]) ++matches;
            }
            const int32_t nxt = 5 + ((step * 13 + 3) % 50);
            hist.push_back(nxt);
            q4::seq_input in1{};
            in1.tokens = &nxt;
            in1.n      = 1u;
            q4::append_options ao{};
            (void) be_gpu->append(seq_g, in1, ao);
            (void) be_cpu->append(seq_c, in1, ao);
        }
        be_gpu->seq_free(seq_g);
        be_cpu->seq_free(seq_c);
        require(matches == total_toks,
                "ModuleDFlash2Drafter GPU vs CPU token mismatch (" + std::to_string(matches) + "/" +
                    std::to_string(total_toks) + ") causal=" + std::to_string(causal ? 1 : 0));
        std::printf("  PASS  dev=%d ModuleDFlash2Drafter GPU vs CPU (causal=%d, conv+selector): %d/%d exact | GPU=%.2f ms CPU=%.2f ms\n",
                    dev, causal ? 1 : 0, matches, total_toks, gpu_ms, cpu_ms);
    }
}

}  // namespace

int main() {
    try {
        test_gpu_store_q8_metadata();

        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::printf("SKIP: cuda backend not available\n");
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::printf("SKIP: no CUDA devices\n");
            return 77;
        }

        const auto tmp_path = std::filesystem::temp_directory_path() / "maya_h40c_q8_mla_prefill_dflash2";
        std::filesystem::create_directories(tmp_path);
        struct DirGuard {
            std::filesystem::path p;
            ~DirGuard() {
                std::error_code ec;
                std::filesystem::remove_all(p, ec);
            }
        } dg{tmp_path};

        std::vector<int> test_devs = {0};
        for (size_t i = 1; i < devs.size(); ++i) {
            if (devs[i].name != devs[0].name) {
                test_devs.push_back(static_cast<int>(i));
                break;
            }
        }

        for (int dev : test_devs) {
            std::printf("=== H40c Q8/F16 MLA + Tiled Prefill + GPU DFlash2 on dev %d (%s) ===\n",
                        dev, devs[static_cast<size_t>(dev)].name.c_str());
            q4::gpu_backend_options gopt{};
            gopt.devices = {dev};
            auto ops = q4::open_backend(gpu_ops, gopt);
            test_hy4_q8_f16_mla(*ops, 0);
            test_ds4_q8_sparse_attn(*ops, 0);
            test_hy4_and_glm53_head_mm_prefill(*ops, 0);
            test_dflash2_attn_noncausal_op2(*ops, 0);
            ops.reset();
            test_module_dflash2_gpu_vs_cpu(gpu_ops, dev, tmp_path.string());
        }

        const uint64_t live_allocs = maya::e2e::gpu_model::global_live_allocs();
        require(live_allocs == 0u, "GPU device allocation leak detected: " + std::to_string(live_allocs));
        std::printf("ALL H40c REGRESSION TESTS PASSED! (leaks=0)\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
