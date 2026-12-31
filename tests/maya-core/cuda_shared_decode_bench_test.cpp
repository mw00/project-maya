// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// cuda_shared_decode_bench_test.cpp - Phase A.2 parity & microbenchmark suite for shared decode kernels:
//   - Q6_K, Q8_0, Q4_K, BF16 single & multi GEMV (q4k_gemvf_direct, q4k_gemvm, q4k_dec_bf16_v2)
//   - Routed-expert MoE down projection (q4k_moevf_down_cu / q4k_moevf_down_kp) across k_il = 4, 6, 8
//   - Exact/fast parity against canonical path + memory bandwidth & latency measurement.

#include "q4_dev.h"
#include "q4_dev_forward.h"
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
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static void fill_q4_k_row(uint8_t * dst, int n_in, std::mt19937 & rng) {
    const int nb = n_in / 256;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int b = 0; b < nb; ++b) {
        uint8_t * blk = dst + (size_t) b * 144u;
        const uint16_t d    = 0x2c00u;  // 0.0625
        const uint16_t dmin = 0x2800u;  // 0.03125
        std::memcpy(blk + 0, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
        for (int i = 4; i < 16; ++i) blk[i] = (uint8_t) (byte_dist(rng) & 0x3fu);
        for (int i = 16; i < 144; ++i) blk[i] = (uint8_t) byte_dist(rng);
    }
}

static void fill_q6_k_row(uint8_t * dst, int n_in, std::mt19937 & rng) {
    const int nb = n_in / 256;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(-12, 12);
    for (int b = 0; b < nb; ++b) {
        uint8_t * blk = dst + (size_t) b * 210u;
        for (int i = 0; i < 192; ++i) blk[i] = (uint8_t) byte_dist(rng);
        for (int i = 0; i < 16; ++i) blk[192 + i] = (uint8_t) (int8_t) sc_dist(rng);
        const uint16_t d = 0x2800u;  // 0.03125
        std::memcpy(blk + 208, &d, 2);
    }
}

static void fill_q8_0_row(uint8_t * dst, int n_in, std::mt19937 & rng) {
    const int nb = n_in / 32;
    std::uniform_int_distribution<int> q_dist(-64, 64);
    for (int b = 0; b < nb; ++b) {
        uint8_t * blk = dst + (size_t) b * 34u;
        const uint16_t d = 0x2c00u;  // 0.0625
        std::memcpy(blk, &d, 2);
        for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t) (int8_t) q_dist(rng);
    }
}

static void fill_iq4_xs_row(uint8_t * dst, int n_in, std::mt19937 & rng) {
    const int nb = n_in / 256;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int b = 0; b < nb; ++b) {
        uint8_t * blk = dst + (size_t) b * 136u;
        const uint16_t d = 0x2800u;
        std::memcpy(blk + 0, &d, 2);
        const uint16_t shi = 0x5555u;
        std::memcpy(blk + 2, &shi, 2);
        for (int i = 4; i < 136; ++i) blk[i] = (uint8_t) byte_dist(rng);
    }
}

static void fill_iq2_xxs_row(uint8_t * dst, int n_in, std::mt19937 & rng) {
    const int nb = n_in / 256;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int b = 0; b < nb; ++b) {
        uint8_t * blk = dst + (size_t) b * 66u;
        const uint16_t d = 0x2c00u;
        std::memcpy(blk + 0, &d, 2);
        for (int i = 2; i < 66; ++i) blk[i] = (uint8_t) byte_dist(rng);
    }
}

static void fill_bf16_row(uint8_t * dst, int n_in, std::mt19937 & rng) {
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    for (int i = 0; i < n_in; ++i) {
        float    v = fdist(rng);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        uint16_t bf = (uint16_t) (u >> 16);
        std::memcpy(dst + (size_t) i * 2u, &bf, 2);
    }
}

static void fill_matrix(uint32_t type, std::vector<uint8_t> & buf, int n_in, int n_rows, uint32_t seed) {
    const uint64_t rb = q4::row_bytes(type, n_in);
    buf.resize((size_t) rb * (size_t) n_rows);
    std::mt19937 rng(seed);
    for (int r = 0; r < n_rows; ++r) {
        uint8_t * row = buf.data() + (size_t) r * (size_t) rb;
        switch (type) {
            case q4::T_Q4_K:    fill_q4_k_row(row, n_in, rng); break;
            case q4::T_Q6_K:    fill_q6_k_row(row, n_in, rng); break;
            case q4::T_Q8_0:    fill_q8_0_row(row, n_in, rng); break;
            case q4::T_IQ4_XS:  fill_iq4_xs_row(row, n_in, rng); break;
            case q4::T_IQ2_XXS: fill_iq2_xxs_row(row, n_in, rng); break;
            case q4::T_BF16:    fill_bf16_row(row, n_in, rng); break;
            default: throw std::runtime_error("unsupported fill_matrix type");
        }
    }
}

struct ParityStats {
    double cos_sim = 0.0;
    double max_rel = 0.0;
    double max_abs = 0.0;
};

static ParityStats compare_vecs(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = a[i], vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        max_abs = std::max(max_abs, std::abs(va - vb));
        max_ref = std::max(max_ref, std::abs(vb));
    }
    ParityStats st;
    st.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    st.max_abs = max_abs;
    st.max_rel = max_ref > 1e-6 ? max_abs / max_ref : max_abs;
    return st;
}

static const char * type_name(uint32_t t) {
    switch (t) {
        case q4::T_Q4_K:    return "Q4_K";
        case q4::T_Q6_K:    return "Q6_K";
        case q4::T_Q8_0:    return "Q8_0";
        case q4::T_IQ4_XS:  return "IQ4_XS";
        case q4::T_IQ2_XXS: return "IQ2_XXS";
        case q4::T_BF16:    return "BF16";
        default:            return "UNK";
    }
}

static void bench_mm(q4_dev_ops * ops, uint32_t type, int n_in, int n_out, int T, uint32_t fast_cls,
                     const char * label) {
    const uint64_t rb     = q4::row_bytes(type, n_in);
    const size_t   wbytes = (size_t) rb * (size_t) n_out;
    std::vector<uint8_t> h_w;
    fill_matrix(type, h_w, n_in, n_out, 1001u + type * 17u + (uint32_t) n_out);

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<float> h_x((size_t) T * (size_t) n_in);
    for (float & v : h_x) v = fdist(rng);

    void * d_w  = ops->alloc(0, wbytes, q4_mem::device);
    void * d_x  = ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device);
    void * d_yf = ops->alloc(0, (size_t) T * (size_t) n_out * sizeof(float), q4_mem::device);
    void * d_yc = ops->alloc(0, (size_t) T * (size_t) n_out * sizeof(float), q4_mem::device);

    q4_launch l_ref{};
    l_ref.dev       = 0;
    l_ref.queue     = q4_queue_compute;
    l_ref.mode.fast = 0;

    q4_launch l_fast{};
    l_fast.dev           = 0;
    l_fast.queue         = q4_queue_compute;
    l_fast.mode.fast     = 1;
    l_fast.mode.any_fast = 1;
    l_fast.mode.fast_cls = fast_cls;

    ops->copy(l_fast, d_w, h_w.data(), wbytes);
    ops->copy(l_fast, d_x, h_x.data(), h_x.size() * sizeof(float));
    ops->sync(l_fast);

    q4a_mm a{};
    a.w.data      = static_cast<const uint8_t *>(d_w);
    a.w.type      = type;
    a.w.n_in      = n_in;
    a.w.n_out     = n_out;
    a.w.row_bytes = rb;
    a.x           = static_cast<const float *>(d_x);
    a.ldx         = n_in;
    a.T           = T;
    a.ldy         = n_out;

    // Canonical reference
    a.y = static_cast<float *>(d_yc);
    ops->mm(l_ref, a);
    ops->sync(l_ref);

    // Fast path
    a.y = static_cast<float *>(d_yf);
    ops->mm(l_fast, a);
    ops->sync(l_fast);

    std::vector<float> h_yc((size_t) T * (size_t) n_out), h_yf((size_t) T * (size_t) n_out);
    ops->copy(l_fast, h_yc.data(), d_yc, h_yc.size() * sizeof(float));
    ops->copy(l_fast, h_yf.data(), d_yf, h_yf.size() * sizeof(float));
    ops->sync(l_fast);

    const ParityStats st      = compare_vecs(h_yf, h_yc);
    const double      cos_bar = (type == q4::T_BF16) ? 0.999999 : 0.9999;
    if (!(st.cos_sim >= cos_bar)) {
        std::fprintf(stderr, "FAIL mm %s %s [%dx%d] T=%d cos=%.8f max_rel=%.6g\n",
                     label, type_name(type), n_out, n_in, T, st.cos_sim, st.max_rel);
        std::exit(1);
    }

    for (int i = 0; i < 16; ++i) ops->mm(l_fast, a);
    ops->sync(l_fast);

    constexpr int kBatch = 8;
    std::vector<double> us_samples;
    for (int s = 0; s < 12; ++s) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int b = 0; b < kBatch; ++b) ops->mm(l_fast, a);
        ops->sync(l_fast);
        const auto t1 = std::chrono::steady_clock::now();
        us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / kBatch);
    }
    std::sort(us_samples.begin(), us_samples.end());
    const double med_us = us_samples[us_samples.size() / 2];
    const double gbps   = ((double) wbytes / (med_us * 1e-6)) / 1e9;
    std::printf("  MM %-14s %-7s %5dx%-4d T=%d  med=%7.1f us  eff_bw=%6.1f GB/s  cos=%.7f max_rel=%.2e\n",
                label, type_name(type), n_out, n_in, T, med_us, gbps, st.cos_sim, st.max_rel);

    ops->release(0, d_w, q4_mem::device);
    ops->release(0, d_x, q4_mem::device);
    ops->release(0, d_yf, q4_mem::device);
    ops->release(0, d_yc, q4_mem::device);
}

static void bench_mm_multi(q4_dev_ops * ops, uint32_t type, int n_in, int n_out, int T, const char * label) {
    const uint64_t rb     = q4::row_bytes(type, n_in);
    const size_t   wbytes = (size_t) rb * (size_t) n_out;
    std::vector<uint8_t> h_w0, h_w1, h_w2;
    fill_matrix(type, h_w0, n_in, n_out, 3001u + type);
    fill_matrix(type, h_w1, n_in, n_out, 3002u + type);
    fill_matrix(type, h_w2, n_in, n_out, 3003u + type);

    std::mt19937 rng(4040u);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<float> h_x((size_t) T * (size_t) n_in);
    for (float & v : h_x) v = fdist(rng);

    void * d_w[3];
    void * d_y[3];
    void * d_yc[3];
    void * d_x = ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device);
    const size_t ybytes = (size_t) T * (size_t) n_out * sizeof(float);
    for (int i = 0; i < 3; ++i) {
        d_w[i]  = ops->alloc(0, wbytes, q4_mem::device);
        d_y[i]  = ops->alloc(0, ybytes, q4_mem::device);
        d_yc[i] = ops->alloc(0, ybytes, q4_mem::device);
    }

    q4_launch l_ref{};
    l_ref.dev = 0; l_ref.queue = q4_queue_compute; l_ref.mode.fast = 0;
    q4_launch l_fast{};
    l_fast.dev = 0; l_fast.queue = q4_queue_compute; l_fast.mode.fast = 1; l_fast.mode.any_fast = 1;

    ops->copy(l_fast, d_w[0], h_w0.data(), wbytes);
    ops->copy(l_fast, d_w[1], h_w1.data(), wbytes);
    ops->copy(l_fast, d_w[2], h_w2.data(), wbytes);
    ops->copy(l_fast, d_x, h_x.data(), h_x.size() * sizeof(float));
    ops->sync(l_fast);

    q4a_mm a[3]{};
    for (int i = 0; i < 3; ++i) {
        a[i].w.data = static_cast<const uint8_t *>(d_w[i]);
        a[i].w.type = type;
        a[i].w.n_in = n_in;
        a[i].w.n_out = n_out;
        a[i].w.row_bytes = rb;
        a[i].x = static_cast<const float *>(d_x);
        a[i].ldx = n_in;
        a[i].T = T;
        a[i].y = static_cast<float *>(d_yc[i]);
        a[i].ldy = n_out;
        ops->mm(l_ref, a[i]);
        a[i].y = static_cast<float *>(d_y[i]);
    }
    ops->sync(l_ref);

    ops->mm_multi(l_fast, a, 3);
    ops->sync(l_fast);

    double min_cos = 1.0;
    for (int i = 0; i < 3; ++i) {
        std::vector<float> h_c((size_t) T * (size_t) n_out), h_f((size_t) T * (size_t) n_out);
        ops->copy(l_fast, h_c.data(), d_yc[i], ybytes);
        ops->copy(l_fast, h_f.data(), d_y[i], ybytes);
        ops->sync(l_fast);
        const ParityStats st = compare_vecs(h_f, h_c);
        min_cos = std::min(min_cos, st.cos_sim);
    }
    if (!(min_cos >= 0.9999)) {
        std::fprintf(stderr, "FAIL mm_multi %s %s [%dx%d] T=%d min_cos=%.8f\n",
                     label, type_name(type), n_out, n_in, T, min_cos);
        std::exit(1);
    }

    for (int i = 0; i < 16; ++i) ops->mm_multi(l_fast, a, 3);
    ops->sync(l_fast);
    constexpr int kBatch = 8;
    std::vector<double> us_samples;
    for (int s = 0; s < 12; ++s) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int b = 0; b < kBatch; ++b) ops->mm_multi(l_fast, a, 3);
        ops->sync(l_fast);
        const auto t1 = std::chrono::steady_clock::now();
        us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / kBatch);
    }
    std::sort(us_samples.begin(), us_samples.end());
    const double med_us = us_samples[us_samples.size() / 2];
    const double gbps   = ((double) (3u * wbytes) / (med_us * 1e-6)) / 1e9;
    std::printf("  M3 %-14s %-7s 3x%4dx%-4d T=%d  med=%7.1f us  eff_bw=%6.1f GB/s  min_cos=%.7f\n",
                label, type_name(type), n_out, n_in, T, med_us, gbps, min_cos);

    for (int i = 0; i < 3; ++i) {
        ops->release(0, d_w[i], q4_mem::device);
        ops->release(0, d_y[i], q4_mem::device);
        ops->release(0, d_yc[i], q4_mem::device);
    }
    ops->release(0, d_x, q4_mem::device);
}

static void bench_moe_down(q4_dev_ops * ops, uint32_t type, int n_ff, int n_embd, int n_exp, int k_il, int T) {
    const uint64_t rb        = q4::row_bytes(type, n_ff);
    const uint64_t exp_bytes = rb * (uint64_t) n_embd;
    const size_t   tot_w     = (size_t) exp_bytes * (size_t) n_exp;
    std::vector<uint8_t> h_w;
    fill_matrix(type, h_w, n_ff, n_embd * n_exp, 5001u + type * 13u + (uint32_t) k_il);

    std::mt19937 rng(6060u);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<float>   h_act((size_t) T * (size_t) k_il * (size_t) n_ff);
    std::vector<float>   h_wts((size_t) T * (size_t) k_il);
    std::vector<int32_t> h_sel((size_t) T * (size_t) k_il);
    std::vector<float>   h_sh((size_t) T * (size_t) n_embd);
    for (float & v : h_act) v = fdist(rng);
    for (float & v : h_sh) v = fdist(rng);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < k_il; ++j) {
            h_sel[(size_t) t * (size_t) k_il + (size_t) j] = (t * 7 + j * 3) % n_exp;
            h_wts[(size_t) t * (size_t) k_il + (size_t) j] = 1.0f / (float) k_il;
        }
    }

    void * d_w   = ops->alloc(0, tot_w, q4_mem::device);
    void * d_act = ops->alloc(0, h_act.size() * sizeof(float), q4_mem::device);
    void * d_wts = ops->alloc(0, h_wts.size() * sizeof(float), q4_mem::device);
    void * d_sel = ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device);
    void * d_sh  = ops->alloc(0, h_sh.size() * sizeof(float), q4_mem::device);
    void * d_of  = ops->alloc(0, h_sh.size() * sizeof(float), q4_mem::device);
    void * d_oc  = ops->alloc(0, h_sh.size() * sizeof(float), q4_mem::device);

    q4_launch l_ref{};
    l_ref.dev = 0; l_ref.queue = q4_queue_compute; l_ref.mode.fast = 0;
    q4_launch l_fast{};
    l_fast.dev = 0; l_fast.queue = q4_queue_compute;
    l_fast.mode.fast = 1; l_fast.mode.any_fast = 1; l_fast.mode.fast_cls = q4fast_experts;

    ops->copy(l_fast, d_w, h_w.data(), tot_w);
    ops->copy(l_fast, d_act, h_act.data(), h_act.size() * sizeof(float));
    ops->copy(l_fast, d_wts, h_wts.data(), h_wts.size() * sizeof(float));
    ops->copy(l_fast, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
    ops->copy(l_fast, d_sh, h_sh.data(), h_sh.size() * sizeof(float));
    ops->sync(l_fast);

    q4a_moe m{};
    m.down.data          = static_cast<const uint8_t *>(d_w);
    m.down.type          = type;
    m.down.n_in          = n_ff;
    m.down.n_out         = n_embd;
    m.down.row_bytes     = rb;
    m.down.expert_stride = exp_bytes;
    m.gate               = m.down;
    m.gate.n_in          = n_embd;
    m.gate.n_out         = n_ff;
    m.gate.row_bytes     = q4::row_bytes(type, n_embd);
    m.up                 = m.gate;
    m.n_embd             = n_embd;
    m.n_ff               = n_ff;
    m.n_expert           = n_exp;
    m.T                  = T;
    m.k0                 = k_il;
    m.k_il               = k_il;
    m.sel                = static_cast<const int32_t *>(d_sel);
    m.lsel               = k_il;
    m.wts                = static_cast<const float *>(d_wts);
    m.lwt                = k_il;
    m.act                = static_cast<float *>(d_act);
    m.lda                = n_ff;
    m.cur                = static_cast<const float *>(d_sh);
    m.ldx                = n_embd;
    m.sh                 = static_cast<const float *>(d_sh);
    m.ldh                = n_embd;
    m.lane               = static_cast<float *>(d_sh);
    m.ldlane             = n_embd;
    m.ldo                = n_embd;

    m.out = static_cast<float *>(d_oc);
    ops->moe_down(l_ref, m);
    ops->sync(l_ref);

    m.out = static_cast<float *>(d_of);
    ops->moe_down(l_fast, m);
    ops->sync(l_fast);

    std::vector<float> h_oc(h_sh.size()), h_of(h_sh.size());
    ops->copy(l_fast, h_oc.data(), d_oc, h_oc.size() * sizeof(float));
    ops->copy(l_fast, h_of.data(), d_of, h_of.size() * sizeof(float));
    ops->sync(l_fast);

    const ParityStats st = compare_vecs(h_of, h_oc);
    if (!(st.cos_sim >= 0.9999)) {
        std::fprintf(stderr, "FAIL moe_down %s [%dx%d] k=%d T=%d cos=%.8f max_rel=%.6g\n",
                     type_name(type), n_embd, n_ff, k_il, T, st.cos_sim, st.max_rel);
        std::exit(1);
    }

    for (int i = 0; i < 16; ++i) ops->moe_down(l_fast, m);
    ops->sync(l_fast);
    constexpr int kBatch = 8;
    std::vector<double> us_samples;
    for (int s = 0; s < 12; ++s) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int b = 0; b < kBatch; ++b) ops->moe_down(l_fast, m);
        ops->sync(l_fast);
        const auto t1 = std::chrono::steady_clock::now();
        us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / kBatch);
    }
    std::sort(us_samples.begin(), us_samples.end());
    const double med_us     = us_samples[us_samples.size() / 2];
    const double read_bytes = (double) exp_bytes * (double) k_il * (double) T;
    const double gbps       = (read_bytes / (med_us * 1e-6)) / 1e9;
    std::printf("  MD %-7s %4dx%-4d k=%d T=%d  med=%7.1f us  eff_bw=%6.1f GB/s  cos=%.7f max_rel=%.2e\n",
                type_name(type), n_embd, n_ff, k_il, T, med_us, gbps, st.cos_sim, st.max_rel);

    ops->release(0, d_w, q4_mem::device);
    ops->release(0, d_act, q4_mem::device);
    ops->release(0, d_wts, q4_mem::device);
    ops->release(0, d_sel, q4_mem::device);
    ops->release(0, d_sh, q4_mem::device);
    ops->release(0, d_of, q4_mem::device);
    ops->release(0, d_oc, q4_mem::device);
}

}  // namespace

int main() {
    const maya_backend_ops_v1 * gpu_ops = maya_gpu_ops_v1();
    if (!gpu_ops) {
        std::fprintf(stderr, "SKIP q4_test_shared_decode_bench: no GPU backend\n");
        return 77;
    }
    const auto devs = q4::probe_backend(gpu_ops);
    if (devs.empty()) {
        std::fprintf(stderr, "SKIP q4_test_shared_decode_bench: 0 GPUs visible\n");
        return 77;
    }

    q4::gpu_backend_options opt{};
    opt.devices    = {0};
    opt.repeatable = false;
    auto ops       = q4::open_backend(gpu_ops, opt);
    ops->reserve_fast(0, 32ull << 20);

    const q4_dev_info info = ops->info(0);
    std::printf("q4_test_shared_decode_bench on dev[0] %s (%s, CUs=%d, free=%lluMiB):\n",
                info.name.c_str(), info.arch.c_str(), info.n_cu,
                (unsigned long long) (info.mem_free >> 20));

    // 1. Q6_K single & multi (lm_head, attn, small/medium n_out)
    bench_mm(ops.get(), q4::T_Q6_K, 2048, 512, 1, 0, "small_nout");
    bench_mm(ops.get(), q4::T_Q6_K, 4096, 4096, 1, 0, "square_4k");
    bench_mm(ops.get(), q4::T_Q6_K, 4096, 4096, 4, 0, "square_4k");
    bench_mm(ops.get(), q4::T_Q6_K, 4096, 4096, 8, 0, "square_4k");
    bench_mm(ops.get(), q4::T_Q6_K, 2048, 32768, 1, q4fast_head, "lm_head_32k");
    bench_mm_multi(ops.get(), q4::T_Q6_K, 4096, 2048, 1, "qkv_3x2k");
    bench_mm_multi(ops.get(), q4::T_Q6_K, 4096, 2048, 8, "qkv_3x2k");

    // 2. Q8_0 single & multi (including n_in=768 non-256-multiple and small/large n_out)
    bench_mm(ops.get(), q4::T_Q8_0, 768, 2048, 1, 0, "nc_768");
    bench_mm(ops.get(), q4::T_Q8_0, 2048, 512, 1, 0, "small_nout");
    bench_mm(ops.get(), q4::T_Q8_0, 4096, 4096, 1, 0, "square_4k");
    bench_mm(ops.get(), q4::T_Q8_0, 4096, 4096, 4, 0, "square_4k");
    bench_mm(ops.get(), q4::T_Q8_0, 4096, 4096, 8, 0, "square_4k");
    bench_mm(ops.get(), q4::T_Q8_0, 2048, 32768, 1, q4fast_head, "lm_head_32k");
    bench_mm_multi(ops.get(), q4::T_Q8_0, 4096, 2048, 1, "qkv_3x2k");

    // 3. BF16 single & multi (including 4-pass n_in=8192 and lm_head)
    bench_mm(ops.get(), q4::T_BF16, 2048, 2048, 1, 0, "sq_2k");
    bench_mm(ops.get(), q4::T_BF16, 4096, 512, 1, 0, "kv_512");
    bench_mm(ops.get(), q4::T_BF16, 4096, 4096, 1, 0, "sq_4k");
    bench_mm(ops.get(), q4::T_BF16, 4096, 4096, 4, 0, "sq_4k");
    bench_mm(ops.get(), q4::T_BF16, 8192, 2048, 1, 0, "wide_8k");
    bench_mm(ops.get(), q4::T_BF16, 2048, 32768, 1, q4fast_head, "lm_head_32k");
    bench_mm_multi(ops.get(), q4::T_BF16, 4096, 2048, 1, "qkv_3x2k");

    // 4. Q4_K T=1, 4, 8
    bench_mm(ops.get(), q4::T_Q4_K, 4096, 4096, 1, 0, "square_4k");
    bench_mm(ops.get(), q4::T_Q4_K, 4096, 4096, 8, 0, "square_4k");

    // 5. MoE down projection (k_il = 4, 6, 8 across Q4_K, Q6_K, Q8_0, IQ4_XS, IQ2_XXS)
    bench_moe_down(ops.get(), q4::T_Q4_K,    1536, 2048, 16, 4, 1);
    bench_moe_down(ops.get(), q4::T_Q4_K,    1536, 2048, 16, 6, 1);
    bench_moe_down(ops.get(), q4::T_Q4_K,    1536, 2048, 16, 8, 1);
    bench_moe_down(ops.get(), q4::T_Q6_K,    1536, 2048, 16, 6, 1);
    bench_moe_down(ops.get(), q4::T_Q6_K,    1536, 2048, 16, 8, 1);
    bench_moe_down(ops.get(), q4::T_Q8_0,    1536, 2048, 16, 6, 1);
    bench_moe_down(ops.get(), q4::T_IQ4_XS,  1536, 2048, 16, 6, 1);
    bench_moe_down(ops.get(), q4::T_IQ4_XS,  1536, 2048, 16, 8, 1);
    bench_moe_down(ops.get(), q4::T_IQ2_XXS, 1536, 2048, 16, 8, 1);
    bench_moe_down(ops.get(), q4::T_Q6_K,    1536, 2048, 16, 6, 4);

    std::printf("q4_test_shared_decode_bench: ALL PASSED\n");
    return 0;
}
