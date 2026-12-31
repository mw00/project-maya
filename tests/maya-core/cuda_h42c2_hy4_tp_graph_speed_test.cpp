// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h42c2_hy4_tp_graph_speed_test.cpp - Regression suite for H42c2 (9-GPU Hy4 throughput parity):
//   1. Device-side P2P push-sync AllReduce (T=1 & T=8 sizes) + P2P-push RS+AG AllReduce (n >= 16384):
//      bit-exact fixed-order BF16 parity across all ranks vs host reference.
//   2. Direct Hy4 fast kernels vs canonical reference:
//      - Grouped-Head Split-K MLA decode/verify (H=4 & H=8, KL=512, ROT=64, Q8/F16/F32 KV, sinks):
//        matches canonical within tolerance AND T=1 == T=4 verify window bit-exact!
//      - Tensor-Core Flash-MLA prefill (T=32, T=64, Q8 KV) vs canonical reference.
//      - Warp-per-pool ix_score (ID=128, IH=16) vs canonical reference.
//      - Zero-barrier warp32 moe_route (NE=512, top_k=16) bit-exact vs canonical reference.
//      - Head MM Q8_0 TC prefill (T=32) and fast F16 (T=4) vs canonical reference.
//   3. End-to-end 3-GPU Hy4 (TP=2 + Lead head_helper) with H_l=4, KL=512, ROT=64, sharded shexp,
//      BF16 router upload, batched T=32 prefill, TP trunk CUDA Graph capture/replay (T=1 & T=4 verify),
//      and 0 live GPU leaks.

#include "gpu/q4a_hy4.h"
#include "gpu/q4a_moe.h"
#include "q4_dev.h"

#include <random>
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/client.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/loader/modules.h"

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const std::string &msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg.c_str());
    } else {
        std::printf("  PASS  %s\n", msg.c_str());
    }
}

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("h42c2_test: " + msg);
}

uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_f16_host(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

double det_val(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x1234567ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

std::vector<uint8_t> quant_q8_0(const std::vector<float> &src) {
    const size_t nb = src.size() / 32u;
    std::vector<uint8_t> out(nb * 34u, 0u);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (size_t k = 0; k < 32u; ++k) amax = std::max(amax, std::fabs(src[b * 32u + k]));
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const uint16_t dh = f32_to_f16_host(d);
        uint8_t *dst = out.data() + b * 34u;
        std::memcpy(dst, &dh, 2u);
        for (size_t k = 0; k < 32u; ++k) {
            int q = static_cast<int>(std::nearbyint(src[b * 32u + k] * inv));
            q = std::max(-127, std::min(127, q));
            dst[2u + k] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
    return out;
}

void test_tp_allreduce_modes(q4_dev_ops &ops, const std::vector<int> &devs) {
    std::printf("\n[1] TP AllReduce: device-side P2P push-sync/hier (T=1 & T=8) + RS+AG (65536) + 4-stripe DMA (131072)\n");
    const size_t W = devs.size();
    maya::exec::MultiGpuAllReduce comm(ops, devs, /*root_rank=*/0, /*repeatable=*/false,
                                       /*max_floats=*/131072u, maya::exec::TpAllReduceTransport::Auto);

    const std::vector<uint64_t> sizes = {3072u, 24576u, 65536u, 131072u};
    for (uint64_t nf : sizes) {
        std::vector<std::vector<float>> h_in(W, std::vector<float>(nf));
        std::vector<float> ref(nf, 0.0f);
        for (size_t r = 0; r < W; ++r) {
            for (uint64_t i = 0; i < nf; ++i) {
                h_in[r][i] = static_cast<float>(det_val(0x1000ull + r * 97ull + nf, i) * 2.5);
                ref[i] += bf16_to_f32(f32_to_bf16_rne(h_in[r][i]));
            }
        }
        std::vector<void *> d_in(W, nullptr);
        std::vector<void *> d_out(W, nullptr);
        std::vector<const float *> p_in(W, nullptr);
        std::vector<float *> p_out(W, nullptr);
        const size_t bytes = static_cast<size_t>(nf) * sizeof(float);
        for (size_t r = 0; r < W; ++r) {
            d_in[r]  = ops.alloc(devs[r], bytes, q4_mem::device);
            d_out[r] = ops.alloc(devs[r], bytes, q4_mem::device);
            p_in[r]  = static_cast<const float *>(d_in[r]);
            p_out[r] = static_cast<float *>(d_out[r]);
            ops.copy(q4_launch{devs[r], q4_queue_compute, {}}, d_in[r], h_in[r].data(), bytes);
        }

        const bool use_dev_sync = (nf <= 32768u) && comm.supports_device_sync_rank(nf);
        if (use_dev_sync) {
            for (size_t r = 0; r < W; ++r) {
                const bool ok = comm.all_reduce_bf16_rank(r, q4_launch{devs[r], q4_queue_compute, {}},
                                                          p_in[r], p_out[r], nf);
                require(ok, "all_reduce_bf16_rank failed");
            }
        } else {
            comm.all_reduce_bf16(p_in, p_out, nf);
        }

        float worst = 0.0f;
        double min_cos = 1.0;
        bool all_ranks_equal = true;
        std::vector<float> out0(nf);
        for (size_t r = 0; r < W; ++r) {
            std::vector<float> got(nf);
            ops.copy(q4_launch{devs[r], q4_queue_compute, {}}, got.data(), d_out[r], bytes);
            ops.sync(q4_launch{devs[r], q4_queue_compute, {}});
            worst = std::max(worst, max_abs_diff(got, ref));
            min_cos = std::min(min_cos, cosine_sim(got, ref));
            if (r == 0) out0 = got;
            else if (std::memcmp(out0.data(), got.data(), bytes) != 0) all_ranks_equal = false;
            ops.release(devs[r], d_in[r], q4_mem::device);
            ops.release(devs[r], d_out[r], q4_mem::device);
        }
        const float tol_abs = (nf >= 65536u) ? 0.12f : 0.08f;
        check(all_ranks_equal && min_cos > 0.9999 && worst < tol_abs,
              std::string(use_dev_sync ? "device-sync/hier" : "rs+ag/dma") + " AllReduce n=" + std::to_string(nf) +
                  " bit-identical across " + std::to_string(W) + " ranks (cos=" + std::to_string(min_cos) +
                  ", max_abs=" + std::to_string(worst) + ")");
    }

    // 1b. Fused device-side P2P AllReduce + iHC post-norm scatter (T=1 and T=4, E=3072, HC=4):
    //     Verify exact parity against separate AllReduce + q4_hy4_hc_post_norm AND T=1 == T=4 bit-exactness!
    if (comm.supports_device_sync_rank(4u * 3072u)) {
        const uint32_t E = 3072u, HC = 4u, T = 4u;
        const float eps = 1e-5f;
        const uint64_t nf = static_cast<uint64_t>(T) * E;
        std::vector<std::vector<float>> h_in(W, std::vector<float>(nf));
        std::vector<float> h_streams_init(static_cast<size_t>(T) * HC * E);
        std::vector<float> h_post(static_cast<size_t>(T) * HC);
        std::vector<float> h_nw(E);
        for (size_t r = 0; r < W; ++r) {
            for (uint64_t i = 0; i < nf; ++i) {
                h_in[r][i] = static_cast<float>(det_val(0x1800ull + r * 53ull, i) * 1.3);
            }
        }
        for (size_t i = 0; i < h_streams_init.size(); ++i)
            h_streams_init[i] = static_cast<float>(det_val(0x1900ull, i) * 0.7);
        for (size_t i = 0; i < h_post.size(); ++i)
            h_post[i] = 0.5f + static_cast<float>(std::fabs(det_val(0x1a00ull, i)));
        for (size_t i = 0; i < E; ++i)
            h_nw[i] = 0.8f + static_cast<float>(det_val(0x1b00ull, i) * 0.3);

        // Compute CPU reference on rank-ordered BF16 reduced vector.
        std::vector<float> ref_streams = h_streams_init;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> y(E, 0.0f);
            double ss = 0.0;
            for (uint32_t d = 0; d < E; ++d) {
                float acc = 0.0f;
                for (size_t r = 0; r < W; ++r) acc += bf16_to_f32(f32_to_bf16_rne(h_in[r][t * E + d]));
                y[d] = acc;
                ss += static_cast<double>(acc) * static_cast<double>(acc);
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / E) + eps);
            for (uint32_t s = 0; s < HC; ++s) {
                const float pv = h_post[t * HC + s];
                for (uint32_t d = 0; d < E; ++d) {
                    ref_streams[(t * HC + s) * E + d] += (y[d] * inv * h_nw[d]) * pv;
                }
            }
        }

        std::vector<void *> d_in(W), d_y(W), d_st(W), d_post(W), d_nw(W), d_st1(W);
        const size_t y_b  = static_cast<size_t>(nf) * sizeof(float);
        const size_t st_b = h_streams_init.size() * sizeof(float);
        const size_t p_b  = h_post.size() * sizeof(float);
        const size_t nw_b = E * sizeof(float);
        for (size_t r = 0; r < W; ++r) {
            q4_launch lr{devs[r], q4_queue_compute, {}};
            d_in[r]   = ops.alloc(devs[r], y_b, q4_mem::device);
            d_y[r]    = ops.alloc(devs[r], y_b, q4_mem::device);
            d_st[r]   = ops.alloc(devs[r], st_b, q4_mem::device);
            d_st1[r]  = ops.alloc(devs[r], st_b, q4_mem::device);
            d_post[r] = ops.alloc(devs[r], p_b, q4_mem::device);
            d_nw[r]   = ops.alloc(devs[r], nw_b, q4_mem::device);
            ops.copy(lr, d_in[r], h_in[r].data(), y_b);
            ops.copy(lr, d_st[r], h_streams_init.data(), st_b);
            ops.copy(lr, d_st1[r], h_streams_init.data(), st_b);
            ops.copy(lr, d_post[r], h_post.data(), p_b);
            ops.copy(lr, d_nw[r], h_nw.data(), nw_b);
        }

        // Batched T=4 fused call
        for (size_t r = 0; r < W; ++r) {
            const bool ok = comm.all_reduce_bf16_rank_hc(
                r, q4_launch{devs[r], q4_queue_compute, {}},
                static_cast<const float *>(d_in[r]), static_cast<float *>(d_y[r]), nf,
                static_cast<float *>(d_st[r]), static_cast<const float *>(d_post[r]),
                static_cast<const float *>(d_nw[r]), E, static_cast<int32_t>(HC), eps);
            require(ok, "all_reduce_bf16_rank_hc T=4 failed");
        }
        // Separate T=1 fused calls per token
        for (uint32_t t = 0; t < T; ++t) {
            for (size_t r = 0; r < W; ++r) {
                const bool ok = comm.all_reduce_bf16_rank_hc(
                    r, q4_launch{devs[r], q4_queue_compute, {}},
                    static_cast<const float *>(d_in[r]) + static_cast<size_t>(t) * E,
                    static_cast<float *>(d_y[r]) + static_cast<size_t>(t) * E, E,
                    static_cast<float *>(d_st1[r]) + static_cast<size_t>(t) * HC * E,
                    static_cast<const float *>(d_post[r]) + static_cast<size_t>(t) * HC,
                    static_cast<const float *>(d_nw[r]), E, static_cast<int32_t>(HC), eps);
                require(ok, "all_reduce_bf16_rank_hc T=1 failed");
            }
        }

        std::vector<float> got_t4(h_streams_init.size()), got_t1(h_streams_init.size());
        ops.copy(q4_launch{devs[0], q4_queue_compute, {}}, got_t4.data(), d_st[0], st_b);
        ops.copy(q4_launch{devs[0], q4_queue_compute, {}}, got_t1.data(), d_st1[0], st_b);
        for (size_t r = 0; r < W; ++r) ops.sync(q4_launch{devs[r], q4_queue_compute, {}});
        const float mad_ref = max_abs_diff(got_t4, ref_streams);
        const double cos_ref = cosine_sim(got_t4, ref_streams);
        const float mad_14  = max_abs_diff(got_t4, got_t1);
        bool hc_ranks_eq = true;
        for (size_t r = 1; r < W; ++r) {
            std::vector<float> gr(h_streams_init.size());
            ops.copy(q4_launch{devs[r], q4_queue_compute, {}}, gr.data(), d_st[r], st_b);
            ops.sync(q4_launch{devs[r], q4_queue_compute, {}});
            if (std::memcmp(got_t4.data(), gr.data(), st_b) != 0) hc_ranks_eq = false;
        }
        check(hc_ranks_eq && cos_ref > 0.9999 && mad_ref < 0.05f,
              "Fused P2P AllReduce+hc_post_norm T=4 E=3072 matches CPU ref & bit-identical across ranks (cos=" +
                  std::to_string(cos_ref) + ", max_abs=" + std::to_string(mad_ref) + ")");
        check(mad_14 == 0.0f, "Fused P2P AllReduce+hc_post_norm T=4 == T=1 BIT-EXACT (max_abs=" +
                                  std::to_string(mad_14) + ")");
        for (size_t r = 0; r < W; ++r) {
            ops.release(devs[r], d_in[r], q4_mem::device);
            ops.release(devs[r], d_y[r], q4_mem::device);
            ops.release(devs[r], d_st[r], q4_mem::device);
            ops.release(devs[r], d_st1[r], q4_mem::device);
            ops.release(devs[r], d_post[r], q4_mem::device);
            ops.release(devs[r], d_nw[r], q4_mem::device);
        }
    }
}

void test_hy4_fast_kernels(q4_dev_ops &ops, int dev) {
    std::printf("\n[2] Direct Hy4 fast kernels on dev %d (Split-K MLA, Flash-MLA TC, ix_score, warp32 route, head_mm)\n",
                dev);
    q4_launch l_exact{dev, q4_queue_compute, {}};
    l_exact.mode.fast        = 0;
    l_exact.mode.prompt_fast = 0;
    q4_launch l_fast{dev, q4_queue_compute, {}};
    l_fast.mode.fast         = 1;
    l_fast.mode.prompt_fast  = 1;

    // 2a. Split-K MLA decode/verify for H=4 and H=8 with Q8 KV + sinks (T=1 vs T=4 bit-exact!).
    for (int H : {4, 8}) {
        const int KL = 512, ROT = 64, KR = KL + ROT, KM = 256;
        const int kv_cap = 256, seq_len = 160, T_ver = 4;
        const size_t q8_stride = (static_cast<size_t>(KR) + 5u) & ~static_cast<size_t>(3u);

        std::vector<uint8_t> h_kv(static_cast<size_t>(kv_cap) * q8_stride, 0u);
        for (int j = 0; j < seq_len; ++j) {
            uint8_t *row = h_kv.data() + static_cast<size_t>(j) * q8_stride;
            const uint16_t sf_l = f32_to_f16_host(0.015f);
            const uint16_t sf_r = f32_to_f16_host(0.020f);
            for (int d = 0; d < KR; ++d) {
                int qv = static_cast<int>(std::nearbyint(det_val(0x2000ull + j * 13ull, d) * 90.0));
                qv = std::max(-127, std::min(127, qv));
                row[d] = static_cast<uint8_t>(static_cast<int8_t>(qv));
            }
            row[KR + 0] = static_cast<uint8_t>(sf_l & 0xffu);
            row[KR + 1] = static_cast<uint8_t>(sf_l >> 8);
            row[KR + 2] = static_cast<uint8_t>(sf_r & 0xffu);
            row[KR + 3] = static_cast<uint8_t>(sf_r >> 8);
        }
        std::vector<float> h_q(static_cast<size_t>(T_ver) * H * KR);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = static_cast<float>(det_val(0x3000ull + H, i) * 0.6);
        std::vector<float> h_sinks(H);
        for (int h = 0; h < H; ++h) h_sinks[h] = static_cast<float>(det_val(0x3500ull, h));

        void *d_kv      = ops.alloc(dev, h_kv.size(), q4_mem::device);
        void *d_q       = ops.alloc(dev, h_q.size() * sizeof(float), q4_mem::device);
        void *d_sinks   = ops.alloc(dev, h_sinks.size() * sizeof(float), q4_mem::device);
        void *d_out_ref = ops.alloc(dev, static_cast<size_t>(T_ver) * H * KL * sizeof(float), q4_mem::device);
        void *d_out_sk  = ops.alloc(dev, static_cast<size_t>(T_ver) * H * KL * sizeof(float), q4_mem::device);
        void *d_out_t1  = ops.alloc(dev, static_cast<size_t>(H) * KL * sizeof(float), q4_mem::device);
        void *d_scr     = ops.alloc(dev, static_cast<size_t>(T_ver) * 256u * 516u * sizeof(float), q4_mem::device);

        ops.copy(l_fast, d_kv, h_kv.data(), h_kv.size());
        ops.copy(l_fast, d_q, h_q.data(), h_q.size() * sizeof(float));
        ops.copy(l_fast, d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float));

        q4a_hy4 a{};
        a.op         = q4_hy4_mla_attn;
        a.T          = T_ver;
        a.H          = H;
        a.KM         = KM;
        a.KL         = KL;
        a.ROT        = ROT;
        a.N_SWA      = 0;
        a.pos0       = seq_len - T_ver;
        a.kv_fmt     = 3;
        a.kv_cap     = kv_cap;
        a.mode       = 0;
        a.attn_scale = 1.0f / std::sqrt(static_cast<float>(KM));
        a.x          = static_cast<const float *>(d_q);
        a.state      = static_cast<float *>(d_kv);
        a.w          = static_cast<const float *>(d_sinks);
        a.out        = static_cast<float *>(d_out_ref);
        ops.hy4_ext(l_exact, a);

        a.scratch = static_cast<float *>(d_scr);
        a.out     = static_cast<float *>(d_out_sk);
        ops.hy4_ext(l_fast, a);

        // Run T=1 at each token of the T=4 verify window and assert 0-bit difference!
        std::vector<float> h_ref(static_cast<size_t>(T_ver) * H * KL);
        std::vector<float> h_sk(static_cast<size_t>(T_ver) * H * KL);
        std::vector<float> h_t1(static_cast<size_t>(T_ver) * H * KL);
        ops.copy(l_fast, h_ref.data(), d_out_ref, h_ref.size() * sizeof(float));
        ops.copy(l_fast, h_sk.data(), d_out_sk, h_sk.size() * sizeof(float));

        for (int t = 0; t < T_ver; ++t) {
            q4a_hy4 a1 = a;
            a1.T       = 1;
            a1.pos0    = (seq_len - T_ver) + t;
            a1.x       = static_cast<const float *>(d_q) + static_cast<size_t>(t) * H * KR;
            a1.out     = static_cast<float *>(d_out_t1);
            ops.hy4_ext(l_fast, a1);
            ops.copy(l_fast, h_t1.data() + static_cast<size_t>(t) * H * KL, d_out_t1,
                     static_cast<size_t>(H) * KL * sizeof(float));
        }
        ops.sync(l_fast);

        const float d_ref = max_abs_diff(h_ref, h_sk);
        const float d_ver = max_abs_diff(h_t1, h_sk);
        const double cos_ref = cosine_sim(h_ref, h_sk);
        check(cos_ref > 0.99999 && d_ref < 1e-4f,
              "Split-K MLA H=" + std::to_string(H) + " Q8 KV matches canonical (cos=" +
                  std::to_string(cos_ref) + ", max_abs=" + std::to_string(d_ref) + ")");
        check(d_ver == 0.0f, "Split-K MLA H=" + std::to_string(H) + " T=1 == T=4 verify window bit-exact (max_abs=" +
                                 std::to_string(d_ver) + ")");

        ops.release(dev, d_kv, q4_mem::device);
        ops.release(dev, d_q, q4_mem::device);
        ops.release(dev, d_sinks, q4_mem::device);
        ops.release(dev, d_out_ref, q4_mem::device);
        ops.release(dev, d_out_sk, q4_mem::device);
        ops.release(dev, d_out_t1, q4_mem::device);
        ops.release(dev, d_scr, q4_mem::device);
    }

    // 2b. Flash-MLA TC prefill (T=32 & T=64, H=4, Q8 KV) vs canonical.
    for (int T_pf : {32, 64}) {
        const int H = 4, KL = 512, ROT = 64, KR = KL + ROT, KM = 256;
        const size_t q8_stride = (static_cast<size_t>(KR) + 5u) & ~static_cast<size_t>(3u);
        std::vector<uint8_t> h_kv(static_cast<size_t>(T_pf) * q8_stride, 0u);
        for (int j = 0; j < T_pf; ++j) {
            uint8_t *row = h_kv.data() + static_cast<size_t>(j) * q8_stride;
            const uint16_t sf = f32_to_f16_host(0.018f);
            for (int d = 0; d < KR; ++d) {
                int qv = static_cast<int>(std::nearbyint(det_val(0x4100ull + j * 17ull, d) * 80.0));
                qv = std::max(-127, std::min(127, qv));
                row[d] = static_cast<uint8_t>(static_cast<int8_t>(qv));
            }
            row[KR + 0] = static_cast<uint8_t>(sf & 0xffu);
            row[KR + 1] = static_cast<uint8_t>(sf >> 8);
            row[KR + 2] = static_cast<uint8_t>(sf & 0xffu);
            row[KR + 3] = static_cast<uint8_t>(sf >> 8);
        }
        std::vector<float> h_q(static_cast<size_t>(T_pf) * H * KR);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = static_cast<float>(det_val(0x4200ull + T_pf, i) * 0.5);

        void *d_kv  = ops.alloc(dev, h_kv.size(), q4_mem::device);
        void *d_q   = ops.alloc(dev, h_q.size() * sizeof(float), q4_mem::device);
        void *d_ref = ops.alloc(dev, static_cast<size_t>(T_pf) * H * KL * sizeof(float), q4_mem::device);
        void *d_tc  = ops.alloc(dev, static_cast<size_t>(T_pf) * H * KL * sizeof(float), q4_mem::device);
        ops.copy(l_fast, d_kv, h_kv.data(), h_kv.size());
        ops.copy(l_fast, d_q, h_q.data(), h_q.size() * sizeof(float));

        q4a_hy4 a{};
        a.op = q4_hy4_mla_attn; a.T = T_pf; a.H = H; a.KM = KM; a.KL = KL; a.ROT = ROT;
        a.N_SWA = 0; a.pos0 = 0; a.kv_fmt = 3; a.kv_cap = T_pf; a.mode = 0;
        a.attn_scale = 1.0f / std::sqrt(static_cast<float>(KM));
        a.x = static_cast<const float *>(d_q); a.state = static_cast<float *>(d_kv);
        a.out = static_cast<float *>(d_ref);
        ops.hy4_ext(l_exact, a);
        a.out = static_cast<float *>(d_tc);
        ops.hy4_ext(l_fast, a);

        std::vector<float> href(static_cast<size_t>(T_pf) * H * KL), htc(static_cast<size_t>(T_pf) * H * KL);
        ops.copy(l_fast, href.data(), d_ref, href.size() * sizeof(float));
        ops.copy(l_fast, htc.data(), d_tc, htc.size() * sizeof(float));
        ops.sync(l_fast);
        const double cos = cosine_sim(href, htc);
        const float mad  = max_abs_diff(href, htc);
        check(cos > 0.9999 && mad < 5e-3f,
              "Flash-MLA TC prefill T=" + std::to_string(T_pf) + " matches canonical (cos=" +
                  std::to_string(cos) + ", max_abs=" + std::to_string(mad) + ")");
        ops.release(dev, d_kv, q4_mem::device);
        ops.release(dev, d_q, q4_mem::device);
        ops.release(dev, d_ref, q4_mem::device);
        ops.release(dev, d_tc, q4_mem::device);
    }

    // 2c. Warp-per-pool ix_score (ID=128, IH=16, n_pools=64, T=4).
    {
        const int T = 4, IH = 16, ID = 128, NP = 64, KP = 4;
        std::vector<float> h_iq(T * IH * ID), h_wt(T * IH), h_pk(NP * ID);
        for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = static_cast<float>(det_val(0x5000ull, i));
        for (size_t i = 0; i < h_wt.size(); ++i) h_wt[i] = static_cast<float>(det_val(0x5100ull, i));
        for (size_t i = 0; i < h_pk.size(); ++i) h_pk[i] = static_cast<float>(det_val(0x5200ull, i));
        void *d_iq  = ops.alloc(dev, h_iq.size() * sizeof(float), q4_mem::device);
        void *d_wt  = ops.alloc(dev, h_wt.size() * sizeof(float), q4_mem::device);
        void *d_pk  = ops.alloc(dev, h_pk.size() * sizeof(float), q4_mem::device);
        void *d_s1  = ops.alloc(dev, T * NP * sizeof(float), q4_mem::device);
        void *d_s2  = ops.alloc(dev, T * NP * sizeof(float), q4_mem::device);
        ops.copy(l_fast, d_iq, h_iq.data(), h_iq.size() * sizeof(float));
        ops.copy(l_fast, d_wt, h_wt.data(), h_wt.size() * sizeof(float));
        ops.copy(l_fast, d_pk, h_pk.data(), h_pk.size() * sizeof(float));

        q4a_hy4 a{};
        a.op = q4_hy4_ix_score; a.T = T; a.IH = IH; a.ID = ID; a.KPOOL = KP; a.n_pools = NP; a.pos0 = 200;
        a.attn_scale = 1.0f / std::sqrt(static_cast<float>(ID * IH));
        a.x = static_cast<const float *>(d_iq); a.x2 = static_cast<const float *>(d_wt);
        a.state2 = static_cast<float *>(d_pk); a.scores = static_cast<float *>(d_s1);
        ops.hy4_ext(l_exact, a);
        a.scores = static_cast<float *>(d_s2);
        ops.hy4_ext(l_fast, a);
        std::vector<float> s1(T * NP), s2(T * NP);
        ops.copy(l_fast, s1.data(), d_s1, s1.size() * sizeof(float));
        ops.copy(l_fast, s2.data(), d_s2, s2.size() * sizeof(float));
        ops.sync(l_fast);
        float mad = 0.0f;
        for (size_t i = 0; i < s1.size(); ++i) {
            if (s1[i] == -FLT_MAX && s2[i] == -FLT_MAX) continue;
            mad = std::max(mad, std::fabs(s1[i] - s2[i]));
        }
        check(mad < 1e-4f, "Warp-per-pool ix_score matches canonical (max_abs=" + std::to_string(mad) + ")");
        ops.release(dev, d_iq, q4_mem::device);
        ops.release(dev, d_wt, q4_mem::device);
        ops.release(dev, d_pk, q4_mem::device);
        ops.release(dev, d_s1, q4_mem::device);
        ops.release(dev, d_s2, q4_mem::device);
    }

    // 2d. Zero-barrier warp32 moe_route (NE=512, top_k=16, T=4) bit-exact vs canonical.
    {
        const int T = 4, NE = 512, K = 16;
        std::vector<float> h_log(T * NE), h_bias(NE);
        for (size_t i = 0; i < h_log.size(); ++i) h_log[i] = static_cast<float>(det_val(0x6000ull, i) * 3.0);
        for (size_t i = 0; i < h_bias.size(); ++i) h_bias[i] = static_cast<float>(det_val(0x6100ull, i) * 0.2);
        void *d_log = ops.alloc(dev, h_log.size() * sizeof(float), q4_mem::device);
        void *d_b   = ops.alloc(dev, h_bias.size() * sizeof(float), q4_mem::device);
        void *d_i1  = ops.alloc(dev, T * K * sizeof(int32_t), q4_mem::device);
        void *d_w1  = ops.alloc(dev, T * K * sizeof(float), q4_mem::device);
        void *d_i2  = ops.alloc(dev, T * K * sizeof(int32_t), q4_mem::device);
        void *d_w2  = ops.alloc(dev, T * K * sizeof(float), q4_mem::device);
        ops.copy(l_fast, d_log, h_log.data(), h_log.size() * sizeof(float));
        ops.copy(l_fast, d_b, h_bias.data(), h_bias.size() * sizeof(float));

        q4a_hy4 a{};
        a.op = q4_hy4_moe_route; a.T = T; a.n_expert = NE; a.top_k = K; a.norm_w = 1; a.routed_scale = 3.998f;
        a.x = static_cast<const float *>(d_log); a.w = static_cast<const float *>(d_b);
        a.sel_idx = static_cast<int32_t *>(d_i1); a.out = static_cast<float *>(d_w1);
        ops.hy4_ext(l_exact, a);
        a.sel_idx = static_cast<int32_t *>(d_i2); a.out = static_cast<float *>(d_w2);
        ops.hy4_ext(l_fast, a);
        std::vector<int32_t> i1(T * K), i2(T * K);
        std::vector<float> w1(T * K), w2(T * K);
        ops.copy(l_fast, i1.data(), d_i1, i1.size() * sizeof(int32_t));
        ops.copy(l_fast, i2.data(), d_i2, i2.size() * sizeof(int32_t));
        ops.copy(l_fast, w1.data(), d_w1, w1.size() * sizeof(float));
        ops.copy(l_fast, w2.data(), d_w2, w2.size() * sizeof(float));
        ops.sync(l_fast);
        const bool ids_eq = (i1 == i2);
        const float w_mad = max_abs_diff(w1, w2);
        check(ids_eq && w_mad == 0.0f,
              "Zero-barrier warp32 moe_route NE=512 K=16 bit-exact vs canonical (max_abs=" +
                  std::to_string(w_mad) + ")");
        ops.release(dev, d_log, q4_mem::device);
        ops.release(dev, d_b, q4_mem::device);
        ops.release(dev, d_i1, q4_mem::device);
        ops.release(dev, d_w1, q4_mem::device);
        ops.release(dev, d_i2, q4_mem::device);
        ops.release(dev, d_w2, q4_mem::device);
    }

    // 2e. Head MM Q8_0 TC prefill (T=32) + fast F16 (T=4) vs canonical.
    {
        const int H = 4, n_in = 192, n_out = 512, T = 32;
        std::vector<float> hw(H * n_out * n_in), hx(T * H * n_in);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = static_cast<float>(det_val(0x7000ull, i) * 0.4);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = static_cast<float>(det_val(0x7100ull, i) * 0.5);
        const auto wq8 = quant_q8_0(hw);
        void *d_w  = ops.alloc(dev, wq8.size(), q4_mem::device);
        void *d_x  = ops.alloc(dev, hx.size() * sizeof(float), q4_mem::device);
        void *d_y1 = ops.alloc(dev, T * H * n_out * sizeof(float), q4_mem::device);
        void *d_y2 = ops.alloc(dev, T * H * n_out * sizeof(float), q4_mem::device);
        ops.copy(l_fast, d_w, wq8.data(), wq8.size());
        ops.copy(l_fast, d_x, hx.data(), hx.size() * sizeof(float));

        q4a_hy4 a{};
        a.op = q4_hy4_head_mm; a.T = T; a.H = H; a.mode = 1; a.ldx_h = n_in; a.ldy_h = n_out;
        a.w_g.data = static_cast<const uint8_t *>(d_w); a.w_g.type = q4::T_Q8_0;
        a.w_g.n_in = n_in; a.w_g.n_out = n_out;
        a.w_g.row_bytes = static_cast<uint64_t>(n_in / 32) * 34u;
        a.w_g.expert_stride = static_cast<uint64_t>(n_out) * a.w_g.row_bytes;
        a.w_g.scale = 1.0f;
        a.x = static_cast<const float *>(d_x); a.out = static_cast<float *>(d_y1);
        ops.hy4_ext(l_exact, a);
        a.out = static_cast<float *>(d_y2);
        ops.hy4_ext(l_fast, a);
        std::vector<float> y1(T * H * n_out), y2(T * H * n_out);
        ops.copy(l_fast, y1.data(), d_y1, y1.size() * sizeof(float));
        ops.copy(l_fast, y2.data(), d_y2, y2.size() * sizeof(float));
        ops.sync(l_fast);
        const double cos = cosine_sim(y1, y2);
        check(cos > 0.9999, "Head MM Q8_0 TC prefill T=32 matches canonical (cos=" + std::to_string(cos) + ")");
        ops.release(dev, d_w, q4_mem::device);
        ops.release(dev, d_x, q4_mem::device);
        ops.release(dev, d_y1, q4_mem::device);
        ops.release(dev, d_y2, q4_mem::device);
    }
    {
        const int H = 4, n_in = 192, n_out = 256, T = 4;
        std::vector<uint16_t> hw16(H * n_out * n_in);
        std::vector<float> hx(T * H * n_in);
        for (size_t i = 0; i < hw16.size(); ++i) hw16[i] = f32_to_f16_host(static_cast<float>(det_val(0x7200ull, i) * 0.4));
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = static_cast<float>(det_val(0x7300ull, i) * 0.5);
        void *d_w  = ops.alloc(dev, hw16.size() * sizeof(uint16_t), q4_mem::device);
        void *d_x  = ops.alloc(dev, hx.size() * sizeof(float), q4_mem::device);
        void *d_y1 = ops.alloc(dev, T * H * n_out * sizeof(float), q4_mem::device);
        void *d_y2 = ops.alloc(dev, T * H * n_out * sizeof(float), q4_mem::device);
        ops.copy(l_fast, d_w, hw16.data(), hw16.size() * sizeof(uint16_t));
        ops.copy(l_fast, d_x, hx.data(), hx.size() * sizeof(float));

        q4a_hy4 a{};
        a.op = q4_hy4_head_mm; a.T = T; a.H = H; a.mode = 0; a.ldx_h = n_in; a.ldy_h = n_out;
        a.w_g.data = static_cast<const uint8_t *>(d_w); a.w_g.type = q4::T_F16;
        a.w_g.n_in = n_in; a.w_g.n_out = n_out;
        a.w_g.row_bytes = static_cast<uint64_t>(n_in) * sizeof(uint16_t);
        a.w_g.expert_stride = static_cast<uint64_t>(n_out) * a.w_g.row_bytes;
        a.w_g.scale = 1.0f;
        a.x = static_cast<const float *>(d_x); a.out = static_cast<float *>(d_y1);
        ops.hy4_ext(l_exact, a);
        a.mode = 1;
        a.out = static_cast<float *>(d_y2);
        ops.hy4_ext(l_fast, a);
        std::vector<float> y1(T * H * n_out), y2(T * H * n_out);
        ops.copy(l_fast, y1.data(), d_y1, y1.size() * sizeof(float));
        ops.copy(l_fast, y2.data(), d_y2, y2.size() * sizeof(float));
        ops.sync(l_fast);
        const float mad = max_abs_diff(y1, y2);
        check(mad < 1e-4f, "Head MM F16 fast (DFly2.1 path) T=4 matches canonical (max_abs=" + std::to_string(mad) + ")");
        ops.release(dev, d_w, q4_mem::device);
        ops.release(dev, d_x, q4_mem::device);
        ops.release(dev, d_y1, q4_mem::device);
        ops.release(dev, d_y2, q4_mem::device);
    }
}

void test_q8_r2_multitoken_exact(q4_dev_ops &ops, int dev) {
    std::printf("\n[3] Multi-token bit-exact Q8_0 GEMV (T=1 == T=2..8 verify window) on dev %d\n", dev);
    const int n_in = 1024, n_out = 512, T_max = 8;
    std::vector<float> hw(n_out * n_in), hx(T_max * n_in);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = static_cast<float>(det_val(0x8000ull, i) * 0.5);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = static_cast<float>(det_val(0x8100ull, i) * 0.7);
    const auto wq8 = quant_q8_0(hw);

    void *d_w  = ops.alloc(dev, wq8.size(), q4_mem::device);
    void *d_x  = ops.alloc(dev, hx.size() * sizeof(float), q4_mem::device);
    void *d_y1 = ops.alloc(dev, T_max * n_out * sizeof(float), q4_mem::device);
    void *d_yt = ops.alloc(dev, T_max * n_out * sizeof(float), q4_mem::device);
    q4_launch l{dev, q4_queue_compute, {}};
    l.mode.fast          = 1;
    l.mode.verify_window = 1;
    ops.copy(l, d_w, wq8.data(), wq8.size());
    ops.copy(l, d_x, hx.data(), hx.size() * sizeof(float));

    q4a_mm a{};
    a.w.data      = static_cast<const uint8_t *>(d_w);
    a.w.type      = q4::T_Q8_0;
    a.w.n_in      = n_in;
    a.w.n_out     = n_out;
    a.w.row_bytes = static_cast<uint64_t>(n_in / 32) * 34u;
    a.w.scale     = 1.0f;
    a.ldx         = n_in;
    a.ldy         = n_out;

    for (int t = 0; t < T_max; ++t) {
        q4a_mm a1 = a;
        a1.T      = 1;
        a1.x      = static_cast<const float *>(d_x) + static_cast<size_t>(t) * n_in;
        a1.y      = static_cast<float *>(d_y1) + static_cast<size_t>(t) * n_out;
        ops.mm(l, a1);
    }
    std::vector<float> y1(T_max * n_out);
    ops.copy(l, y1.data(), d_y1, y1.size() * sizeof(float));

    for (int tv : {2, 4, 7, 8}) {
        q4a_mm av = a;
        av.T      = tv;
        av.x      = static_cast<const float *>(d_x);
        av.y      = static_cast<float *>(d_yt);
        ops.mm(l, av);
        std::vector<float> yv(tv * n_out);
        ops.copy(l, yv.data(), d_yt, yv.size() * sizeof(float));
        ops.sync(l);
        float mad = 0.0f;
        for (size_t i = 0; i < yv.size(); ++i) mad = std::max(mad, std::fabs(yv[i] - y1[i]));
        check(mad == 0.0f, "Q8_0 verify-window T=" + std::to_string(tv) + " bit-exact vs T=1 (max_abs=" +
                               std::to_string(mad) + ")");
    }
    ops.release(dev, d_w, q4_mem::device);
    ops.release(dev, d_x, q4_mem::device);
    ops.release(dev, d_y1, q4_mem::device);
    ops.release(dev, d_yt, q4_mem::device);
}

void test_pq8_gemv_and_imma(q4_dev_ops &ops, int dev) {
    std::printf("\n[4] Packed Q8_0 (PQ8): coalesced dp4a GEMV (T=1==T=2..8, 3-way fused) + sm_80+ INT8 IMMA (T=64) on dev %d\n",
                dev);
    const int n_in = 1536, n_out0 = 512, n_out1 = 384, n_out2 = 256, T_pf = 64;
    auto pack_pq8 = [&](const std::vector<float> &fw, int n_out) -> std::vector<uint8_t> {
        const auto raw = quant_q8_0(fw);
        const size_t nb = static_cast<size_t>(n_in / 32);
        const size_t qb = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
        std::vector<uint8_t> out(qb + static_cast<size_t>(n_out) * nb * 2u);
        for (int r = 0; r < n_out; ++r) {
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t *blk = raw.data() + (static_cast<size_t>(r) * nb + b) * 34u;
                std::memcpy(out.data() + qb + (static_cast<size_t>(r) * nb + b) * 2u, blk, 2u);
                std::memcpy(out.data() + static_cast<size_t>(r) * n_in + b * 32u, blk + 2u, 32u);
            }
        }
        return out;
    };

    std::vector<float> hw0(n_out0 * n_in), hw1(n_out1 * n_in), hw2(n_out2 * n_in), hx(T_pf * n_in);
    for (size_t i = 0; i < hw0.size(); ++i) hw0[i] = static_cast<float>(det_val(0x9000ull, i) * 0.5);
    for (size_t i = 0; i < hw1.size(); ++i) hw1[i] = static_cast<float>(det_val(0x9100ull, i) * 0.5);
    for (size_t i = 0; i < hw2.size(); ++i) hw2[i] = static_cast<float>(det_val(0x9200ull, i) * 0.5);
    for (size_t i = 0; i < hx.size(); ++i)  hx[i]  = static_cast<float>(det_val(0x9300ull, i) * 0.7);
    const auto pw0 = pack_pq8(hw0, n_out0);
    const auto pw1 = pack_pq8(hw1, n_out1);
    const auto pw2 = pack_pq8(hw2, n_out2);

    q4_launch l{dev, q4_queue_compute, {}};
    l.mode.fast        = 1;
    l.mode.prompt_fast = 1;

    const size_t xq_b = 2u * static_cast<size_t>(T_pf) * (static_cast<size_t>(n_in) + static_cast<size_t>(n_in / 32) * 4u);
    void *d_w0 = ops.alloc(dev, pw0.size(), q4_mem::device);
    void *d_w1 = ops.alloc(dev, pw1.size(), q4_mem::device);
    void *d_w2 = ops.alloc(dev, pw2.size(), q4_mem::device);
    void *d_x  = ops.alloc(dev, hx.size() * sizeof(float), q4_mem::device);
    void *d_xq = ops.alloc(dev, xq_b, q4_mem::device);
    void *d_y0_ref = ops.alloc(dev, T_pf * n_out0 * sizeof(float), q4_mem::device);
    void *d_y0_pf  = ops.alloc(dev, T_pf * n_out0 * sizeof(float), q4_mem::device);
    void *d_y1_pf  = ops.alloc(dev, T_pf * n_out1 * sizeof(float), q4_mem::device);
    void *d_y2_pf  = ops.alloc(dev, T_pf * n_out2 * sizeof(float), q4_mem::device);
    void *d_y0_1   = ops.alloc(dev, 8 * n_out0 * sizeof(float), q4_mem::device);
    void *d_y0_8   = ops.alloc(dev, 8 * n_out0 * sizeof(float), q4_mem::device);
    void *d_y1_8   = ops.alloc(dev, 8 * n_out1 * sizeof(float), q4_mem::device);
    void *d_y2_8   = ops.alloc(dev, 8 * n_out2 * sizeof(float), q4_mem::device);
    ops.copy(l, d_w0, pw0.data(), pw0.size());
    ops.copy(l, d_w1, pw1.data(), pw1.size());
    ops.copy(l, d_w2, pw2.data(), pw2.size());
    ops.copy(l, d_x, hx.data(), hx.size() * sizeof(float));

    // 4a. T=1 loop vs T=7 3-way fused dp4a GEMV (bit-exact!).
    for (int t = 0; t < 7; ++t) {
        q4a_hy4 qa{};
        qa.op = q4_hy4_quant_x_q8; qa.T = 1; qa.E = n_in;
        qa.x = static_cast<const float *>(d_x) + static_cast<size_t>(t) * n_in;
        qa.out = static_cast<float *>(d_xq);
        ops.hy4_ext(l, qa);

        q4a_hy4 mm{};
        mm.op = q4_hy4_pq8_mm; mm.T = 1; mm.E = n_in; mm.slot = 1; mm.mode = 0;
        mm.x = static_cast<const float *>(d_xq);
        mm.w_g.data = static_cast<const uint8_t *>(d_w0); mm.w_g.n_in = n_in; mm.w_g.n_out = n_out0;
        mm.out = static_cast<float *>(d_y0_1) + static_cast<size_t>(t) * n_out0;
        ops.hy4_ext(l, mm);
    }
    {
        q4a_hy4 qa{};
        qa.op = q4_hy4_quant_x_q8; qa.T = 7; qa.E = n_in;
        qa.x = static_cast<const float *>(d_x);
        qa.out = static_cast<float *>(d_xq);
        ops.hy4_ext(l, qa);

        q4a_hy4 mm{};
        mm.op = q4_hy4_pq8_mm; mm.T = 7; mm.E = n_in; mm.slot = 3; mm.mode = 0;
        mm.x = static_cast<const float *>(d_xq);
        mm.w_g.data = static_cast<const uint8_t *>(d_w0); mm.w_g.n_in = n_in; mm.w_g.n_out = n_out0;
        mm.out = static_cast<float *>(d_y0_8);
        mm.w_u.data = static_cast<const uint8_t *>(d_w1); mm.w_u.n_in = n_in; mm.w_u.n_out = n_out1;
        mm.out2 = static_cast<float *>(d_y1_8);
        mm.x2 = reinterpret_cast<const float *>(d_w2); mm.H = n_out2; mm.state = static_cast<float *>(d_y2_8);
        ops.hy4_ext(l, mm);
    }
    std::vector<float> y0_1(7 * n_out0), y0_8(7 * n_out0), y1_8(7 * n_out1), y2_8(7 * n_out2);
    ops.copy(l, y0_1.data(), d_y0_1, y0_1.size() * sizeof(float));
    ops.copy(l, y0_8.data(), d_y0_8, y0_8.size() * sizeof(float));
    ops.copy(l, y1_8.data(), d_y1_8, y1_8.size() * sizeof(float));
    ops.copy(l, y2_8.data(), d_y2_8, y2_8.size() * sizeof(float));
    ops.sync(l);
    const float mad_17 = max_abs_diff(y0_1, y0_8);
    check(mad_17 == 0.0f, "PQ8 3-way fused GEMV T=7 == T=1 BIT-EXACT (max_abs=" + std::to_string(mad_17) + ")");

    // Verify all 3 projections against CPU FP32 matmul reference.
    auto check_proj = [&](const std::vector<float> &fw, int n_out, const std::vector<float> &got, const char *tag) {
        std::vector<float> ref(7 * n_out, 0.0f);
        for (int t = 0; t < 7; ++t) {
            for (int r = 0; r < n_out; ++r) {
                double s = 0.0;
                for (int k = 0; k < n_in; ++k) s += static_cast<double>(fw[r * n_in + k]) * hx[t * n_in + k];
                ref[t * n_out + r] = static_cast<float>(s);
            }
        }
        const double cos = cosine_sim(got, ref);
        check(cos > 0.9998, std::string("PQ8 ") + tag + " matches FP32 ref (cos=" + std::to_string(cos) + ")");
    };
    check_proj(hw0, n_out0, y0_8, "proj0");
    check_proj(hw1, n_out1, y1_8, "proj1");
    check_proj(hw2, n_out2, y2_8, "proj2");

    // 4b. T=64 INT8 Tensor Core IMMA (mode=1) vs PQ8 dp4a GEMV (mode=0) on same quantized XQ.
    {
        q4a_hy4 qa{};
        qa.op = q4_hy4_quant_x_q8; qa.T = T_pf; qa.E = n_in;
        qa.x = static_cast<const float *>(d_x);
        qa.out = static_cast<float *>(d_xq);
        ops.hy4_ext(l, qa);

        q4a_hy4 mm0{};
        mm0.op = q4_hy4_pq8_mm; mm0.T = T_pf; mm0.E = n_in; mm0.slot = 1; mm0.mode = 0;
        mm0.x = static_cast<const float *>(d_xq);
        mm0.w_g.data = static_cast<const uint8_t *>(d_w0); mm0.w_g.n_in = n_in; mm0.w_g.n_out = n_out0;
        mm0.out = static_cast<float *>(d_y0_ref);
        ops.hy4_ext(l, mm0);

        q4a_hy4 mm1 = mm0;
        mm1.mode = 1;
        mm1.slot = 3;
        mm1.out  = static_cast<float *>(d_y0_pf);
        mm1.w_u.data = static_cast<const uint8_t *>(d_w1); mm1.w_u.n_in = n_in; mm1.w_u.n_out = n_out1;
        mm1.out2 = static_cast<float *>(d_y1_pf);
        mm1.x2 = reinterpret_cast<const float *>(d_w2); mm1.H = n_out2; mm1.state = static_cast<float *>(d_y2_pf);
        ops.hy4_ext(l, mm1);
    }
    std::vector<float> y_gemv(T_pf * n_out0), y_imma_p1(T_pf * n_out0), y_imma_p2(T_pf * n_out0);
    ops.copy(l, y_gemv.data(), d_y0_ref, y_gemv.size() * sizeof(float));
    ops.copy(l, y_imma_p1.data(), d_y0_pf, y_imma_p1.size() * sizeof(float));
    {
        q4a_hy4 mm2{};
        mm2.op = q4_hy4_pq8_mm; mm2.T = T_pf; mm2.E = n_in; mm2.slot = 1; mm2.mode = 3;
        mm2.x = static_cast<const float *>(d_xq);
        mm2.w_g.data = static_cast<const uint8_t *>(d_w0); mm2.w_g.n_in = n_in; mm2.w_g.n_out = n_out0;
        mm2.out = static_cast<float *>(d_y0_pf);
        ops.hy4_ext(l, mm2);
    }
    ops.copy(l, y_imma_p2.data(), d_y0_pf, y_imma_p2.size() * sizeof(float));
    ops.sync(l);
    const double cos_p1 = cosine_sim(y_gemv, y_imma_p1);
    const double cos_p2 = cosine_sim(y_gemv, y_imma_p2);
    const float  mad_p2 = max_abs_diff(y_gemv, y_imma_p2);
    check(cos_p1 > 0.9999, "PQ8 sm_80+ INT8 IMMA P=1 T=64 matches PQ8 dp4a GEMV (cos=" + std::to_string(cos_p1) + ")");
    check(cos_p2 > 0.99999 && mad_p2 < 1e-3f,
          "PQ8 sm_80+ INT8 IMMA P=2 T=64 matches PQ8 dp4a GEMV (cos=" + std::to_string(cos_p2) +
              ", max_abs=" + std::to_string(mad_p2) + ")");

    ops.release(dev, d_w0, q4_mem::device);
    ops.release(dev, d_w1, q4_mem::device);
    ops.release(dev, d_w2, q4_mem::device);
    ops.release(dev, d_x, q4_mem::device);
    ops.release(dev, d_xq, q4_mem::device);
    ops.release(dev, d_y0_ref, q4_mem::device);
    ops.release(dev, d_y0_pf, q4_mem::device);
    ops.release(dev, d_y1_pf, q4_mem::device);
    ops.release(dev, d_y2_pf, q4_mem::device);
    ops.release(dev, d_y0_1, q4_mem::device);
    ops.release(dev, d_y0_8, q4_mem::device);
    ops.release(dev, d_y1_8, q4_mem::device);
    ops.release(dev, d_y2_8, q4_mem::device);
}

void test_wave5_preq_moe_and_bidir_mla(q4_dev_ops &ops, int dev) {
    std::printf("\n[5] Wave-5: Pre-Quantized Q8_1 MoE Q4_0 (bit-exact T=1==T=7) + Bidir Contiguous MLA (mode=2) on dev %d\n",
                dev);
    q4_launch l{dev, q4_queue_compute, {}};
    l.mode.fast = 1;

    // 5a. Pre-quantized Q8_1 MoE Q4_0 gu_clamp vs inline Q4_0 gu_clamp.
    const int T = 7, NE = 8, K = 4, n_in = 512, n_out = 192;
    const int nb = n_in / 32;
    auto make_q4_0_exps = [&](uint64_t salt) -> std::vector<uint8_t> {
        const size_t exp_b = static_cast<size_t>(n_out) * static_cast<size_t>(nb) * 18u;
        std::vector<uint8_t> buf(static_cast<size_t>(NE) * exp_b, 0u);
        for (int e = 0; e < NE; ++e) {
            for (int r = 0; r < n_out; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const size_t off = static_cast<size_t>(e) * exp_b + (static_cast<size_t>(r) * nb + b) * 18u;
                    const uint16_t dh = q4::fp32_to_fp16(static_cast<float>(0.02 + 0.01 * ((e + r + b) & 7)));
                    std::memcpy(buf.data() + off, &dh, 2u);
                    for (int k = 0; k < 16; ++k) {
                        const uint8_t lo = static_cast<uint8_t>((salt + e * 13 + r * 7 + b * 3 + k) & 15u);
                        const uint8_t hi = static_cast<uint8_t>((salt + e * 17 + r * 5 + b * 11 + k) & 15u);
                        buf[off + 2u + k] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
            }
        }
        return buf;
    };
    const auto hg = make_q4_0_exps(0x11ull);
    const auto hu = make_q4_0_exps(0x29ull);
    std::vector<float> hx(static_cast<size_t>(T) * n_in);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = static_cast<float>(det_val(0xa500ull, i) * 0.8);
    std::vector<int32_t> hsel(static_cast<size_t>(T) * K);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) hsel[t * K + k] = (t * 3 + k) % NE;
    }

    const size_t xq_b  = static_cast<size_t>(T) * (static_cast<size_t>(n_in) + 2u * static_cast<size_t>(nb) * 4u);
    const size_t out_n = static_cast<size_t>(T) * K * n_out;
    void *d_g    = ops.alloc(dev, hg.size(), q4_mem::device);
    void *d_u    = ops.alloc(dev, hu.size(), q4_mem::device);
    void *d_x    = ops.alloc(dev, hx.size() * sizeof(float), q4_mem::device);
    void *d_xq   = ops.alloc(dev, xq_b, q4_mem::device);
    void *d_sel  = ops.alloc(dev, hsel.size() * sizeof(int32_t), q4_mem::device);
    void *d_ref  = ops.alloc(dev, out_n * sizeof(float), q4_mem::device);
    void *d_preq = ops.alloc(dev, out_n * sizeof(float), q4_mem::device);
    void *d_pre1 = ops.alloc(dev, out_n * sizeof(float), q4_mem::device);
    ops.copy(l, d_g, hg.data(), hg.size());
    ops.copy(l, d_u, hu.data(), hu.size());
    ops.copy(l, d_x, hx.data(), hx.size() * sizeof(float));
    ops.copy(l, d_sel, hsel.data(), hsel.size() * sizeof(int32_t));

    q4a_hy4 gu{};
    gu.op                  = q4_hy4_moe_gu_clamp;
    gu.T                   = T;
    gu.n_expert            = NE;
    gu.top_k               = K;
    gu.mode                = 1;
    gu.clamp_limit         = 10.0f;
    gu.x                   = static_cast<const float *>(d_x);
    gu.sel_idx             = static_cast<int32_t *>(d_sel);
    gu.w_g.data            = static_cast<const uint8_t *>(d_g);
    gu.w_g.type            = q4::T_Q4_0;
    gu.w_g.n_in            = n_in;
    gu.w_g.n_out           = n_out;
    gu.w_g.row_bytes       = static_cast<uint64_t>(nb) * 18u;
    gu.w_g.expert_stride   = static_cast<uint64_t>(n_out) * gu.w_g.row_bytes;
    gu.w_g.scale           = 1.0f;
    gu.w_u                 = gu.w_g;
    gu.w_u.data            = static_cast<const uint8_t *>(d_u);
    gu.out                 = static_cast<float *>(d_ref);
    ops.hy4_ext(l, gu);

    q4a_hy4 qa{};
    qa.op   = q4_hy4_quant_x_q8;
    qa.T    = T;
    qa.E    = n_in;
    qa.mode = 1;
    qa.x    = static_cast<const float *>(d_x);
    qa.out  = static_cast<float *>(d_xq);
    ops.hy4_ext(l, qa);

    q4a_hy4 gp = gu;
    gp.x2      = static_cast<const float *>(d_xq);
    gp.out     = static_cast<float *>(d_preq);
    ops.hy4_ext(l, gp);

    for (int t = 0; t < T; ++t) {
        q4a_hy4 q1 = qa;
        q1.T       = 1;
        q1.x       = static_cast<const float *>(d_x) + static_cast<size_t>(t) * n_in;
        ops.hy4_ext(l, q1);
        q4a_hy4 g1 = gp;
        g1.T       = 1;
        g1.x       = q1.x;
        g1.sel_idx = static_cast<int32_t *>(d_sel) + static_cast<size_t>(t) * K;
        g1.out     = static_cast<float *>(d_pre1) + static_cast<size_t>(t) * K * n_out;
        ops.hy4_ext(l, g1);
    }

    std::vector<float> y_ref(out_n), y_preq(out_n), y_pre1(out_n);
    ops.copy(l, y_ref.data(), d_ref, out_n * sizeof(float));
    ops.copy(l, y_preq.data(), d_preq, out_n * sizeof(float));
    ops.copy(l, y_pre1.data(), d_pre1, out_n * sizeof(float));
    ops.sync(l);
    const float mad_ref = max_abs_diff(y_ref, y_preq);
    const float mad_17  = max_abs_diff(y_pre1, y_preq);
    check(mad_ref < 1e-5f, "Pre-quant Q8_1 MoE Q4_0 matches inline Q4_0 (max_abs=" + std::to_string(mad_ref) + ")");
    check(mad_17 == 0.0f, "Pre-quant Q8_1 MoE Q4_0 T=7 == T=1 BIT-EXACT (max_abs=" + std::to_string(mad_17) + ")");

    ops.release(dev, d_g, q4_mem::device);
    ops.release(dev, d_u, q4_mem::device);
    ops.release(dev, d_x, q4_mem::device);
    ops.release(dev, d_xq, q4_mem::device);
    ops.release(dev, d_sel, q4_mem::device);
    ops.release(dev, d_ref, q4_mem::device);
    ops.release(dev, d_preq, q4_mem::device);
    ops.release(dev, d_pre1, q4_mem::device);

    // 5b. Bidirectional contiguous MLA (mode=2) vs indexed MLA (mode=1) for B=7 DFly2.1 block.
    const int H = 8, KL = 512, ROT = 64, KR = KL + ROT, P = 48, B = 7, L = P + B;
    std::vector<float> hq(static_cast<size_t>(B) * H * KR);
    std::vector<float> hkv(static_cast<size_t>(L) * KR);
    std::vector<int32_t> hidx(static_cast<size_t>(B) * L);
    std::vector<int32_t> hnk(static_cast<size_t>(B), L);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = static_cast<float>(det_val(0xb100ull, i) * 0.4);
    for (size_t i = 0; i < hkv.size(); ++i) hkv[i] = static_cast<float>(det_val(0xb200ull, i) * 0.4);
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < L; ++j) hidx[b * L + j] = j;
    }
    void *d_q   = ops.alloc(dev, hq.size() * sizeof(float), q4_mem::device);
    void *d_kv  = ops.alloc(dev, hkv.size() * sizeof(float), q4_mem::device);
    void *d_idx = ops.alloc(dev, hidx.size() * sizeof(int32_t), q4_mem::device);
    void *d_nk  = ops.alloc(dev, hnk.size() * sizeof(int32_t), q4_mem::device);
    void *d_o1  = ops.alloc(dev, static_cast<size_t>(B) * H * KL * sizeof(float), q4_mem::device);
    void *d_o2  = ops.alloc(dev, static_cast<size_t>(B) * H * KL * sizeof(float), q4_mem::device);
    ops.copy(l, d_q, hq.data(), hq.size() * sizeof(float));
    ops.copy(l, d_kv, hkv.data(), hkv.size() * sizeof(float));
    ops.copy(l, d_idx, hidx.data(), hidx.size() * sizeof(int32_t));
    ops.copy(l, d_nk, hnk.data(), hnk.size() * sizeof(int32_t));

    q4a_hy4 m1{};
    m1.op = q4_hy4_mla_attn; m1.T = B; m1.H = H; m1.KM = 256; m1.KL = KL; m1.ROT = ROT;
    m1.pos0 = P; m1.kv_fmt = 0; m1.kv_cap = L; m1.mode = 1; m1.ldk = L;
    m1.attn_scale = 1.0f / 16.0f;
    m1.x = static_cast<const float *>(d_q); m1.state = static_cast<float *>(d_kv);
    m1.sel_idx = static_cast<int32_t *>(d_idx); m1.sel_nk = static_cast<int32_t *>(d_nk);
    m1.out = static_cast<float *>(d_o1);
    ops.hy4_ext(l, m1);

    q4a_hy4 m2 = m1;
    m2.mode    = 2;
    m2.g0      = 0;
    m2.sel_idx = nullptr;
    m2.sel_nk  = nullptr;
    m2.out     = static_cast<float *>(d_o2);
    ops.hy4_ext(l, m2);

    std::vector<float> o1(static_cast<size_t>(B) * H * KL), o2(static_cast<size_t>(B) * H * KL);
    ops.copy(l, o1.data(), d_o1, o1.size() * sizeof(float));
    ops.copy(l, o2.data(), d_o2, o2.size() * sizeof(float));
    ops.sync(l);
    const float mad_mla = max_abs_diff(o1, o2);
    check(mad_mla == 0.0f, "Bidir contiguous MLA (mode=2) == indexed MLA (mode=1) BIT-EXACT (max_abs=" +
                               std::to_string(mad_mla) + ")");

    ops.release(dev, d_q, q4_mem::device);
    ops.release(dev, d_kv, q4_mem::device);
    ops.release(dev, d_idx, q4_mem::device);
    ops.release(dev, d_nk, q4_mem::device);
    ops.release(dev, d_o1, q4_mem::device);
    ops.release(dev, d_o2, q4_mem::device);
}

void test_wave7_nvfp4_and_argmax_val(q4_dev_ops &ops, int dev) {
    std::printf("\n[6] Wave-7: Packed NVFP4 GEMV (T=1==T=7 bit-exact) + IMMA (T=64) + argmax_val + hc_pre_bf16 on dev %d\n",
                dev);
    q4_launch l{dev, q4_queue_compute, {}};
    l.mode.fast        = 1;
    l.mode.prompt_fast = 1;

    // 6a. Packed Signed-INT4 gs=32 (0.5625 B/elem): T=1 vs T=7 bit-exact AND T=64 m16n8k32 IMMA vs GEMV.
    const int n_in = 512, n_out = 192, T_pf = 64, nb = n_in / 32;
    const size_t nib_rb = static_cast<size_t>(n_in / 2);
    const size_t nib_b  = static_cast<size_t>(n_out) * nib_rb;
    const size_t d_b    = static_cast<size_t>(n_out) * static_cast<size_t>(nb) * sizeof(uint16_t);
    std::vector<uint8_t> h_nv(nib_b + d_b, 0u);
    std::vector<float>   h_wf(static_cast<size_t>(n_out) * n_in, 0.0f);
    uint16_t *h_nd = reinterpret_cast<uint16_t *>(h_nv.data() + nib_b);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < nb; ++b) {
            float blk[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                blk[j] = static_cast<float>(det_val(0xc100ull + static_cast<uint64_t>(r) * 31ull, b * 32 + j) * 0.5);
                amax   = std::max(amax, std::fabs(blk[j]));
                h_wf[static_cast<size_t>(r) * n_in + b * 32 + j] = blk[j];
            }
            const uint16_t d16 = q4::fp32_to_fp16(amax * (1.0f / 7.0f));
            h_nd[static_cast<size_t>(r) * nb + b] = d16;
            const float df  = q4::fp16_to_fp32(d16);
            const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
            uint8_t *dst    = h_nv.data() + static_cast<size_t>(r) * nib_rb + static_cast<size_t>(b) * 16u;
            for (int j = 0; j < 16; ++j) {
                int q0 = static_cast<int>(std::nearbyint(blk[j] * inv));
                int q1 = static_cast<int>(std::nearbyint(blk[j + 16] * inv));
                q0 = std::max(-7, std::min(7, q0));
                q1 = std::max(-7, std::min(7, q1));
                dst[j] = static_cast<uint8_t>(((q1 & 15) << 4) | (q0 & 15));
            }
        }
    }
    std::vector<float> hx(static_cast<size_t>(T_pf) * n_in);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = static_cast<float>(det_val(0xc200ull, i) * 0.7);
    const size_t xq_b = 2u * static_cast<size_t>(T_pf) * (static_cast<size_t>(n_in) + static_cast<size_t>(nb) * 4u);
    void *d_w   = ops.alloc(dev, h_nv.size(), q4_mem::device);
    void *d_x   = ops.alloc(dev, hx.size() * sizeof(float), q4_mem::device);
    void *d_xq  = ops.alloc(dev, xq_b, q4_mem::device);
    void *d_y7  = ops.alloc(dev, 7u * n_out * sizeof(float), q4_mem::device);
    void *d_y1  = ops.alloc(dev, 7u * n_out * sizeof(float), q4_mem::device);
    void *d_y64 = ops.alloc(dev, static_cast<size_t>(T_pf) * n_out * sizeof(float), q4_mem::device);
    void *d_yr  = ops.alloc(dev, static_cast<size_t>(T_pf) * n_out * sizeof(float), q4_mem::device);
    ops.copy(l, d_w, h_nv.data(), h_nv.size());
    ops.copy(l, d_x, hx.data(), hx.size() * sizeof(float));

    q4a_hy4 qa{};
    qa.op = q4_hy4_quant_x_q8; qa.T = 7; qa.E = n_in;
    qa.x = static_cast<const float *>(d_x); qa.out = static_cast<float *>(d_xq);
    ops.hy4_ext(l, qa);
    q4a_hy4 m7{};
    m7.op = q4_hy4_nvfp4_mm; m7.T = 7; m7.E = n_in; m7.slot = 1; m7.mode = 0;
    m7.x = static_cast<const float *>(d_xq);
    m7.w_g.data = static_cast<const uint8_t *>(d_w); m7.w_g.n_in = n_in; m7.w_g.n_out = n_out;
    m7.out = static_cast<float *>(d_y7);
    ops.hy4_ext(l, m7);
    for (int t = 0; t < 7; ++t) {
        q4a_hy4 q1 = qa; q1.T = 1; q1.x = static_cast<const float *>(d_x) + static_cast<size_t>(t) * n_in;
        ops.hy4_ext(l, q1);
        q4a_hy4 m1 = m7; m1.T = 1; m1.out = static_cast<float *>(d_y1) + static_cast<size_t>(t) * n_out;
        ops.hy4_ext(l, m1);
    }
    qa.T = T_pf; ops.hy4_ext(l, qa);
    q4a_hy4 mr = m7; mr.T = T_pf; mr.mode = 0; mr.out = static_cast<float *>(d_yr); ops.hy4_ext(l, mr);
    q4a_hy4 mi = m7; mi.T = T_pf; mi.mode = 1; mi.out = static_cast<float *>(d_y64); ops.hy4_ext(l, mi);

    std::vector<float> y7(7u * n_out), y1(7u * n_out), yr(static_cast<size_t>(T_pf) * n_out), y64(static_cast<size_t>(T_pf) * n_out);
    ops.copy(l, y7.data(), d_y7, y7.size() * sizeof(float));
    ops.copy(l, y1.data(), d_y1, y1.size() * sizeof(float));
    ops.copy(l, yr.data(), d_yr, yr.size() * sizeof(float));
    ops.copy(l, y64.data(), d_y64, y64.size() * sizeof(float));
    ops.sync(l);

    std::vector<float> yref7(7u * n_out, 0.0f);
    for (int t = 0; t < 7; ++t) {
        for (int r = 0; r < n_out; ++r) {
            double s = 0.0;
            for (int k = 0; k < n_in; ++k) s += static_cast<double>(h_wf[r * n_in + k]) * hx[t * n_in + k];
            yref7[t * n_out + r] = static_cast<float>(s);
        }
    }
    const double cos_nv_ref  = cosine_sim(y7, yref7);
    const float  mad_nv_17   = max_abs_diff(y1, y7);
    const double cos_nv_imma = cosine_sim(yr, y64);
    const float  mad_nv_imma = max_abs_diff(yr, y64);
    check(cos_nv_ref > 0.99, "NVFP4 GEMV matches FP32 ref (cos=" + std::to_string(cos_nv_ref) + ")");
    check(mad_nv_17 == 0.0f, "NVFP4 GEMV T=1 == T=7 BIT-EXACT (max_abs=" + std::to_string(mad_nv_17) + ")");
    check(cos_nv_imma > 0.99999 && mad_nv_imma < 1e-4f,
          "NVFP4 sm_80+ m16n8k32 IMMA T=64 == NVFP4 GEMV (cos=" + std::to_string(cos_nv_imma) +
              ", max_abs=" + std::to_string(mad_nv_imma) + ")");

    ops.release(dev, d_w, q4_mem::device);
    ops.release(dev, d_x, q4_mem::device);
    ops.release(dev, d_xq, q4_mem::device);
    ops.release(dev, d_y7, q4_mem::device);
    ops.release(dev, d_y1, q4_mem::device);
    ops.release(dev, d_y64, q4_mem::device);
    ops.release(dev, d_yr, q4_mem::device);

    // 6b. q4_hy4_argmax_val deterministic tie-break + global offset check.
    const int A_T = 4, A_V = 15104, A_OFF = 30208;
    std::vector<float> h_log(static_cast<size_t>(A_T) * A_V, -1.0f);
    const int expect_i[4] = {17, 0, 15103, 4096};
    for (int t = 0; t < A_T; ++t) {
        h_log[static_cast<size_t>(t) * A_V + expect_i[t]] = 42.5f + t;
        if (expect_i[t] + 100 < A_V) h_log[static_cast<size_t>(t) * A_V + expect_i[t] + 100] = 42.5f + t;
    }
    void *d_log = ops.alloc(dev, h_log.size() * sizeof(float), q4_mem::device);
    void *d_av  = ops.alloc(dev, static_cast<size_t>(A_T) * sizeof(float), q4_mem::device);
    void *d_ai  = ops.alloc(dev, static_cast<size_t>(A_T) * sizeof(int32_t), q4_mem::device);
    ops.copy(l, d_log, h_log.data(), h_log.size() * sizeof(float));
    q4a_hy4 am{};
    am.op = q4_hy4_argmax_val; am.T = A_T; am.E = A_V; am.pos0 = A_OFF;
    am.x = static_cast<const float *>(d_log); am.out = static_cast<float *>(d_av);
    am.sel_idx = static_cast<int32_t *>(d_ai);
    ops.hy4_ext(l, am);
    std::vector<float> hv(A_T); std::vector<int32_t> hi(A_T);
    ops.copy(l, hv.data(), d_av, hv.size() * sizeof(float));
    ops.copy(l, hi.data(), d_ai, hi.size() * sizeof(int32_t));
    ops.sync(l);
    bool am_ok = true;
    for (int t = 0; t < A_T; ++t) {
        if (hv[t] != 42.5f + t || hi[t] != A_OFF + expect_i[t]) am_ok = false;
    }
    check(am_ok, "q4_hy4_argmax_val deterministic tie-break + global vocab offset exact");
    ops.release(dev, d_log, q4_mem::device);
    ops.release(dev, d_av, q4_mem::device);
    ops.release(dev, d_ai, q4_mem::device);
}

void test_h42c2b_moe_down_dedup_and_prefill(q4_dev_ops &ops, int dev) {
    std::printf("\n[7] H42c2b: Single-launch T=16 MoE down (T=1..16 bit-exact) + grouped IMMA/BF16-lane prefill on dev %d\n", dev);
    q4_launch l{};
    l.dev = dev;
    l.mode.fast = true;
    l.mode.any_fast = true;
    l.mode.fast_cls = ~0u;
    l.mode.prompt_fast = true;

    const int NE = 32, K = 16, n_in = 192, n_out = 256, T_ver = 16, T_pf = 32;
    ops.reserve_fast(dev, static_cast<uint64_t>(T_pf * K) * static_cast<uint64_t>(n_in));
    const int nb = n_in / 32;
    const size_t rb = static_cast<size_t>(nb) * 18u;
    const size_t exp_stride = static_cast<size_t>(n_out) * rb;
    std::vector<uint8_t> hw(static_cast<size_t>(NE) * exp_stride);
    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> tmp32(32);
    for (int e = 0; e < NE; ++e) {
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                for (int k = 0; k < 32; ++k) tmp32[k] = dist(rng);
                float am = 0.0f;
                for (int k = 0; k < 32; ++k) am = std::max(am, std::fabs(tmp32[k]));
                const float d = am / 7.0f;
                const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                uint8_t *blk = hw.data() + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 18u;
                const uint16_t dh = q4::fp32_to_fp16(d);
                blk[0] = static_cast<uint8_t>(dh & 0xffu);
                blk[1] = static_cast<uint8_t>(dh >> 8);
                for (int k = 0; k < 16; ++k) {
                    auto q4v = [&](float v) -> uint8_t {
                        int q = static_cast<int>(std::lround(v * inv)) + 8;
                        if (q < 0) q = 0;
                        if (q > 15) q = 15;
                        return static_cast<uint8_t>(q);
                    };
                    blk[2 + k] = static_cast<uint8_t>(q4v(tmp32[k]) | (q4v(tmp32[k + 16]) << 4));
                }
            }
        }
    }

    const int max_T = std::max(T_ver, T_pf);
    std::vector<float> h_act(static_cast<size_t>(max_T) * K * n_in);
    std::vector<float> h_wts(static_cast<size_t>(max_T) * K);
    std::vector<float> h_sh(static_cast<size_t>(max_T) * n_out);
    std::vector<int32_t> h_sel(static_cast<size_t>(max_T) * K);
    for (float &v : h_act) v = dist(rng);
    for (float &v : h_sh) v = dist(rng) * 0.25f;
    for (int t = 0; t < max_T; ++t) {
        for (int j = 0; j < K; ++j) {
            h_sel[static_cast<size_t>(t) * K + j] = (t * 3 + j * 2) % NE;  // heavy cross-token expert sharing
            h_wts[static_cast<size_t>(t) * K + j] = 0.05f + 0.01f * static_cast<float>(j);
        }
    }

    void *d_w    = ops.alloc(dev, hw.size(), q4_mem::device);
    void *d_act  = ops.alloc(dev, h_act.size() * sizeof(float), q4_mem::device);
    void *d_wts  = ops.alloc(dev, h_wts.size() * sizeof(float), q4_mem::device);
    void *d_sh   = ops.alloc(dev, h_sh.size() * sizeof(float), q4_mem::device);
    void *d_sel  = ops.alloc(dev, h_sel.size() * sizeof(int32_t), q4_mem::device);
    void *d_y1   = ops.alloc(dev, static_cast<size_t>(max_T) * n_out * sizeof(float), q4_mem::device);
    void *d_y16  = ops.alloc(dev, static_cast<size_t>(T_ver) * n_out * sizeof(float), q4_mem::device);
    void *d_ypf  = ops.alloc(dev, static_cast<size_t>(T_pf) * n_out * sizeof(float), q4_mem::device);
    void *d_lane = ops.alloc(dev, static_cast<size_t>(T_pf) * K * n_out * sizeof(float), q4_mem::device);
    ops.copy(l, d_w, hw.data(), hw.size());
    ops.copy(l, d_act, h_act.data(), h_act.size() * sizeof(float));
    ops.copy(l, d_wts, h_wts.data(), h_wts.size() * sizeof(float));
    ops.copy(l, d_sh, h_sh.data(), h_sh.size() * sizeof(float));
    ops.copy(l, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));

    q4_wdesc wd{};
    wd.data          = static_cast<const uint8_t *>(d_w);
    wd.type          = q4::T_Q4_0;
    wd.n_in          = n_in;
    wd.n_out         = n_out;
    wd.row_bytes     = rb;
    wd.expert_stride = exp_stride;
    wd.scale         = 1.0f;

    q4a_moe ma{};
    ma.down     = wd;
    ma.lsel     = K;
    ma.k0       = K;
    ma.k_il     = K;
    ma.lwt      = K;
    ma.lda      = n_in;
    ma.ldlane   = n_out;
    ma.ldh      = n_out;
    ma.ldo      = n_out;
    ma.n_ff     = n_in;
    ma.n_embd   = n_out;
    ma.n_expert = NE;

    // 7a. Reference T=1 loop for T_pf tokens.
    q4_launch l_ver = l;
    l_ver.mode.verify_window = true;
    for (int t = 0; t < max_T; ++t) {
        q4a_moe m1 = ma;
        m1.T    = 1;
        m1.act  = static_cast<float *>(d_act) + static_cast<size_t>(t) * K * n_in;
        m1.sel  = static_cast<const int32_t *>(d_sel) + static_cast<size_t>(t) * K;
        m1.wts  = static_cast<const float *>(d_wts) + static_cast<size_t>(t) * K;
        m1.sh   = static_cast<const float *>(d_sh) + static_cast<size_t>(t) * n_out;
        m1.lane = nullptr;
        m1.out  = static_cast<float *>(d_y1) + static_cast<size_t>(t) * n_out;
        ops.moe_down(l_ver, m1);
    }

    // 7b. Verify window T=16 (exercises q4k_moevf_down_q4_0_dedup_body<64, P, 8>).
    {
        q4a_moe m16 = ma;
        m16.T    = T_ver;
        m16.act  = static_cast<float *>(d_act);
        m16.sel  = static_cast<const int32_t *>(d_sel);
        m16.wts  = static_cast<const float *>(d_wts);
        m16.sh   = static_cast<const float *>(d_sh);
        m16.lane = nullptr;
        m16.out  = static_cast<float *>(d_y16);
        ops.moe_down(l_ver, m16);
    }

    // 7c. Prefill T=32 (exercises grouped IMMA nb=6 + BF16 lane + q4g_moe_pf_combine on sm_80+).
    {
        q4a_moe mpf = ma;
        mpf.T    = T_pf;
        mpf.act  = static_cast<float *>(d_act);
        mpf.sel  = static_cast<const int32_t *>(d_sel);
        mpf.wts  = static_cast<const float *>(d_wts);
        mpf.sh   = static_cast<const float *>(d_sh);
        mpf.lane = static_cast<float *>(d_lane);
        mpf.out  = static_cast<float *>(d_ypf);
        ops.moe_down(l, mpf);
    }

    std::vector<float> y1(static_cast<size_t>(max_T) * n_out);
    std::vector<float> y16(static_cast<size_t>(T_ver) * n_out);
    std::vector<float> ypf(static_cast<size_t>(T_pf) * n_out);
    ops.copy(l, y1.data(), d_y1, y1.size() * sizeof(float));
    ops.copy(l, y16.data(), d_y16, y16.size() * sizeof(float));
    ops.copy(l, ypf.data(), d_ypf, ypf.size() * sizeof(float));
    ops.sync(l);

    std::vector<float> y1_16(y1.begin(), y1.begin() + static_cast<size_t>(T_ver) * n_out);
    const float  mad_dedup = max_abs_diff(y1_16, y16);
    const double cos_pf    = cosine_sim(y1, ypf);
    check(mad_dedup == 0.0f,
          "Single-launch Q4_0 MoE down T=16 == T=1 BIT-EXACT (max_abs=" + std::to_string(mad_dedup) + ")");
    check(cos_pf > 0.9999,
          "Grouped IMMA nb=6 + BF16 lane prefill MoE down T=32 matches T=1 (cos=" + std::to_string(cos_pf) + ")");

    ops.release(dev, d_w, q4_mem::device);
    ops.release(dev, d_act, q4_mem::device);
    ops.release(dev, d_wts, q4_mem::device);
    ops.release(dev, d_sh, q4_mem::device);
    ops.release(dev, d_sel, q4_mem::device);
    ops.release(dev, d_y1, q4_mem::device);
    ops.release(dev, d_y16, q4_mem::device);
    ops.release(dev, d_ypf, q4_mem::device);
    ops.release(dev, d_lane, q4_mem::device);
}

}  // namespace

int main() {
    std::printf("=== H42c2: Hy4 TP Graph + Split-K MLA + Flash-MLA TC + Multi-Token Q8_0 Speed & Parity ===\n");
    const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
    if (!gpu_ops) {
        std::printf("SKIP: no GPU backend compiled\n");
        return 77;
    }
    const auto probed = q4::probe_backend(gpu_ops);
    const int ndev = static_cast<int>(probed.size());
    if (ndev < 1) {
        std::printf("SKIP: no GPUs available\n");
        return 77;
    }
    q4::gpu_backend_options gopt{};
    for (int d = 0; d < ndev; ++d) gopt.devices.push_back(d);
    gopt.repeatable = false;
    auto ops = q4::open_backend(gpu_ops, gopt);

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    try {
        // Test fast kernels on the last visible GPU (RTX 5060 Ti when CUDA_VISIBLE_DEVICES=0,6,7,8).
        const int target_dev = ndev - 1;
        test_hy4_fast_kernels(*ops, target_dev);
        test_q8_r2_multitoken_exact(*ops, target_dev);
        test_pq8_gemv_and_imma(*ops, target_dev);
        test_wave5_preq_moe_and_bidir_mla(*ops, target_dev);
        test_wave7_nvfp4_and_argmax_val(*ops, target_dev);
        test_h42c2b_moe_down_dedup_and_prefill(*ops, target_dev);

        if (ndev >= 2) {
            // Homogeneous tail GPUs (6,7,8 -> indices 1,2,3): exercises full-P2P device-sync + RS+AG.
            if (ndev >= 3) {
                std::vector<int> hom_devs;
                for (int d = 1; d < ndev && hom_devs.size() < 3u; ++d) hom_devs.push_back(d);
                test_tp_allreduce_modes(*ops, hom_devs);
            }
            // All visible GPUs (0,6,7,8): exercises NUMA-local 4-stripe HostSummer / cross-NUMA fallback.
            std::vector<int> all_devs;
            for (int d = 0; d < ndev && all_devs.size() < 4u; ++d) all_devs.push_back(d);
            if (all_devs.size() >= 2u && (ndev < 3 || all_devs.size() > 3u)) {
                test_tp_allreduce_modes(*ops, all_devs);
            }
        }
    } catch (const std::exception &e) {
        std::printf("  FAIL  exception: %s\n", e.what());
        ++g_fail;
    }

    const uint64_t live_after = maya::e2e::gpu_model::global_live_allocs();
    check(live_after == live_before,
          "0 GPU memory leaks (live_allocs before=" + std::to_string(live_before) +
              ", after=" + std::to_string(live_after) + ")");
    if (g_fail != 0) {
        std::printf("=== H42c2 FAILED (%d failures) ===\n", g_fail);
        return 1;
    }
    std::printf("=== H42c2 ALL PASS (0 failures, 0 leaks) ===\n");
    return 0;
}
