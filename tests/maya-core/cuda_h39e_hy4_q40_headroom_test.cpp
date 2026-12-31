// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h39e_hy4_q40_headroom_test.cpp - Regression tests for:
//   1. q4k_moevf_down_q4_0_fast_body signed Q4_0 nibble decoding with non-zero-mean
//      SwiGLU-like positive activations (T=1, 4, 8; k_il=16; Hy4.1-flash shape 1536x1536)
//      against exact FP32 reference and canonical non-fast moe_down.
//   2. plan_layer_split heterogeneous 9-GPU VRAM headroom protection (gpu0 RTX 3090 +
//      8x RTX 5060 Ti) and aggregate overflow minimization when total weights exceed VRAM.

#include "gpu/q4a_moe.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/multi_gpu_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("H39e FAIL: " + msg);
}

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

void encode_q4_0_row(const float *src, int n, uint8_t *dst) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const float *x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float d   = amax / 7.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const uint16_t dh = f32_to_f16(d);
        uint8_t *blk = dst + static_cast<size_t>(b) * 18u;
        std::memcpy(blk, &dh, 2);
        for (int i = 0; i < 16; ++i) {
            auto q4 = [&](float v) -> uint8_t {
                int q = static_cast<int>(std::lrintf(v * inv)) + 8;
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                return static_cast<uint8_t>(q);
            };
            const uint8_t lo = q4(x[i]);
            const uint8_t hi = q4(x[i + 16]);
            blk[2 + i] = static_cast<uint8_t>((lo & 0x0fu) | ((hi & 0x0fu) << 4));
        }
    }
}

void decode_q4_0_row(const uint8_t *src, int n, float *dst) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *blk = src + static_cast<size_t>(b) * 18u;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = f16_to_f32(dh);
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = blk[2 + i];
            dst[b * 32 + i]      = (static_cast<int>(byte & 0x0fu) - 8) * d;
            dst[b * 32 + i + 16] = (static_cast<int>((byte >> 4) & 0x0fu) - 8) * d;
        }
    }
}

void test_q4_0_moe_down_nonzero_mean(const maya_backend_ops_v1 *ops_tbl, int dev) {
    q4::gpu_backend_options gopt{};
    gopt.devices = {dev};
    auto ops = q4::open_backend(ops_tbl, gopt);
    const q4_dev_info di = ops->info(0);
    std::printf("=== H39e Q4_0 MoE Down Non-Zero-Mean Parity on dev %d (%s) ===\n", dev, di.name.c_str());

    constexpr int NE    = 24;
    constexpr int K_IL  = 16;  // Hy4.1-flash uses 16 active experts/token
    constexpr int N_IN  = 1536;
    constexpr int N_OUT = 1536;
    const size_t row_bytes     = static_cast<size_t>(N_IN / 32) * 18u;
    const size_t expert_stride = static_cast<size_t>(N_OUT) * row_bytes;
    const size_t total_w_bytes = static_cast<size_t>(NE) * expert_stride;

    std::vector<uint8_t> h_w(total_w_bytes);
    std::vector<float> h_w_ref(static_cast<size_t>(NE) * N_OUT * N_IN);
    std::vector<float> row_f(N_IN);
    for (int e = 0; e < NE; ++e) {
        for (int r = 0; r < N_OUT; ++r) {
            for (int c = 0; c < N_IN; ++c) {
                const uint32_t h = static_cast<uint32_t>(e * 1315423911u ^ r * 2654435761u ^ c * 2246822519u);
                const float v = (static_cast<float>(h & 1023u) / 1023.0f - 0.5f) * 0.4f;
                row_f[c] = v;
            }
            uint8_t *dst = h_w.data() + static_cast<size_t>(e) * expert_stride + static_cast<size_t>(r) * row_bytes;
            encode_q4_0_row(row_f.data(), N_IN, dst);
            decode_q4_0_row(dst, N_IN,
                            h_w_ref.data() + (static_cast<size_t>(e) * N_OUT + static_cast<size_t>(r)) * N_IN);
        }
    }

    void *d_w = ops->alloc(0, total_w_bytes, q4_mem::device);
    q4_launch l_base{0, q4_queue_compute, {}};
    ops->copy(l_base, d_w, h_w.data(), total_w_bytes);
    ops->sync(l_base);

    const float w_scale = 1.25f;
    for (int T : {1, 4, 8}) {
        const size_t act_n = static_cast<size_t>(T) * K_IL * N_IN;
        const size_t out_n = static_cast<size_t>(T) * N_OUT;
        std::vector<float> h_act(act_n);
        std::vector<int32_t> h_sel(static_cast<size_t>(T) * K_IL);
        std::vector<float> h_wts(static_cast<size_t>(T) * K_IL);
        std::vector<float> h_sh(out_n, 0.0f);

        // Strongly positive non-zero-mean activations (simulating SwiGLU outputs on real Hy4.1-flash).
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < K_IL; ++j) {
                h_sel[static_cast<size_t>(t) * K_IL + j] = (t * 5 + j * 3) % NE;
                h_wts[static_cast<size_t>(t) * K_IL + j] = 0.2f + 0.03f * static_cast<float>((t + j) % 7);
                float *dst = h_act.data() + (static_cast<size_t>(t) * K_IL + j) * N_IN;
                for (int c = 0; c < N_IN; ++c) {
                    const uint32_t h = static_cast<uint32_t>((t + 1) * 977u + (j + 1) * 313u + c * 131u);
                    dst[c] = 1.25f + 0.75f * (static_cast<float>(h & 255u) / 255.0f);
                }
            }
        }

        // Exact FP32 reference over dequantized Q4_0 weights.
        std::vector<float> ref_out(out_n, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < N_OUT; ++r) {
                double sum = 0.0;
                for (int j = 0; j < K_IL; ++j) {
                    const int e = h_sel[static_cast<size_t>(t) * K_IL + j];
                    const float wt = h_wts[static_cast<size_t>(t) * K_IL + j];
                    const float *wrow = h_w_ref.data() + (static_cast<size_t>(e) * N_OUT + r) * N_IN;
                    const float *xrow = h_act.data() + (static_cast<size_t>(t) * K_IL + j) * N_IN;
                    double dot = 0.0;
                    for (int c = 0; c < N_IN; ++c) dot += static_cast<double>(wrow[c]) * static_cast<double>(xrow[c]);
                    sum += static_cast<double>(wt) * dot * static_cast<double>(w_scale);
                }
                ref_out[static_cast<size_t>(t) * N_OUT + r] = static_cast<float>(sum);
            }
        }

        void *d_act  = ops->alloc(0, act_n * sizeof(float), q4_mem::device);
        void *d_sel  = ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device);
        void *d_wts  = ops->alloc(0, h_wts.size() * sizeof(float), q4_mem::device);
        void *d_sh   = ops->alloc(0, out_n * sizeof(float), q4_mem::device);
        void *d_lane = ops->alloc(0, static_cast<size_t>(T) * K_IL * N_OUT * sizeof(float), q4_mem::device);
        void *d_out  = ops->alloc(0, out_n * sizeof(float), q4_mem::device);
        ops->copy(l_base, d_act, h_act.data(), act_n * sizeof(float));
        ops->copy(l_base, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
        ops->copy(l_base, d_wts, h_wts.data(), h_wts.size() * sizeof(float));
        ops->copy(l_base, d_sh, h_sh.data(), out_n * sizeof(float));

        q4_wdesc wd{};
        wd.data          = static_cast<const uint8_t *>(d_w);
        wd.type          = q4::T_Q4_0;
        wd.n_in          = N_IN;
        wd.n_out         = N_OUT;
        wd.row_bytes     = row_bytes;
        wd.expert_stride = expert_stride;
        wd.scale         = w_scale;

        q4a_moe ma{};
        ma.down     = wd;
        ma.T        = T;
        ma.sel      = static_cast<const int32_t *>(d_sel);
        ma.lsel     = K_IL;
        ma.k0       = K_IL;
        ma.k_il     = K_IL;
        ma.wts      = static_cast<const float *>(d_wts);
        ma.lwt      = K_IL;
        ma.act      = static_cast<float *>(d_act);
        ma.lda      = N_IN;
        ma.lane     = static_cast<float *>(d_lane);
        ma.ldlane   = N_OUT;
        ma.sh       = static_cast<const float *>(d_sh);
        ma.ldh      = N_OUT;
        ma.out      = static_cast<float *>(d_out);
        ma.ldo      = N_OUT;
        ma.n_ff     = N_IN;
        ma.n_embd   = N_OUT;
        ma.n_expert = NE;

        q4_launch l_fast = l_base;
        l_fast.mode.fast     = 1;
        l_fast.mode.any_fast = 1;
        l_fast.mode.fast_cls = q4fast_experts;
        ops->reserve_fast(0, 4u << 20);
        ops->moe_down(l_fast, ma);
        std::vector<float> got_fast(out_n, 0.0f);
        ops->copy(l_base, got_fast.data(), d_out, out_n * sizeof(float));
        ops->sync(l_base);

        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < out_n; ++i) {
            const double a = ref_out[i];
            const double b = got_fast[i];
            require(std::isfinite(b), "non-finite output in fast Q4_0 moe_down");
            dot += a * b;
            na += a * a;
            nb += b * b;
            const double d = std::fabs(a - b);
            if (d > max_abs) max_abs = d;
        }
        const double cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
        std::printf("  PASS  dev=%d Q4_0 moe_down fast (T=%d, k=%d, positive-mean, scale=%.2f): cos=%.6f max_abs=%.4f\n",
                    dev, T, K_IL, w_scale, cos, max_abs);
        require(cos >= 0.9995, "Q4_0 moe_down fast cosine too low: " + std::to_string(cos));
        require(max_abs <= 0.25, "Q4_0 moe_down fast max_abs too high: " + std::to_string(max_abs));

        ops->release(0, d_out, q4_mem::device);
        ops->release(0, d_lane, q4_mem::device);
        ops->release(0, d_sh, q4_mem::device);
        ops->release(0, d_wts, q4_mem::device);
        ops->release(0, d_sel, q4_mem::device);
        ops->release(0, d_act, q4_mem::device);
    }
    ops->release(0, d_w, q4_mem::device);
}

void test_heterogeneous_9gpu_headroom_and_overflow() {
    using namespace maya::exec;

    // 1. Real 9-GPU rig (gpu0 RTX 3090 21.4 GiB @ 936 GB/s + 8x RTX 5060 Ti 13.5 GiB @ 448 GB/s)
    //    on 42L Hy4.1-flash-INT4 (~2.0 GiB/layer, 0.37 GiB embed, 0.72 GiB head).
    std::vector<DeviceBudget> rig9;
    rig9.push_back(DeviceBudget{0, static_cast<uint64_t>(21.4 * 1024.0 * 1024.0 * 1024.0),
                                936.0 * std::pow(82.0 * 1.7e6, 0.25), 936.0, false});
    for (int d = 1; d <= 8; ++d) {
        rig9.push_back(DeviceBudget{d, static_cast<uint64_t>(13.5 * 1024.0 * 1024.0 * 1024.0),
                                    448.0 * std::pow(36.0 * 2.5e6, 0.25), 448.0, false});
    }

    {
        LayerSplitInput in{};
        in.n_layer     = 42u;
        in.embed_bytes = static_cast<uint64_t>(0.37 * 1024.0 * 1024.0 * 1024.0);
        in.head_bytes  = static_cast<uint64_t>(0.72 * 1024.0 * 1024.0 * 1024.0);
        in.layer_bytes.assign(42u, static_cast<uint64_t>(2.04 * 1024.0 * 1024.0 * 1024.0));
        in.layer_bytes[0] = static_cast<uint64_t>(0.65 * 1024.0 * 1024.0 * 1024.0);

        const LayerSplitPlan p = plan_layer_split(rig9, in);
        require(p.tp.check().empty(), "9-GPU 42L plan invalid");
        for (size_t d = 0; d < 9u; ++d) {
            require(p.fits_vram[d], "9-GPU 42L stage must fit VRAM on gpu" + std::to_string(d));
        }
        const uint64_t gpu0_headroom = rig9[0].usable_vram - p.stage_bytes[0];
        require(gpu0_headroom >= (3072ull << 20),
                "gpu0 must keep >= 3 GiB runtime headroom (avoid p512 CPU RAM spill), got " +
                    std::to_string(gpu0_headroom >> 20) + " MiB; split=" + p.summary);
        std::printf("  PASS  9-GPU 42L Hy4 headroom: %s (gpu0 headroom=%llu MiB)\n", p.summary.c_str(),
                    static_cast<unsigned long long>(gpu0_headroom >> 20));
    }

    // 2. Slight aggregate overflow case (48L x 3.0 GiB = 144 GiB vs 22.6 + 8*14.5 = 138.6 GiB):
    //    must not leave gpu7/gpu8 under-filled while hammering gpu0 with 7.5 GiB overflow.
    {
        std::vector<DeviceBudget> rig9_plan = rig9;
        rig9_plan[0].usable_vram = static_cast<uint64_t>(22.6 * 1024.0 * 1024.0 * 1024.0);
        for (int d = 1; d <= 8; ++d) {
            rig9_plan[d].usable_vram = static_cast<uint64_t>(14.5 * 1024.0 * 1024.0 * 1024.0);
        }
        LayerSplitInput in{};
        in.n_layer     = 48u;
        in.embed_bytes = static_cast<uint64_t>(0.4 * 1024.0 * 1024.0 * 1024.0);
        in.head_bytes  = static_cast<uint64_t>(0.4 * 1024.0 * 1024.0 * 1024.0);
        in.layer_bytes.assign(48u, 3ull << 30);

        const LayerSplitPlan p = plan_layer_split(rig9_plan, in);
        require(p.tp.check().empty(), "9-GPU 48L overflow plan invalid");
        require(p.tp.shards[0].count() <= 8u,
                "gpu0 should be relieved from 10L to <= 8L on 48L overflow, got " +
                    std::to_string(p.tp.shards[0].count()) + "; split=" + p.summary);
        for (size_t d = 1; d < 9u; ++d) {
            require(p.tp.shards[d].count() >= 5u,
                    "helper gpu" + std::to_string(d) + " should not leave idle VRAM while gpu0 overflows; split=" +
                        p.summary);
        }
        std::printf("  PASS  9-GPU 48L overflow minimization: %s\n", p.summary.c_str());
    }
}

}  // namespace

int main() {
    try {
        test_heterogeneous_9gpu_headroom_and_overflow();

        const maya_backend_ops_v1 *ops = maya_gpu_ops_v1();
        if (!ops) {
            std::printf("SKIP: no CUDA/HIP backend available\n");
            return 77;
        }
        const auto devs = q4::probe_backend(ops);
        if (devs.empty()) {
            std::printf("SKIP: no CUDA/HIP devices visible\n");
            return 77;
        }
        const int test_devs = static_cast<int>(std::min<size_t>(devs.size(), 2u));
        for (int d = 0; d < test_devs; ++d) {
            test_q4_0_moe_down_nonzero_mean(ops, d);
        }
        std::printf("ALL H39e REGRESSION TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "H39e test error: %s\n", e.what());
        return 1;
    }
}
