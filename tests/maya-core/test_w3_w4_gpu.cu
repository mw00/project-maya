// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// test_w3_w4_gpu.cu - native CUDA / HIP parity & contract tests for Wave W3 & Wave W4 GPU kernels:
//   1. Backend ABI registration (maya_gpu_ops_v1 fast_entries + refusal contracts)
//   2. W3 & W4 SWA + attention sinks + relative bias + L2 clip (ops->swa_ext vs maya_core_ref_swa)
//   3. W3 four-stream hyper-connection combine & mix (ops->hc_stream_ext vs maya_core_ref_hc_stream)
//   4. W3 & W4 KV step (all 8 formats + FWHT), KV ring streaming / spill pack & unpack (FP16 & FP8),
//      and paged FP8/FP16 attention (vs maya_core_ref_kv_step, maya::kv::Store, and CPU SWA ref)
//   5. W3 MXFP8 Engram side-table async H2D staging (O_DIRECT + q4g_ple_stager) & fused GPU dequant/add
//   6. W4 NVFP4 (with per-tensor / per-expert .scale) & RDNA-friendly IQ decode and GEMV (10 types)
//   7. W3 DFly2 verification/scoring & W4 DSpark multi-tap drafter head/scoring (vs Drafter::verify & FP64 ref)
//   8. Multi-layer W3 & W4 end-to-end forward steps (GPU vs CPU reference)

#include "gpu/q4_gpu.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4g_ple_stage.h"
#include "gpu/q4k_w34.h"
#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/kv_cache.h"
#include "include/maya/side_table.h"
#include "q4_dev.h"
#include "q4_quant.h"
#include "src/backend/client.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

struct parity_err {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double l2_rel  = 0.0;
    bool   bit_eq  = true;
    int    non_fin = 0;
};

parity_err compare_vec(const float * got, const float * ref, size_t n) {
    parity_err e;
    double     d2 = 0.0, r2 = 0.0, rmax = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            if (!(std::isnan(g) && std::isnan(r))) {
                ++e.non_fin;
            }
            if (std::memcmp(&g, &r, sizeof(float)) != 0) {
                e.bit_eq = false;
            }
            continue;
        }
        if (std::memcmp(&g, &r, sizeof(float)) != 0) {
            e.bit_eq = false;
        }
        const double diff = std::fabs((double) g - (double) r);
        e.max_abs         = std::max(e.max_abs, diff);
        rmax              = std::max(rmax, std::fabs((double) r));
        d2 += diff * diff;
        r2 += (double) r * (double) r;
    }
    e.max_rel = rmax > 1e-12 ? (e.max_abs / rmax) : e.max_abs;
    e.l2_rel  = std::sqrt(r2) > 1e-12 ? (std::sqrt(d2) / std::sqrt(r2)) : std::sqrt(d2);
    return e;
}

void check_cond(bool ok, const char * msg, int line) {
    if (ok) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        ++g_fail;
    }
}

#define CHECK(c, msg) check_cond((c), (msg), __LINE__)

struct rng_t {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    explicit rng_t(uint64_t seed) : s(seed ? seed : 1ull) {}
    uint32_t u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545f4914f6cdd1dull) >> 32);
    }
    float uniform(float lo, float hi) {
        const float u = (float) (u32() >> 8) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
    void fill(std::vector<float> & v, float lo, float hi) {
        for (float & x : v) {
            x = uniform(lo, hi);
        }
    }
};

template <class T> struct dev_arr {
    q4_dev_ops & ops;
    int          dev = 0;
    T *          p   = nullptr;
    size_t       n   = 0;

    dev_arr(q4_dev_ops & o, int d, size_t count) : ops(o), dev(d), n(count) {
        if (count > 0) {
            p = static_cast<T *>(ops.alloc(dev, count * sizeof(T), q4_mem::device));
        }
    }
    dev_arr(q4_dev_ops & o, int d, const std::vector<T> & src) : dev_arr(o, d, src.size()) {
        if (n > 0) {
            upload(src);
        }
    }
    ~dev_arr() {
        if (p != nullptr) {
            ops.release(dev, p, q4_mem::device);
        }
    }
    dev_arr(const dev_arr &)             = delete;
    dev_arr & operator=(const dev_arr &) = delete;

    void upload(const std::vector<T> & src) {
        if (src.size() > n) {
            throw std::runtime_error("dev_arr upload overflow");
        }
        q4_launch l{};
        l.dev = dev;
        ops.copy(l, p, src.data(), src.size() * sizeof(T));
    }
    std::vector<T> download() const {
        std::vector<T> out(n);
        if (n > 0) {
            q4_launch l{};
            l.dev = dev;
            ops.copy(l, out.data(), p, n * sizeof(T));
        }
        return out;
    }
    void zero() {
        if (n > 0) {
            q4_launch l{};
            l.dev = dev;
            ops.fill(l, p, 0, n * sizeof(T));
        }
    }
};

// Build valid synthetic quantized blocks for NVFP4 & IQ formats (avoiding NaN/Inf FP16 scales).
std::vector<uint8_t> make_valid_quant_bytes(uint32_t type, int n_experts, int n_out, int n_in, uint64_t seed) {
    int qk = 0, bbytes = 0;
    if (!q4d_block_of(type, qk, bbytes)) {
        throw std::runtime_error("unsupported quant type in fixture");
    }
    const size_t n_blocks_row = (size_t) (n_in / qk);
    const size_t total_blocks = (size_t) n_experts * (size_t) n_out * n_blocks_row;
    std::vector<uint8_t> buf(total_blocks * (size_t) bbytes, 0u);
    rng_t                rng(seed);

    auto write_f16 = [](uint8_t * dst, uint16_t h) {
        dst[0] = (uint8_t) (h & 0xffu);
        dst[1] = (uint8_t) ((h >> 8) & 0xffu);
    };
    // Realistic small normal FP16 super-scales (exp in [5..8], i.e. 2^-10..2^-7) so dequantized weights stay O(1).
    auto rand_f16 = [&]() -> uint16_t {
        const uint16_t sign = (uint16_t) ((rng.u32() & 1u) << 15);
        const uint16_t exp  = (uint16_t) (5u + (rng.u32() % 4u));
        const uint16_t man  = (uint16_t) (rng.u32() & 0x3ffu);
        return (uint16_t) (sign | (exp << 10) | man);
    };
    // Finite UE4M3 scale byte in [0x18..0x48] (never 0x7f/0xff NaN).
    auto rand_ue4m3 = [&]() -> uint8_t { return (uint8_t) (0x18u + (rng.u32() % 0x30u)); };

    for (size_t bi = 0; bi < total_blocks; ++bi) {
        uint8_t * b = buf.data() + bi * (size_t) bbytes;
        for (int k = 0; k < bbytes; ++k) {
            b[k] = (uint8_t) (rng.u32() & 0xffu);
        }
        if (type == q4::T_NVFP4) {
            for (int s = 0; s < 4; ++s) {
                b[s] = rand_ue4m3();
            }
        } else if (type == q4::T_IQ1_M) {
            // Super-scale FP16 is spread across the top nibbles of b[48..55].
            const uint16_t h = rand_f16();
            for (int k = 0; k < 4; ++k) {
                uint16_t w = (uint16_t) ((uint32_t) b[48 + 2 * k] | ((uint32_t) b[49 + 2 * k] << 8));
                w          = (uint16_t) ((w & 0x0fffu) | (((h >> (4 * k)) & 0x0fu) << 12));
                write_f16(b + 48 + 2 * k, w);
            }
        } else {
            // All other IQ types store their FP16 super-scale at byte offset 0.
            write_f16(b, rand_f16());
        }
    }
    return buf;
}

// ----------------------------------------------------------------------------------------------------------------
// 1. Backend ABI registration & refusal contracts

void test_backend_abi_and_refusals(q4_dev_ops & ops) {
    const maya_backend_ops_v1 * tbl = maya_gpu_ops_v1();
    CHECK(tbl != nullptr, "maya_gpu_ops_v1() non-null");
    CHECK(tbl->swa_ext != nullptr, "maya_gpu_ops_v1()->swa_ext non-null");
    CHECK(tbl->hc_stream_ext != nullptr, "maya_gpu_ops_v1()->hc_stream_ext non-null");
    CHECK(tbl->kv_step_ext != nullptr, "maya_gpu_ops_v1()->kv_step_ext non-null");

    const std::string fe = ops.fast_entries(0);
    CHECK(fe.find("swa_ext") != std::string::npos, "fast_entries advertises swa_ext");
    CHECK(fe.find("hc_stream_ext") != std::string::npos, "fast_entries advertises hc_stream_ext");
    CHECK(fe.find("kv_step_ext") != std::string::npos, "fast_entries advertises kv_step_ext");

    q4_launch l{};
    l.dev = 0;

    // swa_ext refusals
    {
        bool threw = false;
        try {
            maya_swa_desc bad{};
            bad.struct_size = sizeof(bad) - 4;
            ops.swa_ext(l, bad);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, "swa_ext refuses bad struct_size");
    }
    {
        bool threw = false;
        try {
            maya_swa_desc bad{};
            bad.struct_size = sizeof(bad);
            bad.tokens      = 2;
            bad.n_head      = 3;
            bad.n_kv_head   = 2;
            bad.head_dim    = 16;
            bad.window      = 4;
            ops.swa_ext(l, bad);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, "swa_ext refuses non-divisible GQA head ratio");
    }

    // hc_stream_ext refusals
    {
        bool threw = false;
        try {
            maya_hc_stream_desc bad{};
            bad.struct_size = sizeof(bad);
            bad.rows        = 2;
            bad.n_embd      = 16;
            bad.streams     = 5;
            bad.kind        = MAYA_HC_STREAM_COMBINE;
            ops.hc_stream_ext(l, bad);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, "hc_stream_ext refuses streams > 4");
    }

    // kv_step_ext refusals
    {
        bool threw = false;
        try {
            maya_kv_step_desc bad{};
            bad.struct_size = sizeof(bad);
            bad.op          = 2;
            bad.values      = 24;  // not power of two
            ops.kv_step_ext(l, bad);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, "kv_step_ext refuses non-power-of-two Hadamard");
    }
    {
        bool threw = false;
        try {
            maya_kv_step_desc bad{};
            bad.struct_size = sizeof(bad);
            bad.op          = 9;
            bad.values      = 32;
            ops.kv_step_ext(l, bad);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, "kv_step_ext refuses unknown op");
    }

    // Direct kernel validator refusals
    {
        bool threw = false;
        try {
            q4a_kv_ring_op bad{};
            bad.format         = MAYA_KV_Q8;
            bad.vals_per_token = 64;
            bad.slot_stride_bytes = 68;
            q4g_kv_ring_pack(nullptr, bad);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, "kv_ring_pack refuses non-FP16/FP8 format");
    }
    {
        bool threw = false;
        try {
            q4a_engram_dequant bad{};
            bad.values      = 40;  // not multiple of 32
            bad.table_scale = 1.0f;
            q4g_engram_dequant(nullptr, bad);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, "engram_dequant refuses values not multiple of 32");
    }
    {
        bool threw = false;
        try {
            q4a_rdna_iq_decode bad{};
            bad.w.type = q4::T_F32;
            q4g_nvfp4_iq_decode_rdna(nullptr, bad);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, "rdna_iq_decode refuses non-NVFP4/IQ type");
    }
    {
        bool threw = false;
        try {
            q4a_dfly2_verify bad{};
            bad.n_drafts = 40;
            bad.vocab    = 128;
            bad.ldl      = 128;
            q4g_dfly2_verify_score(nullptr, bad);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, "dfly2_verify refuses n_drafts > 32");
    }
    {
        bool threw = false;
        try {
            q4a_dspark_head bad{};
            bad.n_taps    = 0;
            bad.n_embd    = 64;
            bad.draft_dim = 32;
            q4g_dspark_head_score(nullptr, bad);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, "dspark_head refuses n_taps == 0");
    }

    std::printf("[PASS] test_backend_abi_and_refusals\n");
}

// ----------------------------------------------------------------------------------------------------------------
// 2. W3 & W4 SWA + Sinks + Relative Bias + L2 Clip (ops.swa_ext)

void test_w3_w4_swa_ext(q4_dev_ops & ops) {
    struct swa_case {
        const char * name;
        uint32_t     T, H, KVH, D, W, causal, n_sinks;
        bool         use_bias;
        float        l2_clip;
        float        scale;
        float        q_amp;
    };
    const swa_case cases[] = {
        {"W3_SWA_sinks_causal_GQA4", 16, 8, 2, 64, 6, 1, 2, false, 0.0f, 0.0f, 1.0f},
        {"W3_SWA_window_gt_T_sinks4", 10, 4, 4, 128, 32, 1, 4, false, 0.0f, 0.1f, 1.0f},
        {"W4_SWA_sinks_relbias_L2clip_causal", 18, 8, 2, 96, 8, 1, 2, true, 1.5f, 0.0f, 3.5f},
        {"W4_SWA_sinks_relbias_L2clip_bidir", 12, 8, 1, 64, 5, 0, 1, true, 2.0f, 0.0f, 4.0f},
        {"W4_SWA_window1_no_sinks", 8, 4, 2, 48, 1, 1, 0, true, 0.0f, 0.0f, 1.0f},
    };

    q4_launch l{};
    l.dev = 0;
    double worst_abs = 0.0;
    double worst_l2  = 0.0;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const swa_case & c = cases[ci];
        rng_t            rng(0x340100u + ci * 17u);
        std::vector<float> h_q((size_t) c.T * c.H * c.D);
        std::vector<float> h_k((size_t) c.T * c.KVH * c.D);
        std::vector<float> h_v((size_t) c.T * c.KVH * c.D);
        std::vector<float> h_sinks((size_t) c.H * c.n_sinks);
        std::vector<float> h_bias(c.use_bias ? (size_t) c.H * (2u * c.W + 1u) : 0u);
        rng.fill(h_q, -c.q_amp, c.q_amp);
        rng.fill(h_k, -c.q_amp, c.q_amp);
        rng.fill(h_v, -1.5f, 1.5f);
        rng.fill(h_sinks, -1.0f, 2.5f);
        rng.fill(h_bias, -0.5f, 0.5f);

        std::vector<float> ref_out((size_t) c.T * c.H * c.D, 0.0f);
        maya_swa_desc      cd{};
        cd.struct_size = sizeof(cd);
        cd.layer       = (uint32_t) ci;
        cd.tokens      = c.T;
        cd.n_head      = c.H;
        cd.n_kv_head   = c.KVH;
        cd.head_dim    = c.D;
        cd.window      = c.W;
        cd.causal      = c.causal;
        cd.n_sinks     = c.n_sinks;
        cd.scale       = c.scale;
        cd.l2_clip     = c.l2_clip;
        cd.q           = h_q.data();
        cd.k           = h_k.data();
        cd.v           = h_v.data();
        cd.sinks       = c.n_sinks > 0u ? h_sinks.data() : nullptr;
        cd.rel_bias    = c.use_bias ? h_bias.data() : nullptr;
        cd.out         = ref_out.data();
        CHECK(maya_core_ref_swa(&cd) == 0, "maya_core_ref_swa succeeds");

        dev_arr<float> d_q(ops, 0, h_q);
        dev_arr<float> d_k(ops, 0, h_k);
        dev_arr<float> d_v(ops, 0, h_v);
        dev_arr<float> d_sinks(ops, 0, h_sinks);
        dev_arr<float> d_bias(ops, 0, h_bias);
        dev_arr<float> d_out(ops, 0, ref_out.size());
        d_out.zero();

        maya_swa_desc gd = cd;
        gd.q             = d_q.p;
        gd.k             = d_k.p;
        gd.v             = d_v.p;
        gd.sinks         = c.n_sinks > 0u ? d_sinks.p : nullptr;
        gd.rel_bias      = c.use_bias ? d_bias.p : nullptr;
        gd.out           = d_out.p;

        ops.swa_ext(l, gd);
        ops.sync(l);

        const auto       got = d_out.download();
        const parity_err pe  = compare_vec(got.data(), ref_out.data(), ref_out.size());
        worst_abs            = std::max(worst_abs, pe.max_abs);
        worst_l2             = std::max(worst_l2, pe.l2_rel);
        CHECK(pe.non_fin == 0 && pe.max_abs < 5e-5 && pe.l2_rel < 2e-5, c.name);
    }

    std::printf("[PASS] test_w3_w4_swa_ext (5 configs, worst max_abs=%.3e, l2_rel=%.3e)\n", worst_abs, worst_l2);
}

// ----------------------------------------------------------------------------------------------------------------
// 3. W3 Four-Stream HC Combine & Mix (ops.hc_stream_ext)

void test_w3_hc_stream_ext(q4_dev_ops & ops) {
    struct hc_case {
        const char * name;
        uint32_t     rows, E, S, kind, target;
        bool         use_write, use_weights, use_mixed, in_place;
    };
    const hc_case cases[] = {
        {"HC_COMBINE_4s_weights_mixed", 8, 384, 4, MAYA_HC_STREAM_COMBINE, 2, true, true, true, false},
        {"HC_COMBINE_4s_default_inplace", 6, 256, 4, MAYA_HC_STREAM_COMBINE, 0, true, false, true, true},
        {"HC_MIX_4s_matrix_write_mixed", 8, 320, 4, MAYA_HC_STREAM_MIX, 3, true, true, true, false},
        {"HC_MIX_4s_matrix_inplace", 5, 512, 4, MAYA_HC_STREAM_MIX, 1, true, true, true, true},
        {"HC_MIX_2s_identity_no_write", 4, 128, 2, MAYA_HC_STREAM_MIX, 0, false, false, false, false},
    };

    q4_launch l{};
    l.dev            = 0;
    double worst_abs = 0.0;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const hc_case & c = cases[ci];
        rng_t           rng(0x340200u + ci * 31u);
        std::vector<float> h_res((size_t) c.rows * c.S * c.E);
        std::vector<float> h_write(c.use_write ? (size_t) c.rows * c.E : 0u);
        const size_t       w_sz =
            c.use_weights ? (c.kind == MAYA_HC_STREAM_COMBINE ? (size_t) c.rows * c.S : (size_t) c.rows * c.S * c.S)
                          : 0u;
        std::vector<float> h_weights(w_sz);
        rng.fill(h_res, -2.0f, 2.0f);
        rng.fill(h_write, -1.5f, 1.5f);
        rng.fill(h_weights, -0.8f, 0.8f);

        std::vector<float> ref_out = h_res;
        std::vector<float> ref_mix(c.use_mixed ? (size_t) c.rows * c.E : 0u, 0.0f);

        maya_hc_stream_desc cd{};
        cd.struct_size   = sizeof(cd);
        cd.layer         = (uint32_t) ci;
        cd.rows          = c.rows;
        cd.n_embd        = c.E;
        cd.streams       = c.S;
        cd.kind          = c.kind;
        cd.target_stream = c.target;
        cd.res           = h_res.data();
        cd.write         = c.use_write ? h_write.data() : nullptr;
        cd.mix_weights   = c.use_weights ? h_weights.data() : nullptr;
        cd.out           = ref_out.data();
        cd.mixed         = c.use_mixed ? ref_mix.data() : nullptr;
        CHECK(maya_core_ref_hc_stream(&cd) == 0, "maya_core_ref_hc_stream succeeds");

        dev_arr<float> d_res(ops, 0, h_res);
        dev_arr<float> d_write(ops, 0, h_write);
        dev_arr<float> d_weights(ops, 0, h_weights);
        dev_arr<float> d_out(ops, 0, c.in_place ? 0u : h_res.size());
        dev_arr<float> d_mix(ops, 0, ref_mix.size());
        if (!c.in_place) {
            d_out.zero();
        }
        if (c.use_mixed) {
            d_mix.zero();
        }

        maya_hc_stream_desc gd = cd;
        gd.res                 = d_res.p;
        gd.write               = c.use_write ? d_write.p : nullptr;
        gd.mix_weights         = c.use_weights ? d_weights.p : nullptr;
        gd.out                 = c.in_place ? d_res.p : d_out.p;
        gd.mixed               = c.use_mixed ? d_mix.p : nullptr;

        ops.hc_stream_ext(l, gd);
        ops.sync(l);

        const auto       got_out = c.in_place ? d_res.download() : d_out.download();
        const parity_err po      = compare_vec(got_out.data(), ref_out.data(), ref_out.size());
        worst_abs                = std::max(worst_abs, po.max_abs);
        CHECK(po.non_fin == 0 && po.max_abs < 2e-5, c.name);
        if (c.use_mixed) {
            const auto       got_mix = d_mix.download();
            const parity_err pm      = compare_vec(got_mix.data(), ref_mix.data(), ref_mix.size());
            worst_abs                = std::max(worst_abs, pm.max_abs);
            CHECK(pm.non_fin == 0 && pm.max_abs < 2e-5, "hc_stream_ext mixed parity");
        }
    }

    std::printf("[PASS] test_w3_hc_stream_ext (5 configs, worst max_abs=%.3e)\n", worst_abs);
}

// ----------------------------------------------------------------------------------------------------------------
// 4. W3 & W4 KV Step (All 8 Formats + FWHT), KV Ring Streaming / Spill Pack & Unpack, and Paged Attention

void test_w3_w4_kv_step_and_ring_spill(q4_dev_ops & ops) {
    q4_launch l{};
    l.dev = 0;

    // 4a. ops.kv_step_ext across ALL 8 maya_kv_format types (encode + decode) + FWHT (op=2)
    {
        const maya_kv_format fmts[] = {MAYA_KV_F32,     MAYA_KV_F16,     MAYA_KV_Q8,
                                       MAYA_KV_FP8,     MAYA_KV_FP4,     MAYA_KV_MLA_FP8,
                                       MAYA_KV_MLA_FP4, MAYA_KV_FP4_HADAMARD};
        const uint32_t       vals   = 256u;
        const uint32_t       seed   = 0x51a7beefu;
        rng_t                rng(0x340301u);
        std::vector<float>   h_src(vals);
        rng.fill(h_src, -8.0f, 8.0f);
        // Inject edge magnitudes (0, -0, tiny subnormals, large values) into first 32 entries.
        h_src[0] = 0.0f;
        h_src[1] = -0.0f;
        h_src[2] = 0.0005f;
        h_src[3] = -0.001953125f;
        h_src[4] = 448.0f;
        h_src[5] = -512.0f;

        dev_arr<float> d_src(ops, 0, h_src);

        for (maya_kv_format fmt : fmts) {
            const size_t         nbytes = maya_kv_row_bytes(fmt, vals);
            std::vector<uint8_t> ref_enc(nbytes, 0u);
            std::vector<float>   ref_dec(vals, 0.0f);

            maya_kv_step_desc ce{};
            ce.struct_size = sizeof(ce);
            ce.op          = 0u;
            ce.format      = (uint32_t) fmt;
            ce.values      = vals;
            ce.seed        = seed;
            ce.src         = h_src.data();
            ce.bytes       = ref_enc.data();
            ce.bytes_cap   = nbytes;
            CHECK(maya_core_ref_kv_step(&ce) == 0, "CPU ref kv_step encode");

            maya_kv_step_desc cd{};
            cd.struct_size = sizeof(cd);
            cd.op          = 1u;
            cd.format      = (uint32_t) fmt;
            cd.values      = vals;
            cd.seed        = seed;
            cd.encoded     = ref_enc.data();
            cd.encoded_len = nbytes;
            cd.dst         = ref_dec.data();
            CHECK(maya_core_ref_kv_step(&cd) == 0, "CPU ref kv_step decode");

            dev_arr<uint8_t> d_enc(ops, 0, nbytes);
            dev_arr<float>   d_dec(ops, 0, vals);
            d_enc.zero();
            d_dec.zero();

            maya_kv_step_desc ge = ce;
            ge.src               = d_src.p;
            ge.bytes             = d_enc.p;
            ops.kv_step_ext(l, ge);

            maya_kv_step_desc gd = cd;
            gd.encoded           = d_enc.p;
            gd.dst               = d_dec.p;
            ops.kv_step_ext(l, gd);
            ops.sync(l);

            const auto       got_enc = d_enc.download();
            const auto       got_dec = d_dec.download();
            const parity_err pe      = compare_vec(got_dec.data(), ref_dec.data(), vals);
            if (fmt == MAYA_KV_FP4_HADAMARD) {
                // FP32 FWHT vs FP64 FWHT can flip a boundary FP4 tie by 1 step; decode from same bytes is exact.
                dev_arr<uint8_t> d_ref_enc(ops, 0, ref_enc);
                maya_kv_step_desc gd2 = gd;
                gd2.encoded           = d_ref_enc.p;
                ops.kv_step_ext(l, gd2);
                ops.sync(l);
                const auto       got_dec2 = d_dec.download();
                const parity_err pe2      = compare_vec(got_dec2.data(), ref_dec.data(), vals);
                CHECK(pe2.non_fin == 0 && pe2.max_abs < 5e-5, "kv_step FP4_HADAMARD decode vs CPU");
                CHECK(pe.non_fin == 0 && pe.l2_rel < 2e-2, "kv_step FP4_HADAMARD encode+decode roundtrip");
            } else {
                const bool bytes_eq = (got_enc == ref_enc);
                CHECK(bytes_eq, "kv_step encode byte-identical to CPU ref");
                CHECK(pe.non_fin == 0 && pe.bit_eq, "kv_step decode 0-ULP bit-identical to CPU ref");
            }
        }

        // op == 2: forward & inverse signed Walsh-Hadamard (out-of-place & in-place)
        const uint32_t had_sizes[] = {64u, 256u, 1024u};
        for (uint32_t hn : had_sizes) {
            std::vector<float> hx(hn);
            rng.fill(hx, -3.0f, 3.0f);
            std::vector<float> ref_fwd(hn), ref_inv(hn);
            CHECK(maya_kv_hadamard_ref(hn, hx.data(), seed, 0, ref_fwd.data()) == 0, "CPU FWHT fwd");
            CHECK(maya_kv_hadamard_ref(hn, ref_fwd.data(), seed, 1, ref_inv.data()) == 0, "CPU FWHT inv");

            dev_arr<float> dx(ops, 0, hx);
            dev_arr<float> dfwd(ops, 0, hn);
            maya_kv_step_desc gf{};
            gf.struct_size = sizeof(gf);
            gf.op          = 2u;
            gf.values      = hn;
            gf.seed        = seed;
            gf.inverse     = 0u;
            gf.src         = dx.p;
            gf.dst         = dfwd.p;
            ops.kv_step_ext(l, gf);

            // In-place inverse on dfwd
            maya_kv_step_desc gi = gf;
            gi.inverse           = 1u;
            gi.src               = dfwd.p;
            gi.dst               = dfwd.p;
            ops.sync(l);
            const auto got_fwd = dfwd.download();
            ops.kv_step_ext(l, gi);
            ops.sync(l);
            const auto got_inv = dfwd.download();

            const parity_err pf = compare_vec(got_fwd.data(), ref_fwd.data(), hn);
            const parity_err pi = compare_vec(got_inv.data(), ref_inv.data(), hn);
            CHECK(pf.non_fin == 0 && pf.max_abs < 2e-5, "kv_step FWHT forward parity");
            CHECK(pi.non_fin == 0 && pi.max_abs < 2e-5, "kv_step FWHT in-place inverse parity");
        }
    }

    // 4b. W3 KV Ring Streaming + Spill-Slot GPU Pack & Unpack (FP16 & FP8) vs maya::kv::Store
    {
        const maya_kv_format ring_fmts[] = {MAYA_KV_F16, MAYA_KV_FP8};
        const uint32_t       n_kv_head   = 2u;
        const uint32_t       head_dim    = 64u;
        const uint32_t       vals        = n_kv_head * head_dim;
        const uint32_t       ring_cells  = 8u;
        const uint32_t       total_toks  = 24u;  // 3 full ring wraps -> 16 evictions to spill
        const uint32_t       batch_sz    = 8u;

        for (maya_kv_format fmt : ring_fmts) {
            const uint32_t stride = (uint32_t) maya_kv_row_bytes(fmt, vals);
            rng_t          rng(0x340310u + (uint64_t) fmt);

            maya::kv::config cfg{};
            cfg.format        = fmt;
            cfg.n_kv_head     = n_kv_head;
            cfg.head_dim      = head_dim;
            cfg.ring_cells    = ring_cells;
            cfg.spill_enabled = true;
            maya::kv::Store store(cfg);

            std::vector<float> all_k((size_t) total_toks * vals);
            std::vector<float> all_v((size_t) total_toks * vals);
            rng.fill(all_k, -4.0f, 4.0f);
            rng.fill(all_v, -4.0f, 4.0f);
            for (uint32_t t = 0; t < total_toks; ++t) {
                store.append(all_k.data() + (size_t) t * vals, all_v.data() + (size_t) t * vals);
            }

            dev_arr<uint8_t> d_ring_k(ops, 0, (size_t) ring_cells * stride);
            dev_arr<uint8_t> d_ring_v(ops, 0, (size_t) ring_cells * stride);
            d_ring_k.zero();
            d_ring_v.zero();

            // Host-side spill archive capturing GPU-evicted slots
            std::vector<uint8_t> spill_archive_k((size_t) (total_toks - ring_cells) * stride, 0u);
            std::vector<uint8_t> spill_archive_v((size_t) (total_toks - ring_cells) * stride, 0u);

            for (uint32_t b0 = 0; b0 < total_toks; b0 += batch_sz) {
                std::vector<uint64_t> pos(batch_sz);
                std::vector<uint8_t>  evict(batch_sz, b0 >= ring_cells ? 1u : 0u);
                std::vector<float>    bk(all_k.begin() + (ptrdiff_t) ((size_t) b0 * vals),
                                      all_k.begin() + (ptrdiff_t) ((size_t) (b0 + batch_sz) * vals));
                std::vector<float>    bv(all_v.begin() + (ptrdiff_t) ((size_t) b0 * vals),
                                      all_v.begin() + (ptrdiff_t) ((size_t) (b0 + batch_sz) * vals));
                for (uint32_t i = 0; i < batch_sz; ++i) {
                    pos[i] = b0 + i;
                }

                dev_arr<uint64_t> d_pos(ops, 0, pos);
                dev_arr<uint8_t>  d_ev(ops, 0, evict);
                dev_arr<float>    d_bk(ops, 0, bk);
                dev_arr<float>    d_bv(ops, 0, bv);
                dev_arr<uint8_t>  d_sp_k(ops, 0, (size_t) batch_sz * stride);
                dev_arr<uint8_t>  d_sp_v(ops, 0, (size_t) batch_sz * stride);

                q4a_kv_ring_op op{};
                op.format            = (uint32_t) fmt;
                op.n_tokens          = batch_sz;
                op.vals_per_token    = vals;
                op.ring_cells        = ring_cells;
                op.slot_stride_bytes = stride;
                op.positions         = d_pos.p;
                op.evict_mask        = d_ev.p;
                op.k_f32_in          = d_bk.p;
                op.v_f32_in          = d_bv.p;
                op.ring_k            = d_ring_k.p;
                op.ring_v            = d_ring_v.p;
                op.spill_k           = d_sp_k.p;
                op.spill_v           = d_sp_v.p;

                ops.sync(l);
                q4g_kv_ring_pack(nullptr, op);
                Q4G_CHECK(Q4G(DeviceSynchronize)());

                if (b0 >= ring_cells) {
                    const auto sk = d_sp_k.download();
                    const auto sv = d_sp_v.download();
                    const size_t dst_off = (size_t) (b0 - ring_cells) * stride;
                    std::memcpy(spill_archive_k.data() + dst_off, sk.data(), sk.size());
                    std::memcpy(spill_archive_v.data() + dst_off, sv.data(), sv.size());
                }
            }

            // Unpack the 8 resident ring positions [16..23] and compare 0-ULP vs maya::kv::Store::read
            {
                std::vector<uint64_t> pos(ring_cells);
                for (uint32_t i = 0; i < ring_cells; ++i) {
                    pos[i] = total_toks - ring_cells + i;
                }
                dev_arr<uint64_t> d_pos(ops, 0, pos);
                dev_arr<float>    d_ok(ops, 0, (size_t) ring_cells * vals);
                dev_arr<float>    d_ov(ops, 0, (size_t) ring_cells * vals);

                q4a_kv_ring_op uop{};
                uop.format            = (uint32_t) fmt;
                uop.n_tokens          = ring_cells;
                uop.vals_per_token    = vals;
                uop.ring_cells        = ring_cells;
                uop.slot_stride_bytes = stride;
                uop.positions         = d_pos.p;
                uop.k_f32_out         = d_ok.p;
                uop.v_f32_out         = d_ov.p;
                uop.ring_k            = d_ring_k.p;
                uop.ring_v            = d_ring_v.p;

                ops.sync(l);
                q4g_kv_ring_unpack(nullptr, uop);
                Q4G_CHECK(Q4G(DeviceSynchronize)());

                const auto got_k = d_ok.download();
                const auto got_v = d_ov.download();
                for (uint32_t i = 0; i < ring_cells; ++i) {
                    std::vector<float> rk(vals), rv(vals);
                    CHECK(store.is_resident(pos[i]), "Store::is_resident ring slot");
                    store.fetch(pos[i], rk.data(), rv.data(), false);
                    const auto pk = compare_vec(got_k.data() + (size_t) i * vals, rk.data(), vals);
                    const auto pv = compare_vec(got_v.data() + (size_t) i * vals, rv.data(), vals);
                    CHECK(pk.bit_eq && pv.bit_eq, "kv_ring resident unpack 0-ULP vs Store");
                }
            }

            // Reload and unpack all 16 spilled positions [0..15] from spill archive and compare 0-ULP vs Store
            {
                const uint32_t   n_sp = total_toks - ring_cells;
                dev_arr<uint8_t> d_spk(ops, 0, spill_archive_k);
                dev_arr<uint8_t> d_spv(ops, 0, spill_archive_v);
                dev_arr<float>   d_ok(ops, 0, (size_t) n_sp * vals);
                dev_arr<float>   d_ov(ops, 0, (size_t) n_sp * vals);

                q4a_kv_ring_op suop{};
                suop.format            = (uint32_t) fmt;
                suop.n_tokens          = n_sp;
                suop.vals_per_token    = vals;
                suop.ring_cells        = 0u;  // linear spill buffer
                suop.slot_stride_bytes = stride;
                suop.k_f32_out         = d_ok.p;
                suop.v_f32_out         = d_ov.p;
                suop.ring_k            = d_spk.p;
                suop.ring_v            = d_spv.p;

                ops.sync(l);
                q4g_kv_ring_unpack(nullptr, suop);
                Q4G_CHECK(Q4G(DeviceSynchronize)());

                const auto got_k = d_ok.download();
                const auto got_v = d_ov.download();
                for (uint32_t i = 0; i < n_sp; ++i) {
                    std::vector<float> rk(vals), rv(vals);
                    CHECK(store.is_spilled(i), "Store::is_spilled slot");
                    store.fetch(i, rk.data(), rv.data(), false);
                    const auto pk = compare_vec(got_k.data() + (size_t) i * vals, rk.data(), vals);
                    const auto pv = compare_vec(got_v.data() + (size_t) i * vals, rv.data(), vals);
                    CHECK(pk.bit_eq && pv.bit_eq, "kv_ring spill unpack 0-ULP vs Store");
                }
            }
        }
    }

    // 4c. W4 Paged FP8 & FP16 Attention (shuffled physical page table + sinks + rel_bias + L2 clip)
    {
        const maya_kv_format paged_fmts[] = {MAYA_KV_FP8, MAYA_KV_F16};
        const uint32_t       kv_len       = 20u;
        const uint32_t       q_tokens     = 6u;
        const uint32_t       q_pos0       = 14u;  // attend into [0..19]
        const uint32_t       H            = 8u;
        const uint32_t       KVH          = 2u;
        const uint32_t       D            = 64u;
        const uint32_t       page_size    = 4u;
        const uint32_t       n_pages      = (kv_len + page_size - 1u) / page_size;
        const uint32_t       W            = 10u;
        const uint32_t       n_sinks      = 2u;
        const float          l2_clip      = 2.0f;

        // Shuffled physical page mapping
        const std::vector<int32_t> page_table = {3, 0, 4, 1, 2};
        CHECK(page_table.size() == n_pages, "page_table size");

        for (maya_kv_format fmt : paged_fmts) {
            rng_t              rng(0x340350u + (uint64_t) fmt);
            const size_t       head_bytes = maya_kv_row_bytes(fmt, D);
            const size_t       tok_bytes  = (size_t) KVH * head_bytes;
            const size_t       page_bytes = (size_t) page_size * tok_bytes;
            std::vector<float> h_q_full((size_t) kv_len * H * D);
            std::vector<float> h_k_raw((size_t) kv_len * KVH * D);
            std::vector<float> h_v_raw((size_t) kv_len * KVH * D);
            std::vector<float> h_sinks((size_t) H * n_sinks);
            std::vector<float> h_bias((size_t) H * (2u * W + 1u));
            rng.fill(h_q_full, -2.5f, 2.5f);
            rng.fill(h_k_raw, -2.5f, 2.5f);
            rng.fill(h_v_raw, -1.5f, 1.5f);
            rng.fill(h_sinks, -0.5f, 1.5f);
            rng.fill(h_bias, -0.4f, 0.4f);

            // Quantize K/V into shuffled physical pages AND decode back for exact CPU reference
            std::vector<uint8_t> k_pages((size_t) n_pages * page_bytes, 0u);
            std::vector<uint8_t> v_pages((size_t) n_pages * page_bytes, 0u);
            std::vector<float>   k_deq(h_k_raw.size(), 0.0f);
            std::vector<float>   v_deq(h_v_raw.size(), 0.0f);
            for (uint32_t j = 0; j < kv_len; ++j) {
                const int32_t  phys = page_table[j / page_size];
                const uint32_t off  = j % page_size;
                for (uint32_t kh = 0; kh < KVH; ++kh) {
                    const size_t src_off = ((size_t) j * KVH + kh) * D;
                    const size_t dst_off = (size_t) phys * page_bytes + (size_t) off * tok_bytes + (size_t) kh * head_bytes;
                    CHECK(maya_kv_encode_ref(fmt, D, h_k_raw.data() + src_off, k_pages.data() + dst_off, 0u) == 0,
                          "encode paged K");
                    CHECK(maya_kv_encode_ref(fmt, D, h_v_raw.data() + src_off, v_pages.data() + dst_off, 0u) == 0,
                          "encode paged V");
                    CHECK(maya_kv_decode_ref(fmt, D, k_pages.data() + dst_off, k_deq.data() + src_off, 0u) == 0,
                          "decode paged K");
                    CHECK(maya_kv_decode_ref(fmt, D, v_pages.data() + dst_off, v_deq.data() + src_off, 0u) == 0,
                          "decode paged V");
                }
            }

            // CPU reference via maya_core_ref_swa over full kv_len, then slice [q_pos0 .. q_pos0 + q_tokens)
            std::vector<float> ref_full((size_t) kv_len * H * D, 0.0f);
            maya_swa_desc      cd{};
            cd.struct_size = sizeof(cd);
            cd.tokens      = kv_len;
            cd.n_head      = H;
            cd.n_kv_head   = KVH;
            cd.head_dim    = D;
            cd.window      = W;
            cd.causal      = 1u;
            cd.n_sinks     = n_sinks;
            cd.l2_clip     = l2_clip;
            cd.q           = h_q_full.data();
            cd.k           = k_deq.data();
            cd.v           = v_deq.data();
            cd.sinks       = h_sinks.data();
            cd.rel_bias    = h_bias.data();
            cd.out         = ref_full.data();
            CHECK(maya_core_ref_swa(&cd) == 0, "CPU ref paged SWA");

            std::vector<float> h_q_slice(h_q_full.begin() + (ptrdiff_t) ((size_t) q_pos0 * H * D),
                                         h_q_full.begin() + (ptrdiff_t) ((size_t) (q_pos0 + q_tokens) * H * D));
            std::vector<float> ref_slice(ref_full.begin() + (ptrdiff_t) ((size_t) q_pos0 * H * D),
                                         ref_full.begin() + (ptrdiff_t) ((size_t) (q_pos0 + q_tokens) * H * D));

            dev_arr<int32_t> d_pt(ops, 0, page_table);
            dev_arr<uint8_t> d_kp(ops, 0, k_pages);
            dev_arr<uint8_t> d_vp(ops, 0, v_pages);
            dev_arr<float>   d_q(ops, 0, h_q_slice);
            dev_arr<float>   d_sinks(ops, 0, h_sinks);
            dev_arr<float>   d_bias(ops, 0, h_bias);
            dev_arr<float>   d_out(ops, 0, ref_slice.size());
            d_out.zero();

            q4a_kv_paged_attn pa{};
            pa.format     = (uint32_t) fmt;
            pa.tokens     = q_tokens;
            pa.kv_len     = kv_len;
            pa.q_pos0     = q_pos0;
            pa.n_head     = H;
            pa.n_kv_head  = KVH;
            pa.head_dim   = D;
            pa.page_size  = page_size;
            pa.window     = W;
            pa.causal     = 1u;
            pa.n_sinks    = n_sinks;
            pa.l2_clip    = l2_clip;
            pa.page_table = d_pt.p;
            pa.k_pages    = d_kp.p;
            pa.v_pages    = d_vp.p;
            pa.q          = d_q.p;
            pa.sinks      = d_sinks.p;
            pa.rel_bias   = d_bias.p;
            pa.out        = d_out.p;

            ops.sync(l);
            q4g_kv_paged_attn(nullptr, pa);
            Q4G_CHECK(Q4G(DeviceSynchronize)());

            const auto       got = d_out.download();
            const parity_err pe  = compare_vec(got.data(), ref_slice.data(), ref_slice.size());
            CHECK(pe.non_fin == 0 && pe.max_abs < 5e-5 && pe.l2_rel < 2e-5,
                  fmt == MAYA_KV_FP8 ? "kv_paged_attn FP8 parity" : "kv_paged_attn FP16 parity");
        }
    }

    std::printf("[PASS] test_w3_w4_kv_step_and_ring_spill (all 8 KV formats, ring+spill FP16/FP8 0-ULP, paged attn)\n");
}

// ----------------------------------------------------------------------------------------------------------------
// 5. W3 MXFP8 Engram Side-Table Async H2D Staging & Fused GPU Dequant / Gated Residual Add

void test_w3_engram_mxfp8_staging(q4_dev_ops & ops) {
    namespace fs       = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "maya_test_w3_engram_mxfp8.bin";
    std::error_code ec;
    fs::remove(tmp, ec);

    const uint32_t rows       = 256u;
    const uint32_t vals       = 256u;
    const float    tbl_scale  = 0.75f;
    const uint32_t row_bytes  = (uint32_t) maya::side::row_bytes(maya::side::row_mxfp8, vals);
    CHECK(row_bytes == (vals / 32u) * 33u, "MXFP8 row_bytes == (vals/32)*33");

    rng_t rng(0x340500u);
    maya::side::table_desc td{};
    td.struct_size = sizeof(td);
    td.kind        = 2u;  // Engram side-table tag
    td.type        = maya::side::row_mxfp8;
    td.rows        = rows;
    td.values      = vals;
    td.encoded     = row_bytes;
    td.scale       = tbl_scale;
    {
        std::vector<uint8_t> table_bytes((size_t) rows * row_bytes, 0u);
        std::vector<float>   row(vals);
        for (uint32_t r = 0; r < rows; ++r) {
            rng.fill(row, -6.0f, 6.0f);
            maya::side::encode_row(maya::side::row_mxfp8, vals, row.data(), tbl_scale,
                                   table_bytes.data() + (size_t) r * row_bytes);
        }
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char *>(table_bytes.data()), (std::streamsize) table_bytes.size());
        CHECK(ofs.good(), "write MXFP8 Engram side-table file");
    }

    double worst_fused_abs = 0.0;
    {
        std::string           fsrc_err;
        maya::side::source_v1 fsrc = maya::side::file_source(tmp.string().c_str(), td, true, &fsrc_err);
        CHECK(fsrc_err.empty(), "open O_DIRECT file_source for MXFP8 Engram table");
        maya::side::Reader reader(td, fsrc, (uint64_t) 16u * row_bytes);

        const uint32_t   batch_rows = 12u;
        q4g_ple_stager   stager(ops, 0, batch_rows, row_bytes, 2);
        dev_arr<uint8_t> d_raw(ops, 0, (size_t) batch_rows * row_bytes);
        dev_arr<float>   d_out(ops, 0, (size_t) batch_rows * vals);
        dev_arr<float>   d_res(ops, 0, (size_t) batch_rows * vals);
        dev_arr<float>   d_gate(ops, 0, batch_rows);

        q4_launch l{};
        l.dev = 0;

        for (uint32_t bi = 0; bi < 4u; ++bi) {
            std::vector<uint32_t> ids(batch_rows);
            for (uint32_t i = 0; i < batch_rows; ++i) {
                ids[i] = (bi * 53u + i * 19u) % rows;
            }
            std::vector<float> ref_bare((size_t) batch_rows * vals, 0.0f);
            reader.gather(ids.data(), batch_rows, ref_bare.data(), true);

            stager.stage_raw_async(reader, ids.data(), batch_rows, d_raw.p, l, true);
            ops.sync(l);

            // 5a. Bare MXFP8 GPU dequant -> 0-ULP bit-identical vs Reader::gather
            q4a_engram_dequant ed{};
            ed.n_rows      = batch_rows;
            ed.values      = vals;
            ed.row_bytes   = row_bytes;
            ed.ldy         = vals;
            ed.table_scale = tbl_scale;
            ed.raw_mxfp8   = d_raw.p;
            ed.out         = d_out.p;
            q4g_engram_dequant(nullptr, ed);
            Q4G_CHECK(Q4G(DeviceSynchronize)());

            const auto       got_bare = d_out.download();
            const parity_err pb       = compare_vec(got_bare.data(), ref_bare.data(), ref_bare.size());
            CHECK(pb.non_fin == 0 && pb.bit_eq, "Engram MXFP8 bare GPU dequant 0-ULP vs Reader::gather");

            // 5b. Fused MXFP8 GPU dequant * row_gate + residual
            std::vector<float> h_res((size_t) batch_rows * vals);
            std::vector<float> h_gate(batch_rows);
            rng.fill(h_res, -2.0f, 2.0f);
            rng.fill(h_gate, 0.1f, 1.5f);
            d_res.upload(h_res);
            d_gate.upload(h_gate);
            ops.sync(l);

            ed.row_gate = d_gate.p;
            ed.residual = d_res.p;
            q4g_engram_dequant(nullptr, ed);
            Q4G_CHECK(Q4G(DeviceSynchronize)());

            std::vector<float> ref_fused((size_t) batch_rows * vals, 0.0f);
            for (uint32_t r = 0; r < batch_rows; ++r) {
                for (uint32_t c = 0; c < vals; ++c) {
                    const size_t idx = (size_t) r * vals + c;
                    ref_fused[idx]   = (float) ((double) ref_bare[idx] * (double) h_gate[r] + (double) h_res[idx]);
                }
            }
            const auto       got_fused = d_out.download();
            const parity_err pf        = compare_vec(got_fused.data(), ref_fused.data(), ref_fused.size());
            worst_fused_abs            = std::max(worst_fused_abs, pf.max_abs);
            CHECK(pf.non_fin == 0 && pf.max_abs < 5e-6, "Engram MXFP8 fused gate+residual parity");
        }

        stager.flush();
        CHECK(stager.stats().batches_staged == 4u && stager.stats().rows_staged == 4u * batch_rows,
              "Engram stager batch/row counters");
    }
    fs::remove(tmp, ec);

    std::printf("[PASS] test_w3_engram_mxfp8_staging (4 async O_DIRECT batches, 0-ULP bare, fused max_abs=%.3e)\n",
                worst_fused_abs);
}

// ----------------------------------------------------------------------------------------------------------------
// 6. W4 NVFP4 (with per-tensor / per-expert .scale) & RDNA-Friendly Wave32 IQ Decode and GEMV

void test_w4_nvfp4_iq_rdna_decode(q4_dev_ops & ops) {
    struct iq_case {
        const char * name;
        uint32_t     type;
        float        tensor_scale;
        bool         per_expert;
    };
    const iq_case cases[] = {
        {"NVFP4_tensor_scale", q4::T_NVFP4, 0.375f, false},
        {"NVFP4_per_expert_scale", q4::T_NVFP4, 1.0f, true},
        {"IQ4_NL", q4::T_IQ4_NL, 1.0f, false},
        {"IQ4_XS", q4::T_IQ4_XS, 1.0f, false},
        {"IQ3_S", q4::T_IQ3_S, 1.0f, false},
        {"IQ3_XXS", q4::T_IQ3_XXS, 1.0f, false},
        {"IQ2_S", q4::T_IQ2_S, 1.0f, false},
        {"IQ2_XS", q4::T_IQ2_XS, 1.0f, false},
        {"IQ2_XXS", q4::T_IQ2_XXS, 1.0f, false},
        {"IQ1_S", q4::T_IQ1_S, 1.0f, false},
        {"IQ1_M", q4::T_IQ1_M, 1.0f, false},
    };

    const int n_in  = 512;
    const int n_out = 48;
    const int T     = 4;
    q4_launch l{};
    l.dev            = 0;
    double worst_abs = 0.0;
    double worst_l2  = 0.0;

    rng_t              xrng(0x340600u);
    std::vector<float> h_x((size_t) T * (size_t) n_in);
    xrng.fill(h_x, -1.0f, 1.0f);
    dev_arr<float> d_x(ops, 0, h_x);

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const iq_case & c         = cases[ci];
        const int       n_experts = c.per_expert ? 3 : 1;
        int             qk = 0, bbytes = 0;
        CHECK(q4d_block_of(c.type, qk, bbytes), "q4d_block_of");
        const uint64_t row_bytes     = (uint64_t) (n_in / qk) * (uint64_t) bbytes;
        const uint64_t expert_stride = (uint64_t) n_out * row_bytes;

        const auto         wbytes = make_valid_quant_bytes(c.type, n_experts, n_out, n_in, 0x340610u + ci * 19u);
        std::vector<float> exp_scales;
        if (c.per_expert) {
            exp_scales = {0.5f, 1.25f, 2.0f};
        }

        // CPU reference dequantize via q4::dequantize_row * scale
        std::vector<float> ref_deq((size_t) n_experts * (size_t) n_out * (size_t) n_in, 0.0f);
        for (int e = 0; e < n_experts; ++e) {
            const float sc = c.per_expert ? exp_scales[(size_t) e] : c.tensor_scale;
            for (int r = 0; r < n_out; ++r) {
                const uint8_t * src = wbytes.data() + (uint64_t) e * expert_stride + (uint64_t) r * row_bytes;
                float *         dst = ref_deq.data() + ((size_t) e * (size_t) n_out + (size_t) r) * (size_t) n_in;
                q4::dequantize_row(c.type, src, dst, n_in);
                if (sc != 1.0f) {
                    for (int i = 0; i < n_in; ++i) {
                        dst[i] *= sc;
                    }
                }
            }
        }

        dev_arr<uint8_t> d_w(ops, 0, wbytes);
        dev_arr<float>   d_scales(ops, 0, exp_scales);
        dev_arr<float>   d_deq(ops, 0, ref_deq.size());
        d_deq.zero();

        q4_wdesc wd{};
        wd.data          = d_w.p;
        wd.type          = c.type;
        wd.n_in          = n_in;
        wd.n_out         = n_out;
        wd.row_bytes     = row_bytes;
        wd.expert_stride = n_experts > 1 ? expert_stride : 0u;

        q4a_rdna_iq_decode da{};
        da.w                = wd;
        da.y                = d_deq.p;
        da.ldy              = n_in;
        da.row0             = 0;
        da.n_rows           = n_out;
        da.expert0          = 0;
        da.n_experts        = n_experts;
        da.tensor_scale     = c.tensor_scale;
        da.per_expert_scale = c.per_expert ? d_scales.p : nullptr;

        ops.sync(l);
        q4g_nvfp4_iq_decode_rdna(nullptr, da);
        Q4G_CHECK(Q4G(DeviceSynchronize)());

        const auto       got_deq = d_deq.download();
        const parity_err pd      = compare_vec(got_deq.data(), ref_deq.data(), ref_deq.size());
        CHECK(pd.non_fin == 0 && pd.bit_eq, c.name);

        // GEMV test on last expert (e = n_experts - 1) vs FP64 CPU dot
        const int          ev = n_experts - 1;
        std::vector<float> ref_y((size_t) T * (size_t) n_out, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < n_out; ++r) {
                double        acc  = 0.0;
                const float * wrow = ref_deq.data() + ((size_t) ev * (size_t) n_out + (size_t) r) * (size_t) n_in;
                const float * xrow = h_x.data() + (size_t) t * (size_t) n_in;
                for (int i = 0; i < n_in; ++i) {
                    acc += (double) wrow[i] * (double) xrow[i];
                }
                ref_y[(size_t) t * (size_t) n_out + (size_t) r] = (float) acc;
            }
        }

        dev_arr<float> d_y(ops, 0, ref_y.size());
        d_y.zero();
        q4a_rdna_iq_gemv ga{};
        ga.w                = wd;
        ga.x                = d_x.p;
        ga.y                = d_y.p;
        ga.T                = T;
        ga.ldx              = n_in;
        ga.ldy              = n_out;
        ga.expert           = ev;
        ga.tensor_scale     = c.tensor_scale;
        ga.per_expert_scale = c.per_expert ? d_scales.p : nullptr;

        ops.sync(l);
        q4g_nvfp4_iq_gemv_rdna(nullptr, ga);
        Q4G_CHECK(Q4G(DeviceSynchronize)());

        const auto       got_y = d_y.download();
        const parity_err py    = compare_vec(got_y.data(), ref_y.data(), ref_y.size());
        worst_abs              = std::max(worst_abs, py.max_abs);
        worst_l2               = std::max(worst_l2, py.l2_rel);
        CHECK(py.non_fin == 0 && py.max_abs < 5e-4 && py.l2_rel < 2e-5, c.name);
    }

    std::printf("[PASS] test_w4_nvfp4_iq_rdna_decode (11 cases across NVFP4+9 IQ types, 0-ULP decode, GEMV max_abs=%.3e, l2_rel=%.3e)\n",
                worst_abs, worst_l2);
}

// ----------------------------------------------------------------------------------------------------------------
// 7. W3 DFly2 Verification / Scoring & W4 DSpark Fused Head / Scoring

void test_w3_dfly2_and_w4_dspark_drafters(q4_dev_ops & ops) {
    q4_launch l{};
    l.dev = 0;

    // 7a. W3 DFly2 GPU verification & log-prob scoring vs maya::draft::Drafter::verify
    {
        const uint32_t vocab    = 1024u;
        const uint32_t n_drafts = 5u;
        const uint32_t taps[2]  = {1u, 3u};

        maya::draft::config dcfg{};
        dcfg.family     = maya::draft::dfly2;
        dcfg.max_drafts = 8u;
        dcfg.vocab      = vocab;
        dcfg.n_embd     = 64u;
        dcfg.n_layer    = 4u;
        dcfg.n_taps     = 2u;
        dcfg.tap_layers = taps;
        maya::draft::Drafter drafter(dcfg);

        auto run_dfly_case = [&](const char * label, const std::vector<uint32_t> & drafts,
                                 const std::vector<int32_t> & forced_argmax, int nan_row) {
            rng_t              rng(0x340700u + (uint64_t) (nan_row + 10));
            std::vector<float> logits((size_t) (n_drafts + 1u) * vocab);
            rng.fill(logits, -3.0f, 3.0f);
            for (uint32_t r = 0; r <= n_drafts; ++r) {
                if ((int) r == nan_row) {
                    logits[(size_t) r * vocab + 77u] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    logits[(size_t) r * vocab + (uint32_t) forced_argmax[r]] = 9.5f;
                    // Test tie-breaking on row 0: put identical peak at a higher index, lowest index must win.
                    if (r == 0u && (uint32_t) forced_argmax[r] + 10u < vocab) {
                        logits[(size_t) r * vocab + (uint32_t) forced_argmax[r] + 10u] = 9.5f;
                    }
                }
            }

            // FP64 CPU log-prob reference
            std::vector<float> ref_lp(n_drafts, -std::numeric_limits<float>::infinity());
            for (uint32_t r = 0; r < n_drafts; ++r) {
                if ((int) r == nan_row) {
                    continue;
                }
                double mx = -std::numeric_limits<double>::infinity();
                for (uint32_t j = 0; j < vocab; ++j) {
                    mx = std::max(mx, (double) logits[(size_t) r * vocab + j]);
                }
                double sum = 0.0;
                for (uint32_t j = 0; j < vocab; ++j) {
                    sum += std::exp((double) logits[(size_t) r * vocab + j] - mx);
                }
                ref_lp[r] = (float) ((double) logits[(size_t) r * vocab + drafts[r]] - (mx + std::log(sum)));
            }

            // CPU Drafter::verify reference
            std::vector<int32_t>  cpu_am = forced_argmax;
            if (nan_row >= 0) {
                cpu_am[(size_t) nan_row] = -1;
            }
            uint32_t              ref_acc = 0u;
            std::vector<uint32_t> ref_emit(n_drafts + 1u, 0u);
            const uint32_t ref_ecnt = drafter.verify(drafts.data(), n_drafts, cpu_am.data(), &ref_acc, ref_emit.data(),
                                                     (uint32_t) ref_emit.size());

            dev_arr<float>    d_lg(ops, 0, logits);
            dev_arr<uint32_t> d_dr(ops, 0, drafts);
            dev_arr<int32_t>  d_am(ops, 0, n_drafts + 1u);
            dev_arr<float>    d_lp(ops, 0, n_drafts);
            dev_arr<uint32_t> d_acc(ops, 0, 1u);
            dev_arr<uint32_t> d_ecnt(ops, 0, 1u);
            dev_arr<uint32_t> d_emit(ops, 0, n_drafts + 1u);
            d_emit.zero();

            q4a_dfly2_verify va{};
            va.n_drafts       = n_drafts;
            va.vocab          = vocab;
            va.ldl            = vocab;
            va.logits         = d_lg.p;
            va.drafts         = d_dr.p;
            va.model_argmax   = d_am.p;
            va.draft_logprob  = d_lp.p;
            va.accepted_count = d_acc.p;
            va.emitted_count  = d_ecnt.p;
            va.emitted        = d_emit.p;

            ops.sync(l);
            q4g_dfly2_verify_score(nullptr, va);
            Q4G_CHECK(Q4G(DeviceSynchronize)());

            const auto got_am   = d_am.download();
            const auto got_lp   = d_lp.download();
            const auto got_acc  = d_acc.download();
            const auto got_ecnt = d_ecnt.download();
            const auto got_emit = d_emit.download();

            CHECK(got_am == cpu_am, label);
            CHECK(got_acc[0] == ref_acc && got_ecnt[0] == ref_ecnt, label);
            bool emit_ok = true;
            for (uint32_t i = 0; i < ref_ecnt; ++i) {
                if (got_emit[i] != ref_emit[i]) {
                    emit_ok = false;
                }
            }
            CHECK(emit_ok, label);
            for (uint32_t r = 0; r < n_drafts; ++r) {
                if ((int) r == nan_row) {
                    CHECK(std::isinf(got_lp[r]) && got_lp[r] < 0.0f, "DFly2 NaN row logprob == -inf");
                } else {
                    CHECK(std::fabs((double) got_lp[r] - (double) ref_lp[r]) < 2e-5, "DFly2 draft logprob parity");
                }
            }
        };

        run_dfly_case("DFly2_full_accept_plus_bonus", {11, 22, 33, 44, 55}, {11, 22, 33, 44, 55, 66}, -1);
        run_dfly_case("DFly2_mid_reject_correction", {11, 22, 33, 44, 55}, {11, 22, 99, 44, 55, 66}, -1);
        run_dfly_case("DFly2_nonfinite_guard_row1", {11, 22, 33, 44, 55}, {11, 22, 33, 44, 55, 66}, 1);
    }

    // 7b. W4 DSpark Multi-Tap Drafter Head & Scoring vs FP64 CPU reference
    {
        const uint32_t n_taps    = 4u;
        const uint32_t n_embd    = 256u;
        const uint32_t draft_dim = 128u;
        const uint32_t vocab     = 512u;
        const float    rms_eps   = 1e-5f;

        rng_t              rng(0x340750u);
        std::vector<float> h_taps((size_t) n_taps * n_embd);
        std::vector<float> h_fuse_w = {0.15f, 0.25f, 0.30f, 0.30f};
        std::vector<float> h_norm_w(n_embd);
        std::vector<float> h_proj_w((size_t) draft_dim * n_embd);
        std::vector<float> h_proj_b(draft_dim);
        std::vector<float> h_head_w((size_t) vocab * draft_dim);
        rng.fill(h_taps, -1.5f, 1.5f);
        rng.fill(h_norm_w, 0.5f, 1.5f);
        rng.fill(h_proj_w, -0.2f, 0.2f);
        rng.fill(h_proj_b, -0.1f, 0.1f);
        rng.fill(h_head_w, -0.25f, 0.25f);

        // FP64 CPU reference
        std::vector<float> ref_fused(n_embd, 0.0f);
        double             sq = 0.0;
        for (uint32_t e = 0; e < n_embd; ++e) {
            double acc = 0.0;
            for (uint32_t k = 0; k < n_taps; ++k) {
                acc += (double) h_fuse_w[k] * (double) h_taps[(size_t) k * n_embd + e];
            }
            ref_fused[e] = (float) acc;
            sq += acc * acc;
        }
        const double rstd = 1.0 / std::sqrt(sq / (double) n_embd + (double) rms_eps);
        for (uint32_t e = 0; e < n_embd; ++e) {
            ref_fused[e] = (float) ((double) ref_fused[e] * rstd * (double) h_norm_w[e]);
        }
        std::vector<float> ref_hidden(draft_dim, 0.0f);
        for (uint32_t d = 0; d < draft_dim; ++d) {
            double acc = (double) h_proj_b[d];
            for (uint32_t e = 0; e < n_embd; ++e) {
                acc += (double) h_proj_w[(size_t) d * n_embd + e] * (double) ref_fused[e];
            }
            ref_hidden[d] = (float) (acc / (1.0 + std::exp(-acc)));
        }
        std::vector<float> ref_logits(vocab, 0.0f);
        uint32_t           ref_best_tok   = 0u;
        double             ref_best_score = -std::numeric_limits<double>::infinity();
        for (uint32_t v = 0; v < vocab; ++v) {
            double acc = 0.0;
            for (uint32_t d = 0; d < draft_dim; ++d) {
                acc += (double) h_head_w[(size_t) v * draft_dim + d] * (double) ref_hidden[d];
            }
            ref_logits[v] = (float) acc;
            if (acc > ref_best_score) {
                ref_best_score = acc;
                ref_best_tok   = v;
            }
        }

        dev_arr<float>    d_taps(ops, 0, h_taps);
        dev_arr<float>    d_fw(ops, 0, h_fuse_w);
        dev_arr<float>    d_nw(ops, 0, h_norm_w);
        dev_arr<float>    d_pw(ops, 0, h_proj_w);
        dev_arr<float>    d_pb(ops, 0, h_proj_b);
        dev_arr<float>    d_hw(ops, 0, h_head_w);
        dev_arr<float>    d_fused(ops, 0, n_embd);
        dev_arr<float>    d_hid(ops, 0, draft_dim);
        dev_arr<float>    d_lg(ops, 0, vocab);
        dev_arr<uint32_t> d_btok(ops, 0, 1u);
        dev_arr<float>    d_bscr(ops, 0, 1u);
        dev_arr<float>    d_conf(ops, 0, 1u);

        for (uint32_t step = 0; step < 4u; ++step) {
            q4a_dspark_head dh{};
            dh.n_taps          = n_taps;
            dh.n_embd          = n_embd;
            dh.draft_dim       = draft_dim;
            dh.vocab           = vocab;
            dh.step            = step;
            dh.rms_eps         = rms_eps;
            dh.taps            = d_taps.p;
            dh.fuse_w          = d_fw.p;
            dh.norm_w          = d_nw.p;
            dh.proj_w          = d_pw.p;
            dh.proj_b          = d_pb.p;
            dh.head_w          = d_hw.p;
            dh.fused_out       = d_fused.p;
            dh.hidden_out      = d_hid.p;
            dh.logits_out      = d_lg.p;
            dh.best_token      = d_btok.p;
            dh.best_score      = d_bscr.p;
            dh.step_confidence = d_conf.p;

            ops.sync(l);
            q4g_dspark_head_score(nullptr, dh);
            Q4G_CHECK(Q4G(DeviceSynchronize)());

            const auto got_fused = d_fused.download();
            const auto got_hid   = d_hid.download();
            const auto got_lg    = d_lg.download();
            const auto got_btok  = d_btok.download();
            const auto got_bscr  = d_bscr.download();
            const auto got_conf  = d_conf.download();

            const auto pf = compare_vec(got_fused.data(), ref_fused.data(), n_embd);
            const auto ph = compare_vec(got_hid.data(), ref_hidden.data(), draft_dim);
            const auto pl = compare_vec(got_lg.data(), ref_logits.data(), vocab);
            CHECK(pf.non_fin == 0 && pf.max_abs < 2e-5, "DSpark fused RMSNorm parity");
            CHECK(ph.non_fin == 0 && ph.max_abs < 2e-5, "DSpark hidden proj+SiLU parity");
            CHECK(pl.non_fin == 0 && pl.max_abs < 5e-5, "DSpark vocab logits parity");
            CHECK(got_btok[0] == ref_best_tok, "DSpark best_token exact match");
            CHECK(std::fabs((double) got_bscr[0] - ref_best_score) < 5e-5, "DSpark best_score parity");
            const float ref_conf = (float) (0.95 / (double) (step + 1u));
            CHECK(std::fabs(got_conf[0] - ref_conf) < 1e-6f, "DSpark step_confidence formula");
        }
    }

    std::printf("[PASS] test_w3_dfly2_and_w4_dspark_drafters (DFly2 3 scenarios + DSpark 4 steps)\n");
}

// ----------------------------------------------------------------------------------------------------------------
// 8. Multi-Layer W3 & W4 End-to-End Forward Steps (GPU vs CPU Reference)

void test_multilayer_w3_w4_forward(q4_dev_ops & ops) {
    q4_launch l{};
    l.dev = 0;

    // 8a. 4-layer W3 forward: 4-stream HC mix -> SWA+sinks -> KV FP8 ring pack/unpack -> MXFP8 Engram -> HC combine -> DFly2 verify
    {
        const uint32_t n_layers   = 4u;
        const uint32_t T          = 6u;
        const uint32_t H          = 4u;
        const uint32_t KVH        = 2u;
        const uint32_t D          = 64u;
        const uint32_t E          = H * D;  // 256
        const uint32_t kv_vals    = KVH * D;
        const uint32_t S          = 4u;
        const uint32_t W          = 4u;
        const uint32_t n_sinks    = 2u;
        const uint32_t ring_cells = 8u;
        const uint32_t kv_stride  = (uint32_t) maya_kv_row_bytes(MAYA_KV_FP8, kv_vals);
        const uint32_t eng_bytes  = (E / 32u) * 33u;

        rng_t              rng(0x340800u);
        std::vector<float> h_res((size_t) T * S * E);
        rng.fill(h_res, -1.0f, 1.0f);

        std::vector<float> cpu_res = h_res;
        dev_arr<float>     d_res(ops, 0, h_res);
        dev_arr<float>     d_mixed(ops, 0, (size_t) T * E);
        dev_arr<float>     d_swa_out(ops, 0, (size_t) T * E);
        dev_arr<float>     d_eng_out(ops, 0, (size_t) T * E);
        dev_arr<uint8_t>   d_rk(ops, 0, (size_t) ring_cells * kv_stride);
        dev_arr<uint8_t>   d_rv(ops, 0, (size_t) ring_cells * kv_stride);
        dev_arr<float>     d_k_deq(ops, 0, (size_t) T * kv_vals);
        dev_arr<float>     d_v_deq(ops, 0, (size_t) T * kv_vals);

        std::vector<uint64_t> h_pos(T);
        for (uint32_t t = 0; t < T; ++t) {
            h_pos[t] = t;
        }
        dev_arr<uint64_t> d_pos(ops, 0, h_pos);

        for (uint32_t ly = 0; ly < n_layers; ++ly) {
            std::vector<float> h_mw((size_t) T * S * S);
            std::vector<float> h_k((size_t) T * kv_vals);
            std::vector<float> h_v((size_t) T * kv_vals);
            std::vector<float> h_sinks((size_t) H * n_sinks);
            std::vector<float> h_eng_src((size_t) T * E);
            std::vector<float> h_eng_gate(T);
            rng.fill(h_mw, -0.3f, 0.5f);
            rng.fill(h_k, -1.5f, 1.5f);
            rng.fill(h_v, -1.0f, 1.0f);
            rng.fill(h_sinks, -0.5f, 1.0f);
            rng.fill(h_eng_src, -0.8f, 0.8f);
            rng.fill(h_eng_gate, 0.2f, 0.6f);

            std::vector<uint8_t> h_eng_raw((size_t) T * eng_bytes);
            std::vector<float>   h_eng_deq((size_t) T * E);
            for (uint32_t t = 0; t < T; ++t) {
                maya::side::encode_row(maya::side::row_mxfp8, E, h_eng_src.data() + (size_t) t * E, 1.0f,
                                       h_eng_raw.data() + (size_t) t * eng_bytes);
                maya::side::decode_row(maya::side::row_mxfp8, E, h_eng_raw.data() + (size_t) t * eng_bytes, 1.0f,
                                       h_eng_deq.data() + (size_t) t * E);
            }

            // CPU step
            std::vector<float> cpu_mixed((size_t) T * E, 0.0f);
            maya_hc_stream_desc hcm{};
            hcm.struct_size   = sizeof(hcm);
            hcm.layer         = ly;
            hcm.rows          = T;
            hcm.n_embd        = E;
            hcm.streams       = S;
            hcm.kind          = MAYA_HC_STREAM_MIX;
            hcm.target_stream = 0u;
            hcm.res           = cpu_res.data();
            hcm.mix_weights   = h_mw.data();
            hcm.out           = cpu_res.data();
            hcm.mixed         = cpu_mixed.data();
            CHECK(maya_core_ref_hc_stream(&hcm) == 0, "W3 multi-layer CPU HC mix");

            std::vector<float> cpu_k_deq((size_t) T * kv_vals), cpu_v_deq((size_t) T * kv_vals);
            std::vector<uint8_t> tmp_kb(kv_stride), tmp_vb(kv_stride);
            for (uint32_t t = 0; t < T; ++t) {
                CHECK(maya_kv_encode_ref(MAYA_KV_FP8, kv_vals, h_k.data() + (size_t) t * kv_vals, tmp_kb.data(), 0u) == 0,
                      "W3 CPU KV FP8 enc K");
                CHECK(maya_kv_encode_ref(MAYA_KV_FP8, kv_vals, h_v.data() + (size_t) t * kv_vals, tmp_vb.data(), 0u) == 0,
                      "W3 CPU KV FP8 enc V");
                CHECK(maya_kv_decode_ref(MAYA_KV_FP8, kv_vals, tmp_kb.data(), cpu_k_deq.data() + (size_t) t * kv_vals, 0u) == 0,
                      "W3 CPU KV FP8 dec K");
                CHECK(maya_kv_decode_ref(MAYA_KV_FP8, kv_vals, tmp_vb.data(), cpu_v_deq.data() + (size_t) t * kv_vals, 0u) == 0,
                      "W3 CPU KV FP8 dec V");
            }

            std::vector<float> cpu_swa((size_t) T * E, 0.0f);
            maya_swa_desc      sd{};
            sd.struct_size = sizeof(sd);
            sd.layer       = ly;
            sd.tokens      = T;
            sd.n_head      = H;
            sd.n_kv_head   = KVH;
            sd.head_dim    = D;
            sd.window      = W;
            sd.causal      = 1u;
            sd.n_sinks     = n_sinks;
            sd.q           = cpu_mixed.data();
            sd.k           = cpu_k_deq.data();
            sd.v           = cpu_v_deq.data();
            sd.sinks       = h_sinks.data();
            sd.out         = cpu_swa.data();
            CHECK(maya_core_ref_swa(&sd) == 0, "W3 multi-layer CPU SWA");

            std::vector<float> cpu_write((size_t) T * E, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t e = 0; e < E; ++e) {
                    const size_t idx = (size_t) t * E + e;
                    cpu_write[idx]   = cpu_swa[idx] + h_eng_deq[idx] * h_eng_gate[t];
                }
            }
            maya_hc_stream_desc hcc{};
            hcc.struct_size   = sizeof(hcc);
            hcc.layer         = ly;
            hcc.rows          = T;
            hcc.n_embd        = E;
            hcc.streams       = S;
            hcc.kind          = MAYA_HC_STREAM_COMBINE;
            hcc.target_stream = ly % S;
            hcc.res           = cpu_res.data();
            hcc.write         = cpu_write.data();
            hcc.out           = cpu_res.data();
            CHECK(maya_core_ref_hc_stream(&hcc) == 0, "W3 multi-layer CPU HC combine");

            // GPU step
            dev_arr<float>   d_mw(ops, 0, h_mw);
            dev_arr<float>   d_k(ops, 0, h_k);
            dev_arr<float>   d_v(ops, 0, h_v);
            dev_arr<float>   d_sinks(ops, 0, h_sinks);
            dev_arr<uint8_t> d_eng_raw(ops, 0, h_eng_raw);
            dev_arr<float>   d_eng_gate(ops, 0, h_eng_gate);

            maya_hc_stream_desc ghcm = hcm;
            ghcm.res                 = d_res.p;
            ghcm.mix_weights         = d_mw.p;
            ghcm.out                 = d_res.p;
            ghcm.mixed               = d_mixed.p;
            ops.hc_stream_ext(l, ghcm);
            ops.sync(l);

            q4a_kv_ring_op rp{};
            rp.format            = MAYA_KV_FP8;
            rp.n_tokens          = T;
            rp.vals_per_token    = kv_vals;
            rp.ring_cells        = ring_cells;
            rp.slot_stride_bytes = kv_stride;
            rp.positions         = d_pos.p;
            rp.k_f32_in          = d_k.p;
            rp.v_f32_in          = d_v.p;
            rp.k_f32_out         = d_k_deq.p;
            rp.v_f32_out         = d_v_deq.p;
            rp.ring_k            = d_rk.p;
            rp.ring_v            = d_rv.p;
            q4g_kv_ring_pack(nullptr, rp);
            q4g_kv_ring_unpack(nullptr, rp);
            Q4G_CHECK(Q4G(DeviceSynchronize)());

            maya_swa_desc gsd = sd;
            gsd.q             = d_mixed.p;
            gsd.k             = d_k_deq.p;
            gsd.v             = d_v_deq.p;
            gsd.sinks         = d_sinks.p;
            gsd.out           = d_swa_out.p;
            ops.swa_ext(l, gsd);
            ops.sync(l);

            q4a_engram_dequant ed{};
            ed.n_rows      = T;
            ed.values      = E;
            ed.row_bytes   = eng_bytes;
            ed.ldy         = E;
            ed.table_scale = 1.0f;
            ed.raw_mxfp8   = d_eng_raw.p;
            ed.row_gate    = d_eng_gate.p;
            ed.residual    = d_swa_out.p;
            ed.out         = d_eng_out.p;
            q4g_engram_dequant(nullptr, ed);
            Q4G_CHECK(Q4G(DeviceSynchronize)());

            maya_hc_stream_desc ghcc = hcc;
            ghcc.res                 = d_res.p;
            ghcc.write               = d_eng_out.p;
            ghcc.out                 = d_res.p;
            ops.hc_stream_ext(l, ghcc);
            ops.sync(l);
        }

        const auto       got_res = d_res.download();
        const parity_err pe      = compare_vec(got_res.data(), cpu_res.data(), cpu_res.size());
        CHECK(pe.non_fin == 0 && pe.max_abs < 5e-4 && pe.l2_rel < 2e-4, "4-layer W3 forward GPU vs CPU");
        std::printf("[PASS] test_multilayer_w3_forward (4 layers HC+SWA+FP8 ring+Engram, max_abs=%.3e, l2_rel=%.3e)\n",
                    pe.max_abs, pe.l2_rel);
    }

    // 8b. 4-layer W4 forward: SWA+sinks+rel_bias+L2clip -> NVFP4(.scale) + IQ4_XS RDNA GEMV -> DSpark 4-tap head
    {
        const uint32_t n_layers  = 4u;
        const uint32_t T         = 4u;
        const uint32_t H         = 4u;
        const uint32_t KVH       = 2u;
        const uint32_t D         = 64u;
        const uint32_t E         = H * D;  // 256
        const uint32_t W         = 4u;
        const uint32_t n_sinks   = 2u;
        const float    l2_clip   = 2.0f;
        const uint32_t draft_dim = 64u;
        const uint32_t vocab     = 256u;

        rng_t              rng(0x340850u);
        std::vector<float> h_x((size_t) T * E);
        rng.fill(h_x, -1.0f, 1.0f);

        std::vector<float> cpu_x = h_x;
        std::vector<float> cpu_taps((size_t) n_layers * E, 0.0f);
        dev_arr<float>     d_x(ops, 0, h_x);
        dev_arr<float>     d_swa(ops, 0, (size_t) T * E);
        dev_arr<float>     d_taps(ops, 0, (size_t) n_layers * E);

        for (uint32_t ly = 0; ly < n_layers; ++ly) {
            const uint32_t wtype = (ly % 2u == 0u) ? q4::T_NVFP4 : q4::T_IQ4_XS;
            const float    tscale = (wtype == q4::T_NVFP4) ? 0.25f : 1.0f;
            int            qk = 0, bbytes = 0;
            CHECK(q4d_block_of(wtype, qk, bbytes), "W4 multi-layer block_of");
            const uint64_t rbytes = (uint64_t) (E / (uint32_t) qk) * (uint64_t) bbytes;

            std::vector<float> h_k((size_t) T * KVH * D);
            std::vector<float> h_v((size_t) T * KVH * D);
            std::vector<float> h_sinks((size_t) H * n_sinks);
            std::vector<float> h_bias((size_t) H * (2u * W + 1u));
            rng.fill(h_k, -2.0f, 2.0f);
            rng.fill(h_v, -1.0f, 1.0f);
            rng.fill(h_sinks, -0.5f, 1.0f);
            rng.fill(h_bias, -0.3f, 0.3f);

            const auto         wbytes = make_valid_quant_bytes(wtype, 1, (int) E, (int) E, 0x340860u + ly * 23u);
            std::vector<float> w_deq((size_t) E * E, 0.0f);
            for (uint32_t r = 0; r < E; ++r) {
                q4::dequantize_row(wtype, wbytes.data() + (uint64_t) r * rbytes, w_deq.data() + (size_t) r * E, (int) E);
                if (tscale != 1.0f) {
                    for (uint32_t i = 0; i < E; ++i) {
                        w_deq[(size_t) r * E + i] *= tscale;
                    }
                }
            }

            // CPU layer
            std::vector<float> cpu_swa((size_t) T * E, 0.0f);
            maya_swa_desc      sd{};
            sd.struct_size = sizeof(sd);
            sd.layer       = ly;
            sd.tokens      = T;
            sd.n_head      = H;
            sd.n_kv_head   = KVH;
            sd.head_dim    = D;
            sd.window      = W;
            sd.causal      = 1u;
            sd.n_sinks     = n_sinks;
            sd.l2_clip     = l2_clip;
            sd.q           = cpu_x.data();
            sd.k           = h_k.data();
            sd.v           = h_v.data();
            sd.sinks       = h_sinks.data();
            sd.rel_bias    = h_bias.data();
            sd.out         = cpu_swa.data();
            CHECK(maya_core_ref_swa(&sd) == 0, "W4 multi-layer CPU SWA");

            std::vector<float> cpu_next((size_t) T * E, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t r = 0; r < E; ++r) {
                    double acc = 0.0;
                    for (uint32_t i = 0; i < E; ++i) {
                        acc += (double) w_deq[(size_t) r * E + i] * (double) cpu_swa[(size_t) t * E + i];
                    }
                    cpu_next[(size_t) t * E + r] = (float) acc;
                }
            }
            cpu_x.swap(cpu_next);
            std::memcpy(cpu_taps.data() + (size_t) ly * E, cpu_x.data() + (size_t) (T - 1u) * E, E * sizeof(float));

            // GPU layer
            dev_arr<float>   d_k(ops, 0, h_k);
            dev_arr<float>   d_v(ops, 0, h_v);
            dev_arr<float>   d_sinks(ops, 0, h_sinks);
            dev_arr<float>   d_bias(ops, 0, h_bias);
            dev_arr<uint8_t> d_w(ops, 0, wbytes);

            maya_swa_desc gsd = sd;
            gsd.q             = d_x.p;
            gsd.k             = d_k.p;
            gsd.v             = d_v.p;
            gsd.sinks         = d_sinks.p;
            gsd.rel_bias      = d_bias.p;
            gsd.out           = d_swa.p;
            ops.swa_ext(l, gsd);
            ops.sync(l);

            q4a_rdna_iq_gemv ga{};
            ga.w.data       = d_w.p;
            ga.w.type       = wtype;
            ga.w.n_in       = (int) E;
            ga.w.n_out      = (int) E;
            ga.w.row_bytes  = rbytes;
            ga.x            = d_swa.p;
            ga.y            = d_x.p;
            ga.T            = (int) T;
            ga.ldx          = (int) E;
            ga.ldy          = (int) E;
            ga.tensor_scale = tscale;
            q4g_nvfp4_iq_gemv_rdna(nullptr, ga);
            Q4G_CHECK(Q4G(DeviceSynchronize)());

            // Copy last token hidden state into tap buffer
            ops.copy(l, d_taps.p + (size_t) ly * E, d_x.p + (size_t) (T - 1u) * E, E * sizeof(float));
            ops.sync(l);
        }

        // Run DSpark head over the 4 tapped hidden states
        std::vector<float> h_pw((size_t) draft_dim * E);
        std::vector<float> h_hw((size_t) vocab * draft_dim);
        rng.fill(h_pw, -0.15f, 0.15f);
        rng.fill(h_hw, -0.2f, 0.2f);

        // CPU DSpark reference
        std::vector<float> cfused(E, 0.0f);
        double             sq = 0.0;
        for (uint32_t e = 0; e < E; ++e) {
            double acc = 0.0;
            for (uint32_t k = 0; k < n_layers; ++k) {
                acc += 0.25 * (double) cpu_taps[(size_t) k * E + e];
            }
            cfused[e] = (float) acc;
            sq += acc * acc;
        }
        const double rstd = 1.0 / std::sqrt(sq / (double) E + 1e-5);
        for (uint32_t e = 0; e < E; ++e) {
            cfused[e] = (float) ((double) cfused[e] * rstd);
        }
        std::vector<float> chid(draft_dim, 0.0f);
        for (uint32_t d = 0; d < draft_dim; ++d) {
            double acc = 0.0;
            for (uint32_t e = 0; e < E; ++e) {
                acc += (double) h_pw[(size_t) d * E + e] * (double) cfused[e];
            }
            chid[d] = (float) (acc / (1.0 + std::exp(-acc)));
        }
        std::vector<float> clg(vocab, 0.0f);
        uint32_t           cbest = 0u;
        double             cmax  = -std::numeric_limits<double>::infinity();
        for (uint32_t v = 0; v < vocab; ++v) {
            double acc = 0.0;
            for (uint32_t d = 0; d < draft_dim; ++d) {
                acc += (double) h_hw[(size_t) v * draft_dim + d] * (double) chid[d];
            }
            clg[v] = (float) acc;
            if (acc > cmax) {
                cmax  = acc;
                cbest = v;
            }
        }

        dev_arr<float>    d_pw(ops, 0, h_pw);
        dev_arr<float>    d_hw(ops, 0, h_hw);
        dev_arr<float>    d_fused(ops, 0, E);
        dev_arr<float>    d_hid(ops, 0, draft_dim);
        dev_arr<float>    d_lg(ops, 0, vocab);
        dev_arr<uint32_t> d_btok(ops, 0, 1u);

        q4a_dspark_head dh{};
        dh.n_taps     = n_layers;
        dh.n_embd     = E;
        dh.draft_dim  = draft_dim;
        dh.vocab      = vocab;
        dh.rms_eps    = 1e-5f;
        dh.taps       = d_taps.p;
        dh.proj_w     = d_pw.p;
        dh.head_w     = d_hw.p;
        dh.fused_out  = d_fused.p;
        dh.hidden_out = d_hid.p;
        dh.logits_out = d_lg.p;
        dh.best_token = d_btok.p;

        ops.sync(l);
        q4g_dspark_head_score(nullptr, dh);
        Q4G_CHECK(Q4G(DeviceSynchronize)());

        const auto       got_x    = d_x.download();
        const auto       got_lg   = d_lg.download();
        const auto       got_btok = d_btok.download();
        const parity_err px       = compare_vec(got_x.data(), cpu_x.data(), cpu_x.size());
        const parity_err pl       = compare_vec(got_lg.data(), clg.data(), clg.size());
        CHECK(px.non_fin == 0 && px.max_abs < 5e-4 && px.l2_rel < 2e-4, "4-layer W4 forward hidden GPU vs CPU");
        CHECK(pl.non_fin == 0 && pl.max_abs < 5e-4 && pl.l2_rel < 2e-4, "4-layer W4 DSpark logits GPU vs CPU");
        CHECK(got_btok[0] == cbest, "4-layer W4 DSpark best_token exact match");
        std::printf("[PASS] test_multilayer_w4_forward (4 layers SWA+NVFP4/IQ4_XS+DSpark, max_abs=%.3e, l2_rel=%.3e)\n",
                    std::max(px.max_abs, pl.max_abs), std::max(px.l2_rel, pl.l2_rel));
    }
}

void test_hy4_v202_dfly_and_iq_fast_verify(q4_dev_ops & ops) {
    // 1. Grouped IQ2_S and IQ4_XS Hy4 MoE gate+up+clamp fast path:
    //    verify bit-exact parity between grouped T=6 verify window and single-token T=1 fast path,
    //    plus bounded parity against canonical FP32 (mode=0).
    {
        const int n_in     = 1536;
        const int n_out    = 128;
        const int n_expert = 12;
        const int top_k    = 8;
        const int T        = 6;
        rng_t     rng(0x202469u);

        std::vector<float> h_x((size_t) T * (size_t) n_in);
        rng.fill(h_x, -1.0f, 1.0f);
        std::vector<int32_t> h_sel((size_t) T * (size_t) top_k);
        // Deliberately repeat experts 0..3 heavily across all 6 tokens while keeping some unique experts.
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < top_k; ++j) {
                h_sel[(size_t) t * (size_t) top_k + (size_t) j] = (j < 5) ? (j % 4) : ((t + j) % n_expert);
            }
        }
        dev_arr<float>   d_x(ops, 0, h_x);
        dev_arr<int32_t> d_sel(ops, 0, h_sel);

        const uint32_t types[2] = {q4::T_IQ2_S, q4::T_IQ4_XS};
        const char *   names[2] = {"IQ2_S", "IQ4_XS"};
        for (int ti = 0; ti < 2; ++ti) {
            int qk = 0, bbytes = 0;
            CHECK(q4d_block_of(types[ti], qk, bbytes), "hy4 v202 q4d_block_of");
            const uint64_t rb  = (uint64_t) (n_in / qk) * (uint64_t) bbytes;
            const uint64_t est = (uint64_t) n_out * rb;
            const auto     wg_b = make_valid_quant_bytes(types[ti], n_expert, n_out, n_in, 0x202500u + (uint64_t) ti * 13u);
            const auto     wu_b = make_valid_quant_bytes(types[ti], n_expert, n_out, n_in, 0x202600u + (uint64_t) ti * 17u);
            dev_arr<uint8_t> d_wg(ops, 0, wg_b);
            dev_arr<uint8_t> d_wu(ops, 0, wu_b);
            dev_arr<float>   d_out_grp(ops, 0, (size_t) T * (size_t) top_k * (size_t) n_out);
            dev_arr<float>   d_out_ref(ops, 0, (size_t) T * (size_t) top_k * (size_t) n_out);
            dev_arr<float>   d_out_t1(ops, 0, (size_t) top_k * (size_t) n_out);

            q4_wdesc wg{};
            wg.data = d_wg.p; wg.type = types[ti]; wg.n_in = n_in; wg.n_out = n_out;
            wg.row_bytes = rb; wg.expert_stride = est; wg.scale = 1.0f;
            q4_wdesc wu = wg;
            wu.data = d_wu.p;

            q4_launch lf{};
            lf.dev                = 0;
            lf.mode.fast          = 1;
            lf.mode.verify_window = 1;
            q4a_hy4 a{};
            a.op          = q4_hy4_moe_gu_clamp;
            a.T           = T;
            a.n_expert    = n_expert;
            a.top_k       = top_k;
            a.mode        = 1;
            a.clamp_limit = 7.0f;
            a.x           = d_x.p;
            a.sel_idx     = d_sel.p;
            a.out         = d_out_grp.p;
            a.w_g         = wg;
            a.w_u         = wu;
            ops.hy4_ext(lf, a);

            q4_launch lc{};
            lc.dev       = 0;
            lc.mode.fast = 0;
            a.mode       = 0;
            a.out        = d_out_ref.p;
            ops.hy4_ext(lc, a);

            std::vector<float> t1_cat((size_t) T * (size_t) top_k * (size_t) n_out);
            for (int t = 0; t < T; ++t) {
                q4a_hy4 a1 = a;
                a1.T       = 1;
                a1.mode    = 1;
                a1.x       = d_x.p + (size_t) t * (size_t) n_in;
                a1.sel_idx = d_sel.p + (size_t) t * (size_t) top_k;
                a1.out     = d_out_t1.p;
                ops.hy4_ext(lf, a1);
                ops.sync(lf);
                const auto row = d_out_t1.download();
                std::memcpy(t1_cat.data() + (size_t) t * (size_t) top_k * (size_t) n_out, row.data(),
                            row.size() * sizeof(float));
            }
            ops.sync(lc);
            const auto got_grp = d_out_grp.download();
            const auto got_ref = d_out_ref.download();
            const parity_err p_t1  = compare_vec(got_grp.data(), t1_cat.data(), got_grp.size());
            const parity_err p_ref = compare_vec(got_grp.data(), got_ref.data(), got_grp.size());
            const std::string m_t1  = std::string("hy4 v202 grouped vs T=1 bit-exact ") + names[ti];
            const std::string m_ref = std::string("hy4 v202 grouped vs canonical FP32 ") + names[ti];
            CHECK(p_t1.non_fin == 0 && p_t1.max_abs == 0.0, m_t1.c_str());
            CHECK(p_ref.non_fin == 0 && p_ref.l2_rel < 3e-2, m_ref.c_str());
            std::printf("[PASS] test_hy4_v202_moe_gu_%s (T=%d grouped vs T=1 max_abs=%.3e, vs FP32 l2_rel=%.3e)\n",
                        names[ti], T, p_t1.max_abs, p_ref.l2_rel);
        }
    }

    // 2. DFly2 MLA mode==2 dynamic sliding window (d_pos + N_SWA=2048 beyond 2048 rows) vs static g0.
    {
        const int KL = 512, ROT = 64, KR = KL + ROT, H = 4, B = 4, P = 2100, CAP = 2120;
        const int win = 2048;
        rng_t     rng(0x202700u);
        std::vector<float> h_q((size_t) B * (size_t) H * (size_t) KR);
        std::vector<float> h_kv((size_t) CAP * (size_t) KR);
        rng.fill(h_q, -0.5f, 0.5f);
        rng.fill(h_kv, -0.5f, 0.5f);
        std::vector<int32_t> h_pos = {P};
        dev_arr<float>   d_q(ops, 0, h_q);
        dev_arr<float>   d_kv(ops, 0, h_kv);
        dev_arr<int32_t> d_pos(ops, 0, h_pos);
        dev_arr<float>   d_o_dyn(ops, 0, (size_t) B * (size_t) H * (size_t) KL);
        dev_arr<float>   d_o_ref(ops, 0, (size_t) B * (size_t) H * (size_t) KL);

        q4_launch l{};
        l.dev       = 0;
        l.mode.fast = 1;
        q4a_hy4 ma{};
        ma.op         = q4_hy4_mla_attn;
        ma.T          = B;
        ma.H          = H;
        ma.KM         = 256;
        ma.KL         = KL;
        ma.ROT        = ROT;
        ma.kv_fmt     = 0;
        ma.kv_cap     = CAP;
        ma.mode       = 2;
        ma.attn_scale = 1.0f / std::sqrt(256.0f);
        ma.x          = d_q.p;
        ma.state      = d_kv.p;

        // Dynamic d_pos + N_SWA=2048, g0=0 (graph-capturable past 2048 rows)
        ma.pos0  = 0;
        ma.d_pos = d_pos.p;
        ma.g0    = 0;
        ma.N_SWA = win;
        ma.out   = d_o_dyn.p;
        ops.hy4_ext(l, ma);

        // Static reference: explicit g0 = P - 2048 = 52, N_SWA = 0, d_pos = nullptr
        ma.pos0  = P;
        ma.d_pos = nullptr;
        ma.g0    = P - win;
        ma.N_SWA = 0;
        ma.out   = d_o_ref.p;
        ops.hy4_ext(l, ma);
        ops.sync(l);

        const auto o_dyn = d_o_dyn.download();
        const auto o_ref = d_o_ref.download();
        const parity_err pm = compare_vec(o_dyn.data(), o_ref.data(), o_ref.size());
        CHECK(pm.non_fin == 0 && pm.max_abs == 0.0, "hy4 v202 dfly2 mode==2 dynamic N_SWA>2048 bit-exact");
        std::printf("[PASS] test_hy4_v202_dfly2_mla_window (P=%d N_SWA=%d vs static g0=%d max_abs=%.3e)\n",
                    P, win, P - win, pm.max_abs);
    }

    // 3. Device-side DFly2 confidence head (mode=0) and top-1 softmax probability (mode=1).
    {
        const int E = 3072, LC_R = 128, V = 4096;
        rng_t     rng(0x202800u);
        std::vector<float> h_h(E), h_lc(LC_R), h_w(E + LC_R), h_b(1, -0.35f), h_lg(V);
        rng.fill(h_h, -0.5f, 0.5f);
        rng.fill(h_lc, -0.5f, 0.5f);
        rng.fill(h_w, -0.1f, 0.1f);
        rng.fill(h_lg, -2.0f, 2.0f);
        h_lg[1337] = 6.5f;

        dev_arr<float>   d_h(ops, 0, h_h);
        dev_arr<float>   d_lc(ops, 0, h_lc);
        dev_arr<float>   d_w(ops, 0, h_w);
        dev_arr<float>   d_b(ops, 0, h_b);
        dev_arr<float>   d_lg(ops, 0, h_lg);
        dev_arr<float>   d_max(ops, 0, 1);
        dev_arr<int32_t> d_tok(ops, 0, 1);
        dev_arr<float>   d_c0(ops, 0, 1);
        dev_arr<float>   d_c1(ops, 0, 1);

        q4_launch l{};
        l.dev = 0;

        q4a_hy4 am{};
        am.op      = q4_hy4_argmax_val;
        am.T       = 1;
        am.E       = V;
        am.x       = d_lg.p;
        am.out     = d_max.p;
        am.sel_idx = d_tok.p;
        ops.hy4_ext(l, am);

        q4a_hy4 cf0{};
        cf0.op      = q4_hy4_dfly_conf;
        cf0.T       = 1;
        cf0.mode    = 0;
        cf0.E       = E;
        cf0.KL      = LC_R;
        cf0.KM      = E + LC_R;
        cf0.x       = d_h.p;
        cf0.x2      = d_lc.p;
        cf0.w       = d_w.p;
        cf0.w2      = d_b.p;
        cf0.sel_idx = d_tok.p;
        cf0.out     = d_c0.p;
        ops.hy4_ext(l, cf0);

        q4a_hy4 cf1{};
        cf1.op      = q4_hy4_dfly_conf;
        cf1.T       = 1;
        cf1.mode    = 1;
        cf1.E       = V;
        cf1.x       = d_lg.p;
        cf1.x2      = d_max.p;
        cf1.sel_idx = d_tok.p;
        cf1.out     = d_c1.p;
        ops.hy4_ext(l, cf1);
        ops.sync(l);

        double acc = (double) h_b[0];
        for (int i = 0; i < E; ++i) acc += (double) h_w[i] * (double) h_h[i];
        for (int i = 0; i < LC_R; ++i) acc += (double) h_w[E + i] * (double) h_lc[i];
        const float ref_c0 = (float) (1.0 / (1.0 + std::exp(-acc)));

        double denom = 0.0;
        for (int v = 0; v < V; ++v) denom += std::exp((double) h_lg[v] - 6.5);
        const float ref_c1 = (float) (1.0 / denom);

        const auto got_tok = d_tok.download();
        const auto got_c0  = d_c0.download();
        const auto got_c1  = d_c1.download();
        CHECK(got_tok[0] == 1337, "hy4 v202 argmax_val exact id");
        CHECK(std::fabs(got_c0[0] - ref_c0) < 1e-5f, "hy4 v202 dfly_conf mode=0 parity");
        CHECK(std::fabs(got_c1[0] - ref_c1) < 1e-5f, "hy4 v202 dfly_conf mode=1 parity");
        std::printf("[PASS] test_hy4_v202_dfly_conf (c0_err=%.3e, c1_err=%.3e)\n",
                    (double) std::fabs(got_c0[0] - ref_c0), (double) std::fabs(got_c1[0] - ref_c1));
    }
}

}  // namespace

int main(int argc, char ** argv) {
    int req_dev = 0;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0) {
            req_dev = std::atoi(argv[i + 1]);
        }
    }
    int        count  = 0;
    const auto status = Q4G(GetDeviceCount)(&count);
    if (status == Q4G(ErrorNoDevice) || status == Q4G(ErrorInsufficientDriver) || (status == Q4G(Success) && count <= 0)) {
        std::fprintf(stderr, "No GPU device available, skipping test_w3_w4_gpu\n");
        return 77;
    }
    if (status != Q4G(Success)) {
        std::fprintf(stderr, "GetDeviceCount failed\n");
        return 1;
    }
    if (req_dev < 0 || req_dev >= count) {
        std::fprintf(stderr, "Requested device %d out of range [0, %d)\n", req_dev, count);
        return 1;
    }

    try {
        q4::gpu_backend_options opt{};
        opt.devices    = {req_dev};
        opt.repeatable = true;
        auto ops       = q4::open_backend(maya_gpu_ops_v1(), opt);
        Q4G_CHECK(Q4G(SetDevice)(req_dev));
        const auto di = ops->info(0);
        std::printf("=== test_w3_w4_gpu on dev %d: %s (%s, backend=%s, warp=%d, CUs=%d) ===\n", req_dev, di.name.c_str(),
                    di.arch.c_str(), di.backend.c_str(), di.warp, di.n_cu);

        test_backend_abi_and_refusals(*ops);
        test_w3_w4_swa_ext(*ops);
        test_w3_hc_stream_ext(*ops);
        test_w3_w4_kv_step_and_ring_spill(*ops);
        test_w3_engram_mxfp8_staging(*ops);
        test_w4_nvfp4_iq_rdna_decode(*ops);
        test_w3_dfly2_and_w4_dspark_drafters(*ops);
        test_multilayer_w3_w4_forward(*ops);
        test_hy4_v202_dfly_and_iq_fast_verify(*ops);

        std::printf("=== Summary (%s): %d checks passed, %d failed ===\n", di.arch.c_str(), g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
}
