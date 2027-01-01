// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// test_w5_w6_w7_gpu.cu - native CUDA / HIP parity & contract tests for Wave W5, W6 & W7 GPU kernels:
//   1. Backend ABI registration (all 8 structural ext entries on maya_gpu_ops_v1 + refusal contracts)
//   2. W5 Gemma RMSNorm (1+w), RMSNorm, LayerNorm + Full/Partial/YaRN/M-RoPE + 4-stream HC + SwiGLU-OAI
//   3. W5 MSA block-sparse attention (ops->msa_ext) + 4-head top-k indexer (vs maya_core_ref_msa & FP64 ref)
//   4. W5 Hadamard-rotated FP4 KV pack/unpack + ring eviction/spill (vs maya_core_ref_kv_step & maya::kv::Store)
//   5. W5 clean-room EXL3 (registry + 16x16 Hadamard-tile mode) & MXFP8 GPU decode + GEMV
//   6. W6 compressed FP4/FP8 MLA KV quant/dequant + fused compressed MLA attention + DSA indexer
//   7. W6 MXFP4 GPU decode & GEMV + batched --parallel verify scoring + kv_only prefill skip
//   8. W7 KDA + MLA/DSA layer-mix dispatch + DFlash2 (conv_proj & selector_hidden) + GGUF-in-place all 26 Q4_WTYPES
//   9. Multi-layer W5, W6 & W7 end-to-end forward steps (GPU vs CPU reference)

#include "gpu/q4_gpu.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4k_w567.h"
#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/kv_cache.h"
#include "include/maya/quant_registry.h"
#include "q4_dev.h"
#include "q4_quant.h"
#include "src/backend/client.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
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
        ops.sync(l);
    }
    std::vector<T> download() const {
        std::vector<T> out(n);
        if (n > 0) {
            Q4G_CHECK(Q4G(DeviceSynchronize)());
            q4_launch l{};
            l.dev = dev;
            ops.copy(l, out.data(), p, n * sizeof(T));
            ops.sync(l);
        }
        return out;
    }
    void zero() {
        if (n > 0) {
            q4_launch l{};
            l.dev = dev;
            ops.fill(l, p, 0, n * sizeof(T));
            ops.sync(l);
        }
    }
};

void sync_all(q4_dev_ops & ops, const q4_launch & l) {
    ops.sync(l);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
}

uint32_t cpu_mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    x *= 3266489917u;
    x ^= x >> 16;
    return x;
}

double cpu_sign_of(uint32_t i, uint32_t seed) {
    return (cpu_mix32((i + 1u) * 2654435761u + seed) >> 31) ? 1.0 : -1.0;
}

void cpu_exl3_tile_hadamard_2d(double tile[256], uint32_t seed) {
    for (uint32_t r = 0; r < 16; ++r) {
        for (uint32_t len = 1; len < 16; len <<= 1) {
            for (uint32_t i = 0; i < 16; i += len << 1) {
                for (uint32_t j = 0; j < len; ++j) {
                    const double a = tile[r * 16 + i + j];
                    const double b = tile[r * 16 + i + j + len];
                    tile[r * 16 + i + j]       = a + b;
                    tile[r * 16 + i + j + len] = a - b;
                }
            }
        }
    }
    for (uint32_t c = 0; c < 16; ++c) {
        for (uint32_t len = 1; len < 16; len <<= 1) {
            for (uint32_t i = 0; i < 16; i += len << 1) {
                for (uint32_t j = 0; j < len; ++j) {
                    const double a = tile[(i + j) * 16 + c];
                    const double b = tile[(i + j + len) * 16 + c];
                    tile[(i + j) * 16 + c]       = a + b;
                    tile[(i + j + len) * 16 + c] = a - b;
                }
            }
        }
    }
    for (uint32_t idx = 0; idx < 256; ++idx) {
        tile[idx] = tile[idx] * 0.0625 * cpu_sign_of(idx, seed);
    }
}

// Build valid synthetic GGUF quantized bytes for ANY of the 25 Q4_WTYPES (avoiding NaN/Inf FP16/BF16/F8/E8M0).
std::vector<uint8_t> make_valid_gguf_bytes(uint32_t type, int n_rows, int n_in, uint64_t seed) {
    int qk = 0, bb = 0;
    if (!q4d_block_of(type, qk, bb)) {
        throw std::runtime_error("unsupported quant type in fixture: " + std::to_string(type));
    }
    const size_t nblk_row = (size_t) (n_in / qk);
    const size_t tot_blk  = (size_t) n_rows * nblk_row;
    std::vector<uint8_t> buf(tot_blk * (size_t) bb, 0u);
    rng_t                rng(seed);

    auto write_f16 = [](uint8_t * dst, uint16_t h) {
        dst[0] = (uint8_t) (h & 0xffu);
        dst[1] = (uint8_t) ((h >> 8) & 0xffu);
    };
    auto rand_f16 = [&]() -> uint16_t {
        const uint16_t sign = (uint16_t) ((rng.u32() & 1u) << 15);
        const uint16_t exp  = (uint16_t) (5u + (rng.u32() % 4u));
        const uint16_t man  = (uint16_t) (rng.u32() & 0x3ffu);
        return (uint16_t) (sign | (exp << 10) | man);
    };
    auto rand_bf16 = [&]() -> uint16_t {
        const float v = rng.uniform(-0.75f, 0.75f);
        uint32_t    b = 0;
        std::memcpy(&b, &v, 4);
        return (uint16_t) (b >> 16);
    };
    auto rand_ue4m3 = [&]() -> uint8_t { return (uint8_t) (0x18u + (rng.u32() % 0x30u)); };
    auto rand_e8m0  = [&]() -> uint8_t { return (uint8_t) (118u + (rng.u32() % 12u)); };

    for (size_t bi = 0; bi < tot_blk; ++bi) {
        uint8_t * b = buf.data() + bi * (size_t) bb;
        for (int k = 0; k < bb; ++k) {
            b[k] = (uint8_t) (rng.u32() & 0xffu);
        }
        switch (type) {
            case q4::T_F32: {
                const float v = rng.uniform(-0.75f, 0.75f);
                std::memcpy(b, &v, 4);
                break;
            }
            case q4::T_F16: write_f16(b, rand_f16()); break;
            case q4::T_BF16: write_f16(b, rand_bf16()); break;
            case q4::T_F8_E4M3: b[0] = (uint8_t) (((rng.u32() & 1u) << 7) | rand_ue4m3()); break;
            case q4::T_MXFP4: b[0] = rand_e8m0(); break;
            case q4::T_NVFP4:
                for (int s = 0; s < 4; ++s) {
                    b[s] = rand_ue4m3();
                }
                break;
            case q4::T_Q4_1:
            case q4::T_Q5_1:
            case q4::T_Q4_K:
            case q4::T_Q5_K:
                write_f16(b, rand_f16());
                write_f16(b + 2, rand_f16());
                break;
            case q4::T_Q2_K:
                write_f16(b + 80, rand_f16());
                write_f16(b + 82, rand_f16());
                break;
            case q4::T_Q3_K: write_f16(b + 108, rand_f16()); break;
            case q4::T_Q6_K: write_f16(b + 208, rand_f16()); break;
            case q4::T_IQ1_M: {
                const uint16_t h = rand_f16();
                for (int k = 0; k < 4; ++k) {
                    uint16_t w = (uint16_t) ((uint32_t) b[48 + 2 * k] | ((uint32_t) b[49 + 2 * k] << 8));
                    w          = (uint16_t) ((w & 0x0fffu) | (((h >> (4 * k)) & 0x0fu) << 12));
                    write_f16(b + 48 + 2 * k, w);
                }
                break;
            }
            default:
                // Q4_0, Q5_0, Q8_0, IQ1_S, IQ2_*, IQ3_*, IQ4_NL, IQ4_XS all store FP16 d at offset 0.
                write_f16(b, rand_f16());
                break;
        }
    }
    return buf;
}

// ----------------------------------------------------------------------------------------------------------------
// 1. Backend ABI registration (all 8 structural ext entries) & refusal contracts

void test_backend_abi_and_refusals(q4_dev_ops & ops) {
    const maya_backend_ops_v1 * tbl = maya_gpu_ops_v1();
    CHECK(tbl != nullptr, "maya_gpu_ops_v1() non-null");
    CHECK(tbl->norm_rope_ext != nullptr, "maya_gpu_ops_v1()->norm_rope_ext non-null");
    CHECK(tbl->epilogue_ext != nullptr, "maya_gpu_ops_v1()->epilogue_ext non-null");
    CHECK(tbl->kda_ext != nullptr, "maya_gpu_ops_v1()->kda_ext non-null");
    CHECK(tbl->mla_ext != nullptr, "maya_gpu_ops_v1()->mla_ext non-null");
    CHECK(tbl->msa_ext != nullptr, "maya_gpu_ops_v1()->msa_ext non-null");
    CHECK(tbl->swa_ext != nullptr, "maya_gpu_ops_v1()->swa_ext non-null");
    CHECK(tbl->hc_stream_ext != nullptr, "maya_gpu_ops_v1()->hc_stream_ext non-null");
    CHECK(tbl->kv_step_ext != nullptr, "maya_gpu_ops_v1()->kv_step_ext non-null");

    const std::string fe = ops.fast_entries(0);
    CHECK(fe.find("norm_rope_ext") != std::string::npos, "fast_entries advertises norm_rope_ext");
    CHECK(fe.find("msa_ext") != std::string::npos, "fast_entries advertises msa_ext");

    q4_launch l{};
    l.dev = 0;

    auto expect_throw = [](auto fn, const char * msg) {
        bool threw = false;
        try {
            fn();
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw, msg);
    };

    expect_throw([&] {
        maya_norm_rope_desc bad{};
        bad.struct_size = sizeof(bad) - 4;
        ops.norm_rope_ext(l, bad);
    }, "norm_rope_ext refuses bad struct_size");

    expect_throw([&] {
        maya_norm_rope_desc bad{};
        bad.struct_size = sizeof(bad);
        bad.rows        = 1;
        bad.cols        = 16;
        bad.norm_kind   = MAYA_NORM_GEMMA_RMS;
        bad.rope_kind   = MAYA_ROPE_PARTIAL;
        bad.eps         = 1e-6f;
        bad.x           = (const float *) 0x10;
        bad.out         = (float *) 0x20;
        ops.norm_rope_ext(l, bad);  // missing positions
    }, "norm_rope_ext refuses partial RoPE without positions");

    expect_throw([&] {
        maya_norm_rope_desc bad{};
        bad.struct_size = sizeof(bad);
        bad.rows        = 1;
        bad.cols        = 16;
        bad.norm_kind   = MAYA_NORM_RMS;
        bad.epilogue    = MAYA_EPI_SWIGLU_OAI;
        bad.eps         = 1e-6f;
        bad.x           = (const float *) 0x10;
        bad.out         = (float *) 0x20;
        ops.norm_rope_ext(l, bad);
    }, "norm_rope_ext refuses binary epilogue");

    expect_throw([&] {
        maya_msa_desc bad{};
        bad.struct_size = sizeof(bad);
        bad.tokens      = 4;
        bad.n_head      = 2;
        bad.head_dim    = 16;
        bad.block_size  = 0;
        bad.top_k       = 2;
        bad.indexer_dim = 8;
        ops.msa_ext(l, bad);
    }, "msa_ext refuses zero block_size");

    expect_throw([&] {
        q4a_exl3_op bad{};
        bad.n_in  = 128;  // not multiple of 256
        bad.n_out = 4;
        q4g_exl3_decode(nullptr, bad);
    }, "exl3_decode refuses n_in not multiple of 256");

    expect_throw([&] {
        q4a_mxfp8_op bad{};
        bad.n_in  = 16;  // not multiple of 32
        bad.n_out = 4;
        q4g_mxfp8_decode(nullptr, bad);
    }, "mxfp8_decode refuses n_in not multiple of 32");

    expect_throw([&] {
        q4a_mla_compressed_attn bad{};
        bad.tokens = 2; bad.kv_tokens = 2; bad.n_head = 2;
        bad.qk_nope_dim = 16; bad.qk_rope_dim = 8; bad.v_head_dim = 16; bad.kv_lora_rank = 16;
        bad.kv_format = MAYA_KV_F16;  // must be MLA_FP4 or MLA_FP8
        q4g_mla_compressed_attn(nullptr, bad);
    }, "mla_compressed_attn refuses non-MLA-compressed kv_format");

    expect_throw([&] {
        q4a_dsa_indexer bad{};
        bad.tokens = 2; bad.kv_tokens = 2; bad.n_idx_heads = 0; bad.indexer_dim = 16; bad.top_k = 2;
        q4g_dsa_indexer(nullptr, bad);
    }, "dsa_indexer refuses zero n_idx_heads");

    expect_throw([&] {
        q4a_dflash2_conv bad{};
        bad.block_size = 8; bad.width = 64; bad.group_size = 12;  // 64 % 12 != 0
        q4g_dflash2_conv(nullptr, bad);
    }, "dflash2_conv refuses non-divisible group_size");

    expect_throw([&] {
        q4a_gguf_inplace bad{};
        bad.type = 9999u; bad.n_in = 32; bad.n_rows = 2;
        q4g_gguf_inplace_decode(nullptr, bad);
    }, "gguf_inplace_decode refuses unknown type");
}

// ----------------------------------------------------------------------------------------------------------------
// 2. W5 Gemma RMSNorm (1+w), RMSNorm, LayerNorm + Full/Partial/YaRN/M-RoPE + 4-Stream HC + SwiGLU-OAI

void test_w5_norm_rope_and_swiglu_oai(q4_dev_ops & ops) {
    struct cfg {
        const char * name;
        uint32_t     rows, cols, norm_kind, rope_kind, epilogue, hc_streams, partial_dim;
        uint32_t     sec[4];
        bool         has_w, has_b, inplace;
        float        theta, freq_scale, y_ext, y_bf, y_bs, scale, clo, chi;
    };
    const cfg cases[] = {
        {"w5_gemma_partial_rope", 7, 128, MAYA_NORM_GEMMA_RMS, MAYA_ROPE_PARTIAL, MAYA_EPI_NONE, 1, 64, {0, 0, 0, 0},
         true, false, false, 5000000.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
        {"w5_gemma_partial_inplace", 5, 96, MAYA_NORM_GEMMA_RMS, MAYA_ROPE_PARTIAL, MAYA_EPI_NONE, 1, 32, {0, 0, 0, 0},
         true, true, true, 100000.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
        {"w6_rms_yarn_hc4", 4, 128, MAYA_NORM_RMS, MAYA_ROPE_YARN, MAYA_EPI_NONE, 4, 64, {0, 0, 0, 0}, true, false,
         false, 10000.0f, 4.0f, 1.0f, 32.0f, 1.0f, 1.0f, 0.0f, 0.0f},
        {"layernorm_mrope_silu_clamp", 6, 96, MAYA_NORM_LAYER, MAYA_ROPE_MROPE, MAYA_EPI_SILU_CLAMP, 1, 0,
         {16, 16, 16, 16}, true, true, true, 500000.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, -2.5f, 3.5f},
        {"gemma_full_rope_gelu", 3, 64, MAYA_NORM_GEMMA_RMS, MAYA_ROPE_FULL, MAYA_EPI_GELU, 1, 0, {0, 0, 0, 0}, true,
         false, false, 10000.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
        {"rms_none_scale", 8, 256, MAYA_NORM_RMS, MAYA_ROPE_NONE, MAYA_EPI_SCALE, 1, 0, {0, 0, 0, 0}, false, false,
         false, 10000.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.75f, 0.0f, 0.0f},
    };

    q4_launch l{};
    l.dev      = 0;
    double worst_abs = 0.0, worst_l2 = 0.0;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const cfg &    c       = cases[ci];
        const uint32_t streams = (c.hc_streams == 4u) ? 4u : 1u;
        const size_t   n_elems = (size_t) c.rows * streams * c.cols;
        rng_t          rng(5001u + ci * 97u);

        std::vector<float>   hx(n_elems), hw(c.cols), hb(c.cols), href(n_elems, 0.0f);
        std::vector<int32_t> hpos((size_t) c.rows * 4u, 0);
        rng.fill(hx, -2.0f, 2.0f);
        rng.fill(hw, -0.5f, 0.5f);
        rng.fill(hb, -0.3f, 0.3f);
        for (uint32_t r = 0; r < c.rows; ++r) {
            hpos[r * 4u + 0u] = (int32_t) (r * 7u + 3u);
            hpos[r * 4u + 1u] = (int32_t) (r * 3u + 1u);
            hpos[r * 4u + 2u] = (int32_t) (r * 5u + 2u);
            hpos[r * 4u + 3u] = (int32_t) (r + 4u);
        }

        maya_norm_rope_desc ref_d{};
        ref_d.struct_size        = sizeof(ref_d);
        ref_d.rows               = c.rows;
        ref_d.cols               = c.cols;
        ref_d.norm_kind          = c.norm_kind;
        ref_d.rope_kind          = c.rope_kind;
        ref_d.epilogue           = c.epilogue;
        ref_d.hc_streams         = c.hc_streams;
        ref_d.partial_rotary_dim = c.partial_dim;
        for (int s = 0; s < 4; ++s) {
            ref_d.sections[s] = c.sec[s];
        }
        ref_d.eps              = 1e-6f;
        ref_d.rope_theta       = c.theta;
        ref_d.rope_freq_scale  = c.freq_scale;
        ref_d.yarn_attn_factor = 1.0f;
        ref_d.yarn_ext_factor  = c.y_ext;
        ref_d.yarn_beta_fast   = c.y_bf;
        ref_d.yarn_beta_slow   = c.y_bs;
        ref_d.scale            = c.scale;
        ref_d.clamp_lo         = c.clo;
        ref_d.clamp_hi         = c.chi;
        ref_d.x                = hx.data();
        ref_d.out              = href.data();
        ref_d.weight           = c.has_w ? hw.data() : nullptr;
        ref_d.bias             = c.has_b ? hb.data() : nullptr;
        ref_d.positions        = (c.rope_kind != MAYA_ROPE_NONE) ? hpos.data() : nullptr;
        CHECK(maya_core_ref_norm_rope(&ref_d) == 0, "cpu ref norm_rope succeeds");

        dev_arr<float>   dx(ops, 0, hx);
        dev_arr<float>   dw(ops, 0, hw);
        dev_arr<float>   db(ops, 0, hb);
        dev_arr<int32_t> dpos(ops, 0, hpos);
        dev_arr<float>   dout(ops, 0, c.inplace ? 0u : n_elems);

        maya_norm_rope_desc gd = ref_d;
        gd.x                   = dx.p;
        gd.out                 = c.inplace ? dx.p : dout.p;
        gd.weight              = c.has_w ? dw.p : nullptr;
        gd.bias                = c.has_b ? db.p : nullptr;
        gd.positions           = (c.rope_kind != MAYA_ROPE_NONE) ? dpos.p : nullptr;
        ops.norm_rope_ext(l, gd);
        ops.sync(l);

        const std::vector<float> hgot = c.inplace ? dx.download() : dout.download();
        const parity_err         pe   = compare_vec(hgot.data(), href.data(), n_elems);
        worst_abs                     = std::max(worst_abs, pe.max_abs);
        worst_l2                      = std::max(worst_l2, pe.l2_rel);
        CHECK(pe.non_fin == 0 && pe.max_abs < 2e-5 && pe.l2_rel < 2e-5, c.name);
    }

    // SwiGLU-OAI epilogue parity (W5 alpha=1.702, beta=1.0, limit=7.0 incl. saturated gate values outside [-7, 7]).
    {
        const uint32_t     rows = 9, cols = 384;
        const size_t       n = (size_t) rows * cols;
        rng_t              rng(5199u);
        std::vector<float> ha(n), hb(n), href(n, 0.0f);
        rng.fill(ha, -12.0f, 12.0f);  // exercises clamp [-7, 7] heavily
        rng.fill(hb, -3.0f, 3.0f);

        maya_epilogue_desc ed{};
        ed.struct_size = sizeof(ed);
        ed.rows        = rows;
        ed.cols        = cols;
        ed.variant     = MAYA_EPI_SWIGLU_OAI;
        ed.alpha       = 1.702f;
        ed.beta        = 1.0f;
        ed.clamp_lo    = -7.0f;
        ed.clamp_hi    = 7.0f;
        ed.scale       = 1.0f;
        ed.a           = ha.data();
        ed.b           = hb.data();
        ed.out         = href.data();
        CHECK(maya_core_ref_epilogue(&ed) == 0, "cpu ref swiglu_oai");

        dev_arr<float> da(ops, 0, ha), db(ops, 0, hb), dout(ops, 0, n);
        ed.a   = da.p;
        ed.b   = db.p;
        ed.out = dout.p;
        ops.epilogue_ext(l, ed);
        ops.sync(l);

        const std::vector<float> hgot = dout.download();
        const parity_err         pe   = compare_vec(hgot.data(), href.data(), n);
        CHECK(pe.non_fin == 0 && pe.max_abs < 2e-5 && pe.l2_rel < 1e-6, "w5 swiglu_oai epilogue parity");
        std::printf("  [w5 norm_rope + swiglu_oai] norm_rope worst_abs=%.3e worst_l2=%.3e | swiglu_oai max_abs=%.3e\n",
                    worst_abs, worst_l2, pe.max_abs);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 3. W5 MSA Block-Sparse Attention (ops.msa_ext) + 4-Head Top-k Indexer

void test_w5_msa_and_4head_indexer(q4_dev_ops & ops) {
    struct cfg {
        const char * name;
        uint32_t     T, H, D, BS, K, ID, causal;
        float        scale;
    };
    const cfg cases[] = {
        {"msa_causal_prune_13", 13, 4, 64, 4, 2, 32, 1, 0.0f},
        {"msa_causal_32_bs8_k3", 32, 8, 96, 8, 3, 64, 1, 0.0f},
        {"msa_bidir_18_bs4_k2", 18, 4, 48, 4, 2, 16, 0, 0.125f},
        {"msa_topk_gt_nblocks", 6, 4, 32, 4, 4, 16, 1, 0.0f},
    };

    q4_launch l{};
    l.dev      = 0;
    double worst_abs = 0.0, worst_l2 = 0.0;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const cfg & c = cases[ci];
        rng_t       rng(5201u + ci * 131u);
        const size_t nqkv = (size_t) c.T * c.H * c.D;
        const size_t nidx = (size_t) c.T * c.ID;
        const size_t nsel = (size_t) c.T * c.K;

        std::vector<float>   hq(nqkv), hk(nqkv), hv(nqkv), hqi(nidx), hki(nidx), href(nqkv, 0.0f);
        std::vector<int32_t> hsel_ref(nsel, -99);
        rng.fill(hq, -1.0f, 1.0f);
        rng.fill(hk, -1.0f, 1.0f);
        rng.fill(hv, -1.0f, 1.0f);
        rng.fill(hqi, -1.0f, 1.0f);
        rng.fill(hki, -1.0f, 1.0f);

        maya_msa_desc md{};
        md.struct_size    = sizeof(md);
        md.tokens         = c.T;
        md.n_head         = c.H;
        md.head_dim       = c.D;
        md.block_size     = c.BS;
        md.top_k          = c.K;
        md.causal         = c.causal;
        md.indexer_dim    = c.ID;
        md.write_selected = 1;
        md.scale          = c.scale;
        md.q              = hq.data();
        md.k              = hk.data();
        md.v              = hv.data();
        md.q_idx          = hqi.data();
        md.k_idx          = hki.data();
        md.out            = href.data();
        md.selected       = hsel_ref.data();
        CHECK(maya_core_ref_msa(&md) == 0, "cpu ref msa");

        dev_arr<float>   dq(ops, 0, hq), dk(ops, 0, hk), dv(ops, 0, hv), dqi(ops, 0, hqi), dki(ops, 0, hki);
        dev_arr<float>   dout(ops, 0, nqkv);
        dev_arr<int32_t> dsel(ops, 0, nsel);

        maya_msa_desc gd = md;
        gd.q             = dq.p;
        gd.k             = dk.p;
        gd.v             = dv.p;
        gd.q_idx         = dqi.p;
        gd.k_idx         = dki.p;
        gd.out           = dout.p;
        gd.selected      = dsel.p;
        ops.msa_ext(l, gd);
        ops.sync(l);

        const std::vector<float>   hgot     = dout.download();
        const std::vector<int32_t> hsel_got = dsel.download();
        const parity_err           pe       = compare_vec(hgot.data(), href.data(), nqkv);
        worst_abs                           = std::max(worst_abs, pe.max_abs);
        worst_l2                            = std::max(worst_l2, pe.l2_rel);
        CHECK(hsel_got == hsel_ref, "msa selected block ids exact match");
        CHECK(pe.non_fin == 0 && pe.max_abs < 2e-5 && pe.l2_rel < 2e-5, c.name);
    }

    // 4-head MSA indexer query reduction & block scorer (with pos_offset > 0 for decode step).
    {
        const uint32_t T = 5, KT = 20, IH = 4, ID = 32, BS = 4, K = 3, pos_off = 15;
        rng_t          rng(5299u);
        std::vector<float> hqm((size_t) T * IH * ID), hk((size_t) KT * ID);
        rng.fill(hqm, -1.0f, 1.0f);
        rng.fill(hk, -1.0f, 1.0f);

        std::vector<float>   qred_ref((size_t) T * ID, 0.0f);
        std::vector<int32_t> sel_ref((size_t) T * K, -1);
        const uint32_t       n_blocks  = (KT + BS - 1u) / BS;
        const double         idx_scale = 1.0 / std::sqrt((double) ID);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < ID; ++d) {
                double acc = 0.0;
                for (uint32_t ih = 0; ih < IH; ++ih) {
                    acc += (double) hqm[((size_t) t * IH + ih) * ID + d];
                }
                qred_ref[(size_t) t * ID + d] = (float) (acc / IH);
            }
            const uint32_t                  abs_p = pos_off + t;
            std::vector<std::pair<double, uint32_t>> bsc;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                const uint32_t first = b * BS;
                const uint32_t last  = std::min(KT, first + BS);
                const uint32_t ve    = std::min(last, abs_p + 1u);
                if (ve <= first) {
                    continue;
                }
                double best = -std::numeric_limits<double>::infinity();
                for (uint32_t j = first; j < ve; ++j) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < ID; ++d) {
                        dot += (double) qred_ref[(size_t) t * ID + d] * (double) hk[(size_t) j * ID + d];
                    }
                    best = std::max(best, dot * idx_scale);
                }
                bsc.push_back({best, b});
            }
            std::sort(bsc.begin(), bsc.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            for (uint32_t k = 0; k < K; ++k) {
                sel_ref[(size_t) t * K + k] = (k < bsc.size()) ? (int32_t) bsc[k].second : -1;
            }
        }

        dev_arr<float>   dqm(ops, 0, hqm), dki(ops, 0, hk), dqred(ops, 0, (size_t) T * ID);
        dev_arr<int32_t> dsel(ops, 0, (size_t) T * K);
        dev_arr<float>   dsc(ops, 0, (size_t) T * K);
        q4a_msa_index_4head a{};
        a.tokens      = T;
        a.kv_tokens   = KT;
        a.n_idx_heads = IH;
        a.indexer_dim = ID;
        a.block_size  = BS;
        a.top_k       = K;
        a.causal      = 1;
        a.pos_offset  = pos_off;
        a.q_multi     = dqm.p;
        a.k_idx       = dki.p;
        a.q_reduced   = dqred.p;
        a.selected    = dsel.p;
        a.selected_sc = dsc.p;
        q4g_msa_index_4head(nullptr, a);
        ops.sync(l);

        const auto qred_got = dqred.download();
        const auto sel_got  = dsel.download();
        const auto pe       = compare_vec(qred_got.data(), qred_ref.data(), qred_ref.size());
        CHECK(sel_got == sel_ref, "4-head msa indexer exact block selection");
        CHECK(pe.non_fin == 0 && pe.max_abs < 1e-6, "4-head msa query reduction parity");
        std::printf("  [w5 msa + 4-head indexer] worst_abs=%.3e worst_l2=%.3e | q_red max_abs=%.3e\n", worst_abs,
                    worst_l2, pe.max_abs);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 4. W5 Hadamard-Rotated FP4 KV Pack / Unpack + Ring Eviction & Spill

void test_w5_hadamard_fp4_kv(q4_dev_ops & ops) {
    q4_launch      l{};
    l.dev                = 0;
    const uint32_t n_tok = 24, ring_cells = 8, vals = 256, seed = 42u;
    const size_t   rbytes = maya_kv_row_bytes(MAYA_KV_FP4_HADAMARD, vals);
    CHECK(rbytes == (size_t) (vals / 16u) * 9u, "hadamard fp4 row bytes");

    rng_t              rng(5401u);
    std::vector<float> hk((size_t) n_tok * vals), hv((size_t) n_tok * vals);
    rng.fill(hk, -2.0f, 2.0f);
    rng.fill(hv, -2.0f, 2.0f);

    maya::kv::config kcfg{};
    kcfg.format            = MAYA_KV_FP4_HADAMARD;
    kcfg.n_kv_head         = 4;
    kcfg.head_dim          = vals / 4;
    kcfg.ring_cells        = ring_cells;
    kcfg.seed              = seed;
    kcfg.spill_enabled     = true;
    kcfg.spill_limit_bytes = 1u << 20;
    maya::kv::Store store(kcfg);

    for (uint32_t t = 0; t < n_tok; ++t) {
        store.append(hk.data() + (size_t) t * vals, hv.data() + (size_t) t * vals);
    }
    CHECK(store.evictions() == 16 && store.spill_writes() == 16, "cpu kv store evicted 16 rows");

    std::vector<float> cpu_k((size_t) n_tok * vals), cpu_v((size_t) n_tok * vals);
    for (uint32_t t = 0; t < n_tok; ++t) {
        store.fetch(t, cpu_k.data() + (size_t) t * vals, cpu_v.data() + (size_t) t * vals, false);
    }

    // GPU batched pack in 3 waves of 8 tokens (wave 0 fills ring; waves 1 & 2 evict previous 8 into spill_buf!).
    dev_arr<uint8_t> d_ring_k(ops, 0, (size_t) ring_cells * rbytes);
    dev_arr<uint8_t> d_ring_v(ops, 0, (size_t) ring_cells * rbytes);
    dev_arr<uint8_t> d_sp_k(ops, 0, (size_t) 16u * rbytes);
    dev_arr<uint8_t> d_sp_v(ops, 0, (size_t) 16u * rbytes);
    d_ring_k.zero();
    d_ring_v.zero();

    for (uint32_t wave = 0; wave < 3u; ++wave) {
        const uint32_t        t0 = wave * 8u;
        std::vector<uint64_t> hpos(8);
        std::vector<uint8_t>  hevict(8, wave > 0u ? 1u : 0u);
        for (uint32_t i = 0; i < 8u; ++i) {
            hpos[i] = (uint64_t) (t0 + i);
        }
        std::vector<float> wk(hk.begin() + (ptrdiff_t) ((size_t) t0 * vals),
                              hk.begin() + (ptrdiff_t) ((size_t) (t0 + 8u) * vals));
        std::vector<float> wv(hv.begin() + (ptrdiff_t) ((size_t) t0 * vals),
                              hv.begin() + (ptrdiff_t) ((size_t) (t0 + 8u) * vals));

        dev_arr<uint64_t> dpos(ops, 0, hpos);
        dev_arr<uint8_t>  devict(ops, 0, hevict);
        dev_arr<float>    dkin(ops, 0, wk), dvin(ops, 0, wv);

        q4a_kv_hadamard_fp4 a{};
        a.n_tokens   = 8u;
        a.values     = vals;
        a.ring_cells = ring_cells;
        a.seed       = seed;
        a.positions  = dpos.p;
        a.k_in       = dkin.p;
        a.v_in       = dvin.p;
        a.ring_k     = d_ring_k.p;
        a.ring_v     = d_ring_v.p;
        a.spill_k    = (wave > 0u) ? (d_sp_k.p + (size_t) ((wave - 1u) * 8u) * rbytes) : nullptr;
        a.spill_v    = (wave > 0u) ? (d_sp_v.p + (size_t) ((wave - 1u) * 8u) * rbytes) : nullptr;
        a.evict_mask = devict.p;
        q4g_kv_hadamard_fp4_pack(nullptr, a);
        ops.sync(l);
    }

    // Unpack all 24 tokens (tokens 0..15 from spill, tokens 16..23 from resident ring) in one GPU launch!
    std::vector<uint64_t> all_pos(n_tok);
    std::vector<uint8_t>  from_spill(n_tok, 0u);
    for (uint32_t t = 0; t < n_tok; ++t) {
        all_pos[t]    = t;
        from_spill[t] = (t < 16u) ? 1u : 0u;
    }
    dev_arr<uint64_t> d_all_pos(ops, 0, all_pos);
    dev_arr<uint8_t>  d_from_sp(ops, 0, from_spill);
    dev_arr<float>    d_kout(ops, 0, (size_t) n_tok * vals);
    dev_arr<float>    d_vout(ops, 0, (size_t) n_tok * vals);

    q4a_kv_hadamard_fp4 ua{};
    ua.n_tokens   = n_tok;
    ua.values     = vals;
    ua.ring_cells = ring_cells;
    ua.seed       = seed;
    ua.positions  = d_all_pos.p;
    ua.k_out      = d_kout.p;
    ua.v_out      = d_vout.p;
    ua.ring_k     = d_ring_k.p;
    ua.ring_v     = d_ring_v.p;
    ua.spill_k    = d_sp_k.p;
    ua.spill_v    = d_sp_v.p;
    ua.evict_mask = d_from_sp.p;
    q4g_kv_hadamard_fp4_unpack(nullptr, ua);
    ops.sync(l);

    const auto gpu_k = d_kout.download();
    const auto gpu_v = d_vout.download();
    const auto pek   = compare_vec(gpu_k.data(), cpu_k.data(), cpu_k.size());
    const auto pev   = compare_vec(gpu_v.data(), cpu_v.data(), cpu_v.size());
    CHECK(pek.non_fin == 0 && pek.max_abs < 2e-5, "w5 hadamard fp4 kv ring+spill K parity");
    CHECK(pev.non_fin == 0 && pev.max_abs < 2e-5, "w5 hadamard fp4 kv ring+spill V parity");
    std::printf("  [w5 hadamard fp4 kv ring+spill] K max_abs=%.3e | V max_abs=%.3e\n", pek.max_abs, pev.max_abs);
}

// ----------------------------------------------------------------------------------------------------------------
// 5. W5 Clean-Room EXL3 (registry + 16x16 Hadamard-tile) & MXFP8 GPU Decode + GEMV

void test_w5_exl3_and_mxfp8(q4_dev_ops & ops) {
    q4_launch l{};
    l.dev = 0;

    // 5a. EXL3 Registry mode (bit-exact decode vs maya::quantreg::decode_row_ref + GEMV vs gemv_ref)
    {
        const uint32_t n_in = 512, n_out = 24, T = 5;
        const size_t   rb = maya::quantreg::row_bytes(maya::quantreg::exl3, n_in);
        rng_t          rng(5501u);
        std::vector<float>   hw((size_t) n_out * n_in), hx((size_t) T * n_in);
        std::vector<uint8_t> hpack((size_t) n_out * rb);
        rng.fill(hw, -1.5f, 1.5f);
        rng.fill(hx, -1.0f, 1.0f);
        for (uint32_t o = 0; o < n_out; ++o) {
            CHECK(maya::quantreg::pack_row_ref(maya::quantreg::exl3, hw.data() + (size_t) o * n_in, n_in,
                                               hpack.data() + (size_t) o * rb) == 0,
                  "exl3 pack_row_ref");
        }

        std::vector<float> dec_ref((size_t) n_out * n_in), gemv_ref((size_t) T * n_out);
        for (uint32_t o = 0; o < n_out; ++o) {
            CHECK(maya::quantreg::decode_row_ref(maya::quantreg::exl3, hpack.data() + (size_t) o * rb, n_in,
                                                 dec_ref.data() + (size_t) o * n_in) == 0,
                  "exl3 decode_row_ref");
        }
        for (uint32_t t = 0; t < T; ++t) {
            CHECK(maya::quantreg::gemv_ref(maya::quantreg::exl3, hpack.data(), hx.data() + (size_t) t * n_in, n_in,
                                           n_out, gemv_ref.data() + (size_t) t * n_out) == 0,
                  "exl3 gemv_ref");
        }

        dev_arr<uint8_t> dw(ops, 0, hpack);
        dev_arr<float>   dx(ops, 0, hx), ddec(ops, 0, dec_ref.size()), dgemv(ops, 0, gemv_ref.size());

        q4a_exl3_op da{};
        da.w = dw.p; da.y = ddec.p; da.n_in = n_in; da.n_out = n_out; da.ldy = n_in;
        da.mode = q4_exl3_mode_registry; da.scale = 1.0f;
        q4g_exl3_decode(nullptr, da);

        q4a_exl3_op ga = da;
        ga.x = dx.p; ga.y = dgemv.p; ga.T = T; ga.ldx = n_in; ga.ldy = n_out;
        q4g_exl3_gemv(nullptr, ga);
        ops.sync(l);

        const auto dec_got  = ddec.download();
        const auto gemv_got = dgemv.download();
        const auto ped      = compare_vec(dec_got.data(), dec_ref.data(), dec_ref.size());
        const auto peg      = compare_vec(gemv_got.data(), gemv_ref.data(), gemv_ref.size());
        CHECK(ped.bit_eq && ped.non_fin == 0, "exl3 registry decode 0-ULP bit-exact");
        CHECK(peg.non_fin == 0 && peg.max_abs < 1e-4 && peg.l2_rel < 1e-5, "exl3 registry gemv parity");

        // 5b. EXL3 16x16 Hadamard-tile mode (clean-room 2D FWHT + sign flip)
        const uint32_t     hseed = 1337u;
        std::vector<float> hdec_ref((size_t) n_out * n_in), hgemv_ref((size_t) T * n_out, 0.0f);
        const uint32_t     nblk = n_in / 256u;
        for (uint32_t o = 0; o < n_out; ++o) {
            for (uint32_t bi = 0; bi < nblk; ++bi) {
                double tile[256];
                for (uint32_t j = 0; j < 256u; ++j) {
                    tile[j] = (double) dec_ref[(size_t) o * n_in + (size_t) bi * 256u + j];
                }
                cpu_exl3_tile_hadamard_2d(tile, hseed ^ (o * 131u + bi));
                for (uint32_t j = 0; j < 256u; ++j) {
                    hdec_ref[(size_t) o * n_in + (size_t) bi * 256u + j] = (float) tile[j];
                }
            }
        }
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t o = 0; o < n_out; ++o) {
                double acc = 0.0;
                for (uint32_t i = 0; i < n_in; ++i) {
                    acc += (double) hdec_ref[(size_t) o * n_in + i] * (double) hx[(size_t) t * n_in + i];
                }
                hgemv_ref[(size_t) t * n_out + o] = (float) acc;
            }
        }

        da.mode     = q4_exl3_mode_tile_hadamard;
        da.had_seed = hseed;
        q4g_exl3_decode(nullptr, da);
        ga.mode     = q4_exl3_mode_tile_hadamard;
        ga.had_seed = hseed;
        q4g_exl3_gemv(nullptr, ga);
        ops.sync(l);

        const auto hdec_got  = ddec.download();
        const auto hgemv_got = dgemv.download();
        const auto pehd      = compare_vec(hdec_got.data(), hdec_ref.data(), hdec_ref.size());
        const auto pehg      = compare_vec(hgemv_got.data(), hgemv_ref.data(), hgemv_ref.size());
        CHECK(pehd.non_fin == 0 && pehd.max_abs < 1e-5, "exl3 16x16 hadamard decode parity");
        CHECK(pehg.non_fin == 0 && pehg.max_abs < 1e-4 && pehg.l2_rel < 1e-5, "exl3 16x16 hadamard gemv parity");
        std::printf("  [w5 exl3] reg dec bit_eq=%d gemv=%.3e | had16x16 dec=%.3e gemv=%.3e\n", (int) ped.bit_eq,
                    peg.max_abs, pehd.max_abs, pehg.max_abs);
    }

    // 5c. MXFP8 GPU decode + GEMV (0-ULP bit-exact decode vs maya::quantreg::decode_row_ref)
    {
        const uint32_t n_in = 384, n_out = 36, T = 7;
        const size_t   rb = maya::quantreg::row_bytes(maya::quantreg::mxfp8, n_in);
        rng_t          rng(5599u);
        std::vector<float>   hw((size_t) n_out * n_in), hx((size_t) T * n_in);
        std::vector<uint8_t> hpack((size_t) n_out * rb);
        rng.fill(hw, -3.0f, 3.0f);
        rng.fill(hx, -1.0f, 1.0f);
        for (uint32_t o = 0; o < n_out; ++o) {
            CHECK(maya::quantreg::pack_row_ref(maya::quantreg::mxfp8, hw.data() + (size_t) o * n_in, n_in,
                                               hpack.data() + (size_t) o * rb) == 0,
                  "mxfp8 pack_row_ref");
        }
        std::vector<float> dec_ref((size_t) n_out * n_in), gemv_ref((size_t) T * n_out);
        for (uint32_t o = 0; o < n_out; ++o) {
            CHECK(maya::quantreg::decode_row_ref(maya::quantreg::mxfp8, hpack.data() + (size_t) o * rb, n_in,
                                                 dec_ref.data() + (size_t) o * n_in) == 0,
                  "mxfp8 decode_row_ref");
        }
        for (uint32_t t = 0; t < T; ++t) {
            CHECK(maya::quantreg::gemv_ref(maya::quantreg::mxfp8, hpack.data(), hx.data() + (size_t) t * n_in, n_in,
                                           n_out, gemv_ref.data() + (size_t) t * n_out) == 0,
                  "mxfp8 gemv_ref");
        }

        dev_arr<uint8_t> dw(ops, 0, hpack);
        dev_arr<float>   dx(ops, 0, hx), ddec(ops, 0, dec_ref.size()), dgemv(ops, 0, gemv_ref.size());
        q4a_mxfp8_op da{};
        da.w = dw.p; da.y = ddec.p; da.n_in = n_in; da.n_out = n_out; da.ldy = n_in; da.scale = 1.0f;
        q4g_mxfp8_decode(nullptr, da);

        q4a_mxfp8_op ga = da;
        ga.x = dx.p; ga.y = dgemv.p; ga.T = T; ga.ldx = n_in; ga.ldy = n_out;
        q4g_mxfp8_gemv(nullptr, ga);
        ops.sync(l);

        const auto dec_got  = ddec.download();
        const auto gemv_got = dgemv.download();
        const auto ped      = compare_vec(dec_got.data(), dec_ref.data(), dec_ref.size());
        const auto peg      = compare_vec(gemv_got.data(), gemv_ref.data(), gemv_ref.size());
        CHECK(ped.bit_eq && ped.non_fin == 0, "mxfp8 decode 0-ULP bit-exact");
        CHECK(peg.non_fin == 0 && peg.max_abs < 1e-4 && peg.l2_rel < 1e-5, "mxfp8 gemv parity");
        std::printf("  [w5 mxfp8] dec bit_eq=%d | gemv max_abs=%.3e l2=%.3e\n", (int) ped.bit_eq, peg.max_abs,
                    peg.l2_rel);
    }

    // 5d. Issue #2218 regression: >65535-row 2D gridDim.y cap (70016 rows) in q4g_mxfp8_decode
    {
        const uint32_t n_in = 32, n_out = 70016;
        const size_t   rb = maya::quantreg::row_bytes(maya::quantreg::mxfp8, n_in);
        rng_t          rng(2218u);
        std::vector<float>   hw((size_t) n_out * n_in);
        std::vector<uint8_t> hpack((size_t) n_out * rb);
        rng.fill(hw, -2.0f, 2.0f);
        for (uint32_t o = 0; o < n_out; ++o) {
            CHECK(maya::quantreg::pack_row_ref(maya::quantreg::mxfp8, hw.data() + (size_t) o * n_in, n_in,
                                               hpack.data() + (size_t) o * rb) == 0,
                  "mxfp8 >65535 pack_row_ref");
        }
        std::vector<float> dec_ref((size_t) n_out * n_in);
        for (uint32_t o = 0; o < n_out; ++o) {
            CHECK(maya::quantreg::decode_row_ref(maya::quantreg::mxfp8, hpack.data() + (size_t) o * rb, n_in,
                                                 dec_ref.data() + (size_t) o * n_in) == 0,
                  "mxfp8 >65535 decode_row_ref");
        }
        dev_arr<uint8_t> dw(ops, 0, hpack);
        dev_arr<float>   ddec(ops, 0, dec_ref.size());
        q4a_mxfp8_op da{};
        da.w = dw.p; da.y = ddec.p; da.n_in = n_in; da.n_out = n_out; da.ldy = n_in; da.scale = 1.0f;
        q4g_mxfp8_decode(nullptr, da);
        ops.sync(l);
        const auto dec_got = ddec.download();
        const auto ped     = compare_vec(dec_got.data(), dec_ref.data(), dec_ref.size());
        CHECK(ped.bit_eq && ped.non_fin == 0, "mxfp8 decode >65535 rows (70016) 0-ULP bit-exact");
        std::printf("  [w5 mxfp8 >65535 rows] n_out=%u bit_eq=%d\n", n_out, (int) ped.bit_eq);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 6. W6 Compressed FP4/FP8 MLA KV Quant/Dequant + DSA Indexer + Fused Compressed MLA Attention

void test_w6_compressed_mla_and_dsa(q4_dev_ops & ops) {
    q4_launch      l{};
    l.dev                = 0;
    const uint32_t T = 8, KT = 16, H = 4, DN = 32, DR = 16, DV = 32, R = 64, IH = 4, ID = 32, top_k = 6, n_sinks = 2;
    const uint32_t pos_off = KT - T;
    rng_t          rng(6001u);

    std::vector<float> hlat((size_t) KT * R), hkr((size_t) KT * DR), hqn((size_t) T * H * DN), hqr((size_t) T * H * DR);
    std::vector<float> hwuk((size_t) H * DN * R), hwuv((size_t) H * DV * R), hsinks((size_t) H * n_sinks);
    std::vector<float> hqi((size_t) T * IH * ID), hki((size_t) KT * ID), hknw(ID), hknb(ID), hhw((size_t) T * IH);
    rng.fill(hlat, -1.5f, 1.5f);
    rng.fill(hkr, -1.0f, 1.0f);
    rng.fill(hqn, -0.8f, 0.8f);
    rng.fill(hqr, -0.8f, 0.8f);
    rng.fill(hwuk, -0.25f, 0.25f);
    rng.fill(hwuv, -0.25f, 0.25f);
    rng.fill(hsinks, -1.5f, 0.5f);
    rng.fill(hqi, -1.0f, 1.0f);
    rng.fill(hki, -1.0f, 1.0f);
    rng.fill(hknw, 0.8f, 1.2f);
    rng.fill(hknb, -0.1f, 0.1f);
    rng.fill(hhw, 0.2f, 1.0f);

    // 6a. DSA Indexer CPU reference (k_norm + multi-head ReLU weighted top-k)
    std::vector<int32_t> dsa_idx_ref((size_t) T * top_k, -1);
    std::vector<float>   dsa_sc_ref((size_t) T * top_k, -std::numeric_limits<float>::infinity());
    const double         id_scale = 1.0 / std::sqrt((double) ID);
    std::vector<double>  kn_all((size_t) KT * ID);
    for (uint32_t j = 0; j < KT; ++j) {
        double sq = 0.0;
        for (uint32_t d = 0; d < ID; ++d) {
            sq += (double) hki[(size_t) j * ID + d] * (double) hki[(size_t) j * ID + d];
        }
        const double inv = 1.0 / std::sqrt(sq / ID + 1e-6);
        for (uint32_t d = 0; d < ID; ++d) {
            kn_all[(size_t) j * ID + d] = (double) hki[(size_t) j * ID + d] * inv * (double) hknw[d] + (double) hknb[d];
        }
    }
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t lim = std::min(KT, pos_off + t + 1u);
        std::vector<std::pair<double, uint32_t>> sc;
        for (uint32_t j = 0; j < lim; ++j) {
            double tot = 0.0;
            for (uint32_t ih = 0; ih < IH; ++ih) {
                double dot = 0.0;
                for (uint32_t d = 0; d < ID; ++d) {
                    dot += (double) hqi[((size_t) t * IH + ih) * ID + d] * kn_all[(size_t) j * ID + d];
                }
                const double sh = dot * id_scale;
                tot += (double) hhw[(size_t) t * IH + ih] * (sh > 0.0 ? sh : 0.0);
            }
            sc.push_back({tot, j});
        }
        std::sort(sc.begin(), sc.end(), [](const auto & a, const auto & b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        for (uint32_t k = 0; k < top_k; ++k) {
            if (k < sc.size()) {
                dsa_idx_ref[(size_t) t * top_k + k] = (int32_t) sc[k].second;
                dsa_sc_ref[(size_t) t * top_k + k]  = (float) sc[k].first;
            }
        }
    }

    dev_arr<float>   dqi(ops, 0, hqi), dki(ops, 0, hki), dknw(ops, 0, hknw), dknb(ops, 0, hknb), dhw(ops, 0, hhw);
    dev_arr<int32_t> d_dsa_idx(ops, 0, (size_t) T * top_k);
    dev_arr<float>   d_dsa_sc(ops, 0, (size_t) T * top_k);
    {
        q4a_dsa_indexer da{};
        da.tokens = T; da.kv_tokens = KT; da.n_idx_heads = IH; da.indexer_dim = ID;
        da.top_k = top_k; da.causal = 1; da.pos_offset = pos_off; da.eps = 1e-6f;
        da.q_idx = dqi.p; da.k_idx = dki.p; da.k_norm_w = dknw.p; da.k_norm_b = dknb.p;
        da.head_weights = dhw.p; da.selected_idx = d_dsa_idx.p; da.selected_sc = d_dsa_sc.p;
        q4g_dsa_indexer(nullptr, da);
        ops.sync(l);
    }
    const auto dsa_idx_got = d_dsa_idx.download();
    const auto dsa_sc_got  = d_dsa_sc.download();
    const auto pe_dsa      = compare_vec(dsa_sc_got.data(), dsa_sc_ref.data(), dsa_sc_ref.size());
    CHECK(dsa_idx_got == dsa_idx_ref, "w6 dsa indexer exact candidate indices");
    CHECK(pe_dsa.non_fin == 0 && pe_dsa.max_abs < 1e-5, "w6 dsa indexer score parity");

    // 6b. Compressed MLA FP4 & FP8 quant/dequant + fused compressed MLA attention (dense AND DSA-filtered!)
    dev_arr<float> dlat(ops, 0, hlat), dkr(ops, 0, hkr), dqn(ops, 0, hqn), dqr(ops, 0, hqr);
    dev_arr<float> dwuk(ops, 0, hwuk), dwuv(ops, 0, hwuv), dsinks(ops, 0, hsinks);

    for (maya_kv_format fmt : {MAYA_KV_MLA_FP4, MAYA_KV_MLA_FP8}) {
        const size_t         rb = maya_kv_row_bytes(fmt, R);
        std::vector<uint8_t> enc_ref((size_t) KT * rb, 0u);
        std::vector<float>   dec_ref((size_t) KT * R, 0.0f);
        for (uint32_t j = 0; j < KT; ++j) {
            CHECK(maya_kv_encode_ref(fmt, R, hlat.data() + (size_t) j * R, enc_ref.data() + (size_t) j * rb, 0u) == 0,
                  "cpu mla kv encode");
            CHECK(maya_kv_decode_ref(fmt, R, enc_ref.data() + (size_t) j * rb, dec_ref.data() + (size_t) j * R, 0u) ==
                      0,
                  "cpu mla kv decode");
        }

        dev_arr<uint8_t> denc(ops, 0, (size_t) KT * rb);
        dev_arr<float>   ddec(ops, 0, (size_t) KT * R);
        q4a_mla_kv_codec kc{};
        kc.n_tokens = KT; kc.rank = R; kc.format = (uint32_t) fmt;
        kc.src = dlat.p; kc.encoded = denc.p;
        q4g_mla_kv_quant(nullptr, kc);
        kc.dst = ddec.p; kc.encoded_r = denc.p;
        q4g_mla_kv_dequant(nullptr, kc);
        ops.sync(l);

        const auto enc_got = denc.download();
        const auto dec_got = ddec.download();
        const auto pedec   = compare_vec(dec_got.data(), dec_ref.data(), dec_ref.size());
        CHECK(enc_got == enc_ref, "w6 mla kv quant byte-exact");
        CHECK(pedec.bit_eq && pedec.non_fin == 0, "w6 mla kv dequant 0-ULP bit-exact");

        // Fused compressed MLA attention (DSA-filtered + sinks + l2_clip + w_uk + w_uv)
        const double       scale = 1.0 / std::sqrt((double) (DN + DR));
        std::vector<float> out_ref((size_t) T * H * DV, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t lim = std::min(KT, pos_off + t + 1u);
            for (uint32_t h = 0; h < H; ++h) {
                std::vector<double> qn(DN), qr(DR);
                double              qsq = 0.0;
                for (uint32_t i = 0; i < DN; ++i) {
                    qn[i] = (double) hqn[((size_t) t * H + h) * DN + i];
                    qsq += qn[i] * qn[i];
                }
                for (uint32_t i = 0; i < DR; ++i) {
                    qr[i] = (double) hqr[((size_t) t * H + h) * DR + i];
                    qsq += qr[i] * qr[i];
                }
                const double qnrm = std::sqrt(qsq);
                if (qnrm > 3.0) {
                    const double s = 3.0 / qnrm;
                    for (double & v : qn) v *= s;
                    for (double & v : qr) v *= s;
                }
                std::vector<double> qabs(R, 0.0);
                for (uint32_t r = 0; r < R; ++r) {
                    for (uint32_t i = 0; i < DN; ++i) {
                        qabs[r] += qn[i] * (double) hwuk[((size_t) h * DN + i) * R + r];
                    }
                }
                std::vector<uint32_t> js;
                std::vector<double>   sc;
                double                mx = -std::numeric_limits<double>::infinity();
                for (uint32_t k = 0; k < top_k; ++k) {
                    const int32_t j = dsa_idx_ref[(size_t) t * top_k + k];
                    if (j < 0 || (uint32_t) j >= lim) continue;
                    double dot = 0.0;
                    for (uint32_t r = 0; r < R; ++r) dot += qabs[r] * (double) dec_ref[(size_t) j * R + r];
                    for (uint32_t i = 0; i < DR; ++i) dot += qr[i] * (double) hkr[(size_t) j * DR + i];
                    js.push_back((uint32_t) j);
                    sc.push_back(dot * scale);
                    mx = std::max(mx, dot * scale);
                }
                for (uint32_t si = 0; si < n_sinks; ++si) {
                    mx = std::max(mx, (double) hsinks[(size_t) h * n_sinks + si]);
                }
                double denom = 0.0;
                for (double & v : sc) {
                    v = std::exp(v - mx);
                    denom += v;
                }
                for (uint32_t si = 0; si < n_sinks; ++si) {
                    denom += std::exp((double) hsinks[(size_t) h * n_sinks + si] - mx);
                }
                std::vector<double> olat(R, 0.0);
                for (size_t k = 0; k < js.size(); ++k) {
                    const double p = sc[k] / denom;
                    for (uint32_t r = 0; r < R; ++r) olat[r] += p * (double) dec_ref[(size_t) js[k] * R + r];
                }
                for (uint32_t i = 0; i < DV; ++i) {
                    double acc = 0.0;
                    for (uint32_t r = 0; r < R; ++r) acc += (double) hwuv[((size_t) h * DV + i) * R + r] * olat[r];
                    out_ref[((size_t) t * H + h) * DV + i] = (float) acc;
                }
            }
        }

        dev_arr<float> dout(ops, 0, out_ref.size());
        q4a_mla_compressed_attn ma{};
        ma.tokens = T; ma.kv_tokens = KT; ma.n_head = H;
        ma.qk_nope_dim = DN; ma.qk_rope_dim = DR; ma.v_head_dim = DV; ma.kv_lora_rank = R;
        ma.kv_format = (uint32_t) fmt; ma.causal = 1; ma.pos_offset = pos_off;
        ma.n_sinks = n_sinks; ma.cand_top_k = top_k; ma.l2_clip = 1; ma.l2_clip_value = 3.0f;
        ma.q_nope = dqn.p; ma.q_rope = dqr.p; ma.kv_latent_enc = denc.p; ma.k_rope = dkr.p;
        ma.w_uk = dwuk.p; ma.w_uv = dwuv.p; ma.sinks = dsinks.p; ma.cand_idx = d_dsa_idx.p;
        ma.out = dout.p;
        q4g_mla_compressed_attn(nullptr, ma);
        ops.sync(l);

        const auto out_got = dout.download();
        const auto pe      = compare_vec(out_got.data(), out_ref.data(), out_ref.size());
        CHECK(pe.non_fin == 0 && pe.max_abs < 2e-5 && pe.l2_rel < 2e-5, "w6 compressed mla+dsa attn parity");
        std::printf("  [w6 compressed mla %s + dsa] quant byte_eq=1 dec bit_eq=%d attn max_abs=%.3e\n",
                    fmt == MAYA_KV_MLA_FP4 ? "FP4" : "FP8", (int) pedec.bit_eq, pe.max_abs);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 7. W6 MXFP4 GPU Decode & GEMV + Batched --parallel Verify + kv_only Prefill Skip

void test_w6_mxfp4_batch_verify_and_kv_only(q4_dev_ops & ops) {
    q4_launch l{};
    l.dev = 0;

    // 7a. MXFP4 decode & GEMV (2-D + 3-D expert table)
    {
        const int32_t        n_in = 256, n_out = 32, n_exp = 3, T = 5;
        const int64_t        rb   = (int64_t) (n_in / 32) * 17;
        std::vector<uint8_t> hraw = make_valid_gguf_bytes(q4::T_MXFP4, n_exp * n_out, n_in, 6101u);
        std::vector<float>   hx((size_t) T * n_in);
        rng_t(6102u).fill(hx, -1.0f, 1.0f);

        std::vector<float> dec_ref((size_t) n_exp * n_out * n_in);
        for (int32_t e = 0; e < n_exp; ++e) {
            for (int32_t r = 0; r < n_out; ++r) {
                const uint8_t * src = hraw.data() + (size_t) (e * n_out + r) * (size_t) rb;
                q4::dequantize_row(q4::T_MXFP4, src, dec_ref.data() + (size_t) (e * n_out + r) * (size_t) n_in, n_in);
            }
        }
        std::vector<float> gemv_ref((size_t) T * n_out, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t r = 0; r < n_out; ++r) {
                double acc = 0.0;
                for (int32_t i = 0; i < n_in; ++i) {
                    acc += (double) dec_ref[(size_t) (1 * n_out + r) * n_in + i] * (double) hx[(size_t) t * n_in + i];
                }
                gemv_ref[(size_t) t * n_out + r] = (float) acc;
            }
        }

        dev_arr<uint8_t> draw(ops, 0, hraw);
        std::vector<const uint8_t *> hexps((size_t) n_exp);
        for (int32_t e = 0; e < n_exp; ++e) {
            hexps[(size_t) e] = draw.p + (size_t) e * (size_t) n_out * (size_t) rb;
        }
        dev_arr<const uint8_t *> dexps(ops, 0, hexps);
        dev_arr<float>           dx(ops, 0, hx), ddec(ops, 0, dec_ref.size()), dgemv(ops, 0, gemv_ref.size());

        q4a_mxfp4_op op{};
        op.w.type      = q4::T_MXFP4;
        op.w.n_in      = n_in;
        op.w.n_out     = n_out;
        op.w.row_bytes = rb;
        op.w.experts   = dexps.p;
        op.n_rows      = n_out;
        op.n_experts   = n_exp;
        op.y           = ddec.p;
        op.ldy         = n_in;
        q4g_mxfp4_decode(nullptr, op);

        op.expert0 = 1;
        op.T       = T;
        op.x       = dx.p;
        op.ldx     = n_in;
        op.y       = dgemv.p;
        op.ldy     = n_out;
        q4g_mxfp4_gemv(nullptr, op);
        ops.sync(l);

        const auto dec_got  = ddec.download();
        const auto gemv_got = dgemv.download();
        const auto ped      = compare_vec(dec_got.data(), dec_ref.data(), dec_ref.size());
        const auto peg      = compare_vec(gemv_got.data(), gemv_ref.data(), gemv_ref.size());
        CHECK(ped.bit_eq && ped.non_fin == 0, "w6 mxfp4 3-D expert decode 0-ULP bit-exact");
        CHECK(peg.non_fin == 0 && peg.max_abs < 1e-4 && peg.l2_rel < 1e-5, "w6 mxfp4 gemv parity");
        std::printf("  [w6 mxfp4] dec bit_eq=%d | gemv max_abs=%.3e l2=%.3e\n", (int) ped.bit_eq, peg.max_abs,
                    peg.l2_rel);
    }

    // 7b. Batched --parallel verify scoring (4 concurrent sequences: full+bonus, mid-reject, early reject, NaN guard)
    {
        const uint32_t        n_seq = 4, max_d = 4, stride = max_d + 1u, vocab = 512;
        std::vector<uint32_t> hnd = {4, 3, 4, 2};
        std::vector<float>    hlog((size_t) n_seq * stride * vocab);
        rng_t(6201u).fill(hlog, -4.0f, 4.0f);
        std::vector<uint32_t> hdra((size_t) n_seq * max_d, 0u);

        auto set_peak = [&](uint32_t s, uint32_t r, uint32_t tok, float val = 9.5f) {
            hlog[((size_t) s * stride + r) * vocab + tok] = val;
        };
        // Seq 0: all 4 drafts accepted + bonus token 77
        hdra[0 * max_d + 0] = 11; set_peak(0, 0, 11);
        hdra[0 * max_d + 1] = 22; set_peak(0, 1, 22);
        hdra[0 * max_d + 2] = 33; set_peak(0, 2, 33);
        hdra[0 * max_d + 3] = 44; set_peak(0, 3, 44);
        set_peak(0, 4, 77);
        // Seq 1 (n_d=3): accept 2, reject at row 2 -> emit correction 99 (tie-break: 99 vs 150 -> lowest 99 wins)
        hdra[1 * max_d + 0] = 5;  set_peak(1, 0, 5);
        hdra[1 * max_d + 1] = 8;  set_peak(1, 1, 8);
        hdra[1 * max_d + 2] = 15; set_peak(1, 2, 99, 10.0f); set_peak(1, 2, 150, 10.0f);
        // Seq 2: immediate mismatch at row 0 -> accepted=0, emit correction 201
        hdra[2 * max_d + 0] = 3;  set_peak(2, 0, 201);
        // Seq 3 (n_d=2): accept row 0, NaN at row 1 -> argmax=-1, stops cleanly with accepted=1, emitted=1
        hdra[3 * max_d + 0] = 19; set_peak(3, 0, 19);
        hdra[3 * max_d + 1] = 25;
        hlog[((size_t) 3 * stride + 1) * vocab + 123] = std::numeric_limits<float>::quiet_NaN();

        // CPU reference via maya::draft::Drafter::verify + FP64 log-softmax
        maya::draft::config dc{};
        dc.family = maya::draft::dspark; dc.max_drafts = max_d; dc.vocab = vocab; dc.n_embd = 32; dc.n_layer = 2;
        std::vector<uint32_t> acc_ref(n_seq), ecnt_ref(n_seq), em_ref((size_t) n_seq * stride, 0u);
        std::vector<float>    lpsum_ref(n_seq, 0.0f);

        for (uint32_t s = 0; s < n_seq; ++s) {
            std::vector<int32_t> am(hnd[s] + 1u, -1);
            std::vector<double>  lps(hnd[s], -std::numeric_limits<double>::infinity());
            for (uint32_t r = 0; r <= hnd[s]; ++r) {
                const float * lg  = hlog.data() + ((size_t) s * stride + r) * vocab;
                bool          bad = false;
                float         bv  = -std::numeric_limits<float>::infinity();
                int32_t       bi  = -1;
                for (uint32_t v = 0; v < vocab; ++v) {
                    if (!std::isfinite(lg[v])) {
                        bad = true;
                        break;
                    }
                    if (bi < 0 || lg[v] > bv) {
                        bv = lg[v];
                        bi = (int32_t) v;
                    }
                }
                am[r] = bad ? -1 : bi;
                if (!bad && r < hnd[s]) {
                    double z = 0.0;
                    for (uint32_t v = 0; v < vocab; ++v) z += std::exp((double) lg[v] - (double) bv);
                    const uint32_t dt = hdra[(size_t) s * max_d + r];
                    lps[r]            = ((double) lg[dt] - (double) bv) - std::log(z);
                }
            }
            maya::draft::Drafter dr(dc);
            ecnt_ref[s] = dr.verify(hdra.data() + (size_t) s * max_d, hnd[s], am.data(), &acc_ref[s],
                                    em_ref.data() + (size_t) s * stride, stride);
            double sum = 0.0;
            for (uint32_t i = 0; i < acc_ref[s]; ++i) sum += lps[i];
            lpsum_ref[s] = (float) sum;
        }

        dev_arr<uint32_t> dnd(ops, 0, hnd), ddra(ops, 0, hdra);
        dev_arr<float>    dlog(ops, 0, hlog), dlp(ops, 0, (size_t) n_seq * max_d), dlpsum(ops, 0, n_seq);
        dev_arr<int32_t>  dam(ops, 0, (size_t) n_seq * stride);
        dev_arr<uint32_t> dacc(ops, 0, n_seq), decnt(ops, 0, n_seq), dem(ops, 0, (size_t) n_seq * stride);
        dem.zero();

        q4a_batch_verify bv{};
        bv.n_seq = n_seq; bv.max_drafts = max_d; bv.vocab = vocab;
        bv.n_drafts_seq = dnd.p; bv.logits = dlog.p; bv.draft_tokens = ddra.p;
        bv.argmax_out = dam.p; bv.draft_logprobs = dlp.p; bv.accepted_out = dacc.p;
        bv.emitted_cnt = decnt.p; bv.emitted_tokens = dem.p; bv.seq_lp_sum = dlpsum.p;
        q4g_batch_verify_score(nullptr, bv);
        ops.sync(l);

        const auto acc_got   = dacc.download();
        const auto ecnt_got  = decnt.download();
        const auto em_got    = dem.download();
        const auto lpsum_got = dlpsum.download();
        CHECK(acc_got == acc_ref && ecnt_got == ecnt_ref, "w6 batched verify exact accepted/emitted counts");
        bool em_ok = true;
        for (uint32_t s = 0; s < n_seq; ++s) {
            for (uint32_t i = 0; i < ecnt_ref[s]; ++i) {
                if (em_got[(size_t) s * stride + i] != em_ref[(size_t) s * stride + i]) em_ok = false;
            }
        }
        CHECK(em_ok, "w6 batched verify exact emitted tokens across 4 sequences");
        const auto pelp = compare_vec(lpsum_got.data(), lpsum_ref.data(), n_seq);
        CHECK(pelp.non_fin == 0 && pelp.max_abs < 2e-5, "w6 batched verify logprob sum parity");
        std::printf("  [w6 batch verify --parallel] 4 seqs exact match (acc={%u,%u,%u,%u}) lp_sum max_abs=%.3e\n",
                    acc_got[0], acc_got[1], acc_got[2], acc_got[3], pelp.max_abs);
    }

    // 7c. kv_only prefill-skip path: bit-identical last-token output vs full unskipped prefill on GPU!
    {
        const uint32_t     T = 12, E = 128;
        std::vector<float> hx((size_t) T * E), hw(E);
        rng_t(6301u).fill(hx, -2.0f, 2.0f);
        rng_t(6302u).fill(hw, 0.5f, 1.5f);

        dev_arr<float> dx(ops, 0, hx), dw(ops, 0, hw);
        dev_arr<float> d_full_sl(ops, 0, (size_t) T * E), d_full_out(ops, 0, (size_t) T * E);
        dev_arr<float> d_skip_sl(ops, 0, (size_t) E), d_skip_out(ops, 0, (size_t) E);

        q4a_kv_only_slice s_full{T, E, 0u, dx.p, d_full_sl.p};
        q4g_kv_only_tail_slice(nullptr, s_full);
        sync_all(ops, l);
        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof(nd); nd.rows = T; nd.cols = E;
        nd.norm_kind = MAYA_NORM_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = 1e-6f;
        nd.x = d_full_sl.p; nd.weight = dw.p; nd.out = d_full_out.p;
        ops.norm_rope_ext(l, nd);
        sync_all(ops, l);

        q4a_kv_only_slice s_skip{T, E, 1u, dx.p, d_skip_sl.p};
        q4g_kv_only_tail_slice(nullptr, s_skip);
        sync_all(ops, l);
        nd.rows = 1u; nd.x = d_skip_sl.p; nd.out = d_skip_out.p;
        ops.norm_rope_ext(l, nd);
        sync_all(ops, l);

        const auto hfull = d_full_out.download();
        const auto hskip = d_skip_out.download();
        const bool bit_same =
            std::memcmp(hfull.data() + (size_t) (T - 1u) * E, hskip.data(), (size_t) E * sizeof(float)) == 0;
        CHECK(bit_same, "w6 kv_only prefill skip bit-identical (0-ULP) vs full prefill");
        std::printf("  [w6 kv_only prefill skip] T=%u -> 1 row bit_identical=%d\n", T, (int) bit_same);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 8. W7 KDA + MLA/DSA Layer-Mix Dispatch + DFlash2 (conv_proj & selector_hidden) + GGUF-in-Place (all 26 Q4_WTYPES)

void test_w7_layermix_dflash2_gguf_inplace(q4_dev_ops & ops) {
    q4_launch l{};
    l.dev = 0;

    // 8a. KDA + MLA + Compressed MLA/DSA layer-mix GPU dispatcher (4-stream HC + norm + mixer + HC combine)
    {
        const uint32_t T = 4, E = 64, S = 4, H = 4, HD = 16, CK = 3, R = 32, DR = 8;
        rng_t          rng(7001u);
        std::vector<float> hres((size_t) T * S * E), hnw(E), hq((size_t) T * E), hk((size_t) T * E),
            hv((size_t) T * E), hdec((size_t) T * H), hbet((size_t) T * H), hcw((size_t) CK * 3u * E);
        rng.fill(hres, -1.0f, 1.0f);
        rng.fill(hnw, 0.8f, 1.2f);
        rng.fill(hq, -0.5f, 0.5f);
        rng.fill(hk, -0.5f, 0.5f);
        rng.fill(hv, -0.5f, 0.5f);
        rng.fill(hdec, -0.8f, -0.1f);
        rng.fill(hbet, 0.1f, 0.9f);
        rng.fill(hcw, -0.4f, 0.4f);

        // CPU reference for Layer 0 (KDA)
        const size_t       st_n = (size_t) H * HD * HD + (size_t) (CK - 1u) * 3u * E;
        std::vector<float> st_ref(st_n, 0.0f), res_mid(hres.size()), hmix((size_t) T * E), hnorm((size_t) T * E),
            hkda_out((size_t) T * E), res_ref(hres.size());
        {
            maya_hc_stream_desc hm{};
            hm.struct_size = sizeof(hm); hm.rows = T; hm.n_embd = E; hm.streams = S; hm.kind = MAYA_HC_STREAM_MIX;
            hm.res = hres.data(); hm.out = res_mid.data(); hm.mixed = hmix.data();
            CHECK(maya_core_ref_hc_stream(&hm) == 0, "w7 cpu hc_mix");
            maya_norm_rope_desc nd{};
            nd.struct_size = sizeof(nd); nd.rows = T; nd.cols = E; nd.norm_kind = MAYA_NORM_RMS; nd.eps = 1e-5f;
            nd.x = hmix.data(); nd.weight = hnw.data(); nd.out = hnorm.data();
            CHECK(maya_core_ref_norm_rope(&nd) == 0, "w7 cpu pre_norm");
            maya_kda_desc kd{};
            kd.struct_size = sizeof(kd); kd.tokens = T; kd.n_embd = E; kd.n_head = H; kd.head_dim = HD;
            kd.conv_kernel = CK; kd.causal = 1; kd.eps = 1e-5f;
            kd.q = hq.data(); kd.k = hk.data(); kd.v = hv.data(); kd.decay = hdec.data(); kd.beta = hbet.data();
            kd.conv_weight = hcw.data(); kd.out = hkda_out.data(); kd.state = st_ref.data(); kd.state_reset = 1;
            CHECK(maya_core_ref_kda(&kd) == 0, "w7 cpu kda");
            maya_hc_stream_desc hc{};
            hc.struct_size = sizeof(hc); hc.rows = T; hc.n_embd = E; hc.streams = S; hc.kind = MAYA_HC_STREAM_COMBINE;
            hc.target_stream = 1; hc.res = res_mid.data(); hc.write = hkda_out.data(); hc.out = res_ref.data();
            CHECK(maya_core_ref_hc_stream(&hc) == 0, "w7 cpu hc_combine");
        }

        dev_arr<float> dres(ops, 0, hres), dmid(ops, 0, hres.size()), dmix(ops, 0, hmix.size()), dnw(ops, 0, hnw),
            dnorm(ops, 0, hnorm.size()), dq(ops, 0, hq), dk(ops, 0, hk), dv(ops, 0, hv), ddec(ops, 0, hdec),
            dbet(ops, 0, hbet), dcw(ops, 0, hcw), dkout(ops, 0, hkda_out.size()), dst(ops, 0, st_n),
            dout_res(ops, 0, res_ref.size());
        dst.zero();

        q4a_layer_mix_step lm{};
        lm.kind           = q4_layer_mix_kda;
        lm.has_hc_mix     = 1;
        lm.has_pre_norm   = 1;
        lm.has_hc_combine = 1;
        lm.hc_mix         = {sizeof(maya_hc_stream_desc), 0, T, E, S, MAYA_HC_STREAM_MIX, 0, dres.p, nullptr, nullptr,
                             dmid.p, dmix.p};
        lm.pre_norm       = {};
        lm.pre_norm.struct_size = sizeof(maya_norm_rope_desc);
        lm.pre_norm.rows = T; lm.pre_norm.cols = E; lm.pre_norm.norm_kind = MAYA_NORM_RMS; lm.pre_norm.eps = 1e-5f;
        lm.pre_norm.x = dmix.p; lm.pre_norm.weight = dnw.p; lm.pre_norm.out = dnorm.p;
        lm.kda = {sizeof(maya_kda_desc), 0, T, E, H, HD, CK, 1, 0.0f, 1e-5f, dq.p, dk.p, dv.p, ddec.p, dbet.p, dcw.p,
                  dkout.p, dst.p, 1};
        lm.hc_combine = {sizeof(maya_hc_stream_desc), 0, T, E, S, MAYA_HC_STREAM_COMBINE, 1, dmid.p, dkout.p, nullptr,
                         dout_res.p, nullptr};
        q4g_layer_mix_step(nullptr, lm);
        ops.sync(l);

        const auto res_got = dout_res.download();
        const auto pe_kda  = compare_vec(res_got.data(), res_ref.data(), res_ref.size());
        CHECK(pe_kda.non_fin == 0 && pe_kda.max_abs < 2e-5, "w7 layer_mix KDA+HC parity");

        // Layer 1 (MLA dispatch via q4g_layer_mix_step)
        std::vector<float> hqn((size_t) T * H * R), hqr((size_t) T * H * DR), hlat((size_t) T * R),
            hkr((size_t) T * DR), hmla_ref((size_t) T * H * R);
        rng.fill(hqn, -0.5f, 0.5f); rng.fill(hqr, -0.5f, 0.5f); rng.fill(hlat, -0.5f, 0.5f); rng.fill(hkr, -0.5f, 0.5f);
        maya_mla_desc md{};
        md.struct_size = sizeof(md); md.tokens = T; md.n_head = H; md.qk_nope_dim = R; md.qk_rope_dim = DR;
        md.v_head_dim = R; md.kv_lora_rank = R; md.causal = 1;
        md.q_nope = hqn.data(); md.q_rope = hqr.data(); md.kv_latent = hlat.data(); md.k_rope = hkr.data();
        md.out = hmla_ref.data();
        CHECK(maya_core_ref_mla(&md) == 0, "w7 cpu mla");

        dev_arr<float> dqn(ops, 0, hqn), dqr(ops, 0, hqr), dlat(ops, 0, hlat), dkr(ops, 0, hkr),
            dmla_out(ops, 0, hmla_ref.size());
        q4a_layer_mix_step lm2{};
        lm2.kind = q4_layer_mix_mla;
        lm2.mla  = md;
        lm2.mla.q_nope = dqn.p; lm2.mla.q_rope = dqr.p; lm2.mla.kv_latent = dlat.p; lm2.mla.k_rope = dkr.p;
        lm2.mla.out = dmla_out.p;
        q4g_layer_mix_step(nullptr, lm2);
        ops.sync(l);

        const auto mla_got = dmla_out.download();
        const auto pe_mla  = compare_vec(mla_got.data(), hmla_ref.data(), hmla_ref.size());
        CHECK(pe_mla.non_fin == 0 && pe_mla.max_abs < 2e-5, "w7 layer_mix MLA parity");
        std::printf("  [w7 layer_mix KDA+MLA+HC] kda_hc max_abs=%.3e | mla max_abs=%.3e\n", pe_kda.max_abs,
                    pe_mla.max_abs);
    }

    // 8b. Clean-room DFlash2 GPU kernels (conv_proj + selector_hidden & trilinear shortlist scorer)
    {
        const uint32_t B = 8, W = 128, G = 16, K = 2, NG = W / G;
        rng_t          rng(7101u);
        std::vector<float> hin((size_t) B * W), hbase((size_t) 2u * K * W), hcoeff((size_t) B * 2u * K * NG);
        rng.fill(hin, -1.5f, 1.5f);
        rng.fill(hbase, -0.5f, 0.5f);
        rng.fill(hcoeff, -0.5f, 0.5f);

        double conv_worst = 0.0;
        for (uint32_t side = 0; side < 2u; ++side) {
            std::vector<float> href = hin;
            for (int32_t t = (int32_t) B - 1; t >= 0; --t) {
                const float * d = hcoeff.data() + ((size_t) t * 2u + side) * K * NG;
                const float * b = hbase.data() + (size_t) (side * K) * W;
                for (uint32_t i = 0; i < W; ++i) {
                    const uint32_t g = i / G;
                    double         v = ((double) b[i] + (double) d[g]) * (double) href[(size_t) t * W + i];
                    if (t > 0) {
                        v += ((double) b[W + i] + (double) d[NG + g]) * (double) href[(size_t) (t - 1) * W + i];
                    }
                    href[(size_t) t * W + i] = (float) v;
                }
            }
            // Test in-place (out == in) on side 0 and out-of-place on side 1!
            dev_arr<float> din(ops, 0, hin), dbase(ops, 0, hbase), dcoeff(ops, 0, hcoeff);
            dev_arr<float> dout(ops, 0, side == 1u ? hin.size() : 0u);
            q4a_dflash2_conv ca{B, W, G, K, side, din.p, dbase.p, dcoeff.p, side == 1u ? dout.p : din.p};
            q4g_dflash2_conv(nullptr, ca);
            ops.sync(l);

            const auto hgot = (side == 1u) ? dout.download() : din.download();
            const auto pe   = compare_vec(hgot.data(), href.data(), href.size());
            conv_worst      = std::max(conv_worst, pe.max_abs);
            CHECK(pe.non_fin == 0 && pe.max_abs < 1e-5, "w7 dflash2 conv_proj parity");
        }

        // DFlash2 selector_hidden projection + trilinear shortlist scoring + top-(tree_width+1) expansion + NaN guard
        const uint32_t n_lv = 7, rank = 64, top_k = 16, tw = 3;
        std::vector<float>   hhid((size_t) n_lv * W), hws((size_t) rank * W), hunary((size_t) n_lv * top_k),
            hpred((size_t) n_lv * rank), hsucc((size_t) n_lv * top_k * rank);
        std::vector<int32_t> hcids((size_t) n_lv * top_k);
        rng.fill(hhid, -1.0f, 1.0f);
        rng.fill(hws, -0.3f, 0.3f);
        rng.fill(hunary, -2.0f, 2.0f);
        rng.fill(hpred, -0.5f, 0.5f);
        rng.fill(hsucc, -0.5f, 0.5f);
        for (uint32_t lv = 0; lv < n_lv; ++lv) {
            for (uint32_t k = 0; k < top_k; ++k) {
                hcids[(size_t) lv * top_k + k] = (int32_t) (lv * 100u + k * 3u + 7u);
            }
        }
        // Inject NaN on the last level to verify non-finite guard!
        hunary[(size_t) (n_lv - 1u) * top_k + 5u] = std::numeric_limits<float>::quiet_NaN();

        std::vector<float>   proj_ref((size_t) n_lv * rank), sc_ref((size_t) n_lv * top_k);
        std::vector<int32_t> ch_ref((size_t) n_lv * (tw + 1u), -1), nf_ref(n_lv, 0);
        for (uint32_t lv = 0; lv < n_lv; ++lv) {
            for (uint32_t r = 0; r < rank; ++r) {
                double acc = 0.0;
                for (uint32_t i = 0; i < W; ++i) acc += (double) hws[(size_t) r * W + i] * (double) hhid[(size_t) lv * W + i];
                proj_ref[(size_t) lv * rank + r] = (float) acc;
            }
            bool bad = false;
            std::vector<int> ord(top_k);
            std::iota(ord.begin(), ord.end(), 0);
            for (uint32_t k = 0; k < top_k; ++k) {
                double delta = 0.0;
                for (uint32_t r = 0; r < rank; ++r) {
                    delta += (double) hpred[(size_t) lv * rank + r] *
                             (double) hsucc[((size_t) lv * top_k + k) * rank + r] *
                             (double) proj_ref[(size_t) lv * rank + r];
                }
                const float sc               = (float) ((double) hunary[(size_t) lv * top_k + k] + delta);
                sc_ref[(size_t) lv * top_k + k] = sc;
                if (!std::isfinite(sc)) bad = true;
            }
            nf_ref[lv] = bad ? 1 : 0;
            if (!bad) {
                std::partial_sort(ord.begin(), ord.begin() + (ptrdiff_t) (tw + 1u), ord.end(), [&](int a, int b) {
                    const float sa = sc_ref[(size_t) lv * top_k + (size_t) a];
                    const float sb = sc_ref[(size_t) lv * top_k + (size_t) b];
                    return sa == sb ? a < b : sa > sb;
                });
                for (uint32_t p = 0; p <= tw; ++p) {
                    ch_ref[(size_t) lv * (tw + 1u) + p] = hcids[(size_t) lv * top_k + (size_t) ord[p]];
                }
            }
        }

        dev_arr<float>   dhid(ops, 0, hhid), dws(ops, 0, hws), dproj(ops, 0, proj_ref.size()), dun(ops, 0, hunary),
            dpred(ops, 0, hpred), dsucc(ops, 0, hsucc), dsc(ops, 0, sc_ref.size());
        dev_arr<int32_t> dcids(ops, 0, hcids), dch(ops, 0, ch_ref.size()), dnf(ops, 0, n_lv);
        q4a_dflash2_selector sa{n_lv, W, rank, top_k, tw, dhid.p, dws.p, dproj.p, dcids.p, dun.p, dpred.p, dsucc.p,
                                dsc.p, dch.p, dnf.p};
        q4g_dflash2_selector(nullptr, sa);
        ops.sync(l);

        const auto proj_got = dproj.download();
        const auto sc_got   = dsc.download();
        const auto ch_got   = dch.download();
        const auto nf_got   = dnf.download();
        const auto pep      = compare_vec(proj_got.data(), proj_ref.data(), proj_ref.size());
        const auto pes      = compare_vec(sc_got.data(), sc_ref.data(), (size_t) (n_lv - 1u) * top_k);
        CHECK(nf_got == nf_ref && ch_got == ch_ref, "w7 dflash2 selector exact children & nonfinite guard");
        CHECK(pep.non_fin == 0 && pep.max_abs < 2e-5 && pes.non_fin == 0 && pes.max_abs < 2e-5,
              "w7 dflash2 selector_hidden & score parity");
        std::printf("  [w7 dflash2 conv_proj + selector_hidden] conv=%.3e proj=%.3e score=%.3e\n", conv_worst,
                    pep.max_abs, pes.max_abs);
    }

    // 8c. GGUF-in-place row decode & GEMV across ALL 25 Q4_WTYPES (with scattered non-contiguous row_offs!)
    {
        const uint32_t types[] = {
#define Q4W567_T_LIST(T) q4::T_##T,
            Q4_WTYPES(Q4W567_T_LIST)
#undef Q4W567_T_LIST
        };
        const uint32_t n_types = (uint32_t) (sizeof(types) / sizeof(types[0]));
        CHECK(n_types == 26u, "all 26 Q4_WTYPES covered in gguf_inplace test");

        const uint32_t     n_in = 256, n_rows = 8, T = 3;
        std::vector<float> hx((size_t) T * n_in);
        rng_t(7201u).fill(hx, -1.0f, 1.0f);
        dev_arr<float> dx(ops, 0, hx);

        bool   all_dec_exact = true;
        double worst_gemv    = 0.0;
        double worst_l2      = 0.0;

        for (uint32_t ti = 0; ti < n_types; ++ti) {
            const uint32_t ty = types[ti];
            int            qk = 0, bb = 0;
            CHECK(q4d_block_of(ty, qk, bb), "q4d_block_of valid");
            const uint64_t rb    = (uint64_t) (n_in / (uint32_t) qk) * (uint64_t) bb;
            const uint64_t pad   = 32u;  // scattered GGUF alignment gap between rows
            const uint64_t pitch = ((rb + pad - 1u) / pad) * pad + pad;

            std::vector<uint8_t>  hflat = make_valid_gguf_bytes(ty, (int) n_rows, (int) n_in, 7300u + ti * 17u);
            std::vector<uint8_t>  hscat((size_t) (n_rows * pitch), 0xa5u);
            std::vector<uint64_t> hoffs(n_rows);
            for (uint32_t r = 0; r < n_rows; ++r) {
                // Reverse row order in scattered buffer to exercise explicit row_offs indirection!
                const uint64_t off = (uint64_t) (n_rows - 1u - r) * pitch;
                hoffs[r]           = off;
                std::memcpy(hscat.data() + off, hflat.data() + (size_t) r * rb, (size_t) rb);
            }

            std::vector<float> dec_ref((size_t) n_rows * n_in), gemv_ref((size_t) T * n_rows, 0.0f);
            for (uint32_t r = 0; r < n_rows; ++r) {
                q4::dequantize_row(ty, hflat.data() + (size_t) r * rb, dec_ref.data() + (size_t) r * n_in, (int) n_in);
            }
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t r = 0; r < n_rows; ++r) {
                    double acc = 0.0;
                    for (uint32_t i = 0; i < n_in; ++i) {
                        acc += (double) dec_ref[(size_t) r * n_in + i] * (double) hx[(size_t) t * n_in + i];
                    }
                    gemv_ref[(size_t) t * n_rows + r] = (float) acc;
                }
            }

            dev_arr<uint8_t>  dbase(ops, 0, hscat);
            dev_arr<uint64_t> doffs(ops, 0, hoffs);
            dev_arr<float>    ddec(ops, 0, dec_ref.size()), dgemv(ops, 0, gemv_ref.size());

            q4a_gguf_inplace op{};
            op.type = ty; op.n_in = n_in; op.n_rows = n_rows; op.base = dbase.p; op.row_offs = doffs.p;
            op.y = ddec.p; op.ldy = n_in;
            q4g_gguf_inplace_decode(nullptr, op);

            op.T = T; op.x = dx.p; op.ldx = n_in; op.y = dgemv.p; op.ldy = n_rows;
            q4g_gguf_inplace_gemv(nullptr, op);
            ops.sync(l);

            const auto dec_got  = ddec.download();
            const auto gemv_got = dgemv.download();
            const auto ped      = compare_vec(dec_got.data(), dec_ref.data(), dec_ref.size());
            const auto peg      = compare_vec(gemv_got.data(), gemv_ref.data(), gemv_ref.size());
            if (!ped.bit_eq || ped.non_fin != 0) all_dec_exact = false;
            worst_gemv = std::max(worst_gemv, peg.max_abs);
            worst_l2   = std::max(worst_l2, peg.l2_rel);
            CHECK(ped.bit_eq && ped.non_fin == 0, "gguf_inplace decode 0-ULP bit-exact");
            CHECK(peg.non_fin == 0 && peg.max_abs < 2e-4 && peg.l2_rel < 2e-5, "gguf_inplace gemv parity");
        }
        std::printf("  [w7 gguf_inplace all 26 Q4_WTYPES] all_dec_bit_eq=%d | worst_gemv=%.3e worst_l2=%.3e\n",
                    (int) all_dec_exact, worst_gemv, worst_l2);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 9. Multi-Layer W5, W6 & W7 End-to-End Forward Steps (GPU vs CPU Reference)

void test_multilayer_w5_w6_w7_forward(q4_dev_ops & ops) {
    q4_launch l{};
    l.dev = 0;

    // 9a. 4-layer W5 forward: Gemma RMSNorm + partial RoPE -> Hadamard FP4 KV pack/unpack -> MSA -> SwiGLU-OAI -> EXL3/MXFP8 FFN
    {
        const uint32_t L = 4, T = 8, E = 256, H = 4, D = 64, BS = 4, K = 2, ID = 32;
        rng_t          rng(9501u);
        std::vector<float> hx((size_t) T * E);
        rng.fill(hx, -0.7f, 0.7f);
        std::vector<int32_t> hpos((size_t) T * 4u, 0);
        for (uint32_t t = 0; t < T; ++t) hpos[t * 4u] = (int32_t) t;

        std::vector<float> cpu_x = hx;
        dev_arr<float>     gpu_x(ops, 0, hx), d_tmp(ops, 0, hx.size()), d_kv_k(ops, 0, hx.size()),
            d_kv_v(ops, 0, hx.size()), d_msa(ops, 0, hx.size()), d_act(ops, 0, hx.size()), d_ffn(ops, 0, hx.size());
        dev_arr<int32_t> dpos(ops, 0, hpos);
        const size_t     kv_rb = maya_kv_row_bytes(MAYA_KV_FP4_HADAMARD, E);
        dev_arr<uint8_t> d_rk(ops, 0, (size_t) T * kv_rb), d_rv(ops, 0, (size_t) T * kv_rb);
        std::vector<uint64_t> hkvpos(T);
        for (uint32_t t = 0; t < T; ++t) hkvpos[t] = t;
        dev_arr<uint64_t> dkvpos(ops, 0, hkvpos);

        for (uint32_t il = 0; il < L; ++il) {
            std::vector<float> hnw(E), hqi((size_t) T * ID), hki((size_t) T * ID), hb((size_t) T * E);
            rng.fill(hnw, -0.2f, 0.2f); rng.fill(hqi, -0.6f, 0.6f); rng.fill(hki, -0.6f, 0.6f); rng.fill(hb, -0.8f, 0.8f);
            const uint32_t       fam = (il & 1u) ? (uint32_t) maya::quantreg::mxfp8 : (uint32_t) maya::quantreg::exl3;
            const size_t         wrb = maya::quantreg::row_bytes(fam, E);
            std::vector<float>   hwf((size_t) E * E);
            std::vector<uint8_t> hwpack((size_t) E * wrb);
            rng.fill(hwf, -0.2f, 0.2f);
            for (uint32_t o = 0; o < E; ++o) {
                maya::quantreg::pack_row_ref(fam, hwf.data() + (size_t) o * E, E, hwpack.data() + (size_t) o * wrb);
            }

            // CPU layer
            std::vector<float> c_xn(cpu_x.size()), c_kvk(cpu_x.size()), c_kvv(cpu_x.size()), c_msa(cpu_x.size()),
                c_act(cpu_x.size()), c_ffn(cpu_x.size());
            maya_norm_rope_desc nd{};
            nd.struct_size = sizeof(nd); nd.layer = il; nd.rows = T; nd.cols = E;
            nd.norm_kind = MAYA_NORM_GEMMA_RMS; nd.rope_kind = MAYA_ROPE_PARTIAL; nd.partial_rotary_dim = 64;
            nd.eps = 1e-6f; nd.rope_theta = 5000000.0f; nd.rope_freq_scale = 1.0f;
            nd.x = cpu_x.data(); nd.weight = hnw.data(); nd.positions = hpos.data(); nd.out = c_xn.data();
            CHECK(maya_core_ref_norm_rope(&nd) == 0, "w5 ml cpu norm_rope");

            std::vector<uint8_t> enc_tmp(kv_rb);
            for (uint32_t t = 0; t < T; ++t) {
                maya_kv_encode_ref(MAYA_KV_FP4_HADAMARD, E, c_xn.data() + (size_t) t * E, enc_tmp.data(), 10u + il);
                maya_kv_decode_ref(MAYA_KV_FP4_HADAMARD, E, enc_tmp.data(), c_kvk.data() + (size_t) t * E, 10u + il);
                maya_kv_decode_ref(MAYA_KV_FP4_HADAMARD, E, enc_tmp.data(), c_kvv.data() + (size_t) t * E, 10u + il);
            }
            maya_msa_desc md{};
            md.struct_size = sizeof(md); md.layer = il; md.tokens = T; md.n_head = H; md.head_dim = D;
            md.block_size = BS; md.top_k = K; md.causal = 1; md.indexer_dim = ID;
            md.q = c_xn.data(); md.k = c_kvk.data(); md.v = c_kvv.data();
            md.q_idx = hqi.data(); md.k_idx = hki.data(); md.out = c_msa.data();
            CHECK(maya_core_ref_msa(&md) == 0, "w5 ml cpu msa");

            maya_epilogue_desc ed{};
            ed.struct_size = sizeof(ed); ed.layer = il; ed.rows = T; ed.cols = E; ed.variant = MAYA_EPI_SWIGLU_OAI;
            ed.alpha = 1.702f; ed.beta = 1.0f; ed.clamp_lo = -7.0f; ed.clamp_hi = 7.0f;
            ed.a = c_msa.data(); ed.b = hb.data(); ed.out = c_act.data();
            CHECK(maya_core_ref_epilogue(&ed) == 0, "w5 ml cpu swiglu_oai");

            for (uint32_t t = 0; t < T; ++t) {
                maya::quantreg::gemv_ref(fam, hwpack.data(), c_act.data() + (size_t) t * E, E, E,
                                         c_ffn.data() + (size_t) t * E);
            }
            cpu_x.swap(c_ffn);

            // GPU layer
            dev_arr<float>   dnw(ops, 0, hnw), dqi(ops, 0, hqi), dki(ops, 0, hki), db(ops, 0, hb);
            dev_arr<uint8_t> dwp(ops, 0, hwpack);
            nd.x = gpu_x.p; nd.weight = dnw.p; nd.positions = dpos.p; nd.out = d_tmp.p;
            ops.norm_rope_ext(l, nd);
            sync_all(ops, l);
            q4a_kv_hadamard_fp4 kp{T, E, T, 10u + il, dkvpos.p, d_tmp.p, d_tmp.p, d_kv_k.p, d_kv_v.p, d_rk.p, d_rv.p,
                                   nullptr, nullptr, nullptr};
            q4g_kv_hadamard_fp4_pack(nullptr, kp);
            q4g_kv_hadamard_fp4_unpack(nullptr, kp);
            sync_all(ops, l);
            md.q = d_tmp.p; md.k = d_kv_k.p; md.v = d_kv_v.p; md.q_idx = dqi.p; md.k_idx = dki.p; md.out = d_msa.p;
            ops.msa_ext(l, md);
            ed.a = d_msa.p; ed.b = db.p; ed.out = d_act.p;
            ops.epilogue_ext(l, ed);
            sync_all(ops, l);
            if (fam == maya::quantreg::exl3) {
                q4a_exl3_op eo{dwp.p, d_act.p, d_ffn.p, E, E, T, E, E, q4_exl3_mode_registry, 0u, 1.0f};
                q4g_exl3_gemv(nullptr, eo);
            } else {
                q4a_mxfp8_op mo{dwp.p, d_act.p, d_ffn.p, E, E, T, E, E, 1.0f};
                q4g_mxfp8_gemv(nullptr, mo);
            }
            sync_all(ops, l);
            ops.copy(l, gpu_x.p, d_ffn.p, (size_t) T * E * sizeof(float));
            sync_all(ops, l);
        }

        const auto gpu_out = gpu_x.download();
        const auto pe      = compare_vec(gpu_out.data(), cpu_x.data(), cpu_x.size());
        CHECK(pe.non_fin == 0 && pe.max_abs < 5e-4 && pe.l2_rel < 2e-4, "multilayer w5 4-layer forward parity");
        std::printf("  [multilayer w5 (4 layers)] max_abs=%.3e l2_rel=%.3e\n", pe.max_abs, pe.l2_rel);
    }

    // 9b. 4-layer W6 forward: compressed MLA FP4/FP8 + DSA + MXFP4 FFN + kv_only skip on layer 3 (bit-exact vs full)
    {
        const uint32_t L = 4, T = 6, E = 128, H = 4, R = 32, DR = 16, IH = 4, ID = 16, TK = 4;
        rng_t          rng(9601u);
        std::vector<float> hx((size_t) T * E);
        rng.fill(hx, -0.6f, 0.6f);

        auto run_w6_gpu = [&](bool kv_only_skip) -> std::vector<float> {
            rng_t          lrng(9610u);
            dev_arr<float> dx(ops, 0, hx), dlat_out(ops, 0, (size_t) T * H * R), df_sl(ops, 0, (size_t) T * E),
                df_out(ops, 0, (size_t) T * E);
            for (uint32_t il = 0; il < L; ++il) {
                const maya_kv_format fmt = (il & 1u) ? MAYA_KV_MLA_FP8 : MAYA_KV_MLA_FP4;
                const size_t         rb  = maya_kv_row_bytes(fmt, R);
                std::vector<float>   hlat((size_t) T * R), hkr((size_t) T * DR), hqr((size_t) T * H * DR),
                    hqi((size_t) T * IH * ID), hki((size_t) T * ID);
                lrng.fill(hlat, -0.5f, 0.5f); lrng.fill(hkr, -0.5f, 0.5f); lrng.fill(hqr, -0.5f, 0.5f);
                lrng.fill(hqi, -0.5f, 0.5f); lrng.fill(hki, -0.5f, 0.5f);
                std::vector<uint8_t> hmxfp4 = make_valid_gguf_bytes(q4::T_MXFP4, (int) E, (int) E, 9650u + il);

                dev_arr<float>   dlat(ops, 0, hlat), dkr(ops, 0, hkr), dqr(ops, 0, hqr), dqi(ops, 0, hqi), dki(ops, 0, hki);
                dev_arr<uint8_t> denc(ops, 0, (size_t) T * rb), dmxfp4(ops, 0, hmxfp4);
                dev_arr<int32_t> ddsa(ops, 0, (size_t) T * TK);

                q4a_mla_kv_codec kc{T, R, (uint32_t) fmt, 0u, nullptr, dlat.p, nullptr, denc.p, nullptr};
                q4g_mla_kv_quant(nullptr, kc);
                q4a_dsa_indexer da{T, T, IH, ID, TK, 1u, 0u, 0.0f, 1e-6f, dqi.p, dki.p, nullptr, nullptr, nullptr,
                                   ddsa.p, nullptr};
                q4g_dsa_indexer(nullptr, da);
                q4a_mla_compressed_attn ma{};
                ma.tokens = T; ma.kv_tokens = T; ma.n_head = H;
                ma.qk_nope_dim = R; ma.qk_rope_dim = DR; ma.v_head_dim = R; ma.kv_lora_rank = R;
                ma.kv_format = (uint32_t) fmt; ma.causal = 1u; ma.cand_top_k = TK;
                ma.q_nope = dx.p; ma.q_rope = dqr.p; ma.kv_latent_enc = denc.p; ma.k_rope = dkr.p;
                ma.cand_idx = ddsa.p; ma.out = dlat_out.p;
                q4g_mla_compressed_attn(nullptr, ma);

                const bool     skip_now = kv_only_skip && (il == L - 1u);
                const uint32_t act_t    = skip_now ? 1u : T;
                q4a_kv_only_slice ks{T, E, skip_now ? 1u : 0u, dlat_out.p, df_sl.p};
                q4g_kv_only_tail_slice(nullptr, ks);

                q4a_mxfp4_op mo{};
                mo.w.type = q4::T_MXFP4; mo.w.n_in = (int32_t) E; mo.w.n_out = (int32_t) E;
                mo.w.row_bytes = (int64_t) (E / 32u) * 17; mo.w.data = dmxfp4.p;
                mo.T = (int32_t) act_t; mo.x = df_sl.p; mo.ldx = E; mo.y = df_out.p; mo.ldy = E;
                q4g_mxfp4_gemv(nullptr, mo);
                sync_all(ops, l);

                ops.copy(l, dx.p, df_out.p, (size_t) act_t * E * sizeof(float));
                sync_all(ops, l);
            }
            const auto full = dx.download();
            if (kv_only_skip) {
                return std::vector<float>(full.begin(), full.begin() + (ptrdiff_t) E);
            }
            return std::vector<float>(full.begin() + (ptrdiff_t) ((size_t) (T - 1u) * E),
                                      full.begin() + (ptrdiff_t) ((size_t) T * E));
        };

        const auto last_skip = run_w6_gpu(true);
        const auto last_full = run_w6_gpu(false);
        const bool bit_same  = std::memcmp(last_skip.data(), last_full.data(), (size_t) E * sizeof(float)) == 0;
        CHECK(bit_same, "multilayer w6 4-layer kv_only skip bit-identical vs full prefill");
        std::printf("  [multilayer w6 (4 layers)] kv_only skip vs full last-token bit_identical=%d\n", (int) bit_same);
    }

    // 9c. 4-layer W7 forward: 3:1 KDA + MLA + 4-stream HC -> GGUF-in-place Q4_K FFN -> DFlash2 conv_proj + selector
    {
        const uint32_t L = 4, T = 4, E = 64, S = 4, H = 4, HD = 16, R = 16, DR = 8;
        rng_t          rng(9701u);
        std::vector<float> hres((size_t) T * S * E);
        rng.fill(hres, -0.5f, 0.5f);

        std::vector<float> cpu_res = hres;
        dev_arr<float>     gpu_res(ops, 0, hres), d_mid(ops, 0, hres.size()), d_mix(ops, 0, (size_t) T * E),
            d_norm(ops, 0, (size_t) T * E), d_attn(ops, 0, (size_t) T * E), d_ffn(ops, 0, (size_t) T * E);

        for (uint32_t il = 0; il < L; ++il) {
            const bool is_kda = (il != 3u);
            std::vector<float> hnw(E), hdec((size_t) T * H), hbet((size_t) T * H), hqr((size_t) T * H * DR),
                hlat((size_t) T * R), hkr((size_t) T * DR);
            rng.fill(hnw, 0.8f, 1.2f); rng.fill(hdec, -0.5f, -0.1f); rng.fill(hbet, 0.2f, 0.8f);
            rng.fill(hqr, -0.4f, 0.4f); rng.fill(hlat, -0.4f, 0.4f); rng.fill(hkr, -0.4f, 0.4f);
            const uint32_t       qtype64 = (il & 1u) ? q4::T_MXFP4 : q4::T_Q8_0;
            int                  qk = 0, bb = 0;
            q4d_block_of(qtype64, qk, bb);
            const uint64_t       rb64    = (uint64_t) (E / (uint32_t) qk) * (uint64_t) bb;
            std::vector<uint8_t> hqffn64 = make_valid_gguf_bytes(qtype64, (int) E, (int) E, 9760u + il);

            // CPU step
            std::vector<float> c_mid(cpu_res.size()), c_mix((size_t) T * E), c_norm((size_t) T * E),
                c_attn((size_t) T * E), c_ffn((size_t) T * E), c_out(cpu_res.size());
            maya_hc_stream_desc hm{sizeof(maya_hc_stream_desc), il, T, E, S, MAYA_HC_STREAM_MIX, 0, cpu_res.data(),
                                   nullptr, nullptr, c_mid.data(), c_mix.data()};
            CHECK(maya_core_ref_hc_stream(&hm) == 0, "w7 ml cpu hc mix");
            maya_norm_rope_desc nd{};
            nd.struct_size = sizeof(nd); nd.layer = il; nd.rows = T; nd.cols = E; nd.norm_kind = MAYA_NORM_RMS;
            nd.eps = 1e-5f; nd.x = c_mix.data(); nd.weight = hnw.data(); nd.out = c_norm.data();
            CHECK(maya_core_ref_norm_rope(&nd) == 0, "w7 ml cpu norm");
            const size_t       kda_stn = (size_t) H * HD * HD;
            std::vector<float> c_st(kda_stn, 0.0f);
            if (is_kda) {
                maya_kda_desc kd{sizeof(maya_kda_desc), il, T, E, H, HD, 1u, 1u, 1.0f, 1e-5f, c_norm.data(),
                                 c_norm.data(), c_norm.data(), hdec.data(), hbet.data(), nullptr, c_attn.data(),
                                 c_st.data(), 1u};
                CHECK(maya_core_ref_kda(&kd) == 0, "w7 ml cpu kda");
            } else {
                maya_mla_desc md{sizeof(maya_mla_desc), il, T, H, R, DR, R, R, 1u, 0u, 0.0f, 0.0f, c_norm.data(),
                                 hqr.data(), hlat.data(), hkr.data(), nullptr, nullptr, c_attn.data()};
                CHECK(maya_core_ref_mla(&md) == 0, "w7 ml cpu mla");
            }
            // GGUF-in-place FFN reference (scaled by 1/32 to keep residual O(1) across 4 layers)
            std::vector<float> row_f(E);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t o = 0; o < E; ++o) {
                    q4::dequantize_row(qtype64, hqffn64.data() + (size_t) o * rb64, row_f.data(), (int) E);
                    double acc = 0.0;
                    for (uint32_t i = 0; i < E; ++i) acc += (double) row_f[i] * (double) c_attn[(size_t) t * E + i];
                    c_ffn[(size_t) t * E + o] = (float) (acc * 0.03125);
                }
            }
            maya_hc_stream_desc hc{sizeof(maya_hc_stream_desc), il, T, E, S, MAYA_HC_STREAM_COMBINE, il % S,
                                   c_mid.data(), c_ffn.data(), nullptr, c_out.data(), nullptr};
            CHECK(maya_core_ref_hc_stream(&hc) == 0, "w7 ml cpu hc comb");
            cpu_res.swap(c_out);

            // GPU step via q4g_layer_mix_step + q4g_gguf_inplace_gemv + scale epilogue + ops.hc_stream_ext
            dev_arr<float>   dnw(ops, 0, hnw), ddec(ops, 0, hdec), dbet(ops, 0, hbet), dqr(ops, 0, hqr),
                dlat(ops, 0, hlat), dkr(ops, 0, hkr), dst(ops, 0, kda_stn);
            dev_arr<uint8_t> dffnw(ops, 0, hqffn64);
            dst.zero();

            q4a_layer_mix_step lm{};
            lm.kind         = is_kda ? q4_layer_mix_kda : q4_layer_mix_mla;
            lm.has_hc_mix   = 1u;
            lm.has_pre_norm = 1u;
            lm.hc_mix       = {sizeof(maya_hc_stream_desc), il, T, E, S, MAYA_HC_STREAM_MIX, 0, gpu_res.p, nullptr,
                               nullptr, d_mid.p, d_mix.p};
            lm.pre_norm     = nd;
            lm.pre_norm.x   = d_mix.p; lm.pre_norm.weight = dnw.p; lm.pre_norm.out = d_norm.p;
            if (is_kda) {
                lm.kda = {sizeof(maya_kda_desc), il, T, E, H, HD, 1u, 1u, 1.0f, 1e-5f, d_norm.p, d_norm.p, d_norm.p,
                          ddec.p, dbet.p, nullptr, d_attn.p, dst.p, 1u};
            } else {
                lm.mla = {sizeof(maya_mla_desc), il, T, H, R, DR, R, R, 1u, 0u, 0.0f, 0.0f, d_norm.p, dqr.p, dlat.p,
                          dkr.p, nullptr, nullptr, d_attn.p};
            }
            q4g_layer_mix_step(nullptr, lm);

            q4a_gguf_inplace go{qtype64, E, E, T, E, E, dffnw.p, nullptr, rb64, d_attn.p, d_ffn.p};
            q4g_gguf_inplace_gemv(nullptr, go);
            sync_all(ops, l);

            maya_epilogue_desc sc_ed{};
            sc_ed.struct_size = sizeof(sc_ed); sc_ed.layer = il; sc_ed.rows = T; sc_ed.cols = E;
            sc_ed.variant = MAYA_EPI_SCALE; sc_ed.scale = 0.03125f;
            sc_ed.a = d_ffn.p; sc_ed.out = d_ffn.p;
            ops.epilogue_ext(l, sc_ed);

            maya_hc_stream_desc ghc{sizeof(maya_hc_stream_desc), il, T, E, S, MAYA_HC_STREAM_COMBINE, il % S, d_mid.p,
                                    d_ffn.p, nullptr, gpu_res.p, nullptr};
            ops.hc_stream_ext(l, ghc);
            sync_all(ops, l);
        }

        const auto gpu_out = gpu_res.download();
        const auto pe      = compare_vec(gpu_out.data(), cpu_res.data(), cpu_res.size());
        CHECK(pe.non_fin == 0 && pe.max_abs < 2e-4 && pe.l2_rel < 2e-4, "multilayer w7 4-layer 3:1 KDA+MLA+GGUF parity");
        std::printf("  [multilayer w7 (4 layers 3:1 KDA+MLA+HC+GGUF)] max_abs=%.3e l2_rel=%.3e\n", pe.max_abs,
                    pe.l2_rel);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 10. GLM-5.3-Flash IQ2_XXS MoE Gate+Up+Clamp Alignment & Parity Regression (sm_70 / HIP 2-byte aligned loads)

void test_glm53_moe_gu_clamp_iq2xxs_alignment(q4_dev_ops & ops) {
    q4_launch l{};
    l.dev = 0;

    auto cpu_silu = [](double v) -> double { return v / (1.0 + std::exp(-v)); };

    // Exercise both odd super-block count (3 x 66B = 198B, row_bytes % 4 == 2 -> alternating even/odd row offsets)
    // and even super-block count (4 x 66B = 264B, row_bytes % 4 == 0 -> even super-blocks have g_off % 4 == 2),
    // across both separate (w_g, w_u) and fused gate_up layouts with non-32-multiple n_out.
    struct case_cfg {
        const char * name;
        int32_t      n_in;
        int32_t      n_out;
        int32_t      n_expert;
        int32_t      top_k;
        int32_t      T;
        bool         fused;
        float        clamp_limit;
        uint64_t     seed;
    };
    const case_cfg cases[] = {
        {"sep_3sb_odd_rb", 768, 65, 4, 2, 2, false, 7.5f, 10101u},
        {"fused_4sb_even_rb", 1024, 67, 3, 2, 2, true, 6.0f, 10202u},
    };

    for (const auto & tc : cases) {
        int qk = 0, bb = 0;
        CHECK(q4d_block_of(q4::T_IQ2_XXS, qk, bb) && qk == 256 && bb == 66, "iq2_xxs block geometry 256/66");
        const uint64_t rb            = (uint64_t) (tc.n_in / qk) * (uint64_t) bb;
        const int32_t  g_rows        = tc.fused ? (2 * tc.n_out) : tc.n_out;
        const uint64_t expert_stride = (uint64_t) g_rows * rb;

        // Verify g_off % 4 == 2 actually occurs for super-block 0 on even rows (and odd rows when rb % 4 == 2).
        const uint64_t sb0_g_off = 0u * 66u + 2u;
        CHECK((sb0_g_off & 3u) == 2u, "iq2_xxs sb0 g_off is 2 mod 4");

        rng_t              rng(tc.seed);
        std::vector<float> hx((size_t) tc.T * (size_t) tc.n_in);
        rng.fill(hx, -1.5f, 1.5f);
        std::vector<int32_t> hsel((size_t) tc.T * (size_t) tc.top_k);
        for (int32_t t = 0; t < tc.T; ++t) {
            for (int32_t j = 0; j < tc.top_k; ++j) {
                hsel[(size_t) t * (size_t) tc.top_k + (size_t) j] = (t + j) % tc.n_expert;
            }
        }

        std::vector<uint8_t> hwg = make_valid_gguf_bytes(q4::T_IQ2_XXS, tc.n_expert * g_rows, tc.n_in, tc.seed + 1u);
        std::vector<uint8_t> hwu;
        if (!tc.fused) {
            hwu = make_valid_gguf_bytes(q4::T_IQ2_XXS, tc.n_expert * tc.n_out, tc.n_in, tc.seed + 2u);
        }

        // Exact FP64 CPU reference from canonical IQ2_XXS dequantization.
        const size_t       out_n = (size_t) tc.T * (size_t) tc.top_k * (size_t) tc.n_out;
        std::vector<float> ref(out_n, 0.0f);
        std::vector<float> row_g((size_t) tc.n_in), row_u((size_t) tc.n_in);
        for (int32_t t = 0; t < tc.T; ++t) {
            const float * xt = hx.data() + (size_t) t * (size_t) tc.n_in;
            for (int32_t j = 0; j < tc.top_k; ++j) {
                const int32_t   e  = hsel[(size_t) t * (size_t) tc.top_k + (size_t) j];
                const uint8_t * bg = hwg.data() + (size_t) e * (size_t) expert_stride;
                const uint8_t * bu = tc.fused ? bg : (hwu.data() + (size_t) e * (size_t) expert_stride);
                for (int32_t r = 0; r < tc.n_out; ++r) {
                    const uint8_t * rg = bg + (size_t) r * (size_t) rb;
                    const uint8_t * ru = bu + (size_t) (tc.fused ? (r + tc.n_out) : r) * (size_t) rb;
                    q4::dequantize_row(q4::T_IQ2_XXS, rg, row_g.data(), tc.n_in);
                    q4::dequantize_row(q4::T_IQ2_XXS, ru, row_u.data(), tc.n_in);
                    double gv = 0.0, uv = 0.0;
                    for (int32_t i = 0; i < tc.n_in; ++i) {
                        gv += (double) row_g[i] * (double) xt[i];
                        uv += (double) row_u[i] * (double) xt[i];
                    }
                    if (tc.clamp_limit > 0.0f) {
                        if (gv > (double) tc.clamp_limit) gv = (double) tc.clamp_limit;
                        if (uv > (double) tc.clamp_limit) uv = (double) tc.clamp_limit;
                        if (uv < -(double) tc.clamp_limit) uv = -(double) tc.clamp_limit;
                    }
                    ref[((size_t) t * (size_t) tc.top_k + (size_t) j) * (size_t) tc.n_out + (size_t) r] =
                        (float) (cpu_silu(gv) * uv);
                }
            }
        }

        dev_arr<float>   dx(ops, 0, hx), dout_fast(ops, 0, out_n), dout_rep(ops, 0, out_n);
        dev_arr<int32_t> dsel(ops, 0, hsel);
        dev_arr<uint8_t> dwg(ops, 0, hwg);
        dev_arr<uint8_t> dwu(ops, 0, tc.fused ? std::vector<uint8_t>{} : hwu);

        q4a_glm53 a{};
        a.op               = q4_glm53_moe_gu_clamp;
        a.T                = tc.T;
        a.n_expert         = tc.n_expert;
        a.top_k            = tc.top_k;
        a.clamp_limit      = tc.clamp_limit;
        a.x                = dx.p;
        a.sel_idx          = dsel.p;
        a.w_g.type         = q4::T_IQ2_XXS;
        a.w_g.n_in         = tc.n_in;
        a.w_g.n_out        = g_rows;
        a.w_g.row_bytes    = rb;
        a.w_g.expert_stride = expert_stride;
        a.w_g.scale        = 1.0f;
        a.w_g.data         = dwg.p;
        if (!tc.fused) {
            a.w_u          = a.w_g;
            a.w_u.data     = dwu.p;
        }

        // Fast path (mode=1): dispatches q4k_glm53_moe_gu_clamp_iq2xxs_entry<256> (sm_70/HIP q4f_gld64_u16 path).
        a.mode = 1;
        a.out  = dout_fast.p;
        ops.glm53_ext(l, a);
        sync_all(ops, l);

        // Repeatable path (mode=0): canonical FP32 reference on GPU.
        a.mode = 0;
        a.out  = dout_rep.p;
        ops.glm53_ext(l, a);
        sync_all(ops, l);

        const auto got_fast = dout_fast.download();
        const auto got_rep  = dout_rep.download();
        const auto pe_fast  = compare_vec(got_fast.data(), ref.data(), out_n);
        const auto pe_rep   = compare_vec(got_rep.data(), ref.data(), out_n);
        CHECK(pe_rep.non_fin == 0 && pe_rep.l2_rel < 1e-4, "glm53 moe_gu_clamp iq2xxs repeatable parity");
        CHECK(pe_fast.non_fin == 0 && pe_fast.l2_rel < 2.5e-2, "glm53 moe_gu_clamp iq2xxs fast sm70/u16 parity");
        std::printf("  [glm53 iq2xxs %s] fast: max_abs=%.3e l2_rel=%.3e | rep: max_abs=%.3e l2_rel=%.3e\n", tc.name,
                    pe_fast.max_abs, pe_fast.l2_rel, pe_rep.max_abs, pe_rep.l2_rel);
    }
}

}  // namespace

int main() {
    try {
        const auto devs = q4::probe_gpu_devices();
        if (devs.empty()) {
            std::fprintf(stderr, "q4_test_w5_w6_w7_gpu: no GPU device available (skip)\n");
            return 77;
        }
        q4::gpu_backend_options opt{};
        opt.devices = {0};
        auto ops    = q4::open_backend(maya_gpu_ops_v1(), opt);
        const auto di = ops->info(0);
        std::printf("q4_test_w5_w6_w7_gpu: device 0 = %s (%s, %s, warp=%d, cu=%d)\n", di.name.c_str(),
                    di.backend.c_str(), di.arch.c_str(), di.warp, di.n_cu);

        test_backend_abi_and_refusals(*ops);
        test_w5_norm_rope_and_swiglu_oai(*ops);
        test_w5_msa_and_4head_indexer(*ops);
        test_w5_hadamard_fp4_kv(*ops);
        test_w5_exl3_and_mxfp8(*ops);
        test_w6_compressed_mla_and_dsa(*ops);
        test_w6_mxfp4_batch_verify_and_kv_only(*ops);
        test_w7_layermix_dflash2_gguf_inplace(*ops);
        test_multilayer_w5_w6_w7_forward(*ops);
        test_glm53_moe_gu_clamp_iq2xxs_alignment(*ops);

        std::printf("q4_test_w5_w6_w7_gpu: %d passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "q4_test_w5_w6_w7_gpu EXCEPTION: %s\n", e.what());
        return 1;
    }
}
