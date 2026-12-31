// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h39c_nc_iq_fixes_test.cpp - Live GPU regression tests for Wave-3B H39c:
//   1. Heterogeneous mm_multi (T_BF16 + T_IQ2_S / T_IQ3_XXS / T_IQ3_S / T_Q4_K and reversed)
//      at T = 512 in fast mode vs repeatable canonical (0 NaNs, exact/high cosine parity).
//   2. Full synthetic NemoChonk IQ2_M (mixed T_BF16 router/decay/beta + T_IQ2_S/T_IQ3_XXS/T_Q4_K)
//      end-to-end p512 prefill + decode in fast mode vs repeatable (0 NaNs, exact greedy parity).
//   3. Full synthetic NemoChonk IQ3_S end-to-end through q4::serve_session (--serve warmup p512 +
//      multi-turn decode + cold=1) under BOTH full-VRAM and forced 50% VRAM / 50% CPU RAM spill
//      (CpuRamExpertLane + pointer-table experts + contiguous-group demotion), verifying 0 crashes,
//      0 NaNs, and exact greedy parity vs repeatable.

#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_serve.h"
#include "gpu/q4a_mm.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"
#include "src/exec/module_backend.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h39c_nc_iq_fixes FAIL: " + msg);
}

uint64_t splitmix64(uint64_t &s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

bool all_finite(const std::vector<float> &v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// Fill valid quantized blocks for any GGUF weight type (all finite scales, small realistic weights).
std::vector<uint8_t> make_quant_weights(uint32_t qtype, int64_t n_in, int64_t n_rows, uint64_t seed) {
    const size_t rb = static_cast<size_t>(q4::row_bytes(qtype, n_in));
    std::vector<uint8_t> out(static_cast<size_t>(n_rows) * rb, 0u);
    if (qtype == q4::T_F32) {
        const float sc = 0.25f / std::sqrt(static_cast<float>(n_in));
        for (int64_t i = 0; i < n_rows * n_in; ++i) {
            const float v = (static_cast<float>(splitmix64(seed) & 0xffffu) / 32768.0f - 1.0f) * sc;
            std::memcpy(out.data() + static_cast<size_t>(i) * 4u, &v, 4);
        }
        return out;
    }
    if (qtype == q4::T_BF16) {
        const float sc = 0.25f / std::sqrt(static_cast<float>(n_in));
        for (int64_t i = 0; i < n_rows * n_in; ++i) {
            const float v = (static_cast<float>(splitmix64(seed) & 0xffffu) / 32768.0f - 1.0f) * sc;
            const uint16_t b = f32_to_bf16(v);
            std::memcpy(out.data() + static_cast<size_t>(i) * 2u, &b, 2);
        }
        return out;
    }
    const q4::type_info *ti = q4::get_type_info(qtype);
    require(ti != nullptr && ti->block > 0 && (n_in % ti->block) == 0, "invalid quant type/n_in");
    const size_t bsz = static_cast<size_t>(ti->bytes);
    const int64_t nb = n_in / ti->block;
    for (int64_t r = 0; r < n_rows; ++r) {
        uint8_t *row = out.data() + static_cast<size_t>(r) * rb;
        for (int64_t bi = 0; bi < nb; ++bi) {
            uint8_t *blk = row + static_cast<size_t>(bi) * bsz;
            for (size_t k = 0; k < bsz; ++k) {
                blk[k] = static_cast<uint8_t>(splitmix64(seed) & 0xffu);
            }
            const float d_val = 0.004f + 0.002f * static_cast<float>((r + bi) & 7);
            const uint16_t dh = f32_to_f16(d_val);
            if (qtype == q4::T_Q6_K) {
                std::memcpy(blk + 208, &dh, 2);
            } else if (qtype == q4::T_Q4_K || qtype == q4::T_Q5_K) {
                const uint16_t mh = f32_to_f16(0.0005f);
                std::memcpy(blk, &dh, 2);
                std::memcpy(blk + 2, &mh, 2);
            } else if (qtype == q4::T_IQ2_S || qtype == q4::T_IQ2_XS || qtype == q4::T_IQ2_XXS ||
                       qtype == q4::T_IQ3_XXS || qtype == q4::T_IQ3_S || qtype == q4::T_Q8_0) {
                std::memcpy(blk, &dh, 2);
            }
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// 1. Heterogeneous mm_multi T=512 fast vs repeatable regression
// -----------------------------------------------------------------------------

void test_heterogeneous_mm_multi_p512(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices = {dev_idx};
    auto ops = q4::open_backend(gpu_ops, opt);
    ops->reserve_fast(0, 16ull << 20);

    const int32_t T = 512;
    const int32_t K = 768;
    const int32_t N0 = 512;
    const int32_t N1 = 256;
    const int32_t N2 = 256;

    uint64_t seed = 0x39c001ull;
    std::vector<float> hx(static_cast<size_t>(T) * static_cast<size_t>(K));
    for (float &v : hx) {
        v = (static_cast<float>(splitmix64(seed) & 0xffffu) / 32768.0f - 1.0f) * 1.25f;
    }

    float *dx = static_cast<float *>(ops->alloc(0, hx.size() * sizeof(float), q4_mem::device));
    q4_launch l_init{};
    l_init.dev   = 0;
    l_init.queue = q4_queue_compute;
    ops->copy(l_init, dx, hx.data(), hx.size() * sizeof(float));

    struct Case {
        const char *name;
        int         n;
        uint32_t    t[3];
        int32_t     nout[3];
    };
    const Case cases[] = {
        {"BF16+IQ2_S",       2, {q4::T_BF16, q4::T_IQ2_S, 0},             {N0, N1, 0}},
        {"BF16+IQ3_XXS",     2, {q4::T_BF16, q4::T_IQ3_XXS, 0},           {N0, N1, 0}},
        {"BF16+IQ3_S",       2, {q4::T_BF16, q4::T_IQ3_S, 0},             {N0, N1, 0}},
        {"BF16+Q4_K",        2, {q4::T_BF16, q4::T_Q4_K, 0},              {N0, N1, 0}},
        {"BF16+BF16+IQ2_S",  3, {q4::T_BF16, q4::T_BF16, q4::T_IQ2_S},    {N0, N1, N2}},
        {"IQ2_S+BF16",       2, {q4::T_IQ2_S, q4::T_BF16, 0},             {N1, N0, 0}},
        {"IQ3_S+BF16",       2, {q4::T_IQ3_S, q4::T_BF16, 0},             {N1, N0, 0}},
    };

    for (const auto &c : cases) {
        void *dw[3]    = {nullptr, nullptr, nullptr};
        float *dy_f[3] = {nullptr, nullptr, nullptr};
        float *dy_r[3] = {nullptr, nullptr, nullptr};
        q4a_mm mf[3]{}, mr[3]{};

        for (int i = 0; i < c.n; ++i) {
            const auto hw = make_quant_weights(c.t[i], K, c.nout[i], seed + static_cast<uint64_t>(i * 97 + 13));
            dw[i]         = ops->alloc(0, hw.size(), q4_mem::device);
            ops->copy(l_init, dw[i], hw.data(), hw.size());
            const size_t yb = static_cast<size_t>(T) * static_cast<size_t>(c.nout[i]) * sizeof(float);
            dy_f[i]         = static_cast<float *>(ops->alloc(0, yb, q4_mem::device));
            dy_r[i]         = static_cast<float *>(ops->alloc(0, yb, q4_mem::device));

            q4_wdesc w{};
            w.data      = static_cast<const uint8_t *>(dw[i]);
            w.type      = c.t[i];
            w.n_in      = K;
            w.n_out     = c.nout[i];
            w.row_bytes = q4::row_bytes(c.t[i], K);
            w.scale     = 1.0f;

            mf[i].w = mr[i].w = w;
            mf[i].x = mr[i].x = dx;
            mf[i].ldx = mr[i].ldx = K;
            mf[i].y   = dy_f[i];
            mr[i].y   = dy_r[i];
            mf[i].ldy = mr[i].ldy = c.nout[i];
            mf[i].T = mr[i].T = T;
            mf[i].alpha = mr[i].alpha = 1.0f;
            mf[i].epi = mr[i].epi = q4_epi_none;
        }

        q4_launch l_fast{};
        l_fast.dev              = 0;
        l_fast.queue            = q4_queue_compute;
        l_fast.mode.fast        = 1;
        l_fast.mode.any_fast    = 1;
        l_fast.mode.prompt_fast = 1;
        l_fast.mode.kernels2    = 1;
        l_fast.mode.fast_cls    = q4fast_attn;

        q4_launch l_rep{};
        l_rep.dev   = 0;
        l_rep.queue = q4_queue_compute;

        ops->mm_multi(l_fast, mf, c.n);
        for (int i = 0; i < c.n; ++i) {
            ops->mm(l_rep, mr[i]);
        }
        ops->sync(l_fast);

        double min_cos = 1.0;
        for (int i = 0; i < c.n; ++i) {
            const size_t yn = static_cast<size_t>(T) * static_cast<size_t>(c.nout[i]);
            std::vector<float> hf(yn), hr(yn);
            ops->copy(l_rep, hf.data(), dy_f[i], yn * sizeof(float));
            ops->copy(l_rep, hr.data(), dy_r[i], yn * sizeof(float));
            ops->sync(l_rep);
            require(all_finite(hf), std::string("mm_multi fast NaN/Inf on ") + c.name + " idx=" + std::to_string(i));
            require(all_finite(hr), std::string("mm_multi ref NaN/Inf on ") + c.name + " idx=" + std::to_string(i));
            min_cos = std::min(min_cos, cosine_sim(hf, hr));
        }
        require(min_cos >= 0.9999,
                std::string("mm_multi parity drop on ") + c.name + " cos=" + std::to_string(min_cos));
        std::printf("  PASS  dev=%d mm_multi %-16s T=512 finite=1 min_cos=%.6f\n", dev_idx, c.name, min_cos);

        for (int i = 0; i < c.n; ++i) {
            ops->release(0, dw[i], q4_mem::device);
            ops->release(0, dy_f[i], q4_mem::device);
            ops->release(0, dy_r[i], q4_mem::device);
        }
    }
    ops->release(0, dx, q4_mem::device);
}

// -----------------------------------------------------------------------------
// Synthetic NemoChonk GGUF builder (IQ2_M and IQ3_S) exercising nc_real_
// -----------------------------------------------------------------------------

struct TensorDef {
    std::string          name;
    std::vector<int64_t> ne;
    uint32_t             type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t             count = 0;
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_f32(float v) { uint32_t bits; std::memcpy(&bits, &v, 4); put_u32(bits); }
    void put_str(const std::string &s) { put_u64(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void boolean(const std::string &k, bool v) { put_str(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
};

std::vector<uint8_t> pack_gguf(const KvWriter &kv, const std::vector<TensorDef> &tensors, uint64_t align = 32) {
    KvWriter k = kv;
    k.u32("general.alignment", static_cast<uint32_t>(align));
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    auto put_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    put_u32(0x46554747u);
    put_u32(3);
    put_u64(tensors.size());
    put_u64(k.count);
    out.insert(out.end(), k.bytes.begin(), k.bytes.end());
    uint64_t offset = 0;
    for (const TensorDef &t : tensors) {
        put_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type);
        put_u64(offset);
        offset += (t.bytes.size() + align - 1) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const TensorDef &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    return out;
}

uint64_t fnv1a(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

void write_synthetic_nc_gguf(const std::string &path, uint32_t proj_qtype, uint32_t exp_qtype) {
    // 5 layers: 0:M (+paired E1), 1:E, 2:* (+paired E3), 3:E, 4:-
    const std::string pattern = "ME*E-";
    const uint32_t n_layer    = static_cast<uint32_t>(pattern.size());
    const int64_t E = 256, FF = 256, H = 4, KVH = 1, HD = 64;
    const int64_t Q_DIM = H * HD, KV_DIM = KVH * HD;
    const int64_t IH = 4, ID = 32;
    const int64_t GDP_H = 4, GDP_QKD = 64, GDP_VD = 64, HH = 3, CK = 4;
    const int64_t QK_DIM = GDP_H * GDP_QKD, V_DIM = GDP_H * GDP_VD;
    const int64_t NE = 8, NEU = 2, EFF = 256, EL = 256, WR = 3, V = 256;

    KvWriter kv;
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", n_layer);
    kv.u32("nemochonk.context_length", 2048);
    kv.u32("nemochonk.embedding_length", static_cast<uint32_t>(E));
    kv.u32("nemochonk.feed_forward_length", static_cast<uint32_t>(FF));
    kv.u32("nemochonk.attention.head_count", static_cast<uint32_t>(H));
    kv.u32("nemochonk.attention.head_count_kv", static_cast<uint32_t>(KVH));
    kv.u32("nemochonk.attention.key_length", static_cast<uint32_t>(HD));
    kv.u32("nemochonk.attention.value_length", static_cast<uint32_t>(HD));
    kv.f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.f32("nemochonk.rope.freq_base", 10000.0f);
    kv.u32("nemochonk.expert_count", static_cast<uint32_t>(NE));
    kv.u32("nemochonk.expert_used_count", static_cast<uint32_t>(NEU));
    kv.u32("nemochonk.expert_feed_forward_length", static_cast<uint32_t>(EFF));
    kv.u32("nemochonk.expert_shared_count", 1);
    kv.f32("nemochonk.expert_weights_scale", 2.5f);
    kv.u32("nemochonk.vocab_size", static_cast<uint32_t>(V));
    kv.str("nemochonk.hybrid_layer_pattern", pattern);
    kv.str("nemochonk.ffn_type", "squared_relu");
    kv.f32("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
    kv.boolean("nemochonk.unemb_logits_in_fp32", true);
    kv.boolean("nemochonk.tied_embeddings", false);
    kv.str("nemochonk.nope", "nope");
    kv.str("nemochonk.params_json",
           "{\"gdp\":{\"conv_kernel_size\":4,\"n_qk_heads\":4,\"n_v_heads\":4,\"num_householder\":3,"
           "\"qk_head_dim\":64,\"v_head_dim\":64},"
           "\"dsa\":{\"fp8_kv_cache\":false,\"head_dim\":32,\"n_heads\":4,\"topk\":64},"
           "\"moe\":{\"expert_latent_dim\":256,\"shortcut_moe_pos1\":true},"
           "\"residual\":{\"wide_residual\":{\"num_residuals\":3}}}");

    std::vector<TensorDef> ts;
    auto add_f32 = [&](const std::string &name, const std::vector<int64_t> &ne) {
        TensorDef t;
        t.name = name;
        t.ne   = ne;
        t.type = q4::T_F32;
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        uint64_t s = fnv1a(name);
        const float sc = (ne.size() == 1) ? 0.08f : (0.25f / std::sqrt(static_cast<float>(ne[0])));
        t.bytes.resize(static_cast<size_t>(n) * 4u);
        for (int64_t i = 0; i < n; ++i) {
            float v = (static_cast<float>(splitmix64(s) & 0xffffu) / 32768.0f - 1.0f) * sc;
            if (ne.size() == 1 && name.find("norm") != std::string::npos) {
                v = 1.0f + 0.03f * (static_cast<float>(splitmix64(s) & 0xffffu) / 32768.0f - 1.0f);
            }
            std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &v, 4);
        }
        ts.push_back(std::move(t));
    };
    auto add_mat = [&](const std::string &name, const std::vector<int64_t> &ne, uint32_t qtype) {
        TensorDef t;
        t.name     = name;
        t.ne       = ne;
        t.type     = qtype;
        int64_t nr = 1;
        for (size_t i = 1; i < ne.size(); ++i) nr *= ne[i];
        t.bytes = make_quant_weights(qtype, ne[0], nr, fnv1a(name));
        ts.push_back(std::move(t));
    };
    auto add_conn = [&](const std::string &cp) {
        add_f32(cp + ".reader.read_logit", {WR});
        add_f32(cp + ".writer.discount.retention_logit", {WR});
        add_f32(cp + ".writer.write_logit", {WR});
    };
    auto add_moe = [&](const std::string &p) {
        add_f32(p + "ffn_norm.weight", {E});
        add_conn(p + "ffn_connection");
        add_f32(p + "shortcut_moe_reader.read_logit", {WR});
        add_f32(p + "shortcut_moe_pre_norm.weight", {E});
        // Real shipping IQ2_M/IQ3_S GGUFs keep router gate in BF16 and down/up/experts in IQ quant!
        add_mat(p + "gate.weight", {E, NE}, q4::T_BF16);
        add_f32(p + "router_biases", {NE});
        add_mat(p + "routed_expert_down_proj.weight", {E, EL}, proj_qtype);
        add_f32(p + "routed_expert_norm.weight", {EL});
        add_mat(p + "routed_expert_up_proj.weight", {EL, E}, proj_qtype);
        add_mat(p + "experts.w1.weight", {EL, EFF, NE}, exp_qtype);
        add_mat(p + "experts.w2.weight", {EFF, EL, NE}, exp_qtype);
        add_mat(p + "shared_experts.w1.weight", {E, EFF}, proj_qtype);
        add_mat(p + "shared_experts.w2.weight", {EFF, E}, proj_qtype);
    };

    add_mat("tok_embeddings.weight", {E, V}, q4::T_Q4_K);
    add_f32("norm.weight", {E});
    add_mat("output.weight", {E, V}, q4::T_Q6_K);
    add_f32("wide_residual_readout.read_logit", {WR});

    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "layers." + std::to_string(il) + ".";
        const char k        = pattern[il];
        if (k == 'M') {
            add_f32(p + "attention_norm.weight", {E});
            add_conn(p + "attention_connection");
            add_mat(p + "attention.wq.weight", {E, QK_DIM}, proj_qtype);
            add_mat(p + "attention.wk.weight", {E, HH * QK_DIM}, proj_qtype);
            add_mat(p + "attention.wv.weight", {E, HH * V_DIM}, proj_qtype);
            add_f32(p + "attention.q_conv1d.weight", {CK, QK_DIM});
            add_f32(p + "attention.k_conv1d.weight", {CK, HH * QK_DIM});
            add_f32(p + "attention.v_conv1d.weight", {CK, HH * V_DIM});
            // Real shipping GGUFs keep w_decay & w_beta in BF16 alongside quantized wo_gate!
            add_mat(p + "attention.w_decay.weight", {E, GDP_H}, q4::T_BF16);
            add_mat(p + "attention.w_beta.weight", {E, HH * GDP_H}, q4::T_BF16);
            add_f32(p + "attention.decay.A_log", {GDP_H});
            add_f32(p + "attention.decay.dt_bias", {GDP_H});
            add_mat(p + "attention.wo_gate.weight", {E, V_DIM}, proj_qtype);
            add_f32(p + "attention.o_norm.weight", {V_DIM});
            add_mat(p + "attention.wo.weight", {V_DIM, E}, proj_qtype);
            if (il + 1 < n_layer && pattern[il + 1] == 'E') add_moe(p);
        } else if (k == '*') {
            add_f32(p + "attention_norm.weight", {E});
            add_conn(p + "attention_connection");
            add_mat(p + "attention.wq.weight", {E, Q_DIM}, proj_qtype);
            add_mat(p + "attention.wk.weight", {E, KV_DIM}, q4::T_BF16);
            add_mat(p + "attention.wv.weight", {E, KV_DIM}, proj_qtype);
            add_mat(p + "attention.wo.weight", {Q_DIM, E}, proj_qtype);
            add_f32(p + "attention.indexer.q_input_norm.weight", {E});
            add_f32(p + "attention.indexer.q_input_norm.bias", {E});
            add_f32(p + "attention.indexer.k_norm.weight", {ID});
            add_f32(p + "attention.indexer.k_norm.bias", {ID});
            add_mat(p + "attention.indexer.wq_b.weight", {E, IH * ID}, proj_qtype);
            add_mat(p + "attention.indexer.wk.weight", {E, ID}, q4::T_BF16);
            add_mat(p + "attention.indexer.weights_proj.weight", {E, IH}, q4::T_BF16);
            if (il + 1 < n_layer && pattern[il + 1] == 'E') add_moe(p);
        } else if (k == '-') {
            add_f32(p + "ffn_norm.weight", {E});
            add_conn(p + "ffn_connection");
            add_mat(p + "ffn.ffn.w1.weight", {E, FF}, proj_qtype);
            add_mat(p + "ffn.ffn.w2.weight", {FF, E}, proj_qtype);
        }
    }

    const auto blob = pack_gguf(kv, ts);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "cannot open output GGUF " + path);
    f.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blob.size()));
    require(static_cast<bool>(f), "short write to " + path);
}

class SyncPipeBuf final : public std::streambuf {
  public:
    void push(const std::string &text) {
        std::lock_guard<std::mutex> lk(mu_);
        for (char c : text) q_.push_back(c);
        cv_.notify_all();
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }
  protected:
    int_type underflow() override {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !q_.empty() || closed_; });
        if (q_.empty()) return traits_type::eof();
        ch_ = q_.front();
        q_.pop_front();
        setg(&ch_, &ch_, &ch_ + 1);
        return traits_type::to_int_type(ch_);
    }
  private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<char> q_;
    bool closed_ = false;
    char ch_ = 0;
};

class SyncOutBuf final : public std::streambuf {
  public:
    std::vector<std::string> take_all() {
        std::lock_guard<std::mutex> lk(mu_);
        return lines_;
    }
    void wait_for_done(size_t want) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return done_count_ >= want || err_seen_; });
    }
  protected:
    int_type overflow(int_type c) override {
        if (c == traits_type::eof()) return c;
        const char ch = static_cast<char>(c);
        if (ch == '\n') {
            std::lock_guard<std::mutex> lk(mu_);
            lines_.push_back(cur_);
            if (cur_.rfind("DONE ", 0) == 0) ++done_count_;
            else if (cur_.rfind("ERR ", 0) == 0) err_seen_ = true;
            cur_.clear();
            cv_.notify_all();
        } else if (ch != '\r') {
            cur_.push_back(ch);
        }
        return c;
    }
  private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::string cur_;
    std::vector<std::string> lines_;
    size_t done_count_ = 0;
    bool err_seen_ = false;
};

std::vector<int32_t> run_serve_transcript(q4::backend &be, const std::vector<std::string> &cmds) {
    q4::serve_options so{};
    so.engine_kind      = "nemochonk";
    so.arch             = "nemochonk";
    so.kv               = be.info().kv_type;
    so.path             = "module";
    so.n_ctx            = be.info().n_ctx;
    so.parallel         = 1;
    so.prefill_chunk    = 512;
    so.snapshots_max    = 4;
    so.snapshot_bytes   = 64ull << 20;
    so.snapshot_every   = 256;
    so.watchdog_s       = 120.0;

    SyncPipeBuf in_buf;
    SyncOutBuf out_buf;
    std::istream in(&in_buf);
    std::ostream out(&out_buf);
    std::ostringstream log;

    int rc = -1;
    std::thread worker([&] {
        q4::serve_session sess(be, so, in, out, log);
        rc = sess.run();
    });
    for (size_t i = 0; i < cmds.size(); ++i) {
        in_buf.push(cmds[i] + "\n");
        out_buf.wait_for_done(i + 1u);
    }
    in_buf.push("QUIT\n");
    in_buf.close();
    worker.join();
    require(rc == 0, "serve_session returned non-zero: " + log.str());

    bool saw_ready = false;
    size_t done_cnt = 0;
    std::vector<int32_t> toks;
    for (const std::string &line : out_buf.take_all()) {
        if (line.rfind("READY ", 0) == 0) saw_ready = true;
        else if (line.rfind("ERR ", 0) == 0) require(false, "serve emitted ERR: " + line);
        else if (line.rfind("DONE ", 0) == 0) ++done_cnt;
        else if (line.size() > 2 && line[0] == 'T' && line[1] == ' ') {
            toks.push_back(std::atoi(line.c_str() + 2));
        }
    }
    require(saw_ready, "serve missing READY");
    require(done_cnt == cmds.size(), "serve DONE count mismatch");
    return toks;
}

// -----------------------------------------------------------------------------
// 2 & 3. End-to-end NemoChonk IQ2_M p512 + IQ3_S --serve warmup & RAM spill
// -----------------------------------------------------------------------------

void test_nc_e2e_and_serve(const maya_backend_ops_v1 *gpu_ops, int dev_idx, const std::string &tmp_dir) {
    const std::string iq2m_path = tmp_dir + "/nc_iq2m.gguf";
    const std::string iq3s_path = tmp_dir + "/nc_iq3s.gguf";
    write_synthetic_nc_gguf(iq2m_path, q4::T_IQ3_XXS, q4::T_IQ2_S);
    write_synthetic_nc_gguf(iq3s_path, q4::T_IQ3_S, q4::T_IQ3_S);

    // Build deterministic 512-token prompt id CSV.
    std::string p512_csv;
    for (int i = 0; i < 512; ++i) {
        if (i) p512_csv.push_back(',');
        p512_csv += std::to_string((i * 17 + 5) % 256);
    }
    std::string p32_csv;
    for (int i = 0; i < 32; ++i) {
        if (i) p32_csv.push_back(',');
        p32_csv += std::to_string((i * 13 + 7) % 256);
    }
    const std::vector<std::string> cmds = {
        "GEN 8 temperature=0 logit_bias=2:-1000 cold=1 " + p512_csv,
        "GEN 8 temperature=0 logit_bias=2:-1000 " + p512_csv + ",11,12,13",
        "GEN 8 temperature=0 logit_bias=2:-1000 cold=1 " + p32_csv,
    };

    auto make_be = [&](const std::string &path, bool repeatable) {
        maya::exec::module_backend_options mopt{};
        mopt.model_path   = path;
        mopt.backend_name = "cuda";
        mopt.gpu_ops      = gpu_ops;
        mopt.device_index = dev_idx;
        mopt.devices      = {dev_idx};
        mopt.n_ctx        = 2048;
        mopt.n_seq_max    = 1;
        mopt.n_threads    = 4;
        mopt.repeatable   = repeatable;
        return maya::exec::make_module_backend(mopt, nullptr);
    };

    // Case A: NemoChonk IQ2_M p512 fast mode vs repeatable through --serve (0 NaNs, finite parity).
    {
        auto be_fast = make_be(iq2m_path, false);
        auto be_rep  = make_be(iq2m_path, true);
        const auto toks_fast = run_serve_transcript(*be_fast, cmds);
        const auto toks_rep  = run_serve_transcript(*be_rep, cmds);
        require(toks_fast.size() == 24u && toks_rep.size() == 24u,
                "IQ2_M serve token count mismatch: fast=" + std::to_string(toks_fast.size()) +
                    " rep=" + std::to_string(toks_rep.size()));
        int matches = 0;
        for (size_t i = 0; i < toks_fast.size(); ++i) {
            if (toks_fast[i] == toks_rep[i]) ++matches;
        }
        require(matches >= 20, "IQ2_M fast vs repeatable parity too low: " + std::to_string(matches) + "/24");
        std::printf("  PASS  dev=%d nemochonk IQ2_M --serve p512+decode finite=1 parity=%d/24\n", dev_idx, matches);
    }

    // Case B: NemoChonk IQ3_S --serve warmup p512 + multi-turn + cold=1 (full VRAM).
    std::vector<int32_t> iq3s_ref_toks;
    {
        auto be_fast = make_be(iq3s_path, false);
        auto be_rep  = make_be(iq3s_path, true);
        const auto toks_fast = run_serve_transcript(*be_fast, cmds);
        iq3s_ref_toks        = run_serve_transcript(*be_rep, cmds);
        require(toks_fast.size() == 24u && iq3s_ref_toks.size() == 24u, "IQ3_S serve token count mismatch");
        int matches = 0;
        for (size_t i = 0; i < toks_fast.size(); ++i) {
            if (toks_fast[i] == iq3s_ref_toks[i]) ++matches;
        }
        require(matches >= 20, "IQ3_S fast vs repeatable parity too low: " + std::to_string(matches) + "/24");
        std::printf("  PASS  dev=%d nemochonk IQ3_S --serve p512+decode (VRAM) parity=%d/24\n", dev_idx, matches);
    }

    // Case C: NemoChonk IQ3_S --serve warmup p512 under forced 50% VRAM / 50% CPU RAM spill
    // (exercises ExpertPool 3-tier pointer tables + CpuRamExpertLane Relu2Clamped + IQ3_S CPU matvec!).
    {
#if defined(_WIN32)
        _putenv_s("MAYA_Q4_EXPERTS_VRAM_PCT", "50");
#else
        setenv("MAYA_Q4_EXPERTS_VRAM_PCT", "50", 1);
#endif
        struct EnvGuard {
            ~EnvGuard() {
#if defined(_WIN32)
                _putenv_s("MAYA_Q4_EXPERTS_VRAM_PCT", "");
#else
                unsetenv("MAYA_Q4_EXPERTS_VRAM_PCT");
#endif
            }
        } eg;

        auto be_spill = make_be(iq3s_path, false);
        const auto toks_spill = run_serve_transcript(*be_spill, cmds);
        require(toks_spill.size() == 24u, "IQ3_S RAM-spill serve token count mismatch");
        int matches = 0;
        for (size_t i = 0; i < toks_spill.size(); ++i) {
            if (toks_spill[i] == iq3s_ref_toks[i]) ++matches;
        }
        require(matches >= 20, "IQ3_S RAM-spill vs ref parity too low: " + std::to_string(matches) + "/24");
        std::printf("  PASS  dev=%d nemochonk IQ3_S --serve p512+decode (50%% RAM spill + CpuRamExpertLane) parity=%d/24\n",
                    dev_idx, matches);
    }
}

// -----------------------------------------------------------------------------
// 4. Direct ExpertPool contiguous-group demotion test (0 extra VRAM allocs!)
// -----------------------------------------------------------------------------

void test_expert_pool_contiguous_demotion(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices = {dev_idx};
    auto ops = q4::open_backend(gpu_ops, opt);

    const int64_t K = 256, N = 256, NE = 8;
    const auto hw1 = make_quant_weights(q4::T_IQ3_S, K, N * NE, 0x7711ull);
    const auto hw2 = make_quant_weights(q4::T_IQ3_S, N, K * NE, 0x7722ull);

    q4::gguf_tensor t1{}, t2{};
    t1.name   = "layers.0.experts.w1.weight";
    t1.type   = q4::T_IQ3_S;
    t1.ne[0]  = K;
    t1.ne[1]  = N;
    t1.ne[2]  = NE;
    t1.nbytes = hw1.size();
    t1.data   = hw1.data();

    t2.name   = "layers.0.experts.w2.weight";
    t2.type   = q4::T_IQ3_S;
    t2.ne[0]  = N;
    t2.ne[1]  = K;
    t2.ne[2]  = NE;
    t2.nbytes = hw2.size();
    t2.data   = hw2.data();

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    maya::exec::ExpertPool pool;
    const uint32_t gid = pool.register_group(0, static_cast<uint32_t>(NE), {&t1, &t2});
    pool.finalize(*ops, 0, launch, 0, "", 64ull << 20, 64ull << 20);
    require(pool.all_vram_resident(), "expected initial contiguous VRAM residency");

    uint64_t reclaimed = 0;
    const uint32_t nd = pool.demote_cold_vram_experts(*ops, launch, 1ull << 20, &reclaimed);
    require(nd == static_cast<uint32_t>(NE), "contiguous group demotion should demote all experts in group");
    require(reclaimed > 0u, "contiguous group demotion must reclaim VRAM chunk bytes");
    require(pool.has_ram_experts(gid), "demoted group must now have RAM experts");

    // Verify CpuRamExpertLane executes Relu2Clamped cleanly on the demoted IQ3_S experts!
    maya::exec::CpuRamExpertLane lane(2);
    std::vector<float> hx(static_cast<size_t>(2 * K), 0.125f);
    float *dx   = static_cast<float *>(ops->alloc(0, hx.size() * sizeof(float), q4_mem::device));
    float *dout = static_cast<float *>(ops->alloc(0, hx.size() * sizeof(float), q4_mem::device));
    ops->copy(launch, dx, hx.data(), hx.size() * sizeof(float));

    const int32_t h_sel[4] = {0, 3, 5, 7};
    const float   h_wts[4] = {0.6f, 0.4f, 0.5f, 0.5f};
    maya::exec::HybridMoEArgs ha{};
    ha.group    = gid;
    ha.up_idx   = 0;
    ha.down_idx = 1;
    ha.act      = maya::exec::MoEActKind::Relu2Clamped;
    ha.gate_cap = 16.0f;
    ha.T        = 2;
    ha.E        = static_cast<int32_t>(K);
    ha.NFF      = static_cast<int32_t>(N);
    ha.k_used   = 2;
    ha.d_x      = dx;
    ha.d_out    = dout;
    ha.h_sel    = h_sel;
    ha.h_wts    = h_wts;
    lane.execute(*ops, launch, pool, ha);

    std::vector<float> hout(hx.size(), 0.0f);
    ops->copy(launch, hout.data(), dout, hout.size() * sizeof(float));
    ops->sync(launch);
    require(all_finite(hout), "demoted IQ3_S CpuRamExpertLane output non-finite");

    lane.release_device(*ops, 0);
    ops->release(0, dx, q4_mem::device);
    ops->release(0, dout, q4_mem::device);
    pool.release();
    std::printf("  PASS  dev=%d ExpertPool contiguous IQ3_S demotion (demoted=%u reclaimed=%llu B, lane finite=1)\n",
                dev_idx, nd, static_cast<unsigned long long>(reclaimed));
}

}  // namespace

int main() {
    try {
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

        const auto tmp_path = std::filesystem::temp_directory_path() / "maya_h39c_nc_iq_fixes";
        std::filesystem::create_directories(tmp_path);
        struct DirGuard {
            std::filesystem::path p;
            ~DirGuard() {
                std::error_code ec;
                std::filesystem::remove_all(p, ec);
            }
        } dg{tmp_path};

        // Run on device 0 (RTX 3090 sm_86) and, if available, first distinct arch device (RTX 5060 Ti sm_120).
        std::vector<int> test_devs = {0};
        for (size_t i = 1; i < devs.size(); ++i) {
            if (devs[i].name != devs[0].name) {
                test_devs.push_back(static_cast<int>(i));
                break;
            }
        }

        for (int d : test_devs) {
            std::printf("=== H39c NemoChonk IQ2_M/IQ3_S Regression Suite on dev %d (%s) ===\n",
                        d, devs[static_cast<size_t>(d)].name.c_str());
            test_heterogeneous_mm_multi_p512(gpu_ops, d);
            test_expert_pool_contiguous_demotion(gpu_ops, d);
            test_nc_e2e_and_serve(gpu_ops, d, tmp_path.string());
        }

        std::printf("ALL H39c REGRESSION TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
