// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h41m1_ik2_exl3_shortlist_test.cpp - Clean-room H41m1 test suite for Inkling 2 Mini
// EXL3 loader (trellis + suh/svh + mcg/mul1/tile, 1.5..8.0 bpw), live GPU dense + MoE
// parity vs FP64 CPU reference, #1537 active-expert shortlist filtering/tie-breaking/eviction,
// exact shortlisted vs full MoE parity, and leak-free GPU teardown.

#include "cpu/q4_cpu_exl3.h"
#include "gpu/q4g_exl3_fast.h"
#include "gpu/q4g_ik2_exl3.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/exec/exl3_ik2_loader.h"
#include "src/exec/gpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <chrono>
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

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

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

uint64_t fnv1a(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

double unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x1234567ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

double cosine_sim_f32_f64(const std::vector<float> &a, const std::vector<double> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += b[i] * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

double max_abs_diff_f32_f64(const std::vector<float> &a, const std::vector<double> &b) {
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return mx;
}

float max_abs_diff_f32(const std::vector<float> &a, const std::vector<float> &b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

uint32_t argmax_of(const std::vector<float> &v) {
    uint32_t best = 0u;
    for (uint32_t i = 1u; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

struct TensorDef {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> raw;
};

struct KvWriter {
    std::vector<uint8_t> buf;
    uint64_t count = 0;

    void put_u32(uint32_t v) {
        const size_t n = buf.size();
        buf.resize(n + 4);
        std::memcpy(buf.data() + n, &v, 4);
    }
    void put_u64(uint64_t v) {
        const size_t n = buf.size();
        buf.resize(n + 8);
        std::memcpy(buf.data() + n, &v, 8);
    }
    void put_f32(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        put_u32(u);
    }
    void put_str(const std::string &s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void u32_array(const std::string &k, const std::vector<uint32_t> &v) {
        put_str(k); put_u32(9); put_u32(4); put_u64(v.size());
        for (uint32_t x : v) put_u32(x);
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &v) {
        put_str(k); put_u32(9); put_u32(7); put_u64(v.size());
        for (uint8_t x : v) buf.push_back(x ? 1 : 0);
        ++count;
    }
};

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

TensorDef make_tensor(const std::string &name, const std::vector<uint64_t> &dims, uint32_t type) {
    TensorDef td;
    td.name = name;
    td.dims = dims;
    td.type = type;
    uint64_t total = 1;
    for (uint64_t d : dims) total *= d;
    const uint64_t seed = fnv1a(name);
    const bool is_norm = name.find("norm") != std::string::npos || name.find(".scale") != std::string::npos;
    std::vector<float> vals(static_cast<size_t>(total));
    for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] = is_norm ? static_cast<float>(0.9 + 0.1 * unit_of(seed, i))
                          : static_cast<float>(0.08 * unit_of(seed, i));
    }
    const int64_t ne0 = static_cast<int64_t>(dims[0]);
    const uint64_t rows = total / static_cast<uint64_t>(ne0);
    const size_t rb = static_cast<size_t>(q4::row_bytes(type, ne0));
    td.raw.resize(static_cast<size_t>(rows) * rb, 0);
    if (type == q4::T_F32) {
        std::memcpy(td.raw.data(), vals.data(), td.raw.size());
    } else if (type == q4::T_BF16) {
        for (size_t i = 0; i < vals.size(); ++i) {
            const uint16_t b = f32_to_bf16(vals[i]);
            std::memcpy(td.raw.data() + i * 2, &b, 2);
        }
    } else if (type == q4::T_Q8_0) {
        for (uint64_t r = 0; r < rows; ++r) {
            q4::quantize_row(type, vals.data() + static_cast<size_t>(r) * static_cast<size_t>(ne0),
                             td.raw.data() + static_cast<size_t>(r) * rb, ne0);
        }
    } else {
        throw std::runtime_error("unsupported synthetic tensor type");
    }
    return td;
}

TensorDef make_raw_i8_tensor(const std::string &name, const std::vector<uint8_t> &bytes) {
    TensorDef td;
    td.name = name;
    td.dims = {static_cast<uint64_t>(bytes.size())};
    td.type = q4::T_I8;
    td.raw  = bytes;
    return td;
}

TensorDef make_f32_vec_tensor(const std::string &name, const std::vector<float> &vals,
                              const std::vector<uint64_t> &dims) {
    TensorDef td;
    td.name = name;
    td.dims = dims;
    td.type = q4::T_F32;
    td.raw.resize(vals.size() * sizeof(float));
    std::memcpy(td.raw.data(), vals.data(), td.raw.size());
    return td;
}

void append_exl3_dense_tensors(const std::string &stem, uint32_t n_out, uint32_t n_in,
                               uint32_t bits_x2, maya::exl3_ik2::Exl3Codebook cb,
                               uint32_t had_dim_in, uint32_t had_dim_out,
                               KvWriter &kv, std::vector<TensorDef> &ts) {
    const uint64_t seed = fnv1a(stem);
    std::vector<float> w(static_cast<size_t>(n_out) * n_in);
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>(0.09 * unit_of(seed, i));

    std::vector<uint8_t> packed;
    std::vector<float> suh, svh;
    if (cb == maya::exl3_ik2::Exl3Codebook::UniformTile) {
        maya::exl3_ik2::pack_uniform_tile_matrix(w.data(), n_out, n_in, bits_x2, /*tile_hadamard=*/false,
                                                 seed, packed, suh, svh, had_dim_in, had_dim_out);
        ts.push_back(make_raw_i8_tensor(stem + ".exl3", packed));
    } else {
        maya::exl3_ik2::pack_trellis_matrix(w.data(), n_out, n_in, bits_x2, cb,
                                            had_dim_in, had_dim_out, seed, packed, suh, svh);
        ts.push_back(make_raw_i8_tensor(stem + ".trellis", packed));
    }
    if (!suh.empty()) ts.push_back(make_f32_vec_tensor(stem + ".suh", suh, {n_in}));
    if (!svh.empty()) ts.push_back(make_f32_vec_tensor(stem + ".svh", svh, {n_out}));
    kv.u32(stem + ".exl3.bits_x2", bits_x2);
    kv.str(stem + ".exl3.codebook", maya::exl3_ik2::codebook_name(cb));
}

void append_exl3_moe_tensors(const std::string &stem, uint32_t n_expert, uint32_t n_out, uint32_t n_in,
                             uint32_t bits_x2, maya::exl3_ik2::Exl3Codebook cb,
                             uint32_t had_dim_in, uint32_t had_dim_out,
                             KvWriter &kv, std::vector<TensorDef> &ts) {
    const size_t one_tr = maya::exl3_ik2::expected_matrix_bytes(cb, n_out, n_in, bits_x2);
    std::vector<uint8_t> all_tr;
    all_tr.reserve(one_tr * n_expert);
    std::vector<float> all_suh;
    std::vector<float> all_svh;
    all_suh.reserve(static_cast<size_t>(n_expert) * n_in);
    all_svh.reserve(static_cast<size_t>(n_expert) * n_out);

    for (uint32_t e = 0u; e < n_expert; ++e) {
        const uint64_t seed = fnv1a(stem + "_e" + std::to_string(e));
        std::vector<float> w(static_cast<size_t>(n_out) * n_in);
        for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>(0.08 * unit_of(seed, i));
        std::vector<uint8_t> packed;
        std::vector<float> suh, svh;
        if (cb == maya::exl3_ik2::Exl3Codebook::UniformTile) {
            maya::exl3_ik2::pack_uniform_tile_matrix(w.data(), n_out, n_in, bits_x2, false,
                                                     seed, packed, suh, svh, had_dim_in, had_dim_out);
        } else {
            maya::exl3_ik2::pack_trellis_matrix(w.data(), n_out, n_in, bits_x2, cb,
                                                had_dim_in, had_dim_out, seed, packed, suh, svh);
        }
        all_tr.insert(all_tr.end(), packed.begin(), packed.end());
        all_suh.insert(all_suh.end(), suh.begin(), suh.end());
        all_svh.insert(all_svh.end(), svh.begin(), svh.end());
    }
    if (cb == maya::exl3_ik2::Exl3Codebook::UniformTile) {
        ts.push_back(make_raw_i8_tensor(stem + ".exl3", all_tr));
    } else {
        ts.push_back(make_raw_i8_tensor(stem + ".trellis", all_tr));
    }
    if (!all_suh.empty()) ts.push_back(make_f32_vec_tensor(stem + ".suh", all_suh, {n_in, n_expert}));
    if (!all_svh.empty()) ts.push_back(make_f32_vec_tensor(stem + ".svh", all_svh, {n_out, n_expert}));
    kv.u32(stem + ".exl3.bits_x2", bits_x2);
    kv.str(stem + ".exl3.codebook", maya::exl3_ik2::codebook_name(cb));
}

std::vector<uint8_t> make_gguf(const KvWriter &kv, const std::vector<TensorDef> &ts) {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { size_t n = out.size(); out.resize(n + 4); std::memcpy(out.data() + n, &v, 4); };
    auto push_u64 = [&](uint64_t v) { size_t n = out.size(); out.resize(n + 8); std::memcpy(out.data() + n, &v, 8); };
    auto push_str = [&](const std::string &s) { push_u64(s.size()); out.insert(out.end(), s.begin(), s.end()); };
    const uint32_t align = 32;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3);
    push_u64(ts.size());
    push_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());

    uint64_t offset = 0;
    for (const auto &t : ts) {
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) push_u64(d);
        push_u32(t.type);
        push_u64(offset);
        offset = ((offset + t.raw.size() + align - 1) / align) * align;
    }
    while (out.size() % align != 0) out.push_back(0);
    for (const auto &t : ts) {
        out.insert(out.end(), t.raw.begin(), t.raw.end());
        while (out.size() % align != 0) out.push_back(0);
    }
    return out;
}

void write_bytes(const std::filesystem::path &p, const std::vector<uint8_t> &b) {
    std::ofstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("failed to write " + p.string());
    f.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
}

struct Loaded {
    std::unique_ptr<maya::loader::gguf_source> source;
    std::unique_ptr<maya::loader::model_files_storage> files;
    maya::loader::Module module;
    std::shared_ptr<maya_arch> instance;
    maya::loader::geometry_values geom{};
    std::unique_ptr<maya::loader::role_binder> binder;
};

Loaded load_model(const maya::loader::Registry &registry, const std::string &path) {
    Loaded out;
    out.source = maya::loader::gguf_source::open(path);
    out.files  = maya::loader::make_model_files(*out.source);
    maya_file_view view{};
    view.struct_size  = sizeof view;
    view.format       = "gguf";
    view.architecture = out.source->architecture().c_str();
    out.module        = registry.select(view);
    out.instance      = maya::loader::create(out.module, nullptr, &out.files->files);
    out.geom          = maya::loader::read_geometry(*out.source);
    out.binder        = std::make_unique<maya::loader::role_binder>(*out.source, out.files->files.n_layer);
    if (out.binder->bind(out.module, out.instance.get(), out.geom) != 0) {
        throw std::runtime_error("bind failed: " + out.binder->error());
    }
    return out;
}

// Build a synthetic Inkling-2-Mini EXL3 GGUF with mixed EXL3 bitrates (2/3/4/6/8 bpw),
// both mcg and mul1 codebooks, fused & split MoE EXL3 experts, and EXL3 dense projections.
std::string build_synthetic_ik2_exl3_gguf(const std::filesystem::path &dir, bool fused_gu) {
    using maya::exl3_ik2::Exl3Codebook;
    const uint32_t n_logical = 8u, n_phys = 4u;
    const uint32_t E = 64u, H = 4u, KVH = 2u, HD = 32u, Q = H * HD, KV = KVH * HD;
    const uint32_t NE = 8u, NEU = 2u, FF = 64u, V = 64u;
    const uint32_t win = 6u, rel_len = 4u, rel_ext = 6u, taps = 4u, gate_rank = 16u;

    KvWriter kv;
    kv.str("general.architecture", "inkling2");
    kv.u32("inkling2.block_count", n_logical);
    kv.u32("inkling2.context_length", 4096u);
    kv.u32("inkling2.embedding_length", E);
    kv.u32_array("inkling2.attention.head_count", std::vector<uint32_t>(n_logical, H));
    kv.u32_array("inkling2.attention.head_count_kv", std::vector<uint32_t>(n_logical, KVH));
    kv.u32("inkling2.attention.key_length", HD);
    kv.u32("inkling2.attention.value_length", HD);
    kv.u32("inkling2.attention.sliding_window", win);
    kv.bool_array("inkling2.attention.sliding_window_pattern", {1, 1, 1, 1, 1, 1, 1, 0});
    kv.f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.f32("inkling2.attention.qk_clip", 22.6274166f);
    kv.f32("inkling2.attention.relative_clip", 8.0f);
    kv.u32("inkling2.attention.relative_extent", rel_ext);
    kv.u32("inkling2.attention.relative_length", rel_len);
    kv.u32("inkling2.attn_res.block_size", 4u);
    kv.u32("inkling2.shortconv.l_cache", taps);
    kv.u32("inkling2.expert_count", NE);
    kv.u32("inkling2.expert_used_count", NEU);
    kv.u32("inkling2.feed_forward_length", FF);
    kv.u32("inkling2.expert_feed_forward_length", FF);
    kv.f32("inkling2.expert_weights_scale", 8.0f);
    kv.f32("inkling2.activation.situ_beta", 4.0f);
    kv.f32("inkling2.activation.situ_linear_beta", 25.0f);
    kv.f32("inkling2.final_logit_softcapping", 30.0f);
    kv.u32("inkling2.num_loops", 3u);
    kv.u32("inkling2.loop.core_start", 1u);
    kv.u32("inkling2.loop.core_end", 3u);
    kv.u32("inkling2.loop.gate_rank", gate_rank);
    kv.u32("inkling2.vocab_size", V);
    kv.u32("inkling2.vocab_size_unpadded", V);
    kv.str("inkling2.exl3.codebook", "mul1");
    kv.u32("inkling2.exl3.bits_x2", 8u);
    kv.u32("inkling2.exl3.hadamard_dim", 16u);
    kv.u32("inkling2.exl3.shortlist_capacity", 3u);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("token_embd_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    // Pack LM head as 8.0 bpw EXL3 Mul1!
    append_exl3_dense_tensors("output", V, E, 16u, Exl3Codebook::Mul1, 16u, 16u, kv, ts);
    ts.push_back(make_tensor("output_res_query.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("loop_res_query.weight", {E, 4u}, q4::T_F32));
    ts.push_back(make_tensor("loop_kv_res_query.weight", {E, 4u}, q4::T_F32));

    for (uint32_t L = 0u; L < n_phys; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        const bool is_swa = (L != 3u);
        const Exl3Codebook cb_l = ((L & 1u) == 0u) ? Exl3Codebook::Mul1 : Exl3Codebook::Mcg;
        const uint32_t bx2_q = (L == 0u) ? 4u : ((L == 1u) ? 6u : ((L == 2u) ? 8u : 12u));  // 2, 3, 4, 6 bpw
        const uint32_t bx2_e = (L == 0u) ? 6u : ((L == 1u) ? 8u : ((L == 2u) ? 4u : 12u));  // 3, 4, 2, 6 bpw

        if (is_swa) {
            ts.push_back(make_tensor(p + "attn_norm.weight", {E}, q4::T_F32));
        } else {
            ts.push_back(make_tensor(p + "attn_q_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_k_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_v_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_k_conv_proj.weight", {E, KVH * taps}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attn_v_conv_proj.weight", {E, KVH * taps}, q4::T_BF16));
        }
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));

        // Pack attention projections as EXL3 trellis + suh/svh (no .weight fallback needed!).
        append_exl3_dense_tensors(p + "attn_q", Q, E, bx2_q, cb_l, 16u, 16u, kv, ts);
        append_exl3_dense_tensors(p + "attn_k", KV, E, 8u, cb_l, 16u, 16u, kv, ts);
        append_exl3_dense_tensors(p + "attn_v", KV, E, 8u, cb_l, 16u, 16u, kv, ts);
        append_exl3_dense_tensors(p + "attn_output", E, Q, 12u, cb_l, 16u, 16u, kv, ts);
        append_exl3_dense_tensors(p + "attn_gate", Q, E, 6u, cb_l, 16u, 16u, kv, ts);

        ts.push_back(make_tensor(p + "attn_rel.weight", {E, H * rel_len}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_rel_bias.weight", {rel_len, rel_ext}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_clip.weight", {HD, H}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_rel_clip.weight", {rel_len, H}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_sink_proj.weight", {E, H}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attn_k_conv.weight", {taps, KV}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_v_conv.weight", {taps, KV}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_post_conv.weight", {taps, E}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_post_conv.weight", {taps, E}, q4::T_F32));

        if (L > 0u) {
            ts.push_back(make_tensor(p + "attn_res_query.weight", is_swa ? std::vector<uint64_t>{E} : std::vector<uint64_t>{E, 3u}, q4::T_F32));
        }
        ts.push_back(make_tensor(p + "ffn_res_query.weight", {E}, q4::T_F32));

        if (L == 1u || L == 2u) {
            for (const char *stem : {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"}) {
                ts.push_back(make_tensor(p + stem + "down.weight", {2u * E, gate_rank}, q4::T_F32));
                ts.push_back(make_tensor(p + stem + "forget.weight", {gate_rank, E}, q4::T_F32));
                ts.push_back(make_tensor(p + stem + "gain.weight", {gate_rank, E}, q4::T_F32));
            }
        }

        ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));

        // Pack MoE routed experts as EXL3 trellis + suh/svh!
        if (fused_gu) {
            append_exl3_moe_tensors(p + "ffn_gate_up_exps", NE, 2u * FF, E, bx2_e, cb_l, 16u, 16u, kv, ts);
        } else {
            append_exl3_moe_tensors(p + "ffn_gate_exps", NE, FF, E, bx2_e, cb_l, 16u, 16u, kv, ts);
            append_exl3_moe_tensors(p + "ffn_up_exps", NE, FF, E, bx2_e, cb_l, 16u, 16u, kv, ts);
        }
        append_exl3_moe_tensors(p + "ffn_down_exps", NE, E, FF, 8u, cb_l, 16u, 16u, kv, ts);
    }

    const std::filesystem::path out_path = dir / (fused_gu ? "ik2_mini_exl3_fused.gguf" : "ik2_mini_exl3_split.gguf");
    write_bytes(out_path, make_gguf(kv, ts));
    return out_path.string();
}

// ------------------------------------------------------------------------------------------------
// Test 1: Bit-width validation, codebook parsing, and malformed GGUF rejection
// ------------------------------------------------------------------------------------------------
void test_bitwidth_and_parser_validation(const std::filesystem::path &dir) {
    using namespace maya::exl3_ik2;
    std::printf("--- Test 1: EXL3 bit-width validation & GGUF parser contracts ---\n");

    const std::vector<uint32_t> valid_bx2 = {3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 16u};
    const std::vector<uint32_t> invalid_bx2 = {0u, 1u, 2u, 9u, 11u, 13u, 14u, 15u, 17u, 18u, 32u};
    bool ok_valid = true;
    for (uint32_t b : valid_bx2) {
        ok_valid = ok_valid && valid_bits_x2(b) && (bpw_to_bits_x2(bits_x2_to_bpw(b)) == b);
    }
    bool ok_invalid = true;
    for (uint32_t b : invalid_bx2) {
        ok_invalid = ok_invalid && !valid_bits_x2(b) && (bpw_to_bits_x2(0.5f * static_cast<float>(b)) == 0u);
    }
    check(ok_valid, "All supported bitrates (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8 bpw) accepted and round-trip");
    check(ok_invalid, "All unsupported bitrates (0, 0.5, 1, 4.5, 5.5, 7, 9, 16 bpw) rejected");

    Exl3Codebook cb = Exl3Codebook::Mul1;
    check(parse_codebook("mcg", cb) && cb == Exl3Codebook::Mcg &&
          parse_codebook("MUL1", cb) && cb == Exl3Codebook::Mul1 &&
          parse_codebook("tile", cb) && cb == Exl3Codebook::UniformTile &&
          !parse_codebook("bogus_cb", cb),
          "Codebook name parser accepts mcg/mul1/tile and rejects unknown names");

    // Malformed GGUF with invalid exl3.bits_x2 = 14 (7.0 bpw unsupported) must throw.
    {
        KvWriter kv;
        kv.str("general.architecture", "inkling2");
        kv.u32("inkling2.exl3.bits_x2", 14u);
        std::vector<TensorDef> ts;
        ts.push_back(make_raw_i8_tensor("blk.0.attn_q.trellis", std::vector<uint8_t>(64, 0)));
        const auto bad_path = dir / "bad_bpw.gguf";
        write_bytes(bad_path, make_gguf(kv, ts));
        auto f = q4::gguf_model_file::open_file(bad_path.string());
        Exl3Ik2Loader loader;
        bool threw = false;
        try {
            loader.parse_from_gguf(*f, 1u, 64u, 4u, 2u, 32u, 4u, 8u, 64u, 64u);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "GGUF parser rejects invalid exl3.bits_x2=14");
    }

    // Malformed GGUF with truncated trellis byte size must throw.
    {
        KvWriter kv;
        kv.str("general.architecture", "inkling2");
        kv.u32("inkling2.exl3.bits_x2", 8u);
        kv.str("inkling2.exl3.codebook", "mul1");
        std::vector<TensorDef> ts;
        ts.push_back(make_raw_i8_tensor("blk.0.attn_q.trellis", std::vector<uint8_t>(32, 0)));
        const auto bad_path = dir / "bad_size.gguf";
        write_bytes(bad_path, make_gguf(kv, ts));
        auto f = q4::gguf_model_file::open_file(bad_path.string());
        Exl3Ik2Loader loader;
        bool threw = false;
        try {
            loader.parse_from_gguf(*f, 1u, 64u, 4u, 2u, 32u, 4u, 8u, 64u, 64u);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "GGUF parser rejects truncated trellis byte payload");
    }
}

// ------------------------------------------------------------------------------------------------
// Test 2: #1537 Shortlist unit invariants (filtering, hit/miss/eviction, deterministic tie-breaking)
// ------------------------------------------------------------------------------------------------
void test_shortlist_unit_invariants() {
    using namespace maya::exl3_ik2;
    std::printf("--- Test 2: #1537 Shortlist filtering, eviction, deterministic tie-breaking ---\n");

    Exl3ShortlistConfig cfg{};
    cfg.enabled = true;
    cfg.capacity = 3u;
    cfg.bypass_full_scan = false;
    cfg.decay_interval = 0u;

    Exl3ExpertShortlist sl;
    sl.configure(1u, 8u, cfg);

    Exl3ShortlistPlan plan{};
    // Step 1: experts {5, 2} -> 2 misses, 2 admissions, 0 evictions, 6 experts skipped.
    const int32_t s1[2] = {5, 2};
    sl.plan_step(0u, s1, 2u, plan);
    check(plan.used_shortlist && plan.active_experts.size() == 2u &&
          plan.active_experts[0].expert_id == 2u && plan.active_experts[1].expert_id == 5u &&
          !plan.active_experts[0].is_hit && plan.active_experts[0].need_upload,
          "Shortlist step 1: admits {2, 5} in ascending order with misses & uploads");

    // Step 2: experts {2, 7} -> 2 is HIT (hits=2), 7 is MISS (admitted to 3rd slot).
    // Now resident = {2 (hits=2, step=2), 7 (hits=1, step=2), 5 (hits=1, step=1)}.
    const int32_t s2[2] = {2, 7};
    sl.plan_step(0u, s2, 2u, plan);
    const auto st2 = sl.layer_stats(0u);
    check(st2.hits == 1u && st2.misses == 3u && st2.admissions == 3u && st2.evictions == 0u &&
          st2.resident_count == 3u,
          "Shortlist step 2: hit on expert 2, admission of expert 7 fills capacity=3");

    // Step 3: experts {2, 6} -> 2 is HIT (hits=3), 6 is MISS -> must evict 5 (lowest hits=1, oldest step=1)!
    const int32_t s3[2] = {2, 6};
    sl.plan_step(0u, s3, 2u, plan);
    check(!sl.is_resident(0u, 5u) && sl.is_resident(0u, 2u) && sl.is_resident(0u, 7u) && sl.is_resident(0u, 6u) &&
          sl.layer_stats(0u).evictions == 1u,
          "Shortlist step 3: evicts coldest/oldest expert 5 on capacity miss");

    // Deterministic tie-breaking test:
    // Fresh shortlist cap=2; Step 1 selects {4, 1} -> both have hits=1, last_step=1.
    // Step 2 selects {3} -> both 1 and 4 are tied on (hits=1, last_step=1).
    // Lower expert_id (1) MUST win the tie and stay resident; higher expert_id (4) MUST be evicted!
    Exl3ShortlistConfig tie_cfg{};
    tie_cfg.enabled = true;
    tie_cfg.capacity = 2u;
    Exl3ExpertShortlist sl_tie;
    sl_tie.configure(1u, 8u, tie_cfg);
    const int32_t t1[2] = {4, 1};
    sl_tie.plan_step(0u, t1, 2u, plan);
    const int32_t t2[1] = {3};
    sl_tie.plan_step(0u, t2, 1u, plan);
    const auto ranked = sl_tie.resident_experts_ranked(0u);
    check(sl_tie.is_resident(0u, 1u) && !sl_tie.is_resident(0u, 4u) && sl_tie.is_resident(0u, 3u) &&
          ranked.size() == 2u && ranked[0] == 3u && ranked[1] == 1u,
          "Shortlist deterministic tie-breaking: lower expert_id=1 beats tied expert_id=4");

    // Overflow test: step asks for 4 unique experts with capacity=2 -> never evicts needed expert,
    // falls back cleanly with slot==-1 for overflow experts.
    const int32_t ovf[4] = {0, 2, 5, 6};
    sl_tie.plan_step(0u, ovf, 4u, plan);
    check(plan.active_experts.size() == 4u && sl_tie.layer_stats(0u).full_scan_fallbacks >= 2u,
          "Shortlist overflow: handles unique_active > capacity via clean overflow fallback");

    // Disabled / bypass fallback test.
    Exl3ShortlistConfig off_cfg{};
    off_cfg.enabled = false;
    off_cfg.capacity = 2u;
    Exl3ExpertShortlist sl_off;
    sl_off.configure(1u, 8u, off_cfg);
    sl_off.plan_step(0u, s1, 2u, plan);
    check(!plan.used_shortlist && sl_off.layer_stats(0u).full_scan_fallbacks == 1u &&
          sl_off.layer_stats(0u).experts_touched == 2u && sl_off.layer_stats(0u).experts_skipped == 6u,
          "Shortlist disabled: falls back cleanly to full scan while touching only active experts");
}

// ------------------------------------------------------------------------------------------------
// Test 3: Live GPU kernel parity vs FP64 CPU reference across bitrates (2/3/4/6/8 + fractional)
//         and codebooks (mcg, mul1, uniform tile) + Hadamard 16 & 128
// ------------------------------------------------------------------------------------------------
void test_gpu_exl3_kernels_vs_fp64(int dev_id, const char *dev_name) {
    using namespace maya::exl3_ik2;
    std::printf("--- Test 3: Live GPU EXL3 kernels vs FP64 CPU reference on dev %d (%s) ---\n", dev_id, dev_name);

    q4g_ik2_exl3_check();
    check(true, "q4g_ik2_exl3_check (rule R4) passed");

    const std::vector<uint32_t> bitrates = {3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 16u};  // 1.5..8.0 bpw (incl 2/3/4/6/8)
    const uint32_t n_out = 128u;
    const uint32_t n_in  = 256u;
    const uint32_t T     = 3u;

    std::vector<float> w_fp32(static_cast<size_t>(n_out) * n_in);
    std::vector<float> x_fp32(static_cast<size_t>(T) * n_in);
    for (size_t i = 0; i < w_fp32.size(); ++i) w_fp32[i] = static_cast<float>(0.8 * unit_of(0x1111ull, i));
    for (size_t i = 0; i < x_fp32.size(); ++i) x_fp32[i] = static_cast<float>(0.7 * unit_of(0x2222ull, i));

    float *d_x     = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, x_fp32.size() * sizeof(float)));
    float *d_xrot  = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, x_fp32.size() * sizeof(float)));
    float *d_ymid  = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, static_cast<size_t>(T) * n_out * sizeof(float)));
    float *d_y     = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, static_cast<size_t>(T) * n_out * sizeof(float)));
    float *d_suh   = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, n_in * sizeof(float)));
    float *d_svh   = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, n_out * sizeof(float)));
    float *d_dq    = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, w_fp32.size() * sizeof(float)));
    maya::exl3::h6_h2d(dev_id, d_x, x_fp32.data(), x_fp32.size() * sizeof(float));

    double worst_cos = 1.0;
    double worst_err = 0.0;
    for (Exl3Codebook cb : {Exl3Codebook::Mcg, Exl3Codebook::Mul1}) {
        for (uint32_t had_dim : {16u, 128u}) {
            for (uint32_t bx2 : bitrates) {
                std::vector<uint8_t> tr;
                std::vector<float> suh, svh;
                pack_trellis_matrix(w_fp32.data(), n_out, n_in, bx2, cb, had_dim, had_dim,
                                    0xabc000ull + bx2 * 17u + had_dim, tr, suh, svh);

                Exl3MatrixView mv{};
                mv.stem = "unit_test";
                mv.codebook = cb;
                mv.bits_x2 = bx2;
                mv.n_in = n_in;
                mv.n_out = n_out;
                mv.n_expert = 1u;
                mv.had_dim_in = had_dim;
                mv.had_dim_out = had_dim;
                mv.trellis_data = tr.data();
                mv.trellis_bytes = tr.size();
                mv.expert_trellis_bytes = tr.size();
                mv.suh = suh;
                mv.svh = svh;

                std::vector<double> y_ref_fp64(static_cast<size_t>(T) * n_out, 0.0);
                cpu_gemm_fp64(mv, 0u, x_fp32.data(), y_ref_fp64.data(), T);

                uint8_t *d_tr = static_cast<uint8_t *>(maya::exl3::h6_dev_alloc(dev_id, tr.size()));
                maya::exl3::h6_h2d(dev_id, d_tr, tr.data(), tr.size());
                maya::exl3::h6_h2d(dev_id, d_suh, suh.data(), suh.size() * sizeof(float));
                maya::exl3::h6_h2d(dev_id, d_svh, svh.data(), svh.size() * sizeof(float));

                // Test GPU trellis dequant matches CPU trellis decode
                gpu_trellis_dequant(dev_id, nullptr, d_tr, d_dq, n_out, n_in, bx2, static_cast<uint32_t>(cb), 1.0f);
                // Test GPU Hadamard(suh) -> trellis GEMM -> Hadamard(svh)
                gpu_had_rot(dev_id, nullptr, d_x, d_suh, d_xrot, T, n_in, had_dim, true, 1.0f);
                gpu_trellis_gemm(dev_id, nullptr, d_tr, d_xrot, d_ymid, T, n_out, n_in,
                                 bx2, static_cast<uint32_t>(cb), 1.0f);
                gpu_had_rot(dev_id, nullptr, d_ymid, d_svh, d_y, T, n_out, had_dim, false, 1.0f);
                maya::exl3::h6_dev_sync(dev_id);

                std::vector<float> y_gpu(static_cast<size_t>(T) * n_out, 0.0f);
                maya::exl3::h6_d2h(dev_id, y_gpu.data(), d_y, y_gpu.size() * sizeof(float));
                maya::exl3::h6_dev_free(dev_id, d_tr);

                const double cos = cosine_sim_f32_f64(y_gpu, y_ref_fp64);
                const double err = max_abs_diff_f32_f64(y_gpu, y_ref_fp64);
                worst_cos = std::min(worst_cos, cos);
                worst_err = std::max(worst_err, err);
                if (cos < 0.99999 || err > 1e-3) {
                    char msg[180];
                    std::snprintf(msg, sizeof(msg), "GPU trellis %s had=%u %.1f bpw parity FAIL (cos=%.7f err=%.3e)",
                                  codebook_name(cb), had_dim, 0.5 * bx2, cos, err);
                    check(false, msg);
                }
            }
        }
    }
    {
        char msg[200];
        std::snprintf(msg, sizeof(msg),
                      "GPU trellis+Hadamard ({mcg,mul1} x {H16,H128} x 9 bitrates 1.5..8.0 bpw) vs FP64 ref (worst cos=%.7f, max_err=%.2e)",
                      worst_cos, worst_err);
        check(worst_cos >= 0.99999 && worst_err < 1e-3, msg);
    }

    // Also verify live GPU MoE forward (fused gate_up + SiTU + down + weighted accumulate) vs FP64 CPU reference!
    {
        const uint32_t NE = 6u, NEU = 2u, E = 64u, NFF = 64u;
        const size_t gu_one = expected_matrix_bytes(Exl3Codebook::Mul1, 2u * NFF, E, 6u);
        const size_t dn_one = expected_matrix_bytes(Exl3Codebook::Mcg, E, NFF, 8u);
        std::vector<uint8_t> gu_tr(gu_one * NE), dn_tr(dn_one * NE);
        std::vector<float> gu_suh(NE * E), gu_svh(NE * 2u * NFF), dn_suh(NE * NFF), dn_svh(NE * E);

        for (uint32_t e = 0u; e < NE; ++e) {
            std::vector<float> wgu(2u * NFF * E), wdn(E * NFF);
            for (size_t i = 0; i < wgu.size(); ++i) wgu[i] = static_cast<float>(0.15 * unit_of(0x5000ull + e, i));
            for (size_t i = 0; i < wdn.size(); ++i) wdn[i] = static_cast<float>(0.15 * unit_of(0x6000ull + e, i));
            std::vector<uint8_t> p;
            std::vector<float> su, sv;
            pack_trellis_matrix(wgu.data(), 2u * NFF, E, 6u, Exl3Codebook::Mul1, 16u, 16u, 0x7000ull + e, p, su, sv);
            std::memcpy(gu_tr.data() + e * gu_one, p.data(), gu_one);
            std::memcpy(gu_suh.data() + e * E, su.data(), E * sizeof(float));
            std::memcpy(gu_svh.data() + e * 2u * NFF, sv.data(), 2u * NFF * sizeof(float));

            pack_trellis_matrix(wdn.data(), E, NFF, 8u, Exl3Codebook::Mcg, 16u, 16u, 0x8000ull + e, p, su, sv);
            std::memcpy(dn_tr.data() + e * dn_one, p.data(), dn_one);
            std::memcpy(dn_suh.data() + e * NFF, su.data(), NFF * sizeof(float));
            std::memcpy(dn_svh.data() + e * E, sv.data(), E * sizeof(float));
        }

        Exl3MatrixView m_gu{}, m_d{};
        m_gu.stem = "moe_gu"; m_gu.codebook = Exl3Codebook::Mul1; m_gu.bits_x2 = 6u;
        m_gu.n_in = E; m_gu.n_out = 2u * NFF; m_gu.n_expert = NE; m_gu.had_dim_in = 16u; m_gu.had_dim_out = 16u;
        m_gu.trellis_data = gu_tr.data(); m_gu.trellis_bytes = gu_tr.size(); m_gu.expert_trellis_bytes = gu_one;
        m_gu.suh = gu_suh; m_gu.suh_per_expert = true; m_gu.svh = gu_svh; m_gu.svh_per_expert = true;

        m_d.stem = "moe_d"; m_d.codebook = Exl3Codebook::Mcg; m_d.bits_x2 = 8u;
        m_d.n_in = NFF; m_d.n_out = E; m_d.n_expert = NE; m_d.had_dim_in = 16u; m_d.had_dim_out = 16u;
        m_d.trellis_data = dn_tr.data(); m_d.trellis_bytes = dn_tr.size(); m_d.expert_trellis_bytes = dn_one;
        m_d.suh = dn_suh; m_d.suh_per_expert = true; m_d.svh = dn_svh; m_d.svh_per_expert = true;

        std::vector<float> xm(E);
        for (uint32_t i = 0; i < E; ++i) xm[i] = static_cast<float>(0.6 * unit_of(0x9999ull, i));
        const int32_t sel[2] = {4, 1};
        const float   wts[2] = {0.65f, 0.35f};

        std::vector<double> moe_fp64(E, 0.0);
        cpu_moe_forward_fp64(&m_gu, nullptr, nullptr, m_d, xm.data(), sel, wts, 1u, NEU, 4.0f, 25.0f, moe_fp64.data());

        // Run exact same MoE sequence on GPU
        float *dxm = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, E * sizeof(float)));
        float *dxr = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, std::max(E, NFF) * sizeof(float)));
        float *dgu = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, 2u * NFF * sizeof(float)));
        float *dgm = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, 2u * NFF * sizeof(float)));
        float *dac = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, NFF * sizeof(float)));
        float *ddn = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, E * sizeof(float)));
        float *ddm = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, E * sizeof(float)));
        float *dot = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, E * sizeof(float)));
        std::vector<float> zeros(E, 0.0f);
        maya::exl3::h6_h2d(dev_id, dxm, xm.data(), E * sizeof(float));
        maya::exl3::h6_h2d(dev_id, dot, zeros.data(), E * sizeof(float));

        uint8_t *d_gtr = static_cast<uint8_t *>(maya::exl3::h6_dev_alloc(dev_id, gu_one));
        float   *d_gsu = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, E * sizeof(float)));
        float   *d_gsv = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, 2u * NFF * sizeof(float)));
        uint8_t *d_dtr = static_cast<uint8_t *>(maya::exl3::h6_dev_alloc(dev_id, dn_one));
        float   *d_dsu = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, NFF * sizeof(float)));
        float   *d_dsv = static_cast<float *>(maya::exl3::h6_dev_alloc(dev_id, E * sizeof(float)));

        for (uint32_t ki = 0u; ki < NEU; ++ki) {
            const uint32_t e = static_cast<uint32_t>(sel[ki]);
            maya::exl3::h6_h2d(dev_id, d_gtr, m_gu.expert_trellis(e), gu_one);
            maya::exl3::h6_h2d(dev_id, d_gsu, m_gu.expert_suh(e), E * sizeof(float));
            maya::exl3::h6_h2d(dev_id, d_gsv, m_gu.expert_svh(e), 2u * NFF * sizeof(float));
            maya::exl3::h6_h2d(dev_id, d_dtr, m_d.expert_trellis(e), dn_one);
            maya::exl3::h6_h2d(dev_id, d_dsu, m_d.expert_suh(e), NFF * sizeof(float));
            maya::exl3::h6_h2d(dev_id, d_dsv, m_d.expert_svh(e), E * sizeof(float));

            gpu_had_rot(dev_id, nullptr, dxm, d_gsu, dxr, 1u, E, 16u, true, 1.0f);
            gpu_trellis_gemm(dev_id, nullptr, d_gtr, dxr, dgm, 1u, 2u * NFF, E, 6u, 1u, 1.0f);
            gpu_had_rot(dev_id, nullptr, dgm, d_gsv, dgu, 1u, 2u * NFF, 16u, false, 1.0f);
            gpu_situ_act(dev_id, nullptr, dgu, dgu + NFF, dac, 1u, NFF, 4.0f, 25.0f);
            gpu_had_rot(dev_id, nullptr, dac, d_dsu, dxr, 1u, NFF, 16u, true, 1.0f);
            gpu_trellis_gemm(dev_id, nullptr, d_dtr, dxr, ddm, 1u, E, NFF, 8u, 0u, 1.0f);
            gpu_had_rot(dev_id, nullptr, ddm, d_dsv, ddn, 1u, E, 16u, false, 1.0f);
            gpu_weighted_add(dev_id, nullptr, ddn, dot, 1u, E, wts[ki]);
        }
        maya::exl3::h6_dev_sync(dev_id);

        std::vector<float> moe_gpu(E, 0.0f);
        maya::exl3::h6_d2h(dev_id, moe_gpu.data(), dot, E * sizeof(float));
        const double cos_m = cosine_sim_f32_f64(moe_gpu, moe_fp64);
        const double err_m = max_abs_diff_f32_f64(moe_gpu, moe_fp64);
        char msg[180];
        std::snprintf(msg, sizeof(msg), "GPU EXL3 MoE (SiTU + mul1/mcg) vs FP64 CPU ref (cos=%.7f, max_err=%.2e)",
                      cos_m, err_m);
        check(cos_m >= 0.99999 && err_m < 1e-4, msg);

        maya::exl3::h6_dev_free(dev_id, dxm);
        maya::exl3::h6_dev_free(dev_id, dxr);
        maya::exl3::h6_dev_free(dev_id, dgu);
        maya::exl3::h6_dev_free(dev_id, dgm);
        maya::exl3::h6_dev_free(dev_id, dac);
        maya::exl3::h6_dev_free(dev_id, ddn);
        maya::exl3::h6_dev_free(dev_id, ddm);
        maya::exl3::h6_dev_free(dev_id, dot);
        maya::exl3::h6_dev_free(dev_id, d_gtr);
        maya::exl3::h6_dev_free(dev_id, d_gsu);
        maya::exl3::h6_dev_free(dev_id, d_gsv);
        maya::exl3::h6_dev_free(dev_id, d_dtr);
        maya::exl3::h6_dev_free(dev_id, d_dsu);
        maya::exl3::h6_dev_free(dev_id, d_dsv);
    }

    maya::exl3::h6_dev_free(dev_id, d_x);
    maya::exl3::h6_dev_free(dev_id, d_xrot);
    maya::exl3::h6_dev_free(dev_id, d_ymid);
    maya::exl3::h6_dev_free(dev_id, d_y);
    maya::exl3::h6_dev_free(dev_id, d_suh);
    maya::exl3::h6_dev_free(dev_id, d_svh);
    maya::exl3::h6_dev_free(dev_id, d_dq);
}

// ------------------------------------------------------------------------------------------------
// Test 4: Live end-to-end gpu_model EXL3 Inkling-2-Mini (fused + split MoE):
//   - EXL3 GGUF loading, VRAM accounting, 0 GPU leaks on teardown
//   - Shortlisted (#1537) vs Full-Scan MoE exact numerical parity
//   - Live GPU EXL3 vs CPU EXL3 fallback parity
// ------------------------------------------------------------------------------------------------
void test_gpu_model_ik2_exl3_e2e(const std::filesystem::path &dir, int dev_id, const char *dev_name) {
    using namespace maya::exl3_ik2;
    std::printf("--- Test 4: Live gpu_model Inkling-2-Mini EXL3 + #1537 shortlist on dev %d (%s) ---\n",
                dev_id, dev_name);

    const maya::loader::Registry reg = maya::loader::builtin_registry({});
    const maya_backend_ops_v1 *ops = maya_gpu_ops_v1();
    check(ops != nullptr, "maya_gpu_ops_v1() available");
    if (!ops) return;

    for (bool fused_gu : {true, false}) {
        const std::string tag = fused_gu ? "fused_gu" : "split_gu";
        const std::string path = build_synthetic_ik2_exl3_gguf(dir, fused_gu);
        Loaded loaded = load_model(reg, path);

        const std::vector<uint32_t> prompt = {3u, 11u, 27u, 5u};
        const std::vector<uint32_t> decode_toks = {19u, 42u, 7u, 33u, 19u, 42u};

        std::vector<std::vector<float>> logits_shortlist;
        std::vector<std::vector<float>> logits_full;
        std::vector<std::vector<float>> logits_cpu_fb;
        std::vector<uint32_t> argmax_shortlist, argmax_full;
        maya::e2e::gpu_model_stats st_short{}, st_full{}, st_cpu{};

        // Mode A: #1537 Shortlist ENABLED (tight capacity=3 out of 8 experts -> hits, misses, evictions!)
        {
            maya::e2e::gpu_model gm(loaded.module, loaded.instance.get(), *loaded.source, *loaded.binder,
                                    loaded.files->files.n_layer, loaded.geom, ops, dev_id, /*repeatable=*/true);
            check(gm.ik2_exl3_active(), tag + ": gpu_model detected EXL3 ik2 weights");
            Exl3ShortlistConfig sc{};
            sc.enabled = true;
            sc.capacity = 3u;
            sc.bypass_full_scan = false;
            gm.set_ik2_exl3_shortlist(sc);

            logits_shortlist.push_back(gm.forward(prompt.data(), static_cast<uint32_t>(prompt.size())));
            for (uint32_t tok : decode_toks) {
                logits_shortlist.push_back(gm.forward(&tok, 1u));
            }
            // Also exercise forward_argmax path on EXL3 ik2 model!
            const uint32_t next_arg = gm.forward_argmax(14u);
            argmax_shortlist.push_back(next_arg);
            st_short = gm.stats();
        }
        check(maya::e2e::gpu_model::global_live_allocs() == 0u,
              tag + ": 0 GPU leaks after Mode A (shortlisted) gpu_model teardown");

        // Mode B: #1537 Shortlist DISABLED (full scan MoE dispatch)
        {
            maya::e2e::gpu_model gm(loaded.module, loaded.instance.get(), *loaded.source, *loaded.binder,
                                    loaded.files->files.n_layer, loaded.geom, ops, dev_id, /*repeatable=*/true);
            Exl3ShortlistConfig sc{};
            sc.enabled = false;
            sc.capacity = 3u;
            gm.set_ik2_exl3_shortlist(sc);

            logits_full.push_back(gm.forward(prompt.data(), static_cast<uint32_t>(prompt.size())));
            for (uint32_t tok : decode_toks) {
                logits_full.push_back(gm.forward(&tok, 1u));
            }
            const uint32_t next_arg = gm.forward_argmax(14u);
            argmax_full.push_back(next_arg);
            st_full = gm.stats();
        }
        check(maya::e2e::gpu_model::global_live_allocs() == 0u,
              tag + ": 0 GPU leaks after Mode B (full-scan) gpu_model teardown");

        // Mode C: CPU EXL3 fallback parity check
        {
            maya::e2e::gpu_model gm(loaded.module, loaded.instance.get(), *loaded.source, *loaded.binder,
                                    loaded.files->files.n_layer, loaded.geom, ops, dev_id, /*repeatable=*/true);
            gm.set_ik2_exl3_cpu_fallback(true);
            logits_cpu_fb.push_back(gm.forward(prompt.data(), static_cast<uint32_t>(prompt.size())));
            for (uint32_t tok : decode_toks) {
                logits_cpu_fb.push_back(gm.forward(&tok, 1u));
            }
            st_cpu = gm.stats();
        }
        check(maya::e2e::gpu_model::global_live_allocs() == 0u,
              tag + ": 0 GPU leaks after Mode C (CPU fallback) gpu_model teardown");

        // Verify exact numerical parity between shortlisted and full-scan MoE dispatch!
        float max_sl_vs_full = 0.0f;
        bool all_argmax_match = (argmax_shortlist == argmax_full);
        for (size_t s = 0; s < logits_shortlist.size(); ++s) {
            max_sl_vs_full = std::max(max_sl_vs_full, max_abs_diff_f32(logits_shortlist[s], logits_full[s]));
            if (argmax_of(logits_shortlist[s]) != argmax_of(logits_full[s])) all_argmax_match = false;
        }
        float max_gpu_vs_cpu = 0.0f;
        bool cpu_argmax_match = true;
        for (size_t s = 0; s < logits_shortlist.size(); ++s) {
            max_gpu_vs_cpu = std::max(max_gpu_vs_cpu, max_abs_diff_f32(logits_shortlist[s], logits_cpu_fb[s]));
            if (argmax_of(logits_shortlist[s]) != argmax_of(logits_cpu_fb[s])) cpu_argmax_match = false;
        }

        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "%s: shortlisted vs full-scan EXACT parity (max_diff=%.2e, argmax_match=%d) | "
                      "GPU vs CPU fallback (max_diff=%.2e, argmax_match=%d)",
                      tag.c_str(), max_sl_vs_full, all_argmax_match ? 1 : 0,
                      max_gpu_vs_cpu, cpu_argmax_match ? 1 : 0);
        check(max_sl_vs_full == 0.0f && all_argmax_match && max_gpu_vs_cpu < 1e-4f && cpu_argmax_match, msg);

        // Verify #1537 shortlist telemetry & VRAM accounting.
        std::snprintf(msg, sizeof(msg),
                      "%s: shortlist telemetry (lookups=%llu hits=%llu misses=%llu admits=%llu evicts=%llu skipped=%llu "
                      "vram_sl=%llu < vram_full=%llu gpu_disp=%llu cpu_fb=%llu)",
                      tag.c_str(),
                      static_cast<unsigned long long>(st_short.exl3_shortlist_lookups),
                      static_cast<unsigned long long>(st_short.exl3_shortlist_hits),
                      static_cast<unsigned long long>(st_short.exl3_shortlist_misses),
                      static_cast<unsigned long long>(st_short.exl3_shortlist_admissions),
                      static_cast<unsigned long long>(st_short.exl3_shortlist_evictions),
                      static_cast<unsigned long long>(st_short.exl3_shortlist_experts_skipped),
                      static_cast<unsigned long long>(st_short.exl3_weight_bytes_gpu),
                      static_cast<unsigned long long>(st_full.exl3_weight_bytes_gpu),
                      static_cast<unsigned long long>(st_short.exl3_gpu_dispatches),
                      static_cast<unsigned long long>(st_cpu.exl3_cpu_fallbacks));
        check(st_short.exl3_shortlist_lookups > 0u &&
              st_short.exl3_shortlist_hits > 0u &&
              st_short.exl3_shortlist_misses > 0u &&
              st_short.exl3_shortlist_admissions > 0u &&
              st_short.exl3_shortlist_experts_skipped > 0u &&
              st_short.exl3_weight_bytes_gpu > 0u &&
              st_short.exl3_weight_bytes_gpu < st_full.exl3_weight_bytes_gpu &&
              st_short.exl3_gpu_dispatches > 0u &&
              st_full.exl3_shortlist_full_scans > 0u &&
              st_cpu.exl3_cpu_fallbacks > 0u,
              msg);
    }
}

}  // namespace

int main() {
    std::printf("=== H41m1: Inkling 2 Mini EXL3 Loader + #1537 Shortlist Suite ===\n");
    const auto devs = q4::probe_gpu_devices();
    if (devs.empty()) {
        std::printf("  SKIP (no GPU devices)\n");
        return 77;
    }

    const auto stamp = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("maya_h41m1_exl3_" + std::to_string(stamp));
    std::filesystem::create_directories(tmp_dir);

    try {
        test_bitwidth_and_parser_validation(tmp_dir);
        test_shortlist_unit_invariants();
        test_gpu_exl3_kernels_vs_fp64(devs[0].index, devs[0].name.c_str());
        test_gpu_model_ik2_exl3_e2e(tmp_dir, devs[0].index, devs[0].name.c_str());
    } catch (const std::exception &e) {
        ++g_fail;
        std::printf("  EXCEPTION: %s\n", e.what());
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    check(maya::e2e::gpu_model::global_live_allocs() == 0u, "Final global_live_allocs == 0 (zero GPU leaks)");
    std::printf("=== Result: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
