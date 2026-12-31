// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// Wave W5 (MiniMax-M3.1-Flash) CPU end-to-end multi-layer reference test.
// Verifies real minimax-m3 GGUF tensor map (dense lead + MoE layers, MSA
// block-sparse attention + 4-head indexer, Gemma RMSNorm, partial RoPE,
// SwiGLU-OAI, Hadamard-rotated FP4 KV), EXL3/MXFP8 quant codec hooks,
// DSpark MXFP8 drafter hook, 3+ GPU decode pipeline hook, and on-demand vision.

#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/kv_cache.h"
#include "include/maya/multi_gpu.h"
#include "include/maya/quant_registry.h"
#include "include/maya/vision_lend.h"
#include "../../models/mm3/src/tensor_map.h"
#include "q4_gguf.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" const maya_module_v1 *q4_test_fixture_mm3_entry(uint32_t);

namespace {

void require(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error("w5 mm3 cpu test failed: " + what);
}

uint64_t fnv1a(const std::string & s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

double unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x243f6a8885a308d3ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

struct TensorDef {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_f32_tensor(const std::string & name, const std::vector<int64_t> & ne) {
    TensorDef t;
    t.name = name;
    t.ne = ne;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    const uint64_t seed = fnv1a(name);
    const double s = ne.size() == 1 ? 0.08 : 0.4 / std::sqrt(static_cast<double>(ne[0]));
    t.bytes.resize(static_cast<size_t>(n) * 4);
    for (int64_t i = 0; i < n; ++i) {
        float v = static_cast<float>(s * unit_of(seed, static_cast<size_t>(i)));
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        for (int b = 0; b < 4; ++b) t.bytes[static_cast<size_t>(i) * 4 + b] = static_cast<uint8_t>((bits >> (8 * b)) & 0xff);
    }
    return t;
}

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t count = 0;
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_f32(float v) { uint32_t bits; std::memcpy(&bits, &v, 4); put_u32(bits); }
    void put_str(const std::string & s) { put_u64(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void u32(const std::string & k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string & k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string & k, const std::string & v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void bool_array(const std::string & k, const std::vector<uint8_t> & vals) {
        put_str(k); put_u32(9); put_u32(7); put_u64(vals.size());
        for (uint8_t v : vals) bytes.push_back(v ? 1 : 0);
        ++count;
    }
};

std::vector<uint8_t> make_gguf(const KvWriter & kv, const std::vector<TensorDef> & tensors, uint64_t align = 32) {
    KvWriter k = kv;
    k.u32("general.alignment", static_cast<uint32_t>(align));
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    auto put_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    put_u32(0x46554747u); put_u32(3); put_u64(tensors.size()); put_u64(k.count);
    out.insert(out.end(), k.bytes.begin(), k.bytes.end());
    uint64_t offset = 0;
    for (const TensorDef & t : tensors) {
        put_u64(t.name.size()); out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type); put_u64(offset);
        offset += (t.bytes.size() + align - 1) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const TensorDef & t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    return out;
}

void write_file(const std::string & path, const std::vector<uint8_t> & bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) throw std::runtime_error("short write " + path);
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x4d33u;
        path = std::filesystem::temp_directory_path() / ("maya_w5_mm3_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const std::string & name) const { return (path / name).string(); }
};

struct Mm3Shape {
    uint32_t n_layer = 4, lead_dense = 1;
    uint32_t E = 64, H = 4, KVH = 4, HD = 16, ROT = 8;
    uint32_t idx_heads = 4, idx_dim = 16, block_size = 4, top_k = 2;
    uint32_t NE = 8, NEU = 2, FD = 32, FE = 24, FS = 16, V = 64;
};

void build_mm3_gguf(const Mm3Shape & s, const std::string & path, bool omit_blk1_router = false) {
    KvWriter kv;
    kv.str("general.architecture", "minimax-m3");
    kv.str("maya.meta_prefix", "minimax-m3");
    kv.u32("minimax-m3.block_count", s.n_layer);
    kv.u32("minimax-m3.leading_dense_block_count", s.lead_dense);
    kv.u32("minimax-m3.embedding_length", s.E);
    kv.u32("minimax-m3.attention.head_count", s.H);
    kv.u32("minimax-m3.attention.head_count_kv", s.KVH);
    kv.u32("minimax-m3.attention.key_length", s.HD);
    kv.u32("minimax-m3.rope.dimension_count", s.ROT);
    kv.f32("minimax-m3.rope.freq_base", 5000000.0f);
    kv.f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.u32("minimax-m3.attention.indexer.head_count", s.idx_heads);
    kv.u32("minimax-m3.attention.indexer.key_length", s.idx_dim);
    kv.u32("minimax-m3.attention.indexer.block_size", s.block_size);
    kv.u32("minimax-m3.attention.indexer.top_k", s.top_k);
    kv.u32("minimax-m3.expert_count", s.NE);
    kv.u32("minimax-m3.expert_used_count", s.NEU);
    kv.u32("minimax-m3.feed_forward_length", s.FD);
    kv.u32("minimax-m3.expert_feed_forward_length", s.FE);
    kv.u32("minimax-m3.expert_shared_feed_forward_length", s.FS);
    kv.f32("minimax-m3.expert_weights_scale", 1.0f);
    kv.u32("minimax-m3.vocab_size", s.V);
    kv.str("minimax-m3.kv_format", "fp4_hadamard");
    kv.bool_array("maya.layer_is_recurrent", std::vector<uint8_t>(s.n_layer, 0));
    kv.bool_array("maya.layer_is_side", std::vector<uint8_t>(s.n_layer, 0));

    std::vector<TensorDef> ts;
    const int64_t E = s.E, Q = static_cast<int64_t>(s.H) * s.HD, KV = static_cast<int64_t>(s.KVH) * s.HD;
    const int64_t IQ = static_cast<int64_t>(s.idx_heads) * s.idx_dim;
    ts.push_back(make_f32_tensor("token_embd.weight", {E, s.V}));
    ts.push_back(make_f32_tensor("output_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output.weight", {E, s.V}));

    for (uint32_t il = 0; il < s.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "attn_q.weight", {E, Q}));
        ts.push_back(make_f32_tensor(p + "attn_k.weight", {E, KV}));
        ts.push_back(make_f32_tensor(p + "attn_v.weight", {E, KV}));
        ts.push_back(make_f32_tensor(p + "attn_output.weight", {Q, E}));
        ts.push_back(make_f32_tensor(p + "attn_q_norm.weight", {s.HD}));
        ts.push_back(make_f32_tensor(p + "attn_k_norm.weight", {s.HD}));
        // Use canonical name on even layers and alias on odd layers to test both.
        if ((il & 1u) == 0) {
            ts.push_back(make_f32_tensor(p + "indexer.q_proj.weight", {E, IQ}));
            ts.push_back(make_f32_tensor(p + "indexer.k_proj.weight", {E, s.idx_dim}));
        } else {
            ts.push_back(make_f32_tensor(p + "attn_indexer_q.weight", {E, IQ}));
            ts.push_back(make_f32_tensor(p + "attn_indexer_k.weight", {E, s.idx_dim}));
        }
        if (il < s.lead_dense) {
            ts.push_back(make_f32_tensor(p + "ffn_gate.weight", {E, s.FD}));
            ts.push_back(make_f32_tensor(p + "ffn_up.weight", {E, s.FD}));
            ts.push_back(make_f32_tensor(p + "ffn_down.weight", {s.FD, E}));
        } else {
            if (!(omit_blk1_router && il == 1)) {
                ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, s.NE}));
            }
            ts.push_back(make_f32_tensor(p + "exp_probs_b.bias", {s.NE}));
            ts.push_back(make_f32_tensor(p + "ffn_gate_exps.weight", {E, s.FE, s.NE}));
            ts.push_back(make_f32_tensor(p + "ffn_up_exps.weight", {E, s.FE, s.NE}));
            ts.push_back(make_f32_tensor(p + "ffn_down_exps.weight", {s.FE, E, s.NE}));
            ts.push_back(make_f32_tensor(p + "ffn_gate_shexp.weight", {E, s.FS}));
            ts.push_back(make_f32_tensor(p + "ffn_up_shexp.weight", {E, s.FS}));
            ts.push_back(make_f32_tensor(p + "ffn_down_shexp.weight", {s.FS, E}));
        }
    }
    write_file(path, make_gguf(kv, ts));
}

class Mm3CpuRunner {
public:
    Mm3CpuRunner(const maya::mm3::real_config & cfg, const maya::loader::role_binder & binder)
        : cfg_(cfg), binder_(binder), ki_cache_(cfg.n_layer) {
        kv_.reserve(cfg.n_layer);
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            kv_.push_back(std::make_unique<maya::kv::Store>(maya::mm3::make_kv_config(cfg_, 8, true, 1u << 20)));
        }
    }

    void reset() {
        pos_ = 0;
        for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
            kv_[il] = std::make_unique<maya::kv::Store>(maya::mm3::make_kv_config(cfg_, 8, true, 1u << 20));
            ki_cache_[il].clear();
        }
    }

    const maya::kv::Store & kv_store(uint32_t il) const { return *kv_[il]; }

    std::vector<float> forward(const uint32_t * tokens, uint32_t T,
                               std::vector<int32_t> * last_selected = nullptr,
                               std::vector<float> * last_tap = nullptr) {
        const uint32_t E = cfg_.n_embd, H = cfg_.n_head, HD = cfg_.head_dim, ID = cfg_.indexer_dim;
        const uint32_t IH = cfg_.indexer_heads, Q = H * HD, KV = cfg_.n_kv_head * HD, V = cfg_.n_vocab;
        const float * emb_w = f32_ptr(0, maya::mm3::w_tok_embd);
        std::vector<float> x(static_cast<size_t>(T) * E);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(x.data() + static_cast<size_t>(t) * E, emb_w + static_cast<size_t>(tokens[t]) * E,
                        E * sizeof(float));
        }

        std::vector<int32_t> pos4(static_cast<size_t>(T) * 4, 0);
        for (uint32_t t = 0; t < T; ++t) pos4[static_cast<size_t>(t) * 4] = static_cast<int32_t>(pos_ + t);

        for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
            // Gemma RMSNorm + partial RoPE on residual.
            std::vector<float> xn(static_cast<size_t>(T) * E);
            {
                maya_norm_rope_desc nd{};
                nd.struct_size = sizeof nd; nd.layer = il; nd.rows = T; nd.cols = E;
                nd.norm_kind = MAYA_NORM_GEMMA_RMS; nd.rope_kind = MAYA_ROPE_PARTIAL;
                nd.partial_rotary_dim = cfg_.n_rot; nd.eps = cfg_.rms_eps;
                nd.rope_theta = cfg_.rope_theta; nd.rope_freq_scale = 1.0f; nd.scale = 1.0f;
                nd.x = x.data(); nd.weight = f32_ptr(il, maya::mm3::w_attn_norm);
                nd.positions = pos4.data(); nd.out = xn.data();
                require(maya_core_ref_norm_rope(&nd) == 0, "gemma norm + partial rope");
            }

            std::vector<float> q = matmul(xn, T, E, f32_ptr(il, maya::mm3::w_attn_q), Q);
            std::vector<float> k = matmul(xn, T, E, f32_ptr(il, maya::mm3::w_attn_k), KV);
            std::vector<float> v = matmul(xn, T, E, f32_ptr(il, maya::mm3::w_attn_v), KV);

            // 4-head indexer: average 4 indexer query heads into [T, idx_dim] for core MSA block.
            std::vector<float> iq_multi = matmul(xn, T, E, f32_ptr(il, maya::mm3::w_indexer_q), IH * ID);
            std::vector<float> iq(static_cast<size_t>(T) * ID, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t d = 0; d < ID; ++d) {
                    double acc = 0.0;
                    for (uint32_t ih = 0; ih < IH; ++ih)
                        acc += iq_multi[(static_cast<size_t>(t) * IH + ih) * ID + d];
                    iq[static_cast<size_t>(t) * ID + d] = static_cast<float>(acc / IH);
                }
            }
            std::vector<float> ik = matmul(xn, T, E, f32_ptr(il, maya::mm3::w_indexer_k), ID);

            // Append Hadamard-rotated FP4 KV rows (with ring eviction -> spill tier) and index keys.
            for (uint32_t t = 0; t < T; ++t) {
                kv_[il]->append(k.data() + static_cast<size_t>(t) * KV, v.data() + static_cast<size_t>(t) * KV);
            }
            ki_cache_[il].insert(ki_cache_[il].end(), ik.begin(), ik.end());

            const uint32_t seq = pos_ + T;
            std::vector<float> k_seq(static_cast<size_t>(seq) * KV);
            std::vector<float> v_seq(static_cast<size_t>(seq) * KV);
            for (uint32_t p = 0; p < seq; ++p) {
                kv_[il]->fetch(p, k_seq.data() + static_cast<size_t>(p) * KV,
                               v_seq.data() + static_cast<size_t>(p) * KV);
            }

            // Run MSA block-sparse attention via core reference block.
            std::vector<float> attn_ctx(static_cast<size_t>(T) * Q, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t abs_p = pos_ + t;
                std::vector<float> q_pad(static_cast<size_t>(abs_p + 1) * Q, 0.0f);
                std::vector<float> qi_pad(static_cast<size_t>(abs_p + 1) * ID, 0.0f);
                std::memcpy(q_pad.data() + static_cast<size_t>(abs_p) * Q, q.data() + static_cast<size_t>(t) * Q,
                            Q * sizeof(float));
                std::memcpy(qi_pad.data() + static_cast<size_t>(abs_p) * ID, iq.data() + static_cast<size_t>(t) * ID,
                            ID * sizeof(float));
                std::vector<float> out_pad(static_cast<size_t>(abs_p + 1) * Q, 0.0f);
                std::vector<int32_t> sel(static_cast<size_t>(abs_p + 1) * cfg_.msa_top_k, -1);
                maya_msa_desc md{};
                md.struct_size = sizeof md; md.layer = il; md.tokens = abs_p + 1;
                md.n_head = H; md.head_dim = HD; md.block_size = cfg_.msa_block_size;
                md.top_k = cfg_.msa_top_k; md.causal = 1; md.indexer_dim = ID;
                md.write_selected = 1;
                md.q = q_pad.data(); md.k = k_seq.data(); md.v = v_seq.data();
                md.q_idx = qi_pad.data(); md.k_idx = ki_cache_[il].data();
                md.out = out_pad.data(); md.selected = sel.data();
                require(maya_core_ref_msa(&md) == 0, "msa ref");
                std::memcpy(attn_ctx.data() + static_cast<size_t>(t) * Q,
                            out_pad.data() + static_cast<size_t>(abs_p) * Q, Q * sizeof(float));
                if (last_selected && il == cfg_.n_layer - 1 && t == T - 1) {
                    last_selected->assign(sel.data() + static_cast<size_t>(abs_p) * cfg_.msa_top_k,
                                          sel.data() + static_cast<size_t>(abs_p + 1) * cfg_.msa_top_k);
                }
            }
            std::vector<float> ao = matmul(attn_ctx, T, Q, f32_ptr(il, maya::mm3::w_attn_output), E);
            for (size_t i = 0; i < x.size(); ++i) x[i] += ao[i];

            // FFN Gemma norm + SwiGLU-OAI (dense lead or MoE + shared expert).
            std::vector<float> fn(static_cast<size_t>(T) * E);
            {
                maya_norm_rope_desc nd{};
                nd.struct_size = sizeof nd; nd.layer = il; nd.rows = T; nd.cols = E;
                nd.norm_kind = MAYA_NORM_GEMMA_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = cfg_.rms_eps;
                nd.scale = 1.0f; nd.x = x.data(); nd.weight = f32_ptr(il, maya::mm3::w_ffn_norm); nd.out = fn.data();
                require(maya_core_ref_norm_rope(&nd) == 0, "ffn gemma norm");
            }

            if (!cfg_.is_moe(il)) {
                const uint32_t FD = cfg_.n_ff_dense;
                std::vector<float> g = matmul(fn, T, E, f32_ptr(il, maya::mm3::w_ffn_gate), FD);
                std::vector<float> u = matmul(fn, T, E, f32_ptr(il, maya::mm3::w_ffn_up), FD);
                std::vector<float> act(static_cast<size_t>(T) * FD);
                apply_swiglu_oai(il, T, FD, g.data(), u.data(), act.data());
                std::vector<float> d = matmul(act, T, FD, f32_ptr(il, maya::mm3::w_ffn_down), E);
                for (size_t i = 0; i < x.size(); ++i) x[i] += d[i];
            } else {
                const uint32_t NE = cfg_.n_expert, NEU = cfg_.n_expert_used, FE = cfg_.n_ff_exp, FS = cfg_.n_ff_shared;
                std::vector<float> rlog = matmul(fn, T, E, f32_ptr(il, maya::mm3::w_ffn_gate_inp), NE);
                const float * rbias = f32_ptr(il, maya::mm3::w_exp_probs_b);
                const float * ge = f32_ptr(il, maya::mm3::w_ffn_gate_exps);
                const float * ue = f32_ptr(il, maya::mm3::w_ffn_up_exps);
                const float * de = f32_ptr(il, maya::mm3::w_ffn_down_exps);
                std::vector<float> sg = matmul(fn, T, E, f32_ptr(il, maya::mm3::w_ffn_gate_shexp), FS);
                std::vector<float> su = matmul(fn, T, E, f32_ptr(il, maya::mm3::w_ffn_up_shexp), FS);
                std::vector<float> sact(static_cast<size_t>(T) * FS);
                apply_swiglu_oai(il, T, FS, sg.data(), su.data(), sact.data());
                std::vector<float> sd = matmul(sact, T, FS, f32_ptr(il, maya::mm3::w_ffn_down_shexp), E);

                for (uint32_t t = 0; t < T; ++t) {
                    std::vector<double> sc(NE), pk(NE);
                    for (uint32_t e = 0; e < NE; ++e) {
                        sc[e] = 1.0 / (1.0 + std::exp(-static_cast<double>(rlog[t * NE + e])));
                        pk[e] = sc[e] + static_cast<double>(rbias[e]);
                    }
                    std::vector<uint32_t> ord(NE);
                    for (uint32_t e = 0; e < NE; ++e) ord[e] = e;
                    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                        return pk[a] != pk[b] ? pk[a] > pk[b] : a < b;
                    });
                    double sum = 0.0;
                    for (uint32_t ki = 0; ki < NEU; ++ki) sum += sc[ord[ki]];
                    if (!(sum > 0.0)) sum = 1.0;

                    const float * row = fn.data() + static_cast<size_t>(t) * E;
                    std::vector<double> acc(E, 0.0);
                    for (uint32_t ki = 0; ki < NEU; ++ki) {
                        const uint32_t ex = ord[ki];
                        const double rw = (sc[ex] / sum) * static_cast<double>(cfg_.expert_weights_scale);
                        std::vector<float> eg(FE), eu(FE), eact(FE);
                        for (uint32_t f = 0; f < FE; ++f) {
                            eg[f] = static_cast<float>(dot(ge + (static_cast<size_t>(ex) * FE + f) * E, row, E));
                            eu[f] = static_cast<float>(dot(ue + (static_cast<size_t>(ex) * FE + f) * E, row, E));
                        }
                        apply_swiglu_oai(il, 1, FE, eg.data(), eu.data(), eact.data());
                        const float * dw = de + static_cast<size_t>(ex) * E * FE;
                        for (uint32_t o = 0; o < E; ++o) acc[o] += rw * dot(dw + static_cast<size_t>(o) * FE, eact.data(), FE);
                    }
                    for (uint32_t o = 0; o < E; ++o)
                        x[static_cast<size_t>(t) * E + o] += static_cast<float>(acc[o]) + sd[static_cast<size_t>(t) * E + o];
                }
            }
        }
        pos_ += T;
        if (last_tap) last_tap->assign(x.data() + static_cast<size_t>(T - 1) * E, x.data() + static_cast<size_t>(T) * E);

        std::vector<float> last_n(E);
        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof nd; nd.rows = 1; nd.cols = E;
        nd.norm_kind = MAYA_NORM_GEMMA_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = cfg_.rms_eps; nd.scale = 1.0f;
        nd.x = x.data() + static_cast<size_t>(T - 1) * E; nd.weight = f32_ptr(0, maya::mm3::w_output_norm);
        nd.out = last_n.data();
        require(maya_core_ref_norm_rope(&nd) == 0, "output gemma norm");

        const float * out_w = f32_ptr(0, maya::mm3::w_output);
        std::vector<float> logits(V);
        for (uint32_t v = 0; v < V; ++v) logits[v] = static_cast<float>(dot(out_w + static_cast<size_t>(v) * E, last_n.data(), E));
        return logits;
    }

private:
    void apply_swiglu_oai(uint32_t il, uint32_t rows, uint32_t cols, const float * a, const float * b, float * out) const {
        maya_epilogue_desc ed{};
        ed.struct_size = sizeof ed; ed.layer = il; ed.rows = rows; ed.cols = cols;
        ed.variant = MAYA_EPI_SWIGLU_OAI; ed.alpha = cfg_.swiglu_alpha; ed.beta = cfg_.swiglu_beta;
        ed.clamp_lo = -cfg_.swiglu_limit; ed.clamp_hi = cfg_.swiglu_limit; ed.scale = 1.0f;
        ed.a = a; ed.b = b; ed.out = out;
        require(maya_core_ref_epilogue(&ed) == 0, "swiglu_oai ref");
    }

    static double dot(const float * a, const float * b, uint32_t n) {
        double acc = 0.0;
        for (uint32_t i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        return acc;
    }

    static std::vector<float> matmul(const std::vector<float> & x, uint32_t T, uint32_t in, const float * w, uint32_t out) {
        std::vector<float> y(static_cast<size_t>(T) * out);
        for (uint32_t t = 0; t < T; ++t) {
            const float * xr = x.data() + static_cast<size_t>(t) * in;
            for (uint32_t o = 0; o < out; ++o)
                y[static_cast<size_t>(t) * out + o] = static_cast<float>(dot(w + static_cast<size_t>(o) * in, xr, in));
        }
        return y;
    }

    const float * f32_ptr(uint32_t il, uint32_t role) const {
        const q4::gguf_tensor * t = binder_.find(il, role);
        require(t != nullptr && t->data != nullptr, "missing mm3 role " + std::to_string(role));
        return reinterpret_cast<const float *>(t->data);
    }

    maya::mm3::real_config cfg_;
    const maya::loader::role_binder & binder_;
    std::vector<std::unique_ptr<maya::kv::Store>> kv_;
    std::vector<std::vector<float>> ki_cache_;
    uint32_t pos_ = 0;
};

struct OpRec { uint32_t msa = 0, kv_had = 0, epi_oai = 0, moe = 0; };
int rec_block(maya_step * s, const maya_block_desc * b) {
    if (b->kind == MAYA_MOE) ++static_cast<OpRec *>(s->context)->moe;
    return 0;
}
int rec_norm(maya_step *, const maya_block_desc *, const maya_norm_rope_desc * d) {
    return (d->norm_kind == MAYA_NORM_GEMMA_RMS && d->rope_kind == MAYA_ROPE_PARTIAL) ? 0 : -1;
}
int rec_msa(maya_step * s, const maya_block_desc *, const maya_msa_desc * d) {
    ++static_cast<OpRec *>(s->context)->msa;
    return d->block_size > 0 && d->top_k > 0 ? 0 : -1;
}
int rec_kv(maya_step * s, const maya_block_desc *, const maya_kv_step_desc * d) {
    if (d->format == MAYA_KV_FP4_HADAMARD) ++static_cast<OpRec *>(s->context)->kv_had;
    return 0;
}
int rec_epi(maya_step * s, const maya_block_desc *, const maya_epilogue_desc * d) {
    if (d->variant == MAYA_EPI_SWIGLU_OAI) ++static_cast<OpRec *>(s->context)->epi_oai;
    return 0;
}

void check_exl3_mxfp8_and_pipeline(const maya::mm3::real_config & cfg, const std::vector<float> & tap) {
    require(maya::mm3::quant_hooks_available(), "exl3 + mxfp8 quant hooks registered");
    for (uint32_t fam : {static_cast<uint32_t>(maya::quantreg::exl3), static_cast<uint32_t>(maya::quantreg::mxfp8)}) {
        const auto geom = maya::quantreg::geometry_of(fam);
        require(geom.values_per_block > 0 && geom.bytes_per_block > 0, "quant geometry");
        const uint32_t n_in = geom.values_per_block * 2u;
        const uint32_t n_out = 4u;
        std::vector<float> w(n_in * n_out), x(n_in), y(n_out);
        for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>(0.25 * unit_of(fam + 100u, i));
        for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(0.5 * unit_of(fam + 200u, i));
        const size_t rb = maya::quantreg::row_bytes(fam, n_in);
        std::vector<uint8_t> packed(rb * n_out);
        for (uint32_t o = 0; o < n_out; ++o) {
            require(maya::quantreg::pack_row_ref(fam, w.data() + o * n_in, n_in, packed.data() + o * rb) == 0,
                    "pack row ref");
        }
        require(maya::quantreg::gemv_ref(fam, packed.data(), x.data(), n_in, n_out, y.data()) == 0, "gemv ref");
        for (float v : y) require(std::isfinite(v), "finite quant gemv");
    }

    // DSpark MXFP8 drafter hook.
    const uint32_t taps[1] = {cfg.n_layer - 1};
    maya::draft::Drafter dspark(maya::mm3::make_dspark_mxfp8_config(cfg, taps, 1, 4));
    dspark.begin(5, 13);
    dspark.observe_layer(cfg.n_layer - 1, tap.data());
    uint32_t drafts[4] = {};
    float conf[4] = {};
    require(dspark.propose(4, drafts, conf) == 4, "mm3 dspark propose");
    int32_t argmax[5] = {static_cast<int32_t>(drafts[0]), 9, 10, 11, 12};
    uint32_t acc = 0, out_toks[5] = {};
    require(dspark.verify(drafts, 4, argmax, &acc, out_toks, 5) == 2 && acc == 1 && out_toks[1] == 9,
            "mm3 dspark verify");

    // 3+ GPU decode token pipeline hook (rejects < 3, succeeds for 3 & 4 GPUs).
    const uint64_t lat3[3] = {120000, 140000, 110000};
    const auto p3 = maya::mm3::make_decode_pipeline(cfg, 3, lat3, 4, 15000);
    require(p3.check().empty() && p3.stages == 3 && p3.layer_plan.shards.size() == 3, "3-gpu decode pipeline");
    bool refused_two = false;
    try {
        (void)maya::mm3::make_decode_pipeline(cfg, 2, lat3, 2, 10000);
    } catch (const std::invalid_argument &) {
        refused_two = true;
    }
    require(refused_two, "2-gpu pipeline refused");

    // On-demand vision hook.
    auto sh = maya::mm3::make_vision_shape(cfg);
    sh.patch = 4; sh.merge = 2; sh.min_pixels = 64;
    maya::vision::lend_config lc{0, 64 * 1024, 8 * 1024, 32 * 1024};
    maya::vision::VisionRuntime vrt(0, sh, lc);
    require(vrt.vlend(16 * 1024) == 16 * 1024, "mm3 vision vlend");
    std::vector<uint8_t> rgb(16 * 16 * 3, 96);
    maya::vision::vision_rows rows{};
    std::string err;
    require(vrt.encode({16, 16, 48, rgb.data()}, 0, rows, &err) == 0 && rows.nx == 2 && rows.ny == 2, "mm3 vision encode");
    require(vrt.vreclaim(0) == 16 * 1024, "mm3 vision vreclaim");
}

}  // namespace

int main() {
    try {
        TempDir dir;
        // Exercise the archived model in isolation from the production catalogue.
        maya::loader::Registry reg;
        reg.builtin(
            R"({"schema":1,"id":"mm3","display_name":"MiniMax-M3.1-Flash","module_abi":{"major":1,"minor":0},"formats":["gguf","fitq","exl3"],"gguf_architecture":["minimax_m3"],"module_version":"1.0"})",
            q4_test_fixture_mm3_entry);
        Mm3Shape sh{};
        const std::string path = dir.file("mm3_real.gguf");
        build_mm3_gguf(sh, path);

        auto src = maya::loader::gguf_source::open(path);
        auto files = maya::loader::make_model_files(*src);
        auto mod = reg.open("mm3");
        maya_file_view fv{sizeof fv, "gguf", "minimax-m3", nullptr, nullptr};
        maya_probe_result pr{sizeof pr, 0, nullptr};
        require(mod->probe(&fv, &pr) == 0 && pr.score == 10, "probe minimax-m3");

        auto inst = maya::loader::create(mod, nullptr, &files->files);
        maya_geometry g{sizeof g, 0, 0, 0, 0};
        require(mod->geometry(inst.get(), &g) == 0 && g.layers == sh.n_layer, "geometry");
        auto gv = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, sh.n_layer);
        require(binder.bind(mod, inst.get(), gv) == 0, "bind failed: " + binder.error());

        OpRec rec{};
        maya_step st{sizeof st, 0, sh.n_layer, 4, &rec};
        maya_ops_v1 ops{};
        ops.abi_major = MAYA_OPS_ABI_MAJOR; ops.abi_minor = MAYA_OPS_ABI_MINOR; ops.struct_size = sizeof ops;
        ops.block = rec_block; ops.norm_rope = rec_norm; ops.msa = rec_msa; ops.kv_step = rec_kv; ops.epilogue = rec_epi;
        require(mod->forward(inst.get(), &st, &ops) == 0, "module forward");
        require(rec.msa == sh.n_layer && rec.kv_had == sh.n_layer && rec.epi_oai == sh.n_layer &&
                    rec.moe == sh.n_layer - sh.lead_dense,
                "module forward counts (1 dense lead + 3 MoE)");

        // Run 12-token prefill + 1-token decode (> 2 MSA blocks & > ring_cells=8 so both
        // MSA block dropping AND Hadamard FP4 KV ring eviction/spill are exercised!).
        const auto cfg = maya::mm3::parse_real_metadata(src->view());
        Mm3CpuRunner runner(cfg, binder);
        const uint32_t prefill[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        const uint32_t dec_tok = 13;
        std::vector<int32_t> selected;
        std::vector<float> tap;
        const auto l_pf = runner.forward(prefill, 12);
        const auto l_dec = runner.forward(&dec_tok, 1, &selected, &tap);
        require(selected.size() == sh.top_k && selected[0] >= 0, "msa selected top_k blocks");
        require(runner.kv_store(0).evictions() > 0 && runner.kv_store(0).spill_writes() > 0,
                "hadamard fp4 kv ring evicted and spilled");
        require(runner.kv_store(0).check().empty(), "kv store invariants");

        float lo = l_dec[0], hi = l_dec[0];
        for (float v : l_dec) {
            require(std::isfinite(v), "finite mm3 logits");
            lo = std::min(lo, v); hi = std::max(hi, v);
        }
        require(hi - lo > 1e-5f, "non-constant mm3 logits");

        runner.reset();
        const uint32_t full13[13] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
        const auto l_full = runner.forward(full13, 13);
        float max_diff = 0.0f;
        for (size_t i = 0; i < l_full.size(); ++i) max_diff = std::max(max_diff, std::fabs(l_full[i] - l_dec[i]));
        require(max_diff < 1e-4f, "prefill+decode matches full prefill (diff=" + std::to_string(max_diff) + ")");

        check_exl3_mxfp8_and_pipeline(cfg, tap);

        // Negative check: missing MoE router on blk.1 fails bind cleanly.
        const std::string bad_path = dir.file("mm3_missing_router.gguf");
        build_mm3_gguf(sh, bad_path, true);
        auto bsrc = maya::loader::gguf_source::open(bad_path);
        auto bfiles = maya::loader::make_model_files(*bsrc);
        auto binst = maya::loader::create(mod, nullptr, &bfiles->files);
        maya::loader::role_binder bbinder(*bsrc, sh.n_layer);
        require(bbinder.bind(mod, binst.get(), maya::loader::read_geometry(*bsrc)) == -1, "missing router fails");
        require(bbinder.error().find("blk.1.ffn_gate_inp.weight") != std::string::npos, "missing router message");

        std::cout << "Wave W5 MiniMax-M3.1-Flash CPU reference checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
