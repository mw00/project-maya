// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// Wave W4 (Inkling 2 Mini + Small) CPU end-to-end multi-layer reference test.
// Verifies real GGUF metadata & tensor-name binding (inkling2 & inkling2_loop),
// multi-layer numerical CPU forward (SWA + sinks + relative bias + L2 clips +
// FP8 KV + softcapped SwiGLU MoE + looped visits), Expert Parallel hook,
// NVFP4/IQ quant hooks, DSpark drafter hook, and Inkling2v vision VLEND hook.

#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/kv_cache.h"
#include "include/maya/multi_gpu.h"
#include "include/maya/quant_registry.h"
#include "include/maya/vision_lend.h"
#include "../../models/ik2/src/tensor_map.h"
#include "q4_gguf.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error("w4 ik2 cpu test failed: " + what);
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
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x517cc1b727220a95ull);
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

TensorDef make_f32_tensor(const std::string & name, const std::vector<int64_t> & ne, double scale = 0.0) {
    TensorDef t;
    t.name = name;
    t.ne = ne;
    t.type = q4::T_F32;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    const uint64_t seed = fnv1a(name);
    const double s = scale > 0.0 ? scale : (ne.size() == 1 ? 0.1 : 0.45 / std::sqrt(static_cast<double>(ne[0])));
    t.bytes.resize(static_cast<size_t>(n) * 4);
    for (int64_t i = 0; i < n; ++i) {
        float v = static_cast<float>(s * unit_of(seed, static_cast<size_t>(i)));
        if (ne.size() == 1 && name.find("norm") != std::string::npos) {
            v = static_cast<float>(1.0 + 0.05 * unit_of(seed, static_cast<size_t>(i)));
        }
        if (name.find(".scale") != std::string::npos) {
            v = static_cast<float>(1.0 + 0.1 * std::fabs(unit_of(seed, static_cast<size_t>(i))));
        }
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
    void key(const std::string & k) { put_str(k); }
    void u32(const std::string & k, uint32_t v) { key(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string & k, float v) { key(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string & k, const std::string & v) { key(k); put_u32(8); put_str(v); ++count; }
    void bool_array(const std::string & k, const std::vector<uint8_t> & vals) {
        key(k); put_u32(9); put_u32(7); put_u64(vals.size());
        for (uint8_t v : vals) bytes.push_back(v ? 1 : 0);
        ++count;
    }
    void u32_array(const std::string & k, const std::vector<uint32_t> & vals) {
        key(k); put_u32(9); put_u32(4); put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
};

std::vector<uint8_t> make_gguf(const KvWriter & kv, const std::vector<TensorDef> & tensors, uint64_t align = 32) {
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
    for (const TensorDef & t : tensors) {
        put_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type);
        put_u64(offset);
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
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x4b32u;
        path = std::filesystem::temp_directory_path() / ("maya_w4_ik2_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const std::string & name) const { return (path / name).string(); }
};

struct Ik2FixtureShape {
    std::string arch = "inkling2";
    uint32_t n_layer = 6;
    uint32_t E = 64, H = 4, KVH = 2, HD = 16, NE = 8, NEU = 2, FF = 32, V = 64;
    uint32_t window = 6, rel_len = 4, rel_ext = 6, taps = 4;
    uint32_t num_loops = 1, core_start = 0, core_end = 0, gate_rank = 16;
    bool split_gate_up = false;
    bool inject_nvfp4_missing_scale = false;
};

void build_ik2_gguf(const Ik2FixtureShape & s, const std::string & path) {
    const std::string p = s.arch + ".";
    KvWriter kv;
    kv.str("general.architecture", s.arch);
    kv.str("maya.meta_prefix", s.arch);
    kv.u32(p + "block_count", s.n_layer);
    kv.u32(p + "context_length", 131072);
    kv.u32(p + "embedding_length", s.E);
    kv.u32_array(p + "attention.head_count", std::vector<uint32_t>(s.n_layer, s.H));
    kv.u32_array(p + "attention.head_count_kv", std::vector<uint32_t>(s.n_layer, s.KVH));
    kv.u32(p + "attention.key_length", s.HD);
    kv.u32(p + "attention.value_length", s.HD);
    kv.u32(p + "attention.sliding_window", s.window);
    std::vector<uint8_t> swa_pat(s.n_layer, 1);
    swa_pat[s.n_layer - 1] = 0;  // Last layer is full attention.
    kv.bool_array(p + "attention.sliding_window_pattern", swa_pat);
    kv.f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    kv.f32(p + "attention.qk_clip", 22.6274166f);
    kv.f32(p + "attention.relative_clip", 8.0f);
    kv.u32(p + "attention.relative_extent", s.rel_ext);
    kv.u32(p + "attention.relative_length", s.rel_len);
    kv.u32(p + "attn_res.block_size", s.n_layer);
    kv.u32(p + "shortconv.l_cache", s.taps);
    kv.u32(p + "expert_count", s.NE);
    kv.u32(p + "expert_used_count", s.NEU);
    kv.u32(p + "feed_forward_length", s.FF);
    kv.u32(p + "expert_feed_forward_length", s.FF);
    kv.f32(p + "expert_weights_scale", 8.0f);
    kv.f32(p + "activation.situ_beta", 4.0f);
    kv.f32(p + "activation.situ_linear_beta", 25.0f);
    kv.f32(p + "final_logit_softcapping", 30.0f);
    kv.u32(p + "num_loops", s.num_loops);
    kv.u32(p + "loop.core_start", s.core_start);
    kv.u32(p + "loop.core_end", s.core_end);
    kv.u32(p + "loop.gate_rank", s.gate_rank);
    kv.u32(p + "vocab_size", s.V);
    kv.u32(p + "vocab_size_unpadded", s.V - 4);
    kv.str(p + "kv_format", "fp8");
    kv.bool_array("maya.layer_is_recurrent", std::vector<uint8_t>(s.n_layer, 0));
    kv.bool_array("maya.layer_is_side", std::vector<uint8_t>(s.n_layer, 0));

    std::vector<TensorDef> ts;
    const int64_t E = s.E, H = s.H, KVH = s.KVH, HD = s.HD, Q = H * HD, KV = KVH * HD;
    const int64_t NE = s.NE, FF = s.FF, V = s.V;
    ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
    ts.push_back(make_f32_tensor("token_embd_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output.weight", {E, V}));
    ts.push_back(make_f32_tensor("output_res_query.weight", {E}));
    if (s.num_loops > 1) {
        ts.push_back(make_f32_tensor("loop_res_query.weight", {E, H}));
        ts.push_back(make_f32_tensor("loop_kv_res_query.weight", {E, H}));
    }

    for (uint32_t il = 0; il < s.n_layer; ++il) {
        const std::string bp = "blk." + std::to_string(il) + ".";
        ts.push_back(make_f32_tensor(bp + "attn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(bp + "ffn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(bp + "attn_q.weight", {E, Q}));
        ts.push_back(make_f32_tensor(bp + "attn_k.weight", {E, KV}));
        ts.push_back(make_f32_tensor(bp + "attn_v.weight", {E, KV}));
        ts.push_back(make_f32_tensor(bp + "attn_output.weight", {Q, E}));
        ts.push_back(make_f32_tensor(bp + "attn_gate.weight", {E, Q}));
        ts.push_back(make_f32_tensor(bp + "attn_k_conv.weight", {s.taps, KV}));
        ts.push_back(make_f32_tensor(bp + "attn_v_conv.weight", {s.taps, KV}));
        ts.push_back(make_f32_tensor(bp + "attn_post_conv.weight", {s.taps, E}));
        ts.push_back(make_f32_tensor(bp + "ffn_post_conv.weight", {s.taps, E}));
        ts.push_back(make_f32_tensor(bp + "attn_q_clip.weight", {HD, H}));
        ts.push_back(make_f32_tensor(bp + "attn_rel.weight", {E, H * s.rel_len}));
        ts.push_back(make_f32_tensor(bp + "attn_rel_bias.weight", {s.rel_len, s.rel_ext}));
        ts.push_back(make_f32_tensor(bp + "attn_rel_clip.weight", {s.rel_len, H}));
        ts.push_back(make_f32_tensor(bp + "attn_sink_proj.weight", {E, H}));
        if (il > 0) ts.push_back(make_f32_tensor(bp + "attn_res_query.weight", {E}));
        ts.push_back(make_f32_tensor(bp + "ffn_res_query.weight", {E}));

        if (swa_pat[il] == 0) {
            ts.push_back(make_f32_tensor(bp + "attn_k_conv_proj.weight", {E, KVH * s.taps}));
            ts.push_back(make_f32_tensor(bp + "attn_v_conv_proj.weight", {E, KVH * s.taps}));
            ts.push_back(make_f32_tensor(bp + "attn_q_inp_norm.weight", {E}));
            ts.push_back(make_f32_tensor(bp + "attn_k_inp_norm.weight", {E}));
            ts.push_back(make_f32_tensor(bp + "attn_v_inp_norm.weight", {E}));
        }
        if (s.num_loops > 1 && il >= s.core_start && il < s.core_end) {
            const char * stems[4] = {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"};
            for (const char * st : stems) {
                ts.push_back(make_f32_tensor(bp + st + "down.weight", {2 * E, s.gate_rank}));
                ts.push_back(make_f32_tensor(bp + st + "forget.weight", {s.gate_rank, E}));
                ts.push_back(make_f32_tensor(bp + st + "gain.weight", {s.gate_rank, E}));
            }
        }

        ts.push_back(make_f32_tensor(bp + "ffn_gate_inp.weight", {E, NE}));
        ts.push_back(make_f32_tensor(bp + "exp_probs_b.bias", {NE}));
        if (s.split_gate_up) {
            ts.push_back(make_f32_tensor(bp + "ffn_gate_exps.weight", {E, FF, NE}));
            ts.push_back(make_f32_tensor(bp + "ffn_up_exps.weight", {E, FF, NE}));
            ts.push_back(make_f32_tensor(bp + "ffn_gate_exps.scale", {NE}));
            ts.push_back(make_f32_tensor(bp + "ffn_up_exps.scale", {NE}));
        } else {
            TensorDef gu = make_f32_tensor(bp + "ffn_gate_up_exps.weight", {E, 2 * FF, NE});
            if (s.inject_nvfp4_missing_scale && il == 0) {
                // Mark as NVFP4 (type 40, 16 values -> 9 bytes) and omit .scale.
                gu.type = maya::ik2::kGgufTypeNvfp4;
                const size_t blocks = static_cast<size_t>(E * 2 * FF * NE) / 16u;
                gu.bytes.assign(blocks * 9u, 0x11);
            }
            ts.push_back(std::move(gu));
            if (!(s.inject_nvfp4_missing_scale && il == 0)) {
                ts.push_back(make_f32_tensor(bp + "ffn_gate_up_exps.scale", {NE}));
            }
        }
        ts.push_back(make_f32_tensor(bp + "ffn_down_exps.weight", {FF, E, NE}));
        ts.push_back(make_f32_tensor(bp + "ffn_down_exps.scale", {NE}));
    }

    write_file(path, make_gguf(kv, ts));
}

// Multi-layer CPU reference runner for real Inkling 2 GGUF bindings.
class Ik2CpuRunner {
public:
    Ik2CpuRunner(const maya::ik2::real_config & cfg, const maya::loader::role_binder & binder)
        : cfg_(cfg), binder_(binder) {
        const uint32_t visits = cfg_.total_visits();
        kv_.reserve(visits);
        for (uint32_t v = 0; v < visits; ++v) {
            kv_.push_back(std::make_unique<maya::kv::Store>(maya::ik2::make_kv_config(cfg_, 64, true, 1u << 20)));
        }
    }

    void reset() {
        pos_ = 0;
        for (auto & s : kv_) {
            s = std::make_unique<maya::kv::Store>(maya::ik2::make_kv_config(cfg_, 64, true, 1u << 20));
        }
    }

    std::vector<float> forward(const uint32_t * tokens, uint32_t T,
                               std::vector<std::vector<float>> * layer_taps = nullptr) {
        const uint32_t E = cfg_.n_embd, H = cfg_.n_head, KVH = cfg_.n_kv_head, HD = cfg_.head_dim;
        const uint32_t Q = H * HD, KV = KVH * HD, NE = cfg_.n_expert, NEU = cfg_.n_expert_used, FF = cfg_.n_ff;
        const uint32_t V = cfg_.n_vocab;

        const float * emb_w = f32_ptr(0, maya::ik2::w_tok_embd);
        const float * emb_n = opt_f32(0, maya::ik2::w_tok_embd_norm);
        std::vector<float> x(static_cast<size_t>(T) * E);
        for (uint32_t t = 0; t < T; ++t) {
            require(tokens[t] < V, "token id in vocab");
            std::memcpy(x.data() + static_cast<size_t>(t) * E, emb_w + static_cast<size_t>(tokens[t]) * E,
                        E * sizeof(float));
        }
        if (emb_n) {
            std::vector<float> tmp(x.size());
            maya_norm_rope_desc nd{};
            nd.struct_size = sizeof nd;
            nd.rows = T; nd.cols = E; nd.norm_kind = MAYA_NORM_RMS; nd.rope_kind = MAYA_ROPE_NONE;
            nd.eps = cfg_.rms_eps; nd.scale = 1.0f; nd.x = x.data(); nd.weight = emb_n; nd.out = tmp.data();
            require(maya_core_ref_norm_rope(&nd) == 0, "tok_embd_norm");
            x.swap(tmp);
        }

        // Build visit schedule (handles Inkling 2 Mini looped core).
        std::vector<uint32_t> visits;
        if (cfg_.num_loops > 1 && cfg_.loop_core_end > cfg_.loop_core_start) {
            for (uint32_t l = 0; l < cfg_.loop_core_start; ++l) visits.push_back(l);
            for (uint32_t rep = 0; rep < cfg_.num_loops; ++rep) {
                for (uint32_t l = cfg_.loop_core_start; l < cfg_.loop_core_end; ++l) visits.push_back(l);
            }
            for (uint32_t l = cfg_.loop_core_end; l < cfg_.n_layer; ++l) visits.push_back(l);
        } else {
            for (uint32_t l = 0; l < cfg_.n_layer; ++l) visits.push_back(l);
        }

        if (layer_taps) layer_taps->assign(visits.size(), {});

        for (uint32_t vi = 0; vi < visits.size(); ++vi) {
            const uint32_t il = visits[vi];
            std::vector<float> xn(static_cast<size_t>(T) * E);
            {
                maya_norm_rope_desc nd{};
                nd.struct_size = sizeof nd; nd.layer = il; nd.rows = T; nd.cols = E;
                nd.norm_kind = MAYA_NORM_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = cfg_.rms_eps; nd.scale = 1.0f;
                nd.x = x.data(); nd.weight = f32_ptr(il, maya::ik2::w_attn_norm); nd.out = xn.data();
                require(maya_core_ref_norm_rope(&nd) == 0, "attn_norm");
            }

            std::vector<float> q = matmul(xn, T, E, f32_ptr(il, maya::ik2::w_attn_q), Q);
            std::vector<float> k = matmul(xn, T, E, f32_ptr(il, maya::ik2::w_attn_k), KV);
            std::vector<float> v = matmul(xn, T, E, f32_ptr(il, maya::ik2::w_attn_v), KV);
            std::vector<float> gate = matmul(xn, T, E, f32_ptr(il, maya::ik2::w_attn_gate), Q);
            std::vector<float> sink_logits = matmul(xn, T, E, f32_ptr(il, maya::ik2::w_attn_sink_proj), H);

            // Store K/V into FP8 KV Store and fetch full causal sequence [0..pos_+T).
            for (uint32_t t = 0; t < T; ++t) {
                kv_[vi]->append(k.data() + static_cast<size_t>(t) * KV, v.data() + static_cast<size_t>(t) * KV);
            }
            const uint32_t seq = pos_ + T;
            std::vector<float> k_seq(static_cast<size_t>(seq) * KV);
            std::vector<float> v_seq(static_cast<size_t>(seq) * KV);
            for (uint32_t p = 0; p < seq; ++p) {
                kv_[vi]->fetch(p, k_seq.data() + static_cast<size_t>(p) * KV,
                               v_seq.data() + static_cast<size_t>(p) * KV);
            }

            // Build per-head relative bias table [H, 2*win+1] from attn_rel_bias.
            const uint32_t win = cfg_.is_swa(il) ? cfg_.sliding_window : seq;
            std::vector<float> rel_bias(static_cast<size_t>(H) * (2u * win + 1u), 0.0f);
            const float * rb_w = f32_ptr(il, maya::ik2::w_attn_rel_bias);
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t d = 0; d <= win && d < cfg_.rel_extent; ++d) {
                    const uint32_t idx = h * (2u * win + 1u) + (win - d);
                    rel_bias[idx] = rb_w[d * cfg_.rel_length + (h % cfg_.rel_length)];
                }
            }

            // Run sliding-window / full attention with sinks + rel_bias + L2 clip on each query token.
            std::vector<float> attn_ctx(static_cast<size_t>(T) * Q, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t abs_p = pos_ + t;
                // Call core SWA reference over prefix [0..abs_p] using query at abs_p.
                std::vector<float> q_full(static_cast<size_t>(abs_p + 1) * Q, 0.0f);
                std::memcpy(q_full.data() + static_cast<size_t>(abs_p) * Q, q.data() + static_cast<size_t>(t) * Q,
                            Q * sizeof(float));
                std::vector<float> out_full(static_cast<size_t>(abs_p + 1) * Q, 0.0f);
                maya_swa_desc sd{};
                sd.struct_size = sizeof sd; sd.layer = il; sd.tokens = abs_p + 1;
                sd.n_head = H; sd.n_kv_head = KVH; sd.head_dim = HD;
                sd.window = win; sd.causal = 1; sd.n_sinks = 1;
                sd.l2_clip = cfg_.qk_clip;
                sd.q = q_full.data(); sd.k = k_seq.data(); sd.v = v_seq.data();
                sd.sinks = sink_logits.data() + static_cast<size_t>(t) * H;
                sd.rel_bias = rel_bias.data();
                sd.out = out_full.data();
                require(maya_core_ref_swa(&sd) == 0, "swa ref");
                for (uint32_t j = 0; j < Q; ++j) {
                    const double sg = 1.0 / (1.0 + std::exp(-static_cast<double>(gate[static_cast<size_t>(t) * Q + j])));
                    attn_ctx[static_cast<size_t>(t) * Q + j] =
                        static_cast<float>(out_full[static_cast<size_t>(abs_p) * Q + j] * sg);
                }
            }
            std::vector<float> ao = matmul(attn_ctx, T, Q, f32_ptr(il, maya::ik2::w_attn_output), E);
            for (size_t i = 0; i < x.size(); ++i) x[i] += ao[i];

            // FFN norm + sigmoid router with selection bias + softcapped SwiGLU MoE.
            std::vector<float> fn(static_cast<size_t>(T) * E);
            {
                maya_norm_rope_desc nd{};
                nd.struct_size = sizeof nd; nd.layer = il; nd.rows = T; nd.cols = E;
                nd.norm_kind = MAYA_NORM_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = cfg_.rms_eps; nd.scale = 1.0f;
                nd.x = x.data(); nd.weight = f32_ptr(il, maya::ik2::w_ffn_norm); nd.out = fn.data();
                require(maya_core_ref_norm_rope(&nd) == 0, "ffn_norm");
            }
            std::vector<float> rlog = matmul(fn, T, E, f32_ptr(il, maya::ik2::w_ffn_gate_inp), NE);
            const float * rbias = f32_ptr(il, maya::ik2::w_exp_probs_b);
            const float * gu_w = opt_f32(il, maya::ik2::w_ffn_gate_up_exps);
            const float * g_w = opt_f32(il, maya::ik2::w_ffn_gate_exps);
            const float * u_w = opt_f32(il, maya::ik2::w_ffn_up_exps);
            const float * d_w = f32_ptr(il, maya::ik2::w_ffn_down_exps);
            const float * gu_sc = opt_f32(il, maya::ik2::w_ffn_gate_up_scale);
            const float * d_sc = opt_f32(il, maya::ik2::w_ffn_down_scale);

            for (uint32_t t = 0; t < T; ++t) {
                std::vector<double> score(NE), pick_score(NE);
                for (uint32_t e = 0; e < NE; ++e) {
                    const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(rlog[t * NE + e])));
                    score[e] = sig;
                    pick_score[e] = sig + static_cast<double>(rbias[e]);
                }
                std::vector<uint32_t> ord(NE);
                for (uint32_t e = 0; e < NE; ++e) ord[e] = e;
                std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                    return pick_score[a] != pick_score[b] ? pick_score[a] > pick_score[b] : a < b;
                });
                double sum = 0.0;
                for (uint32_t k_i = 0; k_i < NEU; ++k_i) sum += score[ord[k_i]];
                if (!(sum > 0.0)) sum = 1.0;

                const float * row = fn.data() + static_cast<size_t>(t) * E;
                std::vector<double> acc(E, 0.0);
                for (uint32_t k_i = 0; k_i < NEU; ++k_i) {
                    const uint32_t ex = ord[k_i];
                    const double rw = (score[ex] / sum) * static_cast<double>(cfg_.expert_weights_scale);
                    const double gsc = gu_sc ? static_cast<double>(gu_sc[ex]) : 1.0;
                    const double dsc = d_sc ? static_cast<double>(d_sc[ex]) : 1.0;
                    std::vector<float> act(FF);
                    for (uint32_t f = 0; f < FF; ++f) {
                        const float * gw = gu_w ? (gu_w + (static_cast<size_t>(ex) * 2 * FF + f) * E)
                                                : (g_w + (static_cast<size_t>(ex) * FF + f) * E);
                        const float * uw = gu_w ? (gu_w + (static_cast<size_t>(ex) * 2 * FF + FF + f) * E)
                                                : (u_w + (static_cast<size_t>(ex) * FF + f) * E);
                        double gv = dot(gw, row, E) * gsc;
                        double uv = dot(uw, row, E) * gsc;
                        // Inkling 2 softcapped SwiGLU: beta*tanh(g/beta)*sigmoid(g) * lin*tanh(u/lin).
                        const double gcap = cfg_.situ_beta * std::tanh(gv / cfg_.situ_beta);
                        const double ucap = cfg_.situ_linear_beta * std::tanh(uv / cfg_.situ_linear_beta);
                        const double sg = 1.0 / (1.0 + std::exp(-gv));
                        act[f] = static_cast<float>(gcap * sg * ucap);
                    }
                    const float * dw = d_w + static_cast<size_t>(ex) * E * FF;
                    for (uint32_t o = 0; o < E; ++o) {
                        acc[o] += rw * dot(dw + static_cast<size_t>(o) * FF, act.data(), FF) * dsc;
                    }
                }
                for (uint32_t o = 0; o < E; ++o) x[static_cast<size_t>(t) * E + o] += static_cast<float>(acc[o]);
            }
            if (layer_taps) {
                (*layer_taps)[vi].assign(x.data() + static_cast<size_t>(T - 1) * E,
                                         x.data() + static_cast<size_t>(T) * E);
            }
        }
        pos_ += T;

        // Output norm + LM head + final logit softcap (30.0).
        std::vector<float> last_n(E);
        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof nd; nd.rows = 1; nd.cols = E;
        nd.norm_kind = MAYA_NORM_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = cfg_.rms_eps; nd.scale = 1.0f;
        nd.x = x.data() + static_cast<size_t>(T - 1) * E;
        nd.weight = f32_ptr(0, maya::ik2::w_output_norm);
        nd.out = last_n.data();
        require(maya_core_ref_norm_rope(&nd) == 0, "output_norm");

        const float * out_w = opt_f32(0, maya::ik2::w_output);
        if (!out_w) out_w = emb_w;
        std::vector<float> logits(V);
        for (uint32_t v = 0; v < V; ++v) {
            const double raw = dot(out_w + static_cast<size_t>(v) * E, last_n.data(), E);
            logits[v] = static_cast<float>(cfg_.final_logit_softcap * std::tanh(raw / cfg_.final_logit_softcap));
        }
        return logits;
    }

private:
    static double dot(const float * a, const float * b, uint32_t n) {
        double acc = 0.0;
        for (uint32_t i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        return acc;
    }

    static std::vector<float> matmul(const std::vector<float> & x, uint32_t T, uint32_t in, const float * w,
                                     uint32_t out) {
        std::vector<float> y(static_cast<size_t>(T) * out);
        for (uint32_t t = 0; t < T; ++t) {
            const float * xr = x.data() + static_cast<size_t>(t) * in;
            for (uint32_t o = 0; o < out; ++o) {
                y[static_cast<size_t>(t) * out + o] = static_cast<float>(dot(w + static_cast<size_t>(o) * in, xr, in));
            }
        }
        return y;
    }

    const float * opt_f32(uint32_t il, uint32_t role) const {
        const q4::gguf_tensor * t = binder_.find(il, role);
        return t ? reinterpret_cast<const float *>(t->data) : nullptr;
    }

    const float * f32_ptr(uint32_t il, uint32_t role) const {
        const float * p = opt_f32(il, role);
        require(p != nullptr, "missing bound role " + std::to_string(role) + " at layer " + std::to_string(il));
        return p;
    }

    maya::ik2::real_config cfg_;
    const maya::loader::role_binder & binder_;
    std::vector<std::unique_ptr<maya::kv::Store>> kv_;
    uint32_t pos_ = 0;
};

struct OpRec {
    uint32_t swa_calls = 0;
    uint32_t swa_windowed = 0;
    uint32_t swa_full = 0;
    uint32_t fp8_kv = 0;
    uint32_t moe_calls = 0;
};

int rec_block(maya_step * s, const maya_block_desc * b) {
    auto & r = *static_cast<OpRec *>(s->context);
    if (b->kind == MAYA_MOE) ++r.moe_calls;
    return 0;
}
int rec_norm(maya_step *, const maya_block_desc *, const maya_norm_rope_desc * d) {
    return (d->norm_kind == MAYA_NORM_RMS && d->rope_kind == MAYA_ROPE_NONE) ? 0 : -1;
}
int rec_swa(maya_step * s, const maya_block_desc *, const maya_swa_desc * d) {
    auto & r = *static_cast<OpRec *>(s->context);
    ++r.swa_calls;
    if (d->window > 0) ++r.swa_windowed;
    else ++r.swa_full;
    return (d->n_sinks == 1 && d->l2_clip > 0.0f) ? 0 : -1;
}
int rec_kv(maya_step * s, const maya_block_desc *, const maya_kv_step_desc * d) {
    auto & r = *static_cast<OpRec *>(s->context);
    if (d->format == MAYA_KV_FP8) ++r.fp8_kv;
    return 0;
}
int rec_epi(maya_step *, const maya_block_desc *, const maya_epilogue_desc * d) {
    return d->variant == MAYA_EPI_SWIGLU ? 0 : -1;
}

void verify_variant(const maya::loader::Registry & reg, const TempDir & dir, const Ik2FixtureShape & sh,
                    const std::string & fname) {
    const std::string path = dir.file(fname);
    build_ik2_gguf(sh, path);

    auto src = maya::loader::gguf_source::open(path);
    auto files = maya::loader::make_model_files(*src);
    auto mod = reg.open("ik2");
    maya_file_view fv{sizeof fv, "gguf", src->architecture().c_str(), nullptr, nullptr};
    maya_probe_result pr{sizeof pr, 0, nullptr};
    require(mod->probe(&fv, &pr) == 0 && pr.score == 10, fname + ": probe accepted");

    auto inst = maya::loader::create(mod, nullptr, &files->files);
    maya_geometry g{sizeof g, 0, 0, 0, 0};
    require(mod->geometry(inst.get(), &g) == 0 && g.layers == sh.n_layer && g.attention_layers == sh.n_layer &&
                g.recurrent_layers == 0,
            fname + ": geometry");

    const auto cfg = maya::ik2::parse_real_metadata(src->view());
    maya::loader::geometry_values gv{};
    gv.n_embd = cfg.n_embd;
    gv.heads = cfg.n_head;
    gv.kv_heads = cfg.n_kv_head;
    gv.head_dim = cfg.head_dim;
    gv.n_expert = cfg.n_expert;
    gv.ff_exp = cfg.n_ff;
    maya::loader::role_binder binder(*src, sh.n_layer);
    require(binder.bind(mod, inst.get(), gv) == 0, fname + ": bind failed: " + binder.error());

    // Verify module forward graph emits SWA + full + FP8 KV + MoE.
    OpRec rec{};
    maya_step st{sizeof st, 0, sh.n_layer, 3, &rec};
    maya_ops_v1 ops{};
    ops.abi_major = MAYA_OPS_ABI_MAJOR; ops.abi_minor = MAYA_OPS_ABI_MINOR; ops.struct_size = sizeof ops;
    ops.block = rec_block; ops.norm_rope = rec_norm; ops.swa = rec_swa; ops.kv_step = rec_kv; ops.epilogue = rec_epi;
    require(mod->forward(inst.get(), &st, &ops) == 0, fname + ": module forward");
    require(rec.swa_calls == sh.n_layer && rec.swa_windowed == sh.n_layer - 1 && rec.swa_full == 1 &&
                rec.fp8_kv == sh.n_layer && rec.moe_calls == sh.n_layer,
            fname + ": forward block counts");

    // Multi-layer numerical CPU forward: prefill, decode, determinism, chunk parity.
    Ik2CpuRunner runner(cfg, binder);
    const uint32_t prefill[4] = {1, 5, 9, 13};
    const uint32_t dec_tok = 17;
    std::vector<std::vector<float>> taps;
    const auto l_pf = runner.forward(prefill, 4, &taps);
    const auto l_dec = runner.forward(&dec_tok, 1, &taps);
    require(l_pf.size() == sh.V && l_dec.size() == sh.V, fname + ": logits size");
    float lo = l_dec[0], hi = l_dec[0];
    for (float v : l_dec) {
        require(std::isfinite(v) && std::fabs(v) <= cfg.final_logit_softcap + 1e-4f, fname + ": finite softcapped");
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    require(hi - lo > 1e-5f, fname + ": non-constant logits");

    runner.reset();
    const auto l_pf2 = runner.forward(prefill, 4);
    const auto l_dec2 = runner.forward(&dec_tok, 1);
    require(std::memcmp(l_pf.data(), l_pf2.data(), l_pf.size() * sizeof(float)) == 0, fname + ": prefill determinism");
    require(std::memcmp(l_dec.data(), l_dec2.data(), l_dec.size() * sizeof(float)) == 0, fname + ": decode determinism");

    runner.reset();
    const uint32_t full5[5] = {1, 5, 9, 13, 17};
    const auto l_full = runner.forward(full5, 5);
    float max_diff = 0.0f;
    for (size_t i = 0; i < l_full.size(); ++i) max_diff = std::max(max_diff, std::fabs(l_full[i] - l_dec[i]));
    require(max_diff < 1e-4f, fname + ": prefill+decode matches full prefill (diff=" + std::to_string(max_diff) + ")");

    // Test DSpark drafter hook using taps from the forward pass.
    const uint32_t tap_ids[2] = {0, sh.n_layer - 1};
    maya::draft::Drafter dspark(maya::ik2::make_dspark_config(cfg, tap_ids, 2, 4));
    require(dspark.drafter_family() == maya::draft::dspark, "dspark family");
    dspark.begin(dec_tok, 5);
    dspark.observe_layer(0, taps[0].data());
    dspark.observe_layer(sh.n_layer - 1, taps.back().data());
    uint32_t draft_toks[4] = {};
    float draft_conf[4] = {};
    const uint32_t proposed = dspark.propose(4, draft_toks, draft_conf);
    require(proposed == 4, "dspark proposed 4");
    int32_t argmax[5] = {static_cast<int32_t>(draft_toks[0]), static_cast<int32_t>(draft_toks[1]), 3, 4, 5};
    uint32_t acc = 0, emitted[5] = {};
    const uint32_t n_emit = dspark.verify(draft_toks, 4, argmax, &acc, emitted, 5);
    require(acc == 2 && n_emit == 3 && emitted[2] == 3, "dspark verify prefix + correction");

    // Test Expert Parallel hook across 2 and 4 GPUs.
    const auto ep2 = maya::ik2::make_ep_plan(cfg, 2, 1024 * 1024);
    require(ep2.check().empty() && ep2.owner.size() == sh.NE, "ep2 plan valid");
    const uint64_t caps[4] = {4ull << 20, 4ull << 20, 4ull << 20, 4ull << 20};
    const auto ep4 = maya::ik2::make_ep_plan(cfg, 4, 1024 * 1024, caps);
    require(ep4.check().empty() && ep4.within_capacity(caps), "ep4 capacity valid");
}

void check_vision_and_quant_hooks() {
    require(maya::ik2::quant_hooks_available(), "nvfp4 + iq quant hooks registered");
    require(!maya::ik2::dspark_global_tensors().empty() && !maya::ik2::dspark_layer_suffixes().empty(),
            "dspark tensor map non-empty");
    require(!maya::ik2::vision_global_tensors().empty(), "vision tensor map non-empty");

    maya::ik2::real_config cfg{};
    cfg.n_embd = 64;
    maya::ik2::vision_spec vs{};
    vs.patch_size = 4;
    vs.spatial_merge = 2;
    vs.image_size = 32;
    const auto sh = maya::ik2::make_vision_shape(cfg, vs);
    maya::vision::lend_config lc{};
    lc.device_index = 0;
    lc.device_free_bytes = 64 * 1024;
    lc.engine_reserve_bytes = 8 * 1024;
    lc.max_lend_bytes = 32 * 1024;
    maya::vision::VisionRuntime vrt(0, sh, lc);
    require(vrt.vlend(16 * 1024) == 16 * 1024, "vision vlend");
    std::vector<uint8_t> rgb(16 * 16 * 3, 128);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
    maya::vision::image_view img{16, 16, 16 * 3, rgb.data()};
    maya::vision::vision_rows rows{};
    std::string err;
    require(vrt.encode(img, 0, rows, &err) == 0 && rows.nx == 2 && rows.ny == 2, "vision encode");
    require(vrt.vreclaim(0) == 16 * 1024 && vrt.cached_bytes() == 0, "vision vreclaim clears cache");
}

void check_nvfp4_missing_scale_refused(const maya::loader::Registry & reg, const TempDir & dir) {
    Ik2FixtureShape bad{};
    bad.inject_nvfp4_missing_scale = true;
    const std::string path = dir.file("ik2_nvfp4_noscale.gguf");
    build_ik2_gguf(bad, path);
    auto src = maya::loader::gguf_source::open(path);
    auto files = maya::loader::make_model_files(*src);
    auto mod = reg.open("ik2");
    auto inst = maya::loader::create(mod, nullptr, &files->files);
    const auto bad_cfg = maya::ik2::parse_real_metadata(src->view());
    maya::loader::geometry_values gv{};
    gv.n_embd = bad_cfg.n_embd;
    gv.heads = bad_cfg.n_head;
    gv.kv_heads = bad_cfg.n_kv_head;
    gv.head_dim = bad_cfg.head_dim;
    gv.n_expert = bad_cfg.n_expert;
    gv.ff_exp = bad_cfg.n_ff;
    maya::loader::role_binder binder(*src, bad.n_layer);
    require(binder.bind(mod, inst.get(), gv) == -1, "nvfp4 missing .scale must fail");
    require(binder.error().find("ffn_gate_up_exps.scale") != std::string::npos,
            "nvfp4 error names missing scale: " + binder.error());
}

void check_dspark_and_vision_gguf_loaders(const TempDir & dir) {
    // 1. Synthetic DSpark GGUF ("dflash") with 1-based target_layers {5, 23, 41, 48}.
    {
        KvWriter kv;
        kv.str("general.architecture", "dflash");
        kv.u32("dflash.block_count", 3);
        kv.u32("dflash.block_size", 8);
        kv.u32("dflash.embedding_length", 64);
        kv.u32("dflash.feed_forward_length", 128);
        kv.u32("dflash.attention.head_count", 4);
        kv.u32("dflash.attention.head_count_kv", 2);
        kv.u32("dflash.attention.key_length", 16);
        kv.u32("dflash.attention.sliding_window", 1024);
        kv.u32("dflash.dspark.markov_rank", 32);
        kv.u32("dflash.vocab_size", 256);
        kv.u32("dflash.vocab_size_unpadded", 250);
        kv.f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
        kv.f32("dflash.rope.freq_base", 1e6f);
        kv.f32("dflash.final_logit_softcapping", 30.0f);
        kv.u32_array("dflash.target_layers", {5, 23, 41, 48});
        kv.bool_array("dflash.attention.sliding_window_pattern", {1, 0, 1});

        maya::ik2::dspark_spec want{};
        want.block_count = 3;
        std::vector<TensorDef> tensors;
        for (const std::string & name : maya::ik2::dspark_expected_tensors(want)) {
            tensors.push_back(make_f32_tensor(name, {4}));
        }
        const std::string path = dir.file("dspark_tiny.gguf");
        write_file(path, make_gguf(kv, tensors));

        auto src = maya::loader::gguf_source::open(path);
        require(maya::ik2::is_dspark_gguf(src->view()), "synthetic dspark detected");
        const auto ds = maya::ik2::parse_dspark_metadata(src->view());
        require(ds.block_count == 3 && ds.block_size == 8 && ds.markov_rank == 32 && ds.n_taps == 4,
                "synthetic dspark metadata");
        require(ds.tap_layers[0] == 5 && ds.tap_layers[3] == 48, "synthetic dspark taps");
        require(ds.swa_pattern.size() == 3 && ds.swa_pattern[0] == 1 && ds.swa_pattern[1] == 0 && ds.swa_pattern[2] == 1,
                "synthetic dspark swa_pattern");
        std::vector<std::string> missing;
        const size_t mapped = maya::ik2::verify_dspark_tensors(src->view(), ds, &missing);
        require(mapped == 54 && missing.empty() && mapped == src->file().tensors().size(),
                "synthetic dspark 54/54 mapped");

        // Verify 1-based {5,23,41,48} normalizes to 0-based {4,22,40,47} for Drafter on a 48-visit model.
        maya::ik2::real_config cfg{};
        cfg.n_layer = 48;
        cfg.n_physical_layer = 24;
        cfg.num_loops = 3;
        cfg.loop_core_start = 6;
        cfg.loop_core_end = 18;
        cfg.n_embd = 64;
        cfg.n_vocab = 256;
        std::vector<uint32_t> tap0;
        const auto dcfg = maya::ik2::make_dspark_config(cfg, ds, tap0);
        require(tap0.size() == 4 && tap0[0] == 4 && tap0[1] == 22 && tap0[2] == 40 && tap0[3] == 47,
                "dspark 1-based tap normalization");
        maya::draft::Drafter dr(dcfg);
        dr.begin(1, 0);
        std::vector<float> h(64, 0.25f);
        for (uint32_t t : tap0) dr.observe_layer(t, h.data());
        uint32_t toks[8] = {};
        float conf[8] = {};
        require(dr.propose(7, toks, conf) == 7, "dspark drafter proposes 7 (block_size - 1) from normalized taps");
        // Verify full acceptance + bonus, partial acceptance + correction, and 0-acceptance fallback.
        {
            int32_t all_match[8] = {};
            for (int i = 0; i < 7; ++i) all_match[i] = static_cast<int32_t>(toks[i]);
            all_match[7] = 42;
            uint32_t acc = 0, out[8] = {};
            const uint32_t em = dr.verify(toks, 7, all_match, &acc, out, 8);
            require(acc == 7 && em == 8 && out[7] == 42, "dspark verify full accept + bonus");
        }
        {
            int32_t partial[8] = {};
            for (int i = 0; i < 3; ++i) partial[i] = static_cast<int32_t>(toks[i]);
            partial[3] = static_cast<int32_t>((toks[3] + 1u) % 256u);
            uint32_t acc = 0, out[8] = {};
            const uint32_t em = dr.verify(toks, 7, partial, &acc, out, 8);
            require(acc == 3 && em == 4 && out[3] == static_cast<uint32_t>(partial[3]),
                    "dspark verify partial accept + correction");
        }
        {
            int32_t zero_match[8] = {};
            zero_match[0] = static_cast<int32_t>((toks[0] + 1u) % 256u);
            uint32_t acc = 99, out[8] = {};
            const uint32_t em = dr.verify(toks, 7, zero_match, &acc, out, 8);
            require(acc == 0 && em == 1 && out[0] == static_cast<uint32_t>(zero_match[0]),
                    "dspark verify zero accept fallback");
        }
    }

    // 2. Synthetic Inkling 2 vision projector GGUF ("clip" / "inkling2v").
    {
        KvWriter kv;
        kv.str("general.architecture", "clip");
        kv.str("general.type", "mmproj");
        kv.str("clip.vision.projector_type", "inkling2v");
        kv.u32("clip.vision.block_count", 2);
        kv.u32("clip.vision.embedding_length", 64);
        kv.u32("clip.vision.attention.head_count", 4);
        kv.u32("clip.vision.feed_forward_length", 128);
        kv.u32("clip.vision.patch_size", 20);
        kv.u32("clip.vision.spatial_merge_size", 2);
        kv.u32("clip.vision.image_size", 640);
        kv.u32("clip.vision.projection_dim", 128);
        kv.f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);

        maya::ik2::vision_spec want{};
        want.n_blocks = 2;
        std::vector<TensorDef> tensors;
        for (const std::string & name : maya::ik2::vision_expected_tensors(want)) {
            tensors.push_back(make_f32_tensor(name, {4}));
        }
        const std::string path = dir.file("mmproj_tiny.gguf");
        write_file(path, make_gguf(kv, tensors));

        auto src = maya::loader::gguf_source::open(path);
        require(maya::ik2::is_vision_gguf(src->view()), "synthetic inkling2v detected");
        const auto vs = maya::ik2::parse_vision_metadata(src->view());
        require(vs.n_blocks == 2 && vs.vit_embd == 64 && vs.projection_dim == 128, "synthetic inkling2v metadata");
        std::vector<std::string> missing;
        const size_t mapped = maya::ik2::verify_vision_tensors(src->view(), vs, &missing);
        require(mapped == 44 && missing.empty() && mapped == src->file().tensors().size(),
                "synthetic inkling2v 44/44 mapped");
    }

    // 3. Optional real-artifact checks when local NVMe files are present.
    auto check_real_dspark = [](const std::string & path) {
        if (!std::filesystem::exists(path)) return;
        auto src = maya::loader::gguf_source::open(path);
        require(maya::ik2::is_dspark_gguf(src->view()), "real dspark detected: " + path);
        const auto ds = maya::ik2::parse_dspark_metadata(src->view());
        std::vector<std::string> missing;
        const size_t mapped = maya::ik2::verify_dspark_tensors(src->view(), ds, &missing);
        const auto expected = maya::ik2::dspark_expected_tensors(ds);
        std::unordered_set<std::string> exp_set(expected.begin(), expected.end());
        std::vector<std::string> unmapped;
        for (const auto & t : src->file().tensors()) {
            if (exp_set.find(t.name) == exp_set.end()) unmapped.push_back(t.name);
        }
        require(missing.empty() && unmapped.empty() && mapped == src->file().tensors().size(),
                "real dspark exact tensor coverage (" + std::to_string(mapped) + "/" +
                    std::to_string(src->file().tensors().size()) + ", unmapped=" +
                    std::to_string(unmapped.size()) + ")");
        maya::ik2::real_config rcfg{};
        rcfg.n_layer = 48;
        rcfg.n_physical_layer = 24;
        rcfg.num_loops = 3;
        rcfg.loop_core_start = 6;
        rcfg.loop_core_end = 18;
        rcfg.n_embd = ds.n_embd;
        rcfg.n_vocab = ds.n_vocab;
        std::vector<uint32_t> tap0;
        maya::draft::Drafter dr(maya::ik2::make_dspark_config(rcfg, ds, tap0));
        require(dr.drafter_family() == maya::draft::dspark && tap0.size() == ds.n_taps,
                "real dspark drafter construction");
        std::cout << "[REAL-DSPARK] " << path << ": arch=" << src->architecture()
                  << " blocks=" << ds.block_count << " block_size=" << ds.block_size
                  << " markov_rank=" << ds.markov_rank << " mapped=" << mapped << "/"
                  << src->file().tensors().size() << " unmapped=0\n";
    };
    auto check_real_mmproj = [](const std::string & path) {
        if (!std::filesystem::exists(path)) return;
        auto src = maya::loader::gguf_source::open(path);
        require(maya::ik2::is_vision_gguf(src->view()), "real mmproj detected: " + path);
        const auto vs = maya::ik2::parse_vision_metadata(src->view());
        std::vector<std::string> missing;
        const size_t mapped = maya::ik2::verify_vision_tensors(src->view(), vs, &missing);
        const auto expected = maya::ik2::vision_expected_tensors(vs);
        std::unordered_set<std::string> exp_set(expected.begin(), expected.end());
        std::vector<std::string> unmapped;
        for (const auto & t : src->file().tensors()) {
            if (exp_set.find(t.name) == exp_set.end()) unmapped.push_back(t.name);
        }
        require(missing.empty() && unmapped.empty() && mapped == src->file().tensors().size(),
                "real mmproj exact tensor coverage (" + std::to_string(mapped) + "/" +
                    std::to_string(src->file().tensors().size()) + ", unmapped=" +
                    std::to_string(unmapped.size()) + ")");
        std::cout << "[REAL-MMPROJ] " << path << ": arch=" << src->architecture()
                  << " projector=" << vs.projector_type << " blocks=" << vs.n_blocks
                  << " mapped=" << mapped << "/" << src->file().tensors().size() << " unmapped=0\n";
    };
    const char * env_dspark = std::getenv("MAYA_IK2_DSPARK_GGUF");
    const char * env_mmproj = std::getenv("MAYA_IK2_MMPROJ_GGUF");
    const char * env_models = std::getenv("MAYA_MODELS_DIR");
    std::string dspark_path = (env_dspark && *env_dspark) ? std::string(env_dspark) : std::string();
    std::string mmproj_path = (env_mmproj && *env_mmproj) ? std::string(env_mmproj) : std::string();
    if (dspark_path.empty() && env_models && *env_models) {
        dspark_path = (std::filesystem::path(env_models) / "Inkling-2-Mini-Maya-L" / "dspark-Inkling-2-Mini-Q8_0.gguf").string();
    }
    if (mmproj_path.empty() && env_models && *env_models) {
        mmproj_path = (std::filesystem::path(env_models) / "Inkling-2-Mini-UD-Q4_K_XL" / "mmproj-BF16.gguf").string();
    }
    if (!dspark_path.empty()) check_real_dspark(dspark_path.c_str());
    if (!mmproj_path.empty()) check_real_mmproj(mmproj_path.c_str());
}

}  // namespace

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);

namespace {
maya::loader::Registry make_ik2_fixture_registry() {
    maya::loader::Registry reg;
    static const char kManifest[] =
        R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop","ik2"]})";
    reg.builtin(kManifest, q4_test_fixture_ik2_entry);
    return reg;
}
} // namespace

int main() {
    try {
        TempDir dir;
        const auto reg = make_ik2_fixture_registry();

        // Inkling 2 Small layout (6 layers: 5 SWA + 1 full, split gate/up).
        Ik2FixtureShape small{};
        small.arch = "inkling2";
        small.split_gate_up = true;
        verify_variant(reg, dir, small, "ik2_small.gguf");

        // Inkling 2 Mini looped layout (inkling2_loop, core layers 2..4 looped 3x).
        Ik2FixtureShape mini{};
        mini.arch = "inkling2_loop";
        mini.num_loops = 3;
        mini.core_start = 2;
        mini.core_end = 4;
        verify_variant(reg, dir, mini, "ik2_mini_loop.gguf");

        check_vision_and_quant_hooks();
        check_dspark_and_vision_gguf_loaders(dir);
        check_nvfp4_missing_scale_refused(reg, dir);

        std::cout << "Wave W4 Inkling 2 CPU reference checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
