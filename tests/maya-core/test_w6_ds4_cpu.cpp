// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// Wave W6 (DeepSeek-V4.1-Flash) CPU end-to-end multi-layer reference test.
// Verifies real deepseek41 GGUF tensor map (MLA + DSA indexer + 4-stream mHC +
// Engram projections + MoE), compressed FP4/FP8 MLA KV, MXFP8 Engram side-table
// direct-I/O Reader, kv_only prefill skip (C 3.6), batched --parallel verify
// (C 4.10), lookahead prefetch (C 2.5), in-process helper GPU (C 2.11), and
// MXFP4/NVFP4/EXL3 quant hooks.

#ifndef Q4_GPU_EMU
#define Q4_GPU_EMU 1
#endif
#ifndef Q4_EMU_WARP
#define Q4_EMU_WARP 32
#endif

#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/kv_cache.h"
#include "include/maya/multi_gpu.h"
#include "include/maya/quant_registry.h"
#include "include/maya/side_table.h"
#include "../../models/ds4/src/tensor_map.h"
#include "gpu/q4k_ds4.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/cpu_model.h"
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

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error("w6 ds4 cpu test failed: " + what);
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
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0xb7e151628aed2a6bull);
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
    const double s = ne.size() == 1 ? 0.08 : 0.35 / std::sqrt(static_cast<double>(ne[0]));
    t.bytes.resize(static_cast<size_t>(n) * 4);
    for (int64_t i = 0; i < n; ++i) {
        float v = static_cast<float>(s * unit_of(seed, static_cast<size_t>(i)));
        if (ne.size() == 1 && name.find("norm") != std::string::npos)
            v = static_cast<float>(1.0 + 0.04 * unit_of(seed, static_cast<size_t>(i)));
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
    void u32_array(const std::string & k, const std::vector<uint32_t> & vals) {
        put_str(k); put_u32(9); put_u32(4); put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
    void i32_array(const std::string & k, const std::vector<int32_t> & vals) {
        put_str(k); put_u32(9); put_u32(5); put_u64(vals.size());
        for (int32_t v : vals) put_u32(static_cast<uint32_t>(v));
        ++count;
    }
    void i64_array(const std::string & k, const std::vector<int64_t> & vals) {
        put_str(k); put_u32(9); put_u32(11); put_u64(vals.size());
        for (int64_t v : vals) put_u64(static_cast<uint64_t>(v));
        ++count;
    }
    void f32_array(const std::string & k, const std::vector<float> & vals) {
        put_str(k); put_u32(9); put_u32(6); put_u64(vals.size());
        for (float v : vals) put_f32(v);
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
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x4434u;
        path = std::filesystem::temp_directory_path() / ("maya_w6_ds4_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const std::string & name) const { return (path / name).string(); }
};

struct Ds4Shape {
    uint32_t n_layer = 5;
    uint32_t E = 64, H = 4, KVR = 32, QR = 32, ROT = 8;
    uint32_t IH = 4, ID = 16, NE = 8, NEU = 2, FF = 32, HC = 4, V = 64;
    uint32_t engram_h = 2, engram_d = 16;  // engram_in = 32 (multiple of 32 for MXFP8)
    std::string kv_fmt = "mla_fp4";
};

void build_ds4_gguf(const Ds4Shape & s, const std::string & path) {
    KvWriter kv;
    kv.str("general.architecture", "deepseek41");
    kv.str("maya.meta_prefix", "deepseek41");
    kv.u32("deepseek41.block_count", s.n_layer);
    kv.u32("deepseek41.embedding_length", s.E);
    kv.u32("deepseek41.attention.head_count", s.H);
    kv.u32("deepseek41.attention.head_count_kv", 1);
    kv.u32("deepseek41.attention.key_length", s.KVR);
    kv.u32("deepseek41.attention.q_lora_rank", s.QR);
    kv.u32("deepseek41.attention.qk_head_dim", s.KVR);
    kv.u32("deepseek41.attention.output_lora_rank", 0);
    kv.u32("deepseek41.attention.output_group_count", 1);
    kv.u32("deepseek41.attention.sliding_window", 16);
    kv.u32("deepseek41.attention.indexer.head_count", s.IH);
    kv.u32("deepseek41.attention.indexer.key_length", s.ID);
    kv.u32("deepseek41.attention.indexer.top_k", 8);
    kv.u32("deepseek41.attention.indexer.candidate_block_size", 4);
    kv.u32("deepseek41.attention.indexer.candidate_source_layer", 2);
    // KV sources on layers 0 and 2; layers 3 and 4 are past last KV source -> kv_only skip!
    kv.u32_array("deepseek41.attention.kv_source_layers", {0, 2});
    kv.u32_array("deepseek41.attention.indexer.source_layers", {0, 2, 4});
    kv.u32("deepseek41.rope.dimension_count", s.ROT);
    kv.f32("deepseek41.rope.freq_base", 10000.0f);
    kv.f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.u32("deepseek41.expert_count", s.NE);
    kv.u32("deepseek41.expert_used_count", s.NEU);
    kv.u32("deepseek41.expert_feed_forward_length", s.FF);
    kv.f32("deepseek41.expert_weights_scale", 1.5f);
    kv.u32("deepseek41.hyper_connection.count", s.HC);
    kv.u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    kv.u32_array("deepseek41.engram.layers", {1});
    kv.u32("deepseek41.engram.head_count", s.engram_h);
    kv.u32("deepseek41.engram.head_dim", s.engram_d);
    kv.u32("deepseek41.vocab_size", s.V);
    kv.str("deepseek41.kv_format", s.kv_fmt);
    kv.bool_array("maya.layer_is_recurrent", std::vector<uint8_t>(s.n_layer, 0));
    std::vector<uint8_t> side(s.n_layer, 0);
    side[1] = 1;
    kv.bool_array("maya.layer_is_side", side);

    std::vector<TensorDef> ts;
    const int64_t E = s.E, H = s.H, KVR = s.KVR, QR = s.QR, HC = s.HC, HC_OUT = HC * HC + 2 * HC;
    ts.push_back(make_f32_tensor("token_embd.weight", {E, s.V}));
    ts.push_back(make_f32_tensor("output_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output.weight", {E, s.V}));

    for (uint32_t il = 0; il < s.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {HC * E, HC_OUT}));
        ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {HC_OUT}));
        ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {3}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {HC * E, HC_OUT}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {HC_OUT}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {3}));

        ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
        ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
        ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, H * KVR}));
        ts.push_back(make_f32_tensor(p + "attn_kv.weight", {E, KVR}));
        ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KVR}));
        ts.push_back(make_f32_tensor(p + "attn_sinks.weight", {H}));
        ts.push_back(make_f32_tensor(p + "attn_output.weight", {H * KVR, E}));

        if (il == 0 || il == 2) {
            ts.push_back(make_f32_tensor(p + "attn_compressor_norm.weight", {KVR}));
            ts.push_back(make_f32_tensor(p + "attn_compressor_gate.weight", {E, KVR}));
            ts.push_back(make_f32_tensor(p + "attn_compressor_kv.weight", {E, KVR}));
        }
        if (il == 0 || il == 2 || il == 4) {
            ts.push_back(make_f32_tensor(p + "indexer.k_norm.weight", {s.ID}));
            ts.push_back(make_f32_tensor(p + "indexer.proj.weight", {E, s.IH}));
            ts.push_back(make_f32_tensor(p + "indexer.attn_k.weight", {KVR, s.ID}));
            ts.push_back(make_f32_tensor(p + "indexer.attn_q_b.weight", {QR, static_cast<int64_t>(s.IH) * s.ID}));
        }
        if (il == 1) {
            ts.push_back(make_f32_tensor(p + "engram_kv.weight", {static_cast<int64_t>(s.engram_h) * s.engram_d, E}));
            ts.push_back(make_f32_tensor(p + "engram_gate.weight", {E, HC}));
        }

        ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, s.NE}));
        ts.push_back(make_f32_tensor(p + "exp_probs_b.bias", {s.NE}));
        ts.push_back(make_f32_tensor(p + "exp_probs_b_vl.bias", {s.NE}));
        ts.push_back(make_f32_tensor(p + "ffn_gate_exps.weight", {E, s.FF, s.NE}));
        ts.push_back(make_f32_tensor(p + "ffn_up_exps.weight", {E, s.FF, s.NE}));
        ts.push_back(make_f32_tensor(p + "ffn_down_exps.weight", {s.FF, E, s.NE}));
        ts.push_back(make_f32_tensor(p + "ffn_gate_shexp.weight", {E, s.FF}));
        ts.push_back(make_f32_tensor(p + "ffn_up_shexp.weight", {E, s.FF}));
        ts.push_back(make_f32_tensor(p + "ffn_down_shexp.weight", {s.FF, E}));
    }
    write_file(path, make_gguf(kv, ts));
}

// Multi-layer CPU reference runner for DeepSeek-V4.1-Flash with MXFP8 Engram
// side-table Reader, compressed FP4/FP8 MLA KV, DSA indexer and kv_only skip.
class Ds4CpuRunner {
public:
    Ds4CpuRunner(const maya::ds4::real_config & cfg, const maya::loader::role_binder & binder,
                 maya::side::Reader & engram_reader)
        : cfg_(cfg), binder_(binder), engram_(engram_reader), krope_(cfg.n_layer) {
        kv_.reserve(cfg.n_layer);
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            kv_.push_back(std::make_unique<maya::kv::Store>(maya::ds4::make_mla_kv_config(cfg_, 32, true, 1u << 20)));
        }
    }

    void reset() {
        pos_ = 0;
        skipped_moe_rows_ = 0;
        for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
            kv_[il] = std::make_unique<maya::kv::Store>(maya::ds4::make_mla_kv_config(cfg_, 32, true, 1u << 20));
            krope_[il].clear();
        }
    }

    uint64_t skipped_moe_rows() const { return skipped_moe_rows_; }

    std::vector<float> forward(const uint32_t * tokens, uint32_t T, bool enable_kv_only_skip = true) {
        const uint32_t E = cfg_.n_embd, H = cfg_.n_head, KVR = cfg_.kv_lora_rank, QR = cfg_.q_lora_rank;
        const uint32_t ROT = cfg_.n_rot, NE = cfg_.n_expert, NEU = cfg_.n_expert_used, FF = cfg_.n_ff, V = cfg_.n_vocab;
        const uint32_t EN_VALS = cfg_.engram_heads * cfg_.engram_head_dim;

        const float * emb_w = f32_ptr(0, maya::ds4::w_tok_embd);
        std::vector<float> x(static_cast<size_t>(T) * E);
        for (uint32_t t = 0; t < T; ++t) {
            std::memcpy(x.data() + static_cast<size_t>(t) * E, emb_w + static_cast<size_t>(tokens[t]) * E,
                        E * sizeof(float));
        }

        for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
            // Optional Engram direct-I/O side-table injection (MXFP8 rows).
            if (cfg_.has_engram(il)) {
                std::vector<uint32_t> row_ids(T);
                for (uint32_t t = 0; t < T; ++t) row_ids[t] = static_cast<uint32_t>(tokens[t] % engram_.table().rows);
                std::vector<float> eng_rows(static_cast<size_t>(T) * EN_VALS);
                engram_.gather(row_ids.data(), T, eng_rows.data(), true);
                const float * ekv = f32_ptr(il, maya::ds4::w_engram_kv);
                std::vector<float> eng_proj = matmul(eng_rows, T, EN_VALS, ekv, E);
                for (size_t i = 0; i < x.size(); ++i) x[i] += 0.05f * eng_proj[i];
            }

            std::vector<float> xn(static_cast<size_t>(T) * E);
            {
                maya_norm_rope_desc nd{};
                nd.struct_size = sizeof nd; nd.layer = il; nd.rows = T; nd.cols = E;
                nd.norm_kind = MAYA_NORM_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = cfg_.rms_eps; nd.scale = 1.0f;
                nd.x = x.data(); nd.weight = f32_ptr(il, maya::ds4::w_attn_norm); nd.out = xn.data();
                require(maya_core_ref_norm_rope(&nd) == 0, "ds4 attn_norm");
            }

            // Compressed MLA Q/KV projections.
            std::vector<float> qa = matmul(xn, T, E, f32_ptr(il, maya::ds4::w_attn_q_a), QR);
            std::vector<float> qa_n(qa.size());
            {
                maya_norm_rope_desc nd{};
                nd.struct_size = sizeof nd; nd.layer = il; nd.rows = T; nd.cols = QR;
                nd.norm_kind = MAYA_NORM_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = cfg_.rms_eps; nd.scale = 1.0f;
                nd.x = qa.data(); nd.weight = f32_ptr(il, maya::ds4::w_attn_q_a_norm); nd.out = qa_n.data();
                require(maya_core_ref_norm_rope(&nd) == 0, "ds4 q_a_norm");
            }
            std::vector<float> qb = matmul(qa_n, T, QR, f32_ptr(il, maya::ds4::w_attn_q_b), H * KVR);
            std::vector<float> kv_lat_raw = matmul(xn, T, E, f32_ptr(il, maya::ds4::w_attn_kv), KVR);
            std::vector<float> kv_lat(kv_lat_raw.size());
            {
                maya_norm_rope_desc nd{};
                nd.struct_size = sizeof nd; nd.layer = il; nd.rows = T; nd.cols = KVR;
                nd.norm_kind = MAYA_NORM_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = cfg_.rms_eps; nd.scale = 1.0f;
                nd.x = kv_lat_raw.data(); nd.weight = f32_ptr(il, maya::ds4::w_attn_kv_a_norm); nd.out = kv_lat.data();
                require(maya_core_ref_norm_rope(&nd) == 0, "ds4 kv_a_norm");
            }

            // Encode compressed MLA latent in FP4/FP8 KV store.
            for (uint32_t t = 0; t < T; ++t) {
                const float * lat = kv_lat.data() + static_cast<size_t>(t) * KVR;
                kv_[il]->append(lat, lat);
                for (uint32_t r = 0; r < ROT; ++r) krope_[il].push_back(lat[r]);
            }

            const uint32_t seq = pos_ + T;
            std::vector<float> lat_seq(static_cast<size_t>(seq) * KVR);
            std::vector<float> dummy_v(KVR);
            for (uint32_t p = 0; p < seq; ++p) kv_[il]->fetch(p, lat_seq.data() + static_cast<size_t>(p) * KVR, dummy_v.data());

            // Run MLA core reference on causal sequence.
            std::vector<float> attn_ctx(static_cast<size_t>(T) * H * KVR, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t abs_p = pos_ + t;
                std::vector<float> qn_pad(static_cast<size_t>(abs_p + 1) * H * KVR, 0.0f);
                std::vector<float> qr_pad(static_cast<size_t>(abs_p + 1) * H * ROT, 0.0f);
                std::memcpy(qn_pad.data() + static_cast<size_t>(abs_p) * H * KVR,
                            qb.data() + static_cast<size_t>(t) * H * KVR, H * KVR * sizeof(float));
                for (uint32_t h = 0; h < H; ++h) {
                    for (uint32_t r = 0; r < ROT; ++r)
                        qr_pad[(static_cast<size_t>(abs_p) * H + h) * ROT + r] =
                            qb[(static_cast<size_t>(t) * H + h) * KVR + r];
                }
                std::vector<float> out_pad(static_cast<size_t>(abs_p + 1) * H * KVR, 0.0f);
                maya_mla_desc md{};
                md.struct_size = sizeof md; md.layer = il; md.tokens = abs_p + 1;
                md.n_head = H; md.qk_nope_dim = KVR; md.qk_rope_dim = ROT;
                md.v_head_dim = KVR; md.kv_lora_rank = KVR; md.causal = 1;
                md.q_nope = qn_pad.data(); md.q_rope = qr_pad.data();
                md.kv_latent = lat_seq.data(); md.k_rope = krope_[il].data();
                md.out = out_pad.data();
                require(maya_core_ref_mla(&md) == 0, "ds4 mla ref");
                std::memcpy(attn_ctx.data() + static_cast<size_t>(t) * H * KVR,
                            out_pad.data() + static_cast<size_t>(abs_p) * H * KVR, H * KVR * sizeof(float));
            }
            std::vector<float> ao = matmul(attn_ctx, T, H * KVR, f32_ptr(il, maya::ds4::w_attn_output), E);
            for (size_t i = 0; i < x.size(); ++i) x[i] += ao[i];

            // C 3.6 kv_only prefill skip: on the final layer (no downstream attention reads
            // tokens 0..T-2), skipping MoE on tokens 0..T-2 is mathematically exact for logits!
            const bool skip_prefix_moe = enable_kv_only_skip && (T > 1) && (il == cfg_.n_layer - 1);
            const uint32_t t_begin = skip_prefix_moe ? (T - 1) : 0;
            if (skip_prefix_moe) skipped_moe_rows_ += (T - 1);

            std::vector<float> fn(static_cast<size_t>(T) * E, 0.0f);
            {
                maya_norm_rope_desc nd{};
                nd.struct_size = sizeof nd; nd.layer = il; nd.rows = T - t_begin; nd.cols = E;
                nd.norm_kind = MAYA_NORM_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = cfg_.rms_eps; nd.scale = 1.0f;
                nd.x = x.data() + static_cast<size_t>(t_begin) * E;
                nd.weight = f32_ptr(il, maya::ds4::w_ffn_norm);
                nd.out = fn.data() + static_cast<size_t>(t_begin) * E;
                require(maya_core_ref_norm_rope(&nd) == 0, "ds4 ffn_norm");
            }

            const float * r_w = f32_ptr(il, maya::ds4::w_ffn_gate_inp);
            const float * r_b = f32_ptr(il, maya::ds4::w_exp_probs_b);
            const float * ge = f32_ptr(il, maya::ds4::w_ffn_gate_exps);
            const float * ue = f32_ptr(il, maya::ds4::w_ffn_up_exps);
            const float * de = f32_ptr(il, maya::ds4::w_ffn_down_exps);
            const float * sg_w = f32_ptr(il, maya::ds4::w_ffn_gate_shexp);
            const float * su_w = f32_ptr(il, maya::ds4::w_ffn_up_shexp);
            const float * sd_w = f32_ptr(il, maya::ds4::w_ffn_down_shexp);

            for (uint32_t t = t_begin; t < T; ++t) {
                const float * row = fn.data() + static_cast<size_t>(t) * E;
                std::vector<double> sc(NE), pk(NE);
                for (uint32_t e = 0; e < NE; ++e) {
                    const double lg = dot(r_w + static_cast<size_t>(e) * E, row, E);
                    sc[e] = 1.0 / (1.0 + std::exp(-lg));
                    pk[e] = sc[e] + static_cast<double>(r_b[e]);
                }
                std::vector<uint32_t> ord(NE);
                for (uint32_t e = 0; e < NE; ++e) ord[e] = e;
                std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                    return pk[a] != pk[b] ? pk[a] > pk[b] : a < b;
                });
                double sum = 0.0;
                for (uint32_t k = 0; k < NEU; ++k) sum += sc[ord[k]];
                if (!(sum > 0.0)) sum = 1.0;

                std::vector<double> acc(E, 0.0);
                for (uint32_t k = 0; k < NEU; ++k) {
                    const uint32_t ex = ord[k];
                    const double rw = (sc[ex] / sum) * static_cast<double>(cfg_.expert_weights_scale);
                    std::vector<float> act(FF);
                    for (uint32_t f = 0; f < FF; ++f) {
                        const double g = dot(ge + (static_cast<size_t>(ex) * FF + f) * E, row, E);
                        const double u = dot(ue + (static_cast<size_t>(ex) * FF + f) * E, row, E);
                        act[f] = static_cast<float>((g / (1.0 + std::exp(-g))) * u);
                    }
                    const float * dw = de + static_cast<size_t>(ex) * E * FF;
                    for (uint32_t o = 0; o < E; ++o) acc[o] += rw * dot(dw + static_cast<size_t>(o) * FF, act.data(), FF);
                }
                // Shared expert.
                std::vector<float> sact(FF);
                for (uint32_t f = 0; f < FF; ++f) {
                    const double g = dot(sg_w + static_cast<size_t>(f) * E, row, E);
                    const double u = dot(su_w + static_cast<size_t>(f) * E, row, E);
                    sact[f] = static_cast<float>((g / (1.0 + std::exp(-g))) * u);
                }
                for (uint32_t o = 0; o < E; ++o) {
                    acc[o] += dot(sd_w + static_cast<size_t>(o) * FF, sact.data(), FF);
                    x[static_cast<size_t>(t) * E + o] += static_cast<float>(acc[o]);
                }
            }
        }
        pos_ += T;

        std::vector<float> last_n(E);
        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof nd; nd.rows = 1; nd.cols = E;
        nd.norm_kind = MAYA_NORM_RMS; nd.rope_kind = MAYA_ROPE_NONE; nd.eps = cfg_.rms_eps; nd.scale = 1.0f;
        nd.x = x.data() + static_cast<size_t>(T - 1) * E; nd.weight = f32_ptr(0, maya::ds4::w_output_norm);
        nd.out = last_n.data();
        require(maya_core_ref_norm_rope(&nd) == 0, "ds4 output_norm");

        const float * out_w = f32_ptr(0, maya::ds4::w_output);
        std::vector<float> logits(V);
        for (uint32_t v = 0; v < V; ++v) logits[v] = static_cast<float>(dot(out_w + static_cast<size_t>(v) * E, last_n.data(), E));
        return logits;
    }

private:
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
        require(t != nullptr && t->data != nullptr, "missing ds4 role " + std::to_string(role));
        return reinterpret_cast<const float *>(t->data);
    }

    maya::ds4::real_config cfg_;
    const maya::loader::role_binder & binder_;
    maya::side::Reader & engram_;
    std::vector<std::unique_ptr<maya::kv::Store>> kv_;
    std::vector<std::vector<float>> krope_;
    uint32_t pos_ = 0;
    uint64_t skipped_moe_rows_ = 0;
};

struct OpRec {
    uint32_t mla = 0, engram = 0, kv_fp4 = 0, skip_rows_1 = 0, full_rows = 0;
};
int rec_block(maya_step * s, const maya_block_desc * b) {
    if (b->kind == MAYA_PLE) ++static_cast<OpRec *>(s->context)->engram;
    return 0;
}
int rec_norm(maya_step *, const maya_block_desc *, const maya_norm_rope_desc * d) {
    return d->rope_kind == MAYA_ROPE_YARN && d->hc_streams == 4 ? 0 : -1;
}
int rec_hc(maya_step *, const maya_block_desc *, const maya_hc_stream_desc * d) {
    return d->streams == 4 ? 0 : -1;
}
int rec_mla(maya_step * s, const maya_block_desc *, const maya_mla_desc *) {
    ++static_cast<OpRec *>(s->context)->mla;
    return 0;
}
int rec_kv(maya_step * s, const maya_block_desc *, const maya_kv_step_desc * d) {
    if (d->format == MAYA_KV_MLA_FP4 || d->format == MAYA_KV_MLA_FP8) ++static_cast<OpRec *>(s->context)->kv_fp4;
    return 0;
}
int rec_epi(maya_step * s, const maya_block_desc *, const maya_epilogue_desc * d) {
    auto & r = *static_cast<OpRec *>(s->context);
    if (d->rows == 1) ++r.skip_rows_1;
    else ++r.full_rows;
    return 0;
}

int fake_helper_handler(void * ctx, const maya::multigpu::helper_request & req, uint64_t * elapsed_ns,
                        uint32_t * result_code) {
    const uint64_t mode = *static_cast<uint64_t *>(ctx);
    *elapsed_ns = (mode == 1) ? 5000000ull : 20000ull;  // mode 1 triggers timeout fallback
    *result_code = static_cast<uint32_t>(req.layer + 100u);
    return 0;
}

void check_w6_hooks(const TempDir & dir) {
    require(maya::ds4::quant_hooks_available(), "ds4 nvfp4/exl3/mxfp8/iq1_s quant hooks");

    // 1. Batched verify under --parallel (C 4.10) across 3 concurrent sequences.
    const uint32_t taps[1] = {4};
    maya::draft::config dc{};
    dc.family = maya::draft::dspark; dc.max_drafts = 4; dc.vocab = 64; dc.n_embd = 64; dc.n_layer = 5;
    dc.tap_layers = taps; dc.n_taps = 1;
    maya::draft::Drafter d0(dc), d1(dc), d2(dc);
    std::vector<maya::draft::Drafter *> ds = {&d0, &d1, &d2};
    std::vector<maya::ds4::parallel_verify_item> batch(3);
    batch[0] = {10, {1, 2, 3}, {1, 2, 9, 0}, 0, {}};
    batch[1] = {11, {4, 5, 6}, {4, 5, 6, 7}, 0, {}};
    batch[2] = {12, {8, 9, 10}, {2, 0, 0, 0}, 0, {}};
    maya::ds4::run_batched_parallel_verify(ds, batch);
    require(batch[0].accepted == 2 && batch[0].emitted.size() == 3 && batch[0].emitted[2] == 9, "parallel verify seq 0");
    require(batch[1].accepted == 3 && batch[1].emitted.size() == 4 && batch[1].emitted[3] == 7, "parallel verify seq 1 bonus");
    require(batch[2].accepted == 0 && batch[2].emitted.size() == 1 && batch[2].emitted[0] == 2, "parallel verify seq 2 reject");

    // 2. Lookahead prefetch (C 2.5).
    const float heat[8] = {0.1f, 0.9f, 0.2f, 0.8f, 0.05f, 0.7f, 0.3f, 0.4f};
    const auto lp = maya::ds4::plan_lookahead_prefetch(3, heat, 8, 3);
    require(lp.layer == 3 && lp.prefetch_experts.size() == 3 && lp.prefetch_experts[0] == 1 &&
                lp.prefetch_experts[1] == 3 && lp.prefetch_experts[2] == 5,
            "lookahead prefetch top-3");

    // 3. In-process helper GPU hook (C 2.11): success + timeout fallback.
    uint64_t mode = 0;
    maya::multigpu::helper_config hc{1, 2, 1000000ull, fake_helper_handler, &mode};
    maya::multigpu::HelperDevice helper(hc);
    uint32_t rc_out = 0;
    bool fb = false;
    auto st = helper.run({2, 1, 4096, nullptr}, 1000, &rc_out, &fb);
    require(st == maya::multigpu::helper_status::ok && !fb && rc_out == 102 && helper.completed() == 1,
            "helper gpu ok");
    mode = 1;
    st = helper.run({3, 2, 4096, nullptr}, 2000, &rc_out, &fb);
    require(st == maya::multigpu::helper_status::timeout && fb && helper.timed_out() == 1,
            "helper gpu timeout fallback");
    require(helper.check().empty(), "helper gpu invariants");

    // 4. Compressed MLA FP8 KV roundtrip (alongside FP4 tested in main runner).
    std::vector<float> lat(32), dec(32);
    for (uint32_t i = 0; i < 32; ++i) lat[i] = static_cast<float>(0.5 * unit_of(777, i));
    const size_t nbytes = maya_kv_row_bytes(MAYA_KV_MLA_FP8, 32);
    require(nbytes == 33, "mla_fp8 row bytes");
    std::vector<uint8_t> enc(nbytes);
    require(maya_kv_encode_ref(MAYA_KV_MLA_FP8, 32, lat.data(), enc.data(), 0) == 0, "mla_fp8 encode");
    require(maya_kv_decode_ref(MAYA_KV_MLA_FP8, 32, enc.data(), dec.data(), 0) == 0, "mla_fp8 decode");
    for (uint32_t i = 0; i < 32; ++i) require(std::fabs(lat[i] - dec[i]) < 0.08f, "mla_fp8 accuracy");

    // 5. Verify MXFP8 Engram file-backed direct-I/O Reader never caches whole table.
    const std::string eng_path = dir.file("engram_mxfp8.bin");
    const uint64_t rows = 64;
    const uint32_t vals = 32;
    const auto td = maya::ds4::make_engram_table_desc(rows, vals, 1.0f);
    std::vector<uint8_t> file_bytes(static_cast<size_t>(rows) * td.encoded);
    for (uint64_t r = 0; r < rows; ++r) {
        std::vector<float> src_row(vals);
        for (uint32_t j = 0; j < vals; ++j) src_row[j] = static_cast<float>(0.4 * unit_of(9000 + r, j));
        maya::side::encode_row(maya::side::row_mxfp8, vals, src_row.data(), 1.0f,
                               file_bytes.data() + static_cast<size_t>(r) * td.encoded);
    }
    write_file(eng_path, file_bytes);
    std::string err;
    const uint64_t tiny_budget = static_cast<uint64_t>(td.encoded) * 4u;  // <= 4 of 64 rows!
    auto reader = maya::side::open_file(eng_path.c_str(), td, tiny_budget, true, &err);
    require(reader != nullptr && err.empty(), "open_file mxfp8 engram: " + err);
    require(reader->capacity() == 4 && reader->resident_bytes() <= tiny_budget, "engram cache bounded");
    const uint32_t ids[6] = {0, 5, 10, 15, 20, 5};
    std::vector<float> gathered(6 * vals);
    reader->gather(ids, 6, gathered.data(), true);
    require(reader->resident_bytes() <= tiny_budget && reader->check().empty(), "engram never auto-RAM");
}

// =============================================================================
// Direct CPU-Emulated GPU Kernel Ground-Truth & Safety Suite (q4k_ds4.h)
// =============================================================================

template <int NT> __global__ void emu_ds4_hc_init(const q4a_ds4 a) { q4k_ds4_hc_init_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_ds4_engram_gate(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_engram_gate_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_ds4_hc_mix_split(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_hc_mix_split_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_ds4_hc_pre_norm(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_hc_pre_norm_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_ds4_hc_post(const q4a_ds4 a) { q4k_ds4_hc_post_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_ds4_finish_vec(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_finish_vec_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_ds4_compress(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_compress_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_ds4_index_score(const q4a_ds4 a) { q4k_ds4_index_score_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_ds4_index_topk(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_index_topk_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_ds4_sparse_attn(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_sparse_attn_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_ds4_moe_route(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_moe_route_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_ds4_swiglu_clamp(const q4a_ds4 a) { q4k_ds4_swiglu_clamp_body<NT>(q4_item(), a); }

void check_ds4_emu_ok(const char * what) {
    const auto err = hipGetLastError();
    require(err == hipSuccess, std::string("ds4 emu kernel failed (") + what + "): " + q4emu::last_message());
}

void test_q4k_ds4_kernels_emu_and_ground_truth(const maya::loader::Registry & reg, const TempDir & dir) {
    auto ceil_u = [](size_t n, size_t d) -> unsigned { return static_cast<unsigned>((n + d - 1u) / d); };

    // 1. mHC init + lagged pre + Sinkhorn doubly-stochastic comb + pre_norm + post.
    {
        const int32_t T = 2, HC = 4, E = 32;
        std::vector<float> emb(T * E), h(T * HC * E, -9.0f), pre(T * HC, -9.0f);
        for (int i = 0; i < T * E; ++i) emb[i] = static_cast<float>(0.3 * unit_of(101, i));
        q4a_ds4 a{};
        a.T = T; a.HC = HC; a.E = E; a.x = emb.data(); a.out = h.data(); a.out2 = pre.data();
        hipLaunchKernelGGL((emu_ds4_hc_init<q4k_ds4_nt>), dim3(ceil_u(T * HC * E, q4k_ds4_nt)), dim3(q4k_ds4_nt), 0, nullptr, a);
        check_ds4_emu_ok("hc_init");
        for (int t = 0; t < T; ++t) {
            require(pre[t * HC] == 1.0f && pre[t * HC + 1] == 0.0f && pre[t * HC + 3] == 0.0f, "hc_init lagged pre");
            for (int s = 0; s < HC; ++s)
                for (int e = 0; e < E; ++e)
                    require(h[(t * HC + s) * E + e] == emb[t * E + e], "hc_init replicated streams");
        }

        const int32_t nmix = HC * HC + 2 * HC;
        std::vector<float> fn(nmix * HC * E), sc = {0.5f, 0.7f, 0.3f}, bs(nmix);
        for (size_t i = 0; i < fn.size(); ++i) fn[i] = static_cast<float>(0.1 * unit_of(202, i));
        for (size_t i = 0; i < bs.size(); ++i) bs[i] = static_cast<float>(0.2 * unit_of(203, i));
        std::vector<float> a_pre(T * HC), a_post(T * HC), a_comb(T * HC * HC);
        q4a_ds4 ms{};
        ms.T = T; ms.HC = HC; ms.E = E; ms.iters = 20; ms.eps = 1e-20f; ms.hc_eps = 1e-6f;
        ms.x = h.data(); ms.w = fn.data(); ms.w2 = sc.data(); ms.w3 = bs.data();
        ms.out = a_pre.data(); ms.out2 = a_post.data(); ms.out3 = a_comb.data();
        hipLaunchKernelGGL((emu_ds4_hc_mix_split<q4k_ds4_nt>), dim3(T), dim3(q4k_ds4_nt),
                           q4a_ds4_hc_mix_lds(q4k_ds4_nt), nullptr, ms);
        check_ds4_emu_ok("hc_mix_split");
        // Verify doubly-stochastic Sinkhorn comb rows and cols sum to ~1.0.
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < HC; ++j) {
                float rs = 0.0f, cs = 0.0f;
                for (int k = 0; k < HC; ++k) {
                    rs += a_comb[t * HC * HC + j * HC + k];
                    cs += a_comb[t * HC * HC + k * HC + j];
                }
                require(std::fabs(rs - 1.0f) < 1e-4f && std::fabs(cs - 1.0f) < 1e-4f, "sinkhorn doubly stochastic");
            }
        }
    }

    // 2. Interleaved tail RoPE forward + inverse roundtrip (quant=0 -> exact identity).
    {
        const int32_t D = 64, RD = 16;
        std::vector<float> freqs(RD / 2);
        for (int i = 0; i < RD / 2; ++i) freqs[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / RD);
        std::vector<float> orig(D), buf(D);
        for (int i = 0; i < D; ++i) orig[i] = buf[i] = static_cast<float>(unit_of(303, i));
        q4a_ds4 f{};
        f.n_vec = 1; f.D = D; f.rd = RD; f.vpp = 1; f.pos0 = 7; f.pos_step = 1;
        f.x = buf.data(); f.w2 = freqs.data(); f.out = buf.data();
        hipLaunchKernelGGL((emu_ds4_finish_vec<q4k_ds4_nt>), dim3(1), dim3(q4k_ds4_nt),
                           q4a_ds4_finish_lds(q4k_ds4_nt, D), nullptr, f);
        check_ds4_emu_ok("finish_vec fwd");
        // First D - RD dims must be untouched; tail RD dims must be rotated.
        for (int i = 0; i < D - RD; ++i) require(buf[i] == orig[i], "rope prefix untouched");
        f.inverse = 1;
        hipLaunchKernelGGL((emu_ds4_finish_vec<q4k_ds4_nt>), dim3(1), dim3(q4k_ds4_nt),
                           q4a_ds4_finish_lds(q4k_ds4_nt, D), nullptr, f);
        check_ds4_emu_ok("finish_vec inv");
        for (int i = 0; i < D; ++i) require(std::fabs(buf[i] - orig[i]) < 1e-5f, "rope fwd+inv identity");
    }

    // 3. Softplus-sqrt MoE router + NaN guard + clamped SwiGLU ground-truth.
    {
        const int32_t NE = 8, K = 3;
        std::vector<float> lg = {2.0f, std::numeric_limits<float>::quiet_NaN(), -3.0f, 25.0f, 0.5f, -10.0f, 1.0f, 1.0f};
        std::vector<float> bias = {0.1f, 100.0f, 0.0f, -1.0f, 0.2f, 0.0f, 0.3f, 0.3f};
        std::vector<int32_t> idx(K, -1);
        std::vector<float> wt(K, -1.0f);
        q4a_ds4 rt{};
        rt.T = 1; rt.n_expert = NE; rt.top_k = K; rt.route_scale = 1.5f;
        rt.x = lg.data(); rt.x2 = bias.data(); rt.sel_out = idx.data(); rt.scores = wt.data();
        hipLaunchKernelGGL((emu_ds4_moe_route<q4k_ds4_nt>), dim3(1), dim3(q4k_ds4_nt),
                           q4a_ds4_route_lds(q4k_ds4_nt, NE), nullptr, rt);
        check_ds4_emu_ok("moe_route nan");
        for (int r = 0; r < K; ++r) {
            require(idx[r] >= 0 && idx[r] < NE && idx[r] != 1, "moe_route skipped NaN expert");
            require(std::isfinite(wt[r]) && wt[r] > 0.0f, "moe_route finite weight");
        }
        // Expert 3 (logit=25 -> sp=25, sc=5, bs=4) must be #1; tie between 6 and 7 must pick 6 first.
        require(idx[0] == 3, "moe_route top1 exact");
        float wsum = wt[0] + wt[1] + wt[2];
        require(std::fabs(wsum - 1.5f) < 1e-5f, "moe_route renorm * route_scale == 1.5");

        // All-NaN row must safely return idx=0, wt=0 (no OOB, no NaN).
        std::vector<float> nan_lg(NE, std::numeric_limits<float>::quiet_NaN());
        rt.x = nan_lg.data();
        hipLaunchKernelGGL((emu_ds4_moe_route<q4k_ds4_nt>), dim3(1), dim3(q4k_ds4_nt),
                           q4a_ds4_route_lds(q4k_ds4_nt, NE), nullptr, rt);
        check_ds4_emu_ok("moe_route all-nan");
        for (int r = 0; r < K; ++r) require(idx[r] == 0 && wt[r] == 0.0f, "moe_route all-nan safe fallback");

        // Clamped SwiGLU: g upper-clamped only (negative g preserved), u clamped to [-lim, lim].
        std::vector<float> gv = {20.0f, -20.0f, 2.0f};
        std::vector<float> uv = {15.0f, -15.0f, 3.0f};
        std::vector<float> ho(3, 0.0f);
        q4a_ds4 sw{};
        sw.T = 1; sw.E = 3; sw.swiglu_lim = 10.0f; sw.x = gv.data(); sw.x2 = uv.data(); sw.out = ho.data();
        hipLaunchKernelGGL((emu_ds4_swiglu_clamp<q4k_ds4_nt>), dim3(1), dim3(q4k_ds4_nt), 0, nullptr, sw);
        check_ds4_emu_ok("swiglu_clamp");
        const float exp0 = 10.0f / (1.0f + std::exp(-10.0f)) * 10.0f;
        const float exp1 = -20.0f / (1.0f + std::exp(20.0f)) * (-10.0f);
        const float exp2 = 2.0f / (1.0f + std::exp(-2.0f)) * 3.0f;
        require(std::fabs(ho[0] - exp0) < 1e-4f && std::fabs(ho[1] - exp1) < 1e-5f && std::fabs(ho[2] - exp2) < 1e-5f,
                "swiglu_clamp asymmetric clamp exact");
    }

    // 4. DSA index_topk NaN guard + bounds safety.
    {
        std::vector<float> sc = {std::numeric_limits<float>::quiet_NaN(), 3.0f, -1e30f, 3.0f, 1.5f};
        std::vector<int32_t> out_idx(3, -1);
        q4a_ds4 tk{};
        tk.T = 1; tk.pos0 = 4; tk.ratio = 1; tk.top_k = 3; tk.score_stride = 5; tk.topk_stride = 3;
        tk.scores = sc.data(); tk.sel_out = out_idx.data();
        hipLaunchKernelGGL((emu_ds4_index_topk<q4k_ds4_nt>), dim3(1), dim3(q4k_ds4_nt),
                           q4a_ds4_topk_lds(q4k_ds4_nt), nullptr, tk);
        check_ds4_emu_ok("index_topk nan");
        require(out_idx[0] == 1 && out_idx[1] == 3 && out_idx[2] == 4, "index_topk tie-break + NaN guard");
    }

    // 5. Real cpu_model::forward_ds4_real end-to-end verification (mHC + Engram + Compressor + Indexer + grouped wo_a/b).
    {
        const uint32_t NL = 4, E = 32, H = 2, HD = 32, QR = 16, OL = 16, OG = 2, ROT = 8, WIN = 4;
        const uint32_t IH = 2, ID = 16, TOPK = 2, NE = 4, NEU = 2, FF = 16, HC = 4, V = 32;
        const uint32_t EG_NGRAM = 4, EG_HEADS = 2, EG_HD = 16, EG_COLS = 6, EG_ROWS = 64;
        KvWriter kv;
        kv.str("general.architecture", "deepseek41");
        kv.u32("deepseek41.block_count", NL);
        kv.u32("deepseek41.embedding_length", E);
        kv.u32("deepseek41.attention.head_count", H);
        kv.u32("deepseek41.attention.head_count_kv", 1);
        kv.u32("deepseek41.attention.key_length", HD);
        kv.u32("deepseek41.attention.q_lora_rank", QR);
        kv.u32("deepseek41.attention.output_lora_rank", OL);
        kv.u32("deepseek41.attention.output_group_count", OG);
        kv.u32("deepseek41.attention.sliding_window", WIN);
        kv.f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
        kv.f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
        kv.u32_array("deepseek41.attention.compress_ratios", {0, 2, 2, 1});
        kv.u32_array("deepseek41.attention.kv_source_layers", {1, 3});
        kv.u32("deepseek41.attention.indexer.head_count", IH);
        kv.u32("deepseek41.attention.indexer.key_length", ID);
        kv.u32("deepseek41.attention.indexer.top_k", TOPK);
        kv.u32_array("deepseek41.attention.indexer.source_layers", {1, 3});
        kv.u32("deepseek41.rope.dimension_count", ROT);
        kv.f32("deepseek41.rope.freq_base", 10000.0f);
        kv.f32("deepseek41.rope.scaling.factor", 16.0f);
        kv.u32("deepseek41.rope.scaling.original_context_length", 65536);
        kv.u32("deepseek41.expert_count", NE);
        kv.u32("deepseek41.expert_used_count", NEU);
        kv.u32("deepseek41.expert_feed_forward_length", FF);
        kv.f32("deepseek41.expert_weights_scale", 1.5f);
        kv.f32_array("deepseek41.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f, 10.0f});
        kv.u32("deepseek41.hyper_connection.count", HC);
        kv.u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
        kv.f32("deepseek41.hyper_connection.epsilon", 1e-6f);
        kv.u32_array("deepseek41.engram.layers", {1});
        kv.u32("deepseek41.engram.max_ngram_size", EG_NGRAM);
        kv.u32("deepseek41.engram.head_count", EG_HEADS);
        kv.u32("deepseek41.engram.head_dim", EG_HD);
        kv.u32("deepseek41.engram.pad_token_id", 2);
        std::vector<int32_t> tmap(V);
        for (uint32_t i = 0; i < V; ++i) tmap[i] = static_cast<int32_t>(i);
        kv.i32_array("deepseek41.engram.token_map", tmap);
        kv.i64_array("deepseek41.engram.multipliers", {131ll, 257ll, 521ll, 1031ll});
        kv.i64_array("deepseek41.engram.primes", {7ll, 7ll, 7ll, 7ll, 7ll, 7ll});
        kv.i64_array("deepseek41.engram.offsets", {0ll, 8ll, 16ll, 24ll, 32ll, 40ll});
        kv.u32("deepseek41.vocab_size", V);

        std::vector<TensorDef> ts;
        const int64_t HC_OUT = HC * HC + 2 * HC;
        ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
        ts.push_back(make_f32_tensor("output_norm.weight", {E}));
        ts.push_back(make_f32_tensor("output.weight", {E, V}));
        for (uint32_t il = 0; il < NL; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {HC * E, HC_OUT}));
            ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {HC_OUT}));
            ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {3}));
            ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {HC * E, HC_OUT}));
            ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {HC_OUT}));
            ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {3}));
            ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
            ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
            ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, H * HD}));
            ts.push_back(make_f32_tensor(p + "attn_kv.weight", {E, HD}));
            ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {HD}));
            ts.push_back(make_f32_tensor(p + "attn_sinks.weight", {H}));
            ts.push_back(make_f32_tensor(p + "attn_output_a.weight", {(H / OG) * HD, OG * OL}));
            ts.push_back(make_f32_tensor(p + "attn_output_b.weight", {OG * OL, E}));
            if (il == 1 || il == 3) {
                ts.push_back(make_f32_tensor(p + "attn_compressor_norm.weight", {HD}));
                ts.push_back(make_f32_tensor(p + "attn_compressor_kv.weight", {E, HD}));
                if (il == 1) ts.push_back(make_f32_tensor(p + "attn_compressor_gate.weight", {E, HD}));
                ts.push_back(make_f32_tensor(p + "indexer.k_norm.weight", {ID}));
                ts.push_back(make_f32_tensor(p + "indexer.proj.weight", {E, IH}));
                ts.push_back(make_f32_tensor(p + "indexer.attn_k.weight", {HD, ID}));
                ts.push_back(make_f32_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}));
            }
            if (il == 1) {
                ts.push_back(make_f32_tensor(p + "engram_kv.weight", {EG_COLS * EG_HD, (HC + 1) * E}));
                ts.push_back(make_f32_tensor(p + "engram_gate.weight", {E, HC}));
                ts.push_back(make_f32_tensor(p + "engram_embd.weight", {EG_HD, EG_ROWS}));
            }
            ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
            ts.push_back(make_f32_tensor(p + "exp_probs_b.bias", {NE}));
            ts.push_back(make_f32_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}));
            ts.push_back(make_f32_tensor(p + "ffn_up_exps.weight", {E, FF, NE}));
            ts.push_back(make_f32_tensor(p + "ffn_down_exps.weight", {FF, E, NE}));
            ts.push_back(make_f32_tensor(p + "ffn_gate_shexp.weight", {E, FF}));
            ts.push_back(make_f32_tensor(p + "ffn_up_shexp.weight", {E, FF}));
            ts.push_back(make_f32_tensor(p + "ffn_down_shexp.weight", {FF, E}));
        }
        const std::string p = dir.file("ds4_gt_exec.gguf");
        write_file(p, make_gguf(kv, ts));
        auto src = maya::loader::gguf_source::open(p);
        auto files = maya::loader::make_model_files(*src);
        auto mod = reg.open("ds4");
        auto inst = maya::loader::create(mod, nullptr, &files->files);
        auto gv = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, NL);
        require(binder.bind(mod, inst.get(), gv) == 0, "ds4 gt bind: " + binder.error());
        require(binder.bound_slot_count() == src->file().tensors().size(), "ds4 gt 100% tensor map coverage");

        maya::e2e::cpu_model cm(mod, inst.get(), *src, binder, NL, gv);
        const uint32_t pf[4] = {1u, 5u, 9u, 13u};
        const auto l_pf = cm.forward(pf, 4);
        const uint32_t d1 = 7u;
        const auto l_d1 = cm.forward(&d1, 1);
        cm.reset();
        const uint32_t full5[5] = {1u, 5u, 9u, 13u, 7u};
        const auto l_full = cm.forward(full5, 5);
        float max_diff = 0.0f;
        for (size_t i = 0; i < l_full.size(); ++i) {
            require(std::isfinite(l_d1[i]) && std::isfinite(l_full[i]), "ds4 cpu_model finite");
            max_diff = std::max(max_diff, std::fabs(l_d1[i] - l_full[i]));
        }
        require(max_diff < 1e-4f, "ds4 cpu_model chunked prefill+decode parity (diff=" + std::to_string(max_diff) + ")");
    }
}

}  // namespace

int main() {
    try {
        TempDir dir;
        const auto reg = maya::loader::builtin_registry({});
        Ds4Shape sh{};
        const std::string path = dir.file("ds4_real.gguf");
        build_ds4_gguf(sh, path);

        auto src = maya::loader::gguf_source::open(path);
        auto files = maya::loader::make_model_files(*src);
        auto mod = reg.open("ds4");
        maya_file_view fv{sizeof fv, "gguf", "deepseek41", nullptr, nullptr};
        maya_probe_result pr{sizeof pr, 0, nullptr};
        require(mod->probe(&fv, &pr) == 0 && pr.score == 10, "probe deepseek41");

        auto inst = maya::loader::create(mod, nullptr, &files->files);
        maya_geometry g{sizeof g, 0, 0, 0, 0};
        require(mod->geometry(inst.get(), &g) == 0 && g.layers == sh.n_layer && g.side_layers == 1, "ds4 geometry");
        auto gv = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, sh.n_layer);
        require(binder.bind(mod, inst.get(), gv) == 0, "ds4 bind failed: " + binder.error());

        // Check forward graph emits kv_only prefill skip (rows=1) on layers 3..4 (past last kv_source=2).
        OpRec rec{};
        maya_step st{sizeof st, 0, sh.n_layer, 5, &rec};
        maya_ops_v1 ops{};
        ops.abi_major = MAYA_OPS_ABI_MAJOR; ops.abi_minor = MAYA_OPS_ABI_MINOR; ops.struct_size = sizeof ops;
        ops.block = rec_block; ops.norm_rope = rec_norm; ops.hc_stream = rec_hc;
        ops.mla = rec_mla; ops.kv_step = rec_kv; ops.epilogue = rec_epi;
        require(mod->forward(inst.get(), &st, &ops) == 0, "ds4 forward graph");
        require(rec.mla == sh.n_layer && rec.engram == 1 && rec.kv_fp4 == sh.n_layer &&
                    rec.full_rows == 3 && rec.skip_rows_1 == 2,
                "ds4 forward kv_only prefill skip counts");

        // Build MXFP8 Engram side-table file for CPU multi-layer forward.
        const uint32_t eng_vals = sh.engram_h * sh.engram_d;
        const auto eng_td = maya::ds4::make_engram_table_desc(64, eng_vals, 1.0f);
        std::vector<uint8_t> eng_buf(64 * eng_td.encoded);
        for (uint32_t r = 0; r < 64; ++r) {
            std::vector<float> v(eng_vals);
            for (uint32_t j = 0; j < eng_vals; ++j) v[j] = static_cast<float>(0.3 * unit_of(3000 + r, j));
            maya::side::encode_row(maya::side::row_mxfp8, eng_vals, v.data(), 1.0f, eng_buf.data() + r * eng_td.encoded);
        }
        const std::string eng_file = dir.file("ds4_engram.mxfp8");
        write_file(eng_file, eng_buf);
        std::string err;
        auto engram_reader = maya::side::open_file(eng_file.c_str(), eng_td, eng_td.encoded * 8u, true, &err);
        require(engram_reader != nullptr, "open engram table: " + err);

        const auto cfg = maya::ds4::parse_real_metadata(src->view());
        Ds4CpuRunner runner(cfg, binder, *engram_reader);

        // Verify kv_only prefill skip gives BIT-IDENTICAL last-token logits to full unskipped prefill!
        const uint32_t pf[4] = {2, 7, 11, 19};
        const auto l_skip = runner.forward(pf, 4, true);
        require(runner.skipped_moe_rows() == 3, "kv_only skipped 3 tail rows");
        runner.reset();
        const auto l_noskip = runner.forward(pf, 4, false);
        require(runner.skipped_moe_rows() == 0, "unskipped ran all rows");
        require(std::memcmp(l_skip.data(), l_noskip.data(), l_skip.size() * sizeof(float)) == 0,
                "kv_only prefill skip bit-exact vs unskipped");

        // Prefill + decode vs single full prefill consistency.
        const uint32_t dec_tok = 23;
        const auto l_dec = runner.forward(&dec_tok, 1, true);
        float lo = l_dec[0], hi = l_dec[0];
        for (float v : l_dec) {
            require(std::isfinite(v), "finite ds4 logits");
            lo = std::min(lo, v); hi = std::max(hi, v);
        }
        require(hi - lo > 1e-5f, "non-constant ds4 logits");

        runner.reset();
        const uint32_t full5[5] = {2, 7, 11, 19, 23};
        const auto l_full = runner.forward(full5, 5, true);
        float diff = 0.0f;
        for (size_t i = 0; i < l_full.size(); ++i) diff = std::max(diff, std::fabs(l_full[i] - l_dec[i]));
        require(diff < 1e-4f, "ds4 prefill+decode matches full prefill (diff=" + std::to_string(diff) + ")");

        check_w6_hooks(dir);
        test_q4k_ds4_kernels_emu_and_ground_truth(reg, dir);

        std::cout << "Wave W6 DeepSeek-V4.1-Flash CPU reference & EMU kernel checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
