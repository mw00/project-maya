// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// Wave W8 (NemoChonk / Mistral 5 Nano) CPU end-to-end multi-layer reference test.
// Verifies:
//   1. Real nemochonk GGUF metadata + params_json parsing and hybrid M/*/-/E pattern.
//   2. Full real-format tensor map (GDP, NoPE DSA + FP8 qscales, dense squared-ReLU FFN,
//      paired latent MXFP4/F32 MoE + shared experts, 3-stream wide residual, MTP layer)
//      with 0 unmapped tensors and 0 missing required tensors.
//   3. Forward graph block emission across M, *, -, and paired E layers.
//   4. Clean-room math references: squared_relu_clamped, wide_residual read/write,
//      NORMALIZED_SIGMOID routing, 3-Householder GDP step, FP8 KV store, MXFP4 quantreg.
//   5. Optional real-GGUF 2-shard binding audit (--real-nemochonk <path> or env
//      MAYA_TEST_NEMOCHONK_REAL): asserts 0 unmapped tensors across all 1,251 tensors.

#ifndef Q4_GPU_EMU
#define Q4_GPU_EMU 1
#endif
#ifndef Q4_EMU_WARP
#define Q4_EMU_WARP 32
#endif

#include "include/maya/core_blocks.h"
#include "include/maya/kv_cache.h"
#include "include/maya/quant_registry.h"
#include "../../models/nemochonk/src/tensor_map.h"
#include "gpu/q4k_w8.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/cpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error("w8 nemochonk cpu test failed: " + what);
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

TensorDef make_f32_tensor(const std::string & name, const std::vector<int64_t> & ne) {
    TensorDef t;
    t.name = name;
    t.ne = ne;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    const uint64_t seed = fnv1a(name);
    const double s = ne.size() == 1 ? 0.08 : 0.35 / std::sqrt(static_cast<double>(ne[0]));
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    for (int64_t i = 0; i < n; ++i) {
        float v = static_cast<float>(s * unit_of(seed, static_cast<size_t>(i)));
        if (ne.size() == 1 && name.find("norm") != std::string::npos)
            v = static_cast<float>(1.0 + 0.04 * unit_of(seed, static_cast<size_t>(i)));
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        for (int b = 0; b < 4; ++b)
            t.bytes[static_cast<size_t>(i) * 4u + b] = static_cast<uint8_t>((bits >> (8 * b)) & 0xff);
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
    void boolean(const std::string & k, bool v) { put_str(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
    void str(const std::string & k, const std::string & v) { put_str(k); put_u32(8); put_str(v); ++count; }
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
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x4e43u;
        path = std::filesystem::temp_directory_path() / ("maya_w8_nemochonk_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const std::string & name) const { return (path / name).string(); }
};

// Verify that module bind() maps EVERY tensor in a GGUF file with 0 unmapped.
void audit_gguf_bindings(const maya::loader::Module & mod, const std::string & path,
                         uint32_t expected_layers, uint32_t expected_gdp, uint32_t expected_dsa) {
    auto src = maya::loader::gguf_source::open(path);
    auto mfs = maya::loader::make_model_files(*src);
    auto geom = maya::loader::read_geometry(*src);
    auto arch = maya::loader::create(mod, nullptr, &mfs->files);
    require(arch != nullptr, "create()");

    maya_geometry mg{};
    mg.struct_size = sizeof mg;
    require(mod->geometry(arch.get(), &mg) == 0, "geometry()");
    require(mg.layers == expected_layers, "geometry layers");
    require(mg.recurrent_layers == expected_gdp, "geometry recurrent (GDP) layers");
    require(mg.attention_layers == expected_dsa, "geometry attention (DSA) layers");
    require(mg.side_layers == 0, "geometry side_layers == 0");

    std::vector<uint8_t> cut(mg.layers, 0), rec(mg.layers, 0), side(mg.layers, 0);
    maya_state_layout sl{sizeof sl, mg.layers, cut.data(), rec.data(), side.data()};
    require(mod->state(arch.get(), &sl) == 0, "state()");
    uint32_t n_cut = 0, n_rec = 0;
    for (uint32_t i = 0; i < mg.layers; ++i) {
        n_cut += cut[i] ? 1u : 0u;
        n_rec += rec[i] ? 1u : 0u;
        require(side[i] == 0, "state side == 0");
    }
    require(n_cut == expected_dsa && n_rec == expected_gdp, "state cuttable/recurrent counts");

    // Track every bound tensor name and verify 0 missing required & 0 unmapped.
    struct Track {
        const maya::loader::gguf_source * src;
        std::set<std::string> bound;
        std::string err;
    } track{src.get(), {}, {}};

    auto cb = [](void * ctx, uint32_t, const char * name, const int64_t * dims, size_t rank, int required,
                 int flat) -> int {
        auto & t = *static_cast<Track *>(ctx);
        maya_gguf_tensor gt{};
        gt.struct_size = sizeof gt;
        const int rc = t.src->view().tensor(t.src->view().context, name, &gt);
        if (rc == 0) {
            if (required) {
                t.err = std::string("missing required tensor: ") + name;
                return -1;
            }
            return 0;
        }
        if (rc < 0) {
            t.err = std::string("tensor lookup error: ") + name;
            return -1;
        }
        if (flat) {
            int64_t want = 1, got = 1;
            for (size_t i = 0; i < rank; ++i) want *= dims[i];
            for (uint32_t i = 0; i < gt.n_dims; ++i) got *= gt.ne[i];
            if (want != got) {
                t.err = std::string("flat size mismatch for ") + name;
                return -1;
            }
        } else {
            if (gt.n_dims != rank) {
                t.err = std::string("rank mismatch for ") + name;
                return -1;
            }
            for (size_t i = 0; i < rank; ++i) {
                if (gt.ne[i] != dims[i]) {
                    t.err = std::string("dim mismatch for ") + name + " axis " + std::to_string(i) +
                            " want=" + std::to_string(dims[i]) + " got=" + std::to_string(gt.ne[i]);
                    return -1;
                }
            }
        }
        t.bound.insert(name);
        return 1;
    };

    for (uint32_t il = 0; il < mg.layers; ++il) {
        maya_binder b{};
        b.struct_size = sizeof b;
        b.layer = il;
        b.required = 1;
        b.n_embd = geom.n_embd;
        b.head_dim = geom.head_dim;
        b.heads = geom.heads;
        b.kv_heads = geom.kv_heads;
        b.n_expert = geom.n_expert;
        b.context = &track;
        b.tensor = cb;
        const int rc = mod->bind(arch.get(), &b);
        require(rc == 0, "bind layer " + std::to_string(il) + " failed: " + track.err);
    }

    size_t unmapped = 0;
    std::string first_unmapped;
    for (const auto & gt : src->file().tensors()) {
        if (track.bound.find(gt.name) == track.bound.end()) {
            if (first_unmapped.empty()) first_unmapped = gt.name;
            ++unmapped;
        }
    }
    require(unmapped == 0,
            "unmapped tensors=" + std::to_string(unmapped) + " first=" + first_unmapped);

    // Verify forward graph runs cleanly over all layers.
    struct Trace {
        uint32_t n_begin = 0, n_kda = 0, n_msa = 0, n_kv = 0, n_hc = 0, n_epi = 0, n_moe = 0;
    } tr{};
    maya_ops_v1 ops{};
    ops.abi_major = MAYA_OPS_ABI_MAJOR;
    ops.abi_minor = MAYA_OPS_ABI_MINOR;
    ops.struct_size = sizeof ops;
    ops.block = [](maya_step * s, const maya_block_desc * b) -> int {
        auto & t = *static_cast<Trace *>(s->context);
        if (b->kind == MAYA_LAYER_BEGIN) ++t.n_begin;
        else if (b->kind == MAYA_MOE) ++t.n_moe;
        return 0;
    };
    ops.norm_rope = [](maya_step *, const maya_block_desc *, const maya_norm_rope_desc *) -> int { return 0; };
    ops.kda = [](maya_step * s, const maya_block_desc *, const maya_kda_desc *) -> int {
        ++static_cast<Trace *>(s->context)->n_kda;
        return 0;
    };
    ops.msa = [](maya_step * s, const maya_block_desc *, const maya_msa_desc *) -> int {
        ++static_cast<Trace *>(s->context)->n_msa;
        return 0;
    };
    ops.kv_step = [](maya_step * s, const maya_block_desc *, const maya_kv_step_desc *) -> int {
        ++static_cast<Trace *>(s->context)->n_kv;
        return 0;
    };
    ops.hc_stream = [](maya_step * s, const maya_block_desc *, const maya_hc_stream_desc *) -> int {
        ++static_cast<Trace *>(s->context)->n_hc;
        return 0;
    };
    ops.epilogue = [](maya_step * s, const maya_block_desc *, const maya_epilogue_desc *) -> int {
        ++static_cast<Trace *>(s->context)->n_epi;
        return 0;
    };

    maya_step step{};
    step.struct_size = sizeof step;
    step.first = 0;
    step.end = mg.layers;
    step.rows = 4;
    step.context = &tr;
    require(mod->forward(arch.get(), &step, &ops) == 0, "forward()");
    require(tr.n_kda == expected_gdp, "forward GDP/KDA count");
    require(tr.n_msa == expected_dsa, "forward DSA/MSA count");
    require(tr.n_kv == expected_dsa, "forward KV step count");
    require(tr.n_moe > 0 && tr.n_hc > 0 && tr.n_epi > 0, "forward MoE/wide-res/epilogue counts");
}

void test_synthetic_real_gguf(const maya::loader::Module & mod) {
    // Mini hybrid pattern exercising every layer kind:
    //   0: M (standalone GDP)
    //   1: - (dense squared-ReLU FFN)
    //   2: * (DSA NoPE + paired MoE for slot 3)
    //   3: E (paired into layer 2)
    //   4: M (GDP + paired MoE for slot 5)
    //   5: E (paired into layer 4)
    //   6: - (dense squared-ReLU FFN)
    // 7 layers: M-*EME- -> 0:M, 1:-, 2:*, 3:E, 4:M, 5:E, 6:-
    const std::string pattern = "M-*EME-";
    const uint32_t n_layer = static_cast<uint32_t>(pattern.size());
    const int64_t E = 64, FF = 128, H = 4, KVH = 1, HD = 32;
    const int64_t Q_DIM = H * HD, KV_DIM = KVH * HD;
    const int64_t IH = 4, ID = 16;
    const int64_t GDP_H = 4, GDP_QKD = 16, GDP_VD = 8, HH = 3, CK = 4;
    const int64_t QK_DIM = GDP_H * GDP_QKD, V_DIM = GDP_H * GDP_VD;
    const int64_t NE = 8, NEU = 2, EFF = 64, EL = 32, WR = 3, V = 128, QB = 32;

    KvWriter kv;
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", n_layer);
    kv.u32("nemochonk.context_length", 4096);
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
    kv.f32("nemochonk.expert_weights_scale", 3.16f);
    kv.u32("nemochonk.vocab_size", static_cast<uint32_t>(V));
    kv.str("nemochonk.hybrid_layer_pattern", pattern);
    kv.str("nemochonk.ffn_type", "squared_relu");
    kv.f32("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
    kv.boolean("nemochonk.unemb_logits_in_fp32", true);
    kv.boolean("nemochonk.tied_embeddings", false);
    kv.str("nemochonk.nope", "nope");
    kv.str("nemochonk.params_json",
           "{\"gdp\":{\"conv_kernel_size\":4,\"n_qk_heads\":4,\"n_v_heads\":4,\"num_householder\":3,"
           "\"qk_head_dim\":16,\"v_head_dim\":8},"
           "\"dsa\":{\"fp8_kv_cache\":true,\"head_dim\":16,\"n_heads\":4,\"topk\":64},"
           "\"moe\":{\"expert_latent_dim\":32,\"shortcut_moe_pos1\":true},"
           "\"residual\":{\"wide_residual\":{\"num_residuals\":3}},"
           "\"mtp\":{\"depth\":3,\"n_layers\":1},"
           "\"quantization\":{\"block_size_in\":32}}");

    std::vector<TensorDef> ts;
    auto add = [&](const std::string & name, const std::vector<int64_t> & ne) {
        ts.push_back(make_f32_tensor(name, ne));
    };
    auto add_conn = [&](const std::string & cp) {
        add(cp + ".reader.read_logit", {WR});
        add(cp + ".writer.discount.retention_logit", {WR});
        add(cp + ".writer.write_logit", {WR});
    };
    auto add_moe = [&](const std::string & p, bool with_conn) {
        add(p + "ffn_norm.weight", {E});
        if (with_conn) {
            add_conn(p + "ffn_connection");
            add(p + "shortcut_moe_reader.read_logit", {WR});
        }
        add(p + "shortcut_moe_pre_norm.weight", {E});
        add(p + "gate.weight", {E, NE});
        add(p + "router_biases", {NE});
        add(p + "routed_expert_down_proj.weight", {E, EL});
        add(p + "routed_expert_norm.weight", {EL});
        add(p + "routed_expert_up_proj.weight", {EL, E});
        add(p + "experts.w1.weight", {EL, EFF, NE});
        add(p + "experts.w2.weight", {EFF, EL, NE});
        add(p + "shared_experts.w1.weight", {E, EFF});
        add(p + "shared_experts.w1.qscale_weight", {E / QB, EFF});
        add(p + "shared_experts.w2.weight", {EFF, E});
        add(p + "shared_experts.w2.qscale_weight", {EFF / QB, E});
    };
    auto add_dsa = [&](const std::string & p, bool with_conn) {
        add(p + "attention_norm.weight", {E});
        if (with_conn) add_conn(p + "attention_connection");
        add(p + "attention.wq.weight", {E, Q_DIM});
        add(p + "attention.wq.qscale_weight", {E / QB, Q_DIM});
        add(p + "attention.wk.weight", {E, KV_DIM});
        add(p + "attention.wk.qscale_weight", {E / QB, KV_DIM});
        add(p + "attention.wv.weight", {E, KV_DIM});
        add(p + "attention.wv.qscale_weight", {E / QB, KV_DIM});
        add(p + "attention.wo.weight", {Q_DIM, E});
        add(p + "attention.wo.qscale_weight", {Q_DIM / QB, E});
        add(p + "attention.indexer.q_input_norm.weight", {E});
        add(p + "attention.indexer.q_input_norm.bias", {E});
        add(p + "attention.indexer.k_norm.weight", {ID});
        add(p + "attention.indexer.k_norm.bias", {ID});
        add(p + "attention.indexer.wq_b.weight", {E, IH * ID});
        add(p + "attention.indexer.wq_b.qscale_weight", {E / QB, IH * ID});
        add(p + "attention.indexer.wk.weight", {E, ID});
        add(p + "attention.indexer.weights_proj.weight", {E, IH});
    };

    // Globals + MTP layer.
    add("tok_embeddings.weight", {E, V});
    add("norm.weight", {E});
    add("output.weight", {E, V});
    add("wide_residual_readout.read_logit", {WR});
    add("mtp_linear.weight", {2 * E, E});
    add("mtp_linear.qscale_weight", {2 * E / QB, E});
    add("mtp_norm.weight", {E});
    add("mtp_norm_e.weight", {E});
    add("mtp_norm_h.weight", {E});
    add_dsa("mtp_layers.0.", false);
    add_moe("mtp_layers.0.", false);

    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "layers." + std::to_string(il) + ".";
        const char k = pattern[il];
        if (k == 'M') {
            add(p + "attention_norm.weight", {E});
            add_conn(p + "attention_connection");
            add(p + "attention.wq.weight", {E, QK_DIM});
            add(p + "attention.wk.weight", {E, HH * QK_DIM});
            add(p + "attention.wv.weight", {E, HH * V_DIM});
            add(p + "attention.q_conv1d.weight", {CK, QK_DIM});
            add(p + "attention.k_conv1d.weight", {CK, HH * QK_DIM});
            add(p + "attention.v_conv1d.weight", {CK, HH * V_DIM});
            add(p + "attention.w_decay.weight", {E, GDP_H});
            add(p + "attention.w_beta.weight", {E, HH * GDP_H});
            add(p + "attention.decay.A_log", {GDP_H});
            add(p + "attention.decay.dt_bias", {GDP_H});
            add(p + "attention.wo_gate.weight", {E, V_DIM});
            add(p + "attention.o_norm.weight", {V_DIM});
            add(p + "attention.wo.weight", {V_DIM, E});
            if (il + 1 < n_layer && pattern[il + 1] == 'E') add_moe(p, true);
        } else if (k == '*') {
            add_dsa(p, true);
            if (il + 1 < n_layer && pattern[il + 1] == 'E') add_moe(p, true);
        } else if (k == '-') {
            add(p + "ffn_norm.weight", {E});
            add_conn(p + "ffn_connection");
            add(p + "ffn.ffn.w1.weight", {E, FF});
            add(p + "ffn.ffn.w1.qscale_weight", {E / QB, FF});
            add(p + "ffn.ffn.w2.weight", {FF, E});
            add(p + "ffn.ffn.w2.qscale_weight", {FF / QB, E});
        }
    }

    TempDir tmp;
    const std::string path = tmp.file("tiny_nemochonk_real.gguf");
    write_file(path, make_gguf(kv, ts));
    audit_gguf_bindings(mod, path, n_layer, 2, 1);
}

void test_metadata_parsing_variants() {
    TempDir tmp;
    auto make_base_kv = []() {
        KvWriter kv;
        kv.str("general.architecture", "nemochonk");
        kv.u32("nemochonk.block_count", 2);
        kv.u32("nemochonk.embedding_length", 64);
        kv.u32("nemochonk.attention.head_count", 4);
        kv.u32("nemochonk.attention.key_length", 32);
        kv.str("nemochonk.hybrid_layer_pattern", "M-");
        return kv;
    };
    const std::vector<TensorDef> minimal_ts = {make_f32_tensor("tok_embeddings.weight", {64, 16})};

    // 1. Defaults when neither flat keys nor params_json specify retention/dsa/router fields.
    {
        const std::string path = tmp.file("meta_defaults.gguf");
        write_file(path, make_gguf(make_base_kv(), minimal_ts));
        auto src = maya::loader::gguf_source::open(path);
        const auto cfg = maya::nemochonk::parse_real_metadata(src->view());
        require(std::fabs(cfg.wide_residual_max_forget - 0.1f) < 1e-7f, "default max_forget == 0.1");
        require(std::fabs(cfg.dsa_norm_eps - 1e-6f) < 1e-9f, "default dsa_norm_eps == 1e-6");
        require(cfg.router_bias_space == "score", "default router_bias_space == score");
    }

    // 2. params_json fields (nested retention.max_forget, dsa.norm_eps, moe.router_bias_space).
    {
        KvWriter kv = make_base_kv();
        kv.str("nemochonk.params_json",
               "{\"dsa\":{\"n_heads\":4,\"head_dim\":16,\"topk\":64,\"norm_eps\":2.5e-5},"
               "\"moe\":{\"expert_latent_dim\":32,\"router_bias_space\":\"logit\"},"
               "\"residual\":{\"wide_residual\":{\"num_residuals\":3,\"retention\":{\"init\":0.999,\"max_forget\":0.25}}}}");
        const std::string path = tmp.file("meta_json.gguf");
        write_file(path, make_gguf(kv, minimal_ts));
        auto src = maya::loader::gguf_source::open(path);
        const auto cfg = maya::nemochonk::parse_real_metadata(src->view());
        require(std::fabs(cfg.wide_residual_max_forget - 0.25f) < 1e-6f, "json max_forget == 0.25");
        require(std::fabs(cfg.dsa_norm_eps - 2.5e-5f) < 1e-9f, "json dsa_norm_eps == 2.5e-5");
        require(cfg.router_bias_space == "logit", "json router_bias_space == logit");
    }

    // 3. Flat nemochonk.params.* GGUF keys standalone (without params_json).
    {
        KvWriter kv = make_base_kv();
        kv.f32("nemochonk.params.residual.wide_residual.retention.max_forget", 0.35f);
        kv.f32("nemochonk.params.dsa.norm_eps", 5e-6f);
        kv.str("nemochonk.params.moe.router_bias_space", "logit");
        const std::string path = tmp.file("meta_flat.gguf");
        write_file(path, make_gguf(kv, minimal_ts));
        auto src = maya::loader::gguf_source::open(path);
        const auto cfg = maya::nemochonk::parse_real_metadata(src->view());
        require(std::fabs(cfg.wide_residual_max_forget - 0.35f) < 1e-6f, "flat max_forget == 0.35");
        require(std::fabs(cfg.dsa_norm_eps - 5e-6f) < 1e-9f, "flat dsa_norm_eps == 5e-6");
        require(cfg.router_bias_space == "logit", "flat router_bias_space == logit");
    }

    // 4. Flat keys override params_json values when both are present.
    {
        KvWriter kv = make_base_kv();
        kv.str("nemochonk.params_json",
               "{\"dsa\":{\"norm_eps\":1e-4},"
               "\"moe\":{\"router_bias_space\":\"logit\"},"
               "\"residual\":{\"wide_residual\":{\"num_residuals\":3,\"retention\":{\"max_forget\":0.4}}}}");
        kv.f32("nemochonk.params.residual.wide_residual.retention.max_forget", 0.15f);
        kv.f32("nemochonk.params.dsa.norm_eps", 2e-6f);
        kv.str("nemochonk.params.moe.router_bias_space", "score");
        const std::string path = tmp.file("meta_flat_override.gguf");
        write_file(path, make_gguf(kv, minimal_ts));
        auto src = maya::loader::gguf_source::open(path);
        const auto cfg = maya::nemochonk::parse_real_metadata(src->view());
        require(std::fabs(cfg.wide_residual_max_forget - 0.15f) < 1e-6f, "flat override max_forget == 0.15");
        require(std::fabs(cfg.dsa_norm_eps - 2e-6f) < 1e-9f, "flat override dsa_norm_eps == 2e-6");
        require(cfg.router_bias_space == "score", "flat override router_bias_space == score");
    }

    // 5. Invalid router_bias_space is rejected.
    {
        KvWriter kv = make_base_kv();
        kv.str("nemochonk.params.moe.router_bias_space", "invalid");
        const std::string path = tmp.file("meta_bad_bias_space.gguf");
        write_file(path, make_gguf(kv, minimal_ts));
        auto src = maya::loader::gguf_source::open(path);
        bool threw = false;
        try {
            (void) maya::nemochonk::parse_real_metadata(src->view());
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw, "invalid router_bias_space throws");
    }
}

void test_clean_room_math_helpers() {
    // 1. Squared ReLU with soft tanh pre-clamp: (max(0, c * tanh(x / c)))^2 (asymptote c^2 = 256).
    require(maya::nemochonk::squared_relu_clamped(-2.5f, 16.0f) == 0.0f, "sq_relu negative");
    require(maya::nemochonk::squared_relu_clamped(0.0f, 16.0f) == 0.0f, "sq_relu zero");
    const float v_small = maya::nemochonk::squared_relu_clamped(2.0f, 16.0f);
    const float want_small = std::pow(16.0f * std::tanh(2.0f / 16.0f), 2.0f);
    require(std::fabs(v_small - want_small) < 1e-6f, "sq_relu clamped small");
    const float v_large = maya::nemochonk::squared_relu_clamped(1000.0f, 16.0f);
    require(std::fabs(v_large - 256.0f) < 1e-4f, "sq_relu asymptote c^2 == 256");
    require(std::fabs(maya::nemochonk::squared_relu_clamped(3.0f, 0.0f) - 9.0f) < 1e-6f, "sq_relu unclamped");

    // 2. 3-stream wide residual read: independent per-stream sigmoid(read_logit[s]) (unnormalized).
    float streams[3 * 4] = {1, 2, 3, 4,  10, 20, 30, 40,  100, 200, 300, 400};
    const float read_zero[3] = {0.0f, 0.0f, 0.0f};  // sigmoid(0) = 0.5 each -> sum of weights 1.5
    float out[4] = {};
    maya::nemochonk::wide_residual_read(streams, read_zero, 3, 4, out);
    require(std::fabs(out[0] - 55.5f) < 1e-5f, "wide_residual unnormalized sigmoid read (zero logits)");
    require(std::fabs(out[3] - 222.0f) < 1e-5f, "wide_residual unnormalized sigmoid read col 3");
    const float read_asym[3] = {-100.0f, 0.0f, 100.0f};  // weights {0.0, 0.5, 1.0}
    maya::nemochonk::wide_residual_read(streams, read_asym, 3, 4, out);
    require(std::fabs(out[0] - 105.0f) < 1e-5f, "wide_residual asymmetric sigmoid read");

    // 3. 3-stream wide residual write: r = 1 - max_forget * sigmoid(-retain_logit), w = 2 * sigmoid(write_logit).
    const float delta[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float retain_l[3] = {100.0f, 0.0f, -100.0f};  // default max_forget=0.1 -> r = {1.0, 0.95, 0.90}
    const float write_l[3] = {0.0f, 100.0f, -100.0f};   // w = 2*sigmoid(write_l) = {1.0, 2.0, 0.0}
    maya::nemochonk::wide_residual_write(streams, delta, retain_l, write_l, 3, 4);
    require(std::fabs(streams[0] - (1.0f * 1.0f + 1.0f)) < 1e-5f, "wide_residual stream 0 write (high retain)");
    require(std::fabs(streams[4] - (0.95f * 10.0f + 2.0f)) < 1e-5f, "wide_residual stream 1 write (zero retain, max write)");
    require(std::fabs(streams[8] - (0.90f * 100.0f + 0.0f)) < 1e-5f, "wide_residual stream 2 write (neg retain, zero write)");

    // Explicit max_forget scaling with negative retain_logit.
    float streams_mf[2 * 2] = {10.0f, 20.0f,  10.0f, 20.0f};
    const float delta_mf[2] = {2.0f, -4.0f};
    const float retain_mf[2] = {-1.0f, 1.0f};
    const float write_mf[2] = {0.0f, 0.0f};  // w = 2 * 0.5 = 1.0
    const float mf = 0.25f;
    maya::nemochonk::wide_residual_write(streams_mf, delta_mf, retain_mf, write_mf, 2, 2, mf);
    const float r0 = 1.0f - mf * (1.0f / (1.0f + std::exp(-1.0f)));  // sigmoid(-(-1)) = sigmoid(+1)
    const float r1 = 1.0f - mf * (1.0f / (1.0f + std::exp(1.0f)));   // sigmoid(-(+1)) = sigmoid(-1)
    require(std::fabs(streams_mf[0] - (r0 * 10.0f + 2.0f)) < 1e-5f, "wide_residual max_forget neg retain");
    require(std::fabs(streams_mf[2] - (r1 * 10.0f + 2.0f)) < 1e-5f, "wide_residual max_forget pos retain");

    // 4. NORMALIZED_SIGMOID top-K routing in both "score" and "logit" bias spaces.
    const float logits[6] = {-1.0f, 0.5f, 2.0f, -0.5f, 1.0f, 0.0f};
    const float biases[6] = {0.0f, 0.8f, 0.0f, 0.0f, 0.0f, 0.0f};  // lifts expert 1 in score space
    auto chosen = maya::nemochonk::normalized_sigmoid_route(logits, biases, 6, 3, 3.16f, "score");
    require(chosen.size() == 3, "route topk count");
    float wsum = 0.0f;
    for (const auto & e : chosen) wsum += e.weight;
    require(std::fabs(wsum - 3.16f) < 1e-5f, "route weights sum to routed_scale");
    require(chosen[0].index == 1 && chosen[1].index == 2 && chosen[2].index == 4, "route score-space bias ordering");

    // Case where "score" vs "logit" bias space selects different top-1 experts.
    const float cmp_logits[2] = {0.0f, 3.0f};
    const float cmp_biases[2] = {0.5f, 0.0f};
    // score space: e0 = 0.5 + 0.5 = 1.0 > e1 = sigmoid(3.0) ~= 0.9526 -> picks e0
    auto score_top1 = maya::nemochonk::normalized_sigmoid_route(cmp_logits, cmp_biases, 2, 1, 3.16f, "score");
    // logit space: e0 = 0.0 + 0.5 = 0.5 < e1 = 3.0 + 0.0 = 3.0 -> picks e1
    auto logit_top1 = maya::nemochonk::normalized_sigmoid_route(cmp_logits, cmp_biases, 2, 1, 3.16f, "logit");
    require(score_top1.size() == 1 && score_top1[0].index == 0, "route score space selects expert 0");
    require(logit_top1.size() == 1 && logit_top1[0].index == 1, "route logit space selects expert 1");
    require(std::fabs(logit_top1[0].weight - 3.16f) < 1e-5f, "route logit space normalizes sigmoid weights");

    // 5. 3-Householder GDP linear attention step (orthonormal + decayed scaled-q check).
    float state[2 * 2] = {0, 0, 0, 0};
    const float q[2] = {1.0f, 0.0f};
    const float k_hh[3 * 2] = {1, 0,  0, 1,  1, 0};
    const float v_hh[3 * 2] = {2, 3,  4, 5,  6, 7};
    const float beta[3] = {1.0f, 1.0f, 0.5f};
    float gdp_out[2] = {};
    maya::nemochonk::gdp_householder_step(state, 2, 2, 3, 1.0f, q, k_hh, v_hh, beta, gdp_out);
    // After h0: col0=(2,3); h1: col1=(4,5); h2 (beta=0.5 on col0): col0=(2,3)+0.5*((6,7)-(2,3))=(4,5).
    require(std::fabs(gdp_out[0] - 4.0f) < 1e-5f && std::fabs(gdp_out[1] - 5.0f) < 1e-5f, "gdp 3-Householder exact");
    // Step 2 with decay=0.5, zero update (beta=0), and q scaled by 1/sqrt(2): state halves, output scales by 0.5/sqrt(2).
    const float q_scaled[2] = {1.0f / std::sqrt(2.0f), 0.0f};
    const float beta_zero[3] = {0.0f, 0.0f, 0.0f};
    maya::nemochonk::gdp_householder_step(state, 2, 2, 3, 0.5f, q_scaled, k_hh, v_hh, beta_zero, gdp_out);
    require(std::fabs(gdp_out[0] - 2.0f / std::sqrt(2.0f)) < 1e-5f &&
            std::fabs(gdp_out[1] - 2.5f / std::sqrt(2.0f)) < 1e-5f, "gdp decay + scaled q");

    // 6. FP8 DSA KV store & MXFP4/MXFP8 quant registry hooks.
    maya::nemochonk::real_config rc{};
    rc.n_kv_head = 1;
    rc.head_dim = 64;
    rc.kv_format = MAYA_KV_FP8;
    maya::kv::Store kv_store(maya::nemochonk::make_dsa_fp8_kv_config(rc, 16));
    std::vector<float> kvec(64), vvec(64), kdec(64), vdec(64);
    for (size_t i = 0; i < 64; ++i) {
        kvec[i] = std::sin(static_cast<float>(i) * 0.1f);
        vvec[i] = std::cos(static_cast<float>(i) * 0.1f);
    }
    kv_store.append(kvec.data(), vvec.data());
    kv_store.fetch(0, kdec.data(), vdec.data());
    float max_err = 0.0f;
    for (size_t i = 0; i < 64; ++i) max_err = std::max(max_err, std::fabs(kvec[i] - kdec[i]));
    require(max_err < 0.08f, "FP8 KV roundtrip");
    require(maya::nemochonk::quant_hooks_available(), "MXFP4/MXFP8 quant hooks registered");
    const auto mx4_geom = maya::quantreg::geometry_of(maya::quantreg::mxfp4);
    require(mx4_geom.values_per_block == 32 && mx4_geom.bytes_per_block == 17, "MXFP4 block geometry");
    std::vector<uint8_t> mx4_packed(maya::quantreg::row_bytes(maya::quantreg::mxfp4, 64));
    std::vector<float> mx4_dec(64);
    require(maya::quantreg::pack_row_ref(maya::quantreg::mxfp4, kvec.data(), 64, mx4_packed.data()) == 0, "MXFP4 pack");
    require(maya::quantreg::decode_row_ref(maya::quantreg::mxfp4, mx4_packed.data(), 64, mx4_dec.data()) == 0,
            "MXFP4 decode");
    for (float v : mx4_dec) require(std::isfinite(v), "MXFP4 finite");
}

// =============================================================================
// Independent Ground-Truth Reference (matching src/nemochonk/{nc_ref,nc_model}.cpp)
// =============================================================================
// Written independently from scratch with explicit (h * hh + r) -> (r * heads + h)
// row reordering of wk/wv/k_conv1d/v_conv1d/w_beta, matching shipping nc_model.cpp
// and nc_ref.cpp so tests NEVER rely on self-consistent CPU-vs-GPU circularity.

struct GtModel {
    std::string pattern;
    uint32_t E = 0, FF = 0, H = 0, KVH = 0, HD = 0;
    uint32_t G_NH = 0, G_QKD = 0, G_VD = 0, G_HH = 0, G_CK = 0;
    uint32_t D_IH = 0, D_ID = 0, D_TOPK = 0;
    uint32_t NE = 0, NEU = 0, EL = 0, EFF = 0, WR = 0, V = 0;
    float rms_eps = 1e-5f;
    float dsa_norm_eps = 1e-6f;
    float max_forget = 0.1f;
    float sq_relu_clamp = 16.0f;
    float routed_scale = 3.16f;
    bool shortcut_moe_pos1 = true;
    std::string router_bias_space = "score";

    std::unordered_map<std::string, std::vector<float>> w;
    std::unordered_map<std::string, std::vector<int64_t>> shapes;
};

struct GtState {
    uint32_t pos = 0;
    struct Layer {
        std::vector<float> conv_hist;  // [(CK-1), ch] where ch = d + R*d + R*dv
        std::vector<float> gdp_s;      // [G_NH, G_VD, G_QKD]
        std::vector<float> k_cache, v_cache, ki_cache;
    };
    std::vector<Layer> layers;
};

double gt_sigmoid(double x) {
    if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}
double gt_silu(double x) { return x * gt_sigmoid(x); }
double gt_softplus(double x) { return x > 20.0 ? x : std::log1p(std::exp(std::min(x, 20.0))); }
double gt_clamped_relu2(double x, double c) {
    if (x <= 0.0) return 0.0;
    const double u = (c > 0.0) ? (c * std::tanh(x / c)) : x;
    return u * u;
}

std::vector<float> gt_matmul(const std::vector<float> & w, uint32_t n_in, uint32_t n_out, const float * x, uint32_t T,
                             uint64_t slice = 0) {
    std::vector<float> y(static_cast<size_t>(T) * n_out, 0.0f);
    const size_t base = static_cast<size_t>(slice) * n_out * n_in;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t o = 0; o < n_out; ++o) {
            double s = 0.0;
            const float * wr = w.data() + base + static_cast<size_t>(o) * n_in;
            const float * xr = x + static_cast<size_t>(t) * n_in;
            for (uint32_t i = 0; i < n_in; ++i) s += static_cast<double>(wr[i]) * static_cast<double>(xr[i]);
            y[static_cast<size_t>(t) * n_out + o] = static_cast<float>(s);
        }
    }
    return y;
}

std::vector<float> gt_rms_norm(const std::vector<float> & x, const std::vector<float> & w, uint32_t T, uint32_t n,
                               double eps) {
    std::vector<float> y(static_cast<size_t>(T) * n);
    for (uint32_t t = 0; t < T; ++t) {
        const float * xr = x.data() + static_cast<size_t>(t) * n;
        double sq = 0.0;
        for (uint32_t i = 0; i < n; ++i) sq += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
        const double sc = 1.0 / std::sqrt(sq / static_cast<double>(n) + eps);
        for (uint32_t i = 0; i < n; ++i)
            y[static_cast<size_t>(t) * n + i] = static_cast<float>((static_cast<double>(xr[i]) * sc) * w[i]);
    }
    return y;
}

std::vector<float> gt_layer_norm(const std::vector<float> & x, const std::vector<float> & w,
                                 const std::vector<float> & b, uint32_t T, uint32_t n, double eps) {
    std::vector<float> y(static_cast<size_t>(T) * n);
    for (uint32_t t = 0; t < T; ++t) {
        const float * xr = x.data() + static_cast<size_t>(t) * n;
        double mu = 0.0;
        for (uint32_t i = 0; i < n; ++i) mu += xr[i];
        mu /= static_cast<double>(n);
        double var = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const double d = xr[i] - mu;
            var += d * d;
        }
        const double sc = 1.0 / std::sqrt(var / static_cast<double>(n) + eps);
        for (uint32_t i = 0; i < n; ++i)
            y[static_cast<size_t>(t) * n + i] = static_cast<float>(((xr[i] - mu) * sc) * w[i] + b[i]);
    }
    return y;
}

// Explicit nc_model.cpp synth_reorder_rows: (h * hh + r) * sub + d -> (r * heads + h) * sub + d.
std::vector<float> gt_reorder_rows(const std::vector<float> & src, uint32_t n_in, uint32_t n_out, uint32_t heads,
                                   uint32_t hh) {
    const uint32_t sub = n_out / (heads * hh);
    std::vector<float> dst(src.size(), 0.0f);
    for (uint32_t r = 0; r < hh; ++r) {
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t d = 0; d < sub; ++d) {
                const uint32_t sr = (h * hh + r) * sub + d;
                const uint32_t dr = (r * heads + h) * sub + d;
                std::memcpy(dst.data() + static_cast<size_t>(dr) * n_in,
                            src.data() + static_cast<size_t>(sr) * n_in, static_cast<size_t>(n_in) * sizeof(float));
            }
        }
    }
    return dst;
}

std::vector<float> gt_forward(const GtModel & m, GtState & st, const uint32_t * tokens, uint32_t T) {
    const uint32_t NL = static_cast<uint32_t>(m.pattern.size());
    if (st.layers.size() != NL) st.layers.resize(NL);
    const uint32_t E = m.E, WR = m.WR;

    // P0-30a: all WR streams initialized to tok_embeddings[token].
    std::vector<float> streams(static_cast<size_t>(T) * WR * E, 0.0f);
    const auto & emb = m.w.at("tok_embeddings.weight");
    for (uint32_t t = 0; t < T; ++t) {
        const float * row = emb.data() + static_cast<size_t>(tokens[t]) * E;
        for (uint32_t s = 0; s < WR; ++s)
            std::memcpy(streams.data() + (static_cast<size_t>(t) * WR + s) * E, row, static_cast<size_t>(E) * 4u);
    }

    // P0-30b: per-stream independent sigmoid read (matching nc_model.cpp synth_sigmoid(..., 1.0)).
    auto wide_read = [&](const std::string & name) {
        std::vector<float> out(static_cast<size_t>(T) * E, 0.0f);
        if (WR <= 1 || m.w.find(name) == m.w.end()) {
            for (uint32_t t = 0; t < T; ++t)
                std::memcpy(out.data() + static_cast<size_t>(t) * E,
                            streams.data() + (static_cast<size_t>(t) * WR) * E, static_cast<size_t>(E) * 4u);
            return out;
        }
        const auto & rl = m.w.at(name);
        std::vector<double> fac(WR);
        for (uint32_t s = 0; s < WR; ++s) fac[s] = gt_sigmoid(rl[s]);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < E; ++i) {
                double acc = 0.0;
                for (uint32_t s = 0; s < WR; ++s) acc += fac[s] * streams[(static_cast<size_t>(t) * WR + s) * E + i];
                out[static_cast<size_t>(t) * E + i] = static_cast<float>(acc);
            }
        }
        return out;
    };

    // P0-30c: r = 1 - max_forget / (1 + exp(+ret_logit)), w = 2 * sigmoid(write_logit).
    auto wide_write = [&](const std::string & ret_name, const std::string & wr_name, const std::vector<float> & upd) {
        if (WR <= 1 || m.w.find(ret_name) == m.w.end()) {
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t i = 0; i < E; ++i)
                    streams[(static_cast<size_t>(t) * WR) * E + i] += upd[static_cast<size_t>(t) * E + i];
            return;
        }
        const auto & rl = m.w.at(ret_name);
        const auto & wl = m.w.at(wr_name);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t s = 0; s < WR; ++s) {
                const double r = 1.0 - static_cast<double>(m.max_forget) / (1.0 + std::exp(static_cast<double>(rl[s])));
                const double w = 2.0 * gt_sigmoid(wl[s]);
                float * dst = streams.data() + (static_cast<size_t>(t) * WR + s) * E;
                const float * src = upd.data() + static_cast<size_t>(t) * E;
                for (uint32_t i = 0; i < E; ++i) dst[i] = static_cast<float>(r * dst[i] + w * src[i]);
            }
        }
    };

    auto run_moe_gt = [&](const std::string & p, const std::vector<float> * pre_shortcut_norm) {
        const auto ffn_in = gt_rms_norm(wide_read(p + "ffn_connection.reader.read_logit"),
                                        m.w.at(p + "ffn_norm.weight"), T, E, m.rms_eps);
        std::vector<float> sc_local;
        const std::vector<float> & sc_norm =
            pre_shortcut_norm ? *pre_shortcut_norm
                              : (sc_local = gt_rms_norm(wide_read(p + "shortcut_moe_reader.read_logit"),
                                                        m.w.at(p + "shortcut_moe_pre_norm.weight"), T, E, m.rms_eps));

        const auto logits = gt_matmul(m.w.at(p + "gate.weight"), E, m.NE, sc_norm.data(), T);
        const auto & rbias = m.w.at(p + "router_biases");
        const auto latent = gt_matmul(m.w.at(p + "routed_expert_down_proj.weight"), E, m.EL, sc_norm.data(), T);
        const auto & ew1 = m.w.at(p + "experts.w1.weight");
        const auto & ew2 = m.w.at(p + "experts.w2.weight");
        std::vector<float> routed(static_cast<size_t>(T) * m.EL, 0.0f);

        const uint32_t K = std::min(m.NEU, m.NE);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<double> probs(m.NE), keys(m.NE);
            std::vector<uint32_t> ord(m.NE);
            for (uint32_t e = 0; e < m.NE; ++e) {
                const double lg = logits[static_cast<size_t>(t) * m.NE + e];
                probs[e] = gt_sigmoid(lg);
                const double base = (m.router_bias_space == "logit") ? lg : probs[e];
                keys[e] = base + rbias[e];
                ord[e] = e;
            }
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                              [&](uint32_t a, uint32_t b) { return keys[a] != keys[b] ? keys[a] > keys[b] : a < b; });
            double wsum = 0.0;
            for (uint32_t j = 0; j < K; ++j) wsum += probs[ord[j]];
            const double norm = wsum > 0.0 ? (static_cast<double>(m.routed_scale) / wsum) : 0.0;
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t ex = ord[j];
                const double wt = probs[ex] * norm;
                auto h1 = gt_matmul(ew1, m.EL, m.EFF, latent.data() + static_cast<size_t>(t) * m.EL, 1, ex);
                for (float & z : h1) z = static_cast<float>(gt_clamped_relu2(z, m.sq_relu_clamp));
                auto h2 = gt_matmul(ew2, m.EFF, m.EL, h1.data(), 1, ex);
                for (uint32_t d = 0; d < m.EL; ++d) routed[static_cast<size_t>(t) * m.EL + d] += static_cast<float>(wt * h2[d]);
            }
        }
        // P0-30i: routed_expert_norm AFTER routed accumulation, BEFORE up_proj.
        const auto routed_norm = gt_rms_norm(routed, m.w.at(p + "routed_expert_norm.weight"), T, m.EL, m.rms_eps);
        auto out = gt_matmul(m.w.at(p + "routed_expert_up_proj.weight"), m.EL, E, routed_norm.data(), T);
        if (m.w.find(p + "shared_experts.w1.weight") != m.w.end()) {
            auto sh = gt_matmul(m.w.at(p + "shared_experts.w1.weight"), E, m.EFF, ffn_in.data(), T);
            for (float & z : sh) z = static_cast<float>(gt_clamped_relu2(z, m.sq_relu_clamp));
            const auto sh_out = gt_matmul(m.w.at(p + "shared_experts.w2.weight"), m.EFF, E, sh.data(), T);
            for (size_t i = 0; i < out.size(); ++i) out[i] += sh_out[i];
        }
        wide_write(p + "ffn_connection.writer.discount.retention_logit", p + "ffn_connection.writer.write_logit", out);
    };

    for (uint32_t il = 0; il < NL; ++il) {
        const char k = m.pattern[il];
        const bool is_paired_e = m.shortcut_moe_pos1 && k == 'E' && il > 0 &&
                                 (m.pattern[il - 1] == 'M' || m.pattern[il - 1] == '*');
        if (is_paired_e) continue;
        const bool has_paired = m.shortcut_moe_pos1 && (k == 'M' || k == '*') && (il + 1u < NL) && m.pattern[il + 1u] == 'E';
        const std::string p = "layers." + std::to_string(il) + ".";
        auto & lst = st.layers[il];

        if (k == 'M') {
            const auto x = gt_rms_norm(wide_read(p + "attention_connection.reader.read_logit"),
                                       m.w.at(p + "attention_norm.weight"), T, E, m.rms_eps);
            // P0-30h: shortcut MoE read from pre-attention streams BEFORE wide_write.
            std::vector<float> shortcut;
            if (has_paired) {
                shortcut = gt_rms_norm(wide_read(p + "shortcut_moe_reader.read_logit"),
                                       m.w.at(p + "shortcut_moe_pre_norm.weight"), T, E, m.rms_eps);
            }
            // P0-30e: explicit nc_model.cpp row reordering on wk, wv, k_conv1d, v_conv1d, w_beta.
            const uint32_t G = m.G_NH, K = m.G_QKD, Vh = m.G_VD, R = m.G_HH, CK = m.G_CK;
            const uint32_t d = G * K, dv = G * Vh, ch = d + R * d + R * dv;
            const auto wk_r = gt_reorder_rows(m.w.at(p + "attention.wk.weight"), E, R * d, G, R);
            const auto wv_r = gt_reorder_rows(m.w.at(p + "attention.wv.weight"), E, R * dv, G, R);
            const auto wb_r = gt_reorder_rows(m.w.at(p + "attention.w_beta.weight"), E, R * G, G, R);
            const auto kc_r = gt_reorder_rows(m.w.at(p + "attention.k_conv1d.weight"), CK, R * d, G, R);
            const auto vc_r = gt_reorder_rows(m.w.at(p + "attention.v_conv1d.weight"), CK, R * dv, G, R);
            std::vector<float> conv_w(static_cast<size_t>(ch) * CK);
            std::memcpy(conv_w.data(), m.w.at(p + "attention.q_conv1d.weight").data(), static_cast<size_t>(d) * CK * 4u);
            std::memcpy(conv_w.data() + static_cast<size_t>(d) * CK, kc_r.data(), static_cast<size_t>(R * d) * CK * 4u);
            std::memcpy(conv_w.data() + static_cast<size_t>(d + R * d) * CK, vc_r.data(),
                        static_cast<size_t>(R * dv) * CK * 4u);

            const auto q_p = gt_matmul(m.w.at(p + "attention.wq.weight"), E, d, x.data(), T);
            const auto k_p = gt_matmul(wk_r, E, R * d, x.data(), T);
            const auto v_p = gt_matmul(wv_r, E, R * dv, x.data(), T);
            const auto gate = gt_matmul(m.w.at(p + "attention.wo_gate.weight"), E, dv, x.data(), T);
            const auto d_log = gt_matmul(m.w.at(p + "attention.w_decay.weight"), E, G, x.data(), T);
            const auto b_log = gt_matmul(wb_r, E, R * G, x.data(), T);
            const auto & a_log = m.w.at(p + "attention.decay.A_log");
            const auto & dt_b = m.w.at(p + "attention.decay.dt_bias");

            const uint32_t hn = CK - 1u;
            if (lst.conv_hist.size() != static_cast<size_t>(hn) * ch) lst.conv_hist.assign(static_cast<size_t>(hn) * ch, 0.0f);
            if (lst.gdp_s.size() != static_cast<size_t>(G) * Vh * K) lst.gdp_s.assign(static_cast<size_t>(G) * Vh * K, 0.0f);

            std::vector<float> o_all(static_cast<size_t>(T) * dv, 0.0f);
            std::vector<float> cur(ch), conv(ch), qn(K), kn(K);
            for (uint32_t t = 0; t < T; ++t) {
                std::memcpy(cur.data(), q_p.data() + static_cast<size_t>(t) * d, static_cast<size_t>(d) * 4u);
                std::memcpy(cur.data() + d, k_p.data() + static_cast<size_t>(t) * R * d, static_cast<size_t>(R * d) * 4u);
                std::memcpy(cur.data() + d + R * d, v_p.data() + static_cast<size_t>(t) * R * dv,
                            static_cast<size_t>(R * dv) * 4u);
                for (uint32_t c = 0; c < ch; ++c) {
                    const float * cw = conv_w.data() + static_cast<size_t>(c) * CK;
                    double acc = 0.0;
                    for (uint32_t j = 0; j < hn; ++j) acc += cw[j] * lst.conv_hist[static_cast<size_t>(j) * ch + c];
                    acc += cw[hn] * cur[c];
                    conv[c] = static_cast<float>(gt_silu(acc));
                }
                for (uint32_t j = 0; j + 1u < hn; ++j)
                    std::memcpy(lst.conv_hist.data() + static_cast<size_t>(j) * ch,
                                lst.conv_hist.data() + static_cast<size_t>(j + 1u) * ch, static_cast<size_t>(ch) * 4u);
                if (hn > 0) std::memcpy(lst.conv_hist.data() + static_cast<size_t>(hn - 1u) * ch, cur.data(),
                                        static_cast<size_t>(ch) * 4u);

                for (uint32_t hh = 0; hh < G; ++hh) {
                    // P0-30f: l2_norm(..., 1e-6f) on q and k, plus q *= 1 / sqrt(K).
                    double qsq = 0.0;
                    for (uint32_t i = 0; i < K; ++i) qsq += static_cast<double>(conv[hh * K + i]) * conv[hh * K + i];
                    const double qinv = 1.0 / std::sqrt(qsq + 1e-6);
                    const double qsc = 1.0 / std::sqrt(static_cast<double>(K));
                    for (uint32_t i = 0; i < K; ++i) qn[i] = static_cast<float>((conv[hh * K + i] * qinv) * qsc);

                    const double g = -std::exp(static_cast<double>(a_log[hh])) *
                                     gt_softplus(static_cast<double>(d_log[static_cast<size_t>(t) * G + hh]) + dt_b[hh]);
                    const double decay = std::exp(std::max(g, -80.0));
                    float * sm = lst.gdp_s.data() + static_cast<size_t>(hh) * Vh * K;
                    for (size_t q = 0; q < static_cast<size_t>(Vh) * K; ++q) sm[q] = static_cast<float>(sm[q] * decay);

                    for (uint32_t step = 0; step < R; ++step) {
                        const float * kraw = conv.data() + d + step * d + hh * K;
                        double ksq = 0.0;
                        for (uint32_t i = 0; i < K; ++i) ksq += static_cast<double>(kraw[i]) * kraw[i];
                        const double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                        for (uint32_t i = 0; i < K; ++i) kn[i] = static_cast<float>(kraw[i] * kinv);
                        const float * vraw = conv.data() + d + R * d + step * dv + hh * Vh;
                        const double beta = gt_sigmoid(b_log[(static_cast<size_t>(t) * R + step) * G + hh]);
                        for (uint32_t rr = 0; rr < Vh; ++rr) {
                            float * srow = sm + static_cast<size_t>(rr) * K;
                            double u = 0.0;
                            for (uint32_t i = 0; i < K; ++i) u += static_cast<double>(srow[i]) * kn[i];
                            const double delta = beta * (static_cast<double>(vraw[rr]) - u);
                            for (uint32_t i = 0; i < K; ++i) srow[i] = static_cast<float>(srow[i] + delta * kn[i]);
                        }
                    }
                    for (uint32_t rr = 0; rr < Vh; ++rr) {
                        double dot = 0.0;
                        const float * srow = sm + static_cast<size_t>(rr) * K;
                        for (uint32_t i = 0; i < K; ++i) dot += static_cast<double>(srow[i]) * qn[i];
                        o_all[static_cast<size_t>(t) * dv + hh * Vh + rr] = static_cast<float>(dot);
                    }
                }
            }
            // P0-30g: per-head (group_size = Vh) RMSNorm AFTER multiplying y * silu(gate).
            const auto & onw = m.w.at(p + "attention.o_norm.weight");
            std::vector<float> onorm(static_cast<size_t>(T) * dv);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t hh = 0; hh < G; ++hh) {
                    const size_t bf = static_cast<size_t>(hh) * Vh;
                    std::vector<double> xg(Vh);
                    double sq = 0.0;
                    for (uint32_t i = 0; i < Vh; ++i) {
                        const double vv = static_cast<double>(o_all[static_cast<size_t>(t) * dv + bf + i]) *
                                          gt_silu(gate[static_cast<size_t>(t) * dv + bf + i]);
                        xg[i] = vv;
                        sq += vv * vv;
                    }
                    const double sc = 1.0 / std::sqrt(sq / static_cast<double>(Vh) + static_cast<double>(m.rms_eps));
                    for (uint32_t i = 0; i < Vh; ++i)
                        onorm[static_cast<size_t>(t) * dv + bf + i] = static_cast<float>((xg[i] * sc) * onw[bf + i]);
                }
            }
            const auto mixer_out = gt_matmul(m.w.at(p + "attention.wo.weight"), dv, E, onorm.data(), T);
            wide_write(p + "attention_connection.writer.discount.retention_logit",
                       p + "attention_connection.writer.write_logit", mixer_out);
            if (has_paired) run_moe_gt(p, &shortcut);
        } else if (k == '*') {
            const auto x = gt_rms_norm(wide_read(p + "attention_connection.reader.read_logit"),
                                       m.w.at(p + "attention_norm.weight"), T, E, m.rms_eps);
            std::vector<float> shortcut;
            if (has_paired) {
                shortcut = gt_rms_norm(wide_read(p + "shortcut_moe_reader.read_logit"),
                                       m.w.at(p + "shortcut_moe_pre_norm.weight"), T, E, m.rms_eps);
            }
            const uint32_t qdim = m.H * m.HD, kvdim = m.KVH * m.HD;
            const auto q = gt_matmul(m.w.at(p + "attention.wq.weight"), E, qdim, x.data(), T);
            const auto kn = gt_matmul(m.w.at(p + "attention.wk.weight"), E, kvdim, x.data(), T);
            const auto vn = gt_matmul(m.w.at(p + "attention.wv.weight"), E, kvdim, x.data(), T);
            lst.k_cache.insert(lst.k_cache.end(), kn.begin(), kn.end());
            lst.v_cache.insert(lst.v_cache.end(), vn.begin(), vn.end());

            const auto qin = gt_layer_norm(x, m.w.at(p + "attention.indexer.q_input_norm.weight"),
                                           m.w.at(p + "attention.indexer.q_input_norm.bias"), T, E, m.dsa_norm_eps);
            const auto idx_q = gt_matmul(m.w.at(p + "attention.indexer.wq_b.weight"), E, m.D_IH * m.D_ID, qin.data(), T);
            const auto idx_k_raw = gt_matmul(m.w.at(p + "attention.indexer.wk.weight"), E, m.D_ID, x.data(), T);
            const auto idx_k = gt_layer_norm(idx_k_raw, m.w.at(p + "attention.indexer.k_norm.weight"),
                                             m.w.at(p + "attention.indexer.k_norm.bias"), T, m.D_ID, m.dsa_norm_eps);
            lst.ki_cache.insert(lst.ki_cache.end(), idx_k.begin(), idx_k.end());
            auto idx_w = gt_matmul(m.w.at(p + "attention.indexer.weights_proj.weight"), E, m.D_IH, x.data(), T);
            const double idx_scale = 1.0 / (std::sqrt(static_cast<double>(m.D_ID)) * std::sqrt(static_cast<double>(m.D_IH)));
            for (float & z : idx_w) z = static_cast<float>(static_cast<double>(z) * idx_scale);

            std::vector<float> ctx(static_cast<size_t>(T) * qdim, 0.0f);
            const double attn_scale = 1.0 / std::sqrt(static_cast<double>(m.HD));
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t n_vis = st.pos + t + 1u;
                std::vector<uint32_t> keys(n_vis);
                for (uint32_t j = 0; j < n_vis; ++j) keys[j] = j;
                if (m.D_TOPK > 0 && n_vis > m.D_TOPK) {
                    std::vector<double> sc(n_vis, 0.0);
                    for (uint32_t j = 0; j < n_vis; ++j) {
                        const float * ik = lst.ki_cache.data() + static_cast<size_t>(j) * m.D_ID;
                        double s = 0.0;
                        for (uint32_t ih = 0; ih < m.D_IH; ++ih) {
                            const float * iq = idx_q.data() + (static_cast<size_t>(t) * m.D_IH + ih) * m.D_ID;
                            double dot = 0.0;
                            for (uint32_t d = 0; d < m.D_ID; ++d) dot += static_cast<double>(iq[d]) * ik[d];
                            if (dot > 0.0) s += static_cast<double>(idx_w[static_cast<size_t>(t) * m.D_IH + ih]) * dot;
                        }
                        sc[j] = s;
                    }
                    std::partial_sort(keys.begin(), keys.begin() + m.D_TOPK, keys.end(),
                                      [&](uint32_t a, uint32_t b) { return sc[a] != sc[b] ? sc[a] > sc[b] : a < b; });
                    keys.resize(m.D_TOPK);
                    std::sort(keys.begin(), keys.end());
                }
                for (uint32_t h = 0; h < m.H; ++h) {
                    const uint32_t kvh = (h * m.KVH) / m.H;
                    const float * qh = q.data() + (static_cast<size_t>(t) * m.H + h) * m.HD;
                    std::vector<double> probs(keys.size());
                    double mx = -std::numeric_limits<double>::infinity();
                    for (size_t ki = 0; ki < keys.size(); ++ki) {
                        const float * kh = lst.k_cache.data() + static_cast<size_t>(keys[ki]) * kvdim +
                                           static_cast<size_t>(kvh) * m.HD;
                        double dot = 0.0;
                        for (uint32_t d = 0; d < m.HD; ++d) dot += static_cast<double>(qh[d]) * kh[d];
                        probs[ki] = dot * attn_scale;
                        if (probs[ki] > mx) mx = probs[ki];
                    }
                    double sum = 0.0;
                    for (double & pr : probs) {
                        pr = std::exp(pr - mx);
                        sum += pr;
                    }
                    float * dst = ctx.data() + (static_cast<size_t>(t) * m.H + h) * m.HD;
                    for (uint32_t d = 0; d < m.HD; ++d) {
                        double acc = 0.0;
                        for (size_t ki = 0; ki < keys.size(); ++ki) {
                            const float * vh = lst.v_cache.data() + static_cast<size_t>(keys[ki]) * kvdim +
                                               static_cast<size_t>(kvh) * m.HD;
                            acc += (probs[ki] / sum) * vh[d];
                        }
                        dst[d] = static_cast<float>(acc);
                    }
                }
            }
            const auto mixer_out = gt_matmul(m.w.at(p + "attention.wo.weight"), qdim, E, ctx.data(), T);
            wide_write(p + "attention_connection.writer.discount.retention_logit",
                       p + "attention_connection.writer.write_logit", mixer_out);
            if (has_paired) run_moe_gt(p, &shortcut);
        } else if (k == '-') {
            const auto ffn_in = gt_rms_norm(wide_read(p + "ffn_connection.reader.read_logit"),
                                            m.w.at(p + "ffn_norm.weight"), T, E, m.rms_eps);
            auto act = gt_matmul(m.w.at(p + "ffn.ffn.w1.weight"), E, m.FF, ffn_in.data(), T);
            for (float & z : act) z = static_cast<float>(gt_clamped_relu2(z, m.sq_relu_clamp));
            const auto ffn_out = gt_matmul(m.w.at(p + "ffn.ffn.w2.weight"), m.FF, E, act.data(), T);
            wide_write(p + "ffn_connection.writer.discount.retention_logit", p + "ffn_connection.writer.write_logit",
                       ffn_out);
        } else if (k == 'E') {
            run_moe_gt(p, nullptr);
        }
    }
    st.pos += T;
    const auto final_mixed = wide_read("wide_residual_readout.read_logit");
    const auto final_h = gt_rms_norm(final_mixed, m.w.at("norm.weight"), T, E, m.rms_eps);
    return gt_matmul(m.w.at("output.weight"), E, m.V, final_h.data() + static_cast<size_t>(T - 1u) * E, 1);
}

TensorDef make_quant_tensor_gt(const std::string & name, const std::vector<int64_t> & ne, uint32_t type,
                               const std::vector<float> & f32_vals, std::vector<float> & decoded_out) {
    TensorDef t;
    t.name = name;
    t.ne = ne;
    t.type = type;
    const int64_t row_w = ne[0];
    int64_t n_rows = 1;
    for (size_t i = 1; i < ne.size(); ++i) n_rows *= ne[i];
    const size_t total = static_cast<size_t>(row_w) * static_cast<size_t>(n_rows);
    decoded_out.resize(total);
    if (type == q4::T_F32) {
        t.bytes.resize(total * 4u);
        std::memcpy(t.bytes.data(), f32_vals.data(), total * 4u);
        decoded_out = f32_vals;
    } else if (type == q4::T_BF16) {
        t.bytes.resize(total * 2u);
        for (size_t i = 0; i < total; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &f32_vals[i], 4);
            const uint16_t bf = static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
            t.bytes[i * 2u] = static_cast<uint8_t>(bf & 0xffu);
            t.bytes[i * 2u + 1u] = static_cast<uint8_t>(bf >> 8);
            const uint32_t rec = static_cast<uint32_t>(bf) << 16;
            std::memcpy(&decoded_out[i], &rec, 4);
        }
    } else if (type == q4::T_MXFP4) {
        const size_t rb = static_cast<size_t>(q4::row_bytes(q4::T_MXFP4, row_w));
        t.bytes.resize(static_cast<size_t>(n_rows) * rb);
        for (int64_t r = 0; r < n_rows; ++r) {
            const int prc = maya::quantreg::pack_row_ref(
                maya::quantreg::mxfp4, f32_vals.data() + static_cast<size_t>(r) * static_cast<size_t>(row_w),
                static_cast<uint32_t>(row_w), t.bytes.data() + static_cast<size_t>(r) * rb);
            require(prc == 0, "mxfp4 pack_row_ref");
            q4::dequantize_row(q4::T_MXFP4, t.bytes.data() + static_cast<size_t>(r) * rb,
                               decoded_out.data() + static_cast<size_t>(r) * static_cast<size_t>(row_w), row_w);
        }
    } else {
        throw std::runtime_error("unsupported test tensor type");
    }
    return t;
}

std::pair<double, uint32_t> compare_gt_logits(const std::vector<float> & got, const std::vector<float> & ref,
                                              uint32_t & argmax_got, uint32_t & argmax_ref) {
    require(got.size() == ref.size() && !got.empty(), "gt logits size");
    double max_abs = 0.0;
    argmax_got = 0;
    argmax_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]) && std::isfinite(ref[i]), "gt logits finite");
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
        if (got[i] > got[argmax_got]) argmax_got = static_cast<uint32_t>(i);
        if (ref[i] > ref[argmax_ref]) argmax_ref = static_cast<uint32_t>(i);
    }
    return {max_abs, argmax_got == argmax_ref ? 1u : 0u};
}

std::vector<float> gen_vals(const std::string & name, const std::vector<int64_t> & ne, double scale = 0.0) {
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    const uint64_t seed = fnv1a(name);
    const double s = (scale > 0.0) ? scale : (ne.size() == 1 ? 0.35 : 0.45 / std::sqrt(static_cast<double>(ne[0])));
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        double v = s * unit_of(seed, static_cast<size_t>(i));
        if (ne.size() == 1 && name.find("norm") != std::string::npos && name.find("bias") == std::string::npos)
            v = 1.0 + 0.35 * unit_of(seed, static_cast<size_t>(i));
        out[static_cast<size_t>(i)] = static_cast<float>(v);
    }
    return out;
}

void build_gt_gguf_and_verify(const maya::loader::Module & mod, const GtModel & m_in,
                              const std::unordered_map<std::string, std::vector<float>> & overrides,
                              const std::vector<uint32_t> & prompt, uint32_t decode_steps,
                              bool use_flat_params, bool check_chunk_parity, const std::string & label,
                              std::vector<float> * first_logits_out = nullptr) {
    GtModel m = m_in;
    const uint32_t NL = static_cast<uint32_t>(m.pattern.size());
    KvWriter kv;
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", NL);
    kv.u32("nemochonk.context_length", 512);
    kv.u32("nemochonk.embedding_length", m.E);
    kv.u32("nemochonk.feed_forward_length", m.FF);
    kv.u32("nemochonk.attention.head_count", m.H);
    kv.u32("nemochonk.attention.head_count_kv", m.KVH);
    kv.u32("nemochonk.attention.key_length", m.HD);
    kv.u32("nemochonk.attention.value_length", m.HD);
    kv.f32("nemochonk.attention.layer_norm_rms_epsilon", m.rms_eps);
    kv.u32("nemochonk.expert_count", m.NE);
    kv.u32("nemochonk.expert_used_count", m.NEU);
    kv.u32("nemochonk.expert_feed_forward_length", m.EFF);
    kv.u32("nemochonk.expert_shared_count", 1);
    kv.f32("nemochonk.expert_weights_scale", m.routed_scale);
    kv.f32("nemochonk.squared_relu_tanh_clamp_scale", m.sq_relu_clamp);
    kv.u32("nemochonk.vocab_size", m.V);
    kv.str("nemochonk.nope", "nope");
    kv.str("nemochonk.hybrid_layer_pattern", m.pattern);
    const std::string pj =
        "{\"gdp\":{\"n_qk_heads\":" + std::to_string(m.G_NH) + ",\"n_v_heads\":" + std::to_string(m.G_NH) +
        ",\"qk_head_dim\":" + std::to_string(m.G_QKD) + ",\"v_head_dim\":" + std::to_string(m.G_VD) +
        ",\"num_householder\":" + std::to_string(m.G_HH) + ",\"conv_kernel_size\":" + std::to_string(m.G_CK) +
        "},\"dsa\":{\"n_heads\":" + std::to_string(m.D_IH) + ",\"head_dim\":" + std::to_string(m.D_ID) +
        ",\"topk\":" + std::to_string(m.D_TOPK) + ",\"norm_eps\":" + std::to_string(m.dsa_norm_eps) +
        "},\"moe\":{\"expert_latent_dim\":" + std::to_string(m.EL) + ",\"shortcut_moe_pos1\":" +
        (m.shortcut_moe_pos1 ? "true" : "false") + ",\"router_bias_space\":\"" +
        (use_flat_params ? "score" : m.router_bias_space) +
        "\"},\"wide_residual\":{\"num_residuals\":" + std::to_string(m.WR) +
        ",\"retention\":{\"max_forget\":" + std::to_string(use_flat_params ? 0.1f : m.max_forget) +
        "}},\"mtp\":{\"depth\":0,\"n_layers\":0}}";
    kv.str("nemochonk.params_json", pj);
    if (use_flat_params) {
        kv.f32("nemochonk.params.residual.wide_residual.retention.max_forget", m.max_forget);
        kv.f32("nemochonk.params.dsa.norm_eps", m.dsa_norm_eps);
        kv.str("nemochonk.params.moe.router_bias_space", m.router_bias_space);
    }

    std::vector<TensorDef> ts;
    auto add_t = [&](const std::string & name, const std::vector<int64_t> & ne, uint32_t type) {
        auto it = overrides.find(name);
        std::vector<float> vals = (it != overrides.end()) ? it->second : gen_vals(name, ne);
        std::vector<float> dec_v;
        ts.push_back(make_quant_tensor_gt(name, ne, type, vals, dec_v));
        m.w[name] = std::move(dec_v);
        m.shapes[name] = ne;
    };
    auto add_conn = [&](const std::string & cp) {
        if (m.WR <= 1) return;
        add_t(cp + ".reader.read_logit", {m.WR}, q4::T_F32);
        add_t(cp + ".writer.discount.retention_logit", {m.WR}, q4::T_F32);
        add_t(cp + ".writer.write_logit", {m.WR}, q4::T_F32);
    };
    auto add_moe = [&](const std::string & p) {
        add_t(p + "ffn_norm.weight", {m.E}, q4::T_F32);
        add_conn(p + "ffn_connection");
        if (m.WR > 1) add_t(p + "shortcut_moe_reader.read_logit", {m.WR}, q4::T_F32);
        add_t(p + "shortcut_moe_pre_norm.weight", {m.E}, q4::T_F32);
        add_t(p + "gate.weight", {m.E, m.NE}, q4::T_F32);
        add_t(p + "router_biases", {m.NE}, q4::T_F32);
        add_t(p + "routed_expert_down_proj.weight", {m.E, m.EL}, q4::T_BF16);
        add_t(p + "routed_expert_norm.weight", {m.EL}, q4::T_F32);
        add_t(p + "routed_expert_up_proj.weight", {m.EL, m.E}, q4::T_BF16);
        add_t(p + "experts.w1.weight", {m.EL, m.EFF, m.NE}, q4::T_MXFP4);
        add_t(p + "experts.w2.weight", {m.EFF, m.EL, m.NE}, q4::T_MXFP4);
        add_t(p + "shared_experts.w1.weight", {m.E, m.EFF}, q4::T_BF16);
        add_t(p + "shared_experts.w2.weight", {m.EFF, m.E}, q4::T_BF16);
    };

    add_t("tok_embeddings.weight", {m.E, m.V}, q4::T_BF16);
    add_t("norm.weight", {m.E}, q4::T_F32);
    add_t("output.weight", {m.E, m.V}, q4::T_BF16);
    if (m.WR > 1) add_t("wide_residual_readout.read_logit", {m.WR}, q4::T_F32);

    const int64_t Q_DIM = static_cast<int64_t>(m.H) * m.HD;
    const int64_t KV_DIM = static_cast<int64_t>(m.KVH) * m.HD;
    const int64_t G_QK = static_cast<int64_t>(m.G_NH) * m.G_QKD;
    const int64_t G_V = static_cast<int64_t>(m.G_NH) * m.G_VD;

    for (uint32_t il = 0; il < NL; ++il) {
        const char k = m.pattern[il];
        const bool is_paired_e = m.shortcut_moe_pos1 && k == 'E' && il > 0 &&
                                 (m.pattern[il - 1] == 'M' || m.pattern[il - 1] == '*');
        if (is_paired_e) continue;
        const bool paired = m.shortcut_moe_pos1 && (k == 'M' || k == '*') && (il + 1u < NL) && m.pattern[il + 1u] == 'E';
        const std::string p = "layers." + std::to_string(il) + ".";
        if (k == 'M') {
            add_t(p + "attention_norm.weight", {m.E}, q4::T_F32);
            add_conn(p + "attention_connection");
            add_t(p + "attention.wq.weight", {m.E, G_QK}, q4::T_BF16);
            add_t(p + "attention.wk.weight", {m.E, static_cast<int64_t>(m.G_HH) * G_QK}, q4::T_BF16);
            add_t(p + "attention.wv.weight", {m.E, static_cast<int64_t>(m.G_HH) * G_V}, q4::T_BF16);
            add_t(p + "attention.q_conv1d.weight", {m.G_CK, G_QK}, q4::T_F32);
            add_t(p + "attention.k_conv1d.weight", {m.G_CK, static_cast<int64_t>(m.G_HH) * G_QK}, q4::T_F32);
            add_t(p + "attention.v_conv1d.weight", {m.G_CK, static_cast<int64_t>(m.G_HH) * G_V}, q4::T_F32);
            add_t(p + "attention.w_decay.weight", {m.E, m.G_NH}, q4::T_F32);
            add_t(p + "attention.w_beta.weight", {m.E, static_cast<int64_t>(m.G_HH) * m.G_NH}, q4::T_F32);
            add_t(p + "attention.decay.A_log", {m.G_NH}, q4::T_F32);
            add_t(p + "attention.decay.dt_bias", {m.G_NH}, q4::T_F32);
            add_t(p + "attention.wo_gate.weight", {m.E, G_V}, q4::T_BF16);
            add_t(p + "attention.o_norm.weight", {G_V}, q4::T_F32);
            add_t(p + "attention.wo.weight", {G_V, m.E}, q4::T_BF16);
            if (paired) add_moe(p);
        } else if (k == '*') {
            add_t(p + "attention_norm.weight", {m.E}, q4::T_F32);
            add_conn(p + "attention_connection");
            add_t(p + "attention.wq.weight", {m.E, Q_DIM}, q4::T_BF16);
            add_t(p + "attention.wk.weight", {m.E, KV_DIM}, q4::T_BF16);
            add_t(p + "attention.wv.weight", {m.E, KV_DIM}, q4::T_BF16);
            add_t(p + "attention.wo.weight", {Q_DIM, m.E}, q4::T_BF16);
            add_t(p + "attention.indexer.q_input_norm.weight", {m.E}, q4::T_F32);
            add_t(p + "attention.indexer.q_input_norm.bias", {m.E}, q4::T_F32);
            add_t(p + "attention.indexer.k_norm.weight", {m.D_ID}, q4::T_F32);
            add_t(p + "attention.indexer.k_norm.bias", {m.D_ID}, q4::T_F32);
            add_t(p + "attention.indexer.wq_b.weight", {m.E, static_cast<int64_t>(m.D_IH) * m.D_ID}, q4::T_BF16);
            add_t(p + "attention.indexer.wk.weight", {m.E, m.D_ID}, q4::T_BF16);
            add_t(p + "attention.indexer.weights_proj.weight", {m.E, m.D_IH}, q4::T_F32);
            if (paired) add_moe(p);
        } else if (k == '-') {
            add_t(p + "ffn_norm.weight", {m.E}, q4::T_F32);
            add_conn(p + "ffn_connection");
            add_t(p + "ffn.ffn.w1.weight", {m.E, m.FF}, q4::T_BF16);
            add_t(p + "ffn.ffn.w2.weight", {m.FF, m.E}, q4::T_BF16);
        } else if (k == 'E') {
            add_moe(p);
        }
    }

    TempDir dir;
    const std::string path = dir.file("nc_gt_" + label + ".gguf");
    write_file(path, make_gguf(kv, ts));

    auto src = maya::loader::gguf_source::open(path);
    auto mfs = maya::loader::make_model_files(*src);
    auto geom = maya::loader::read_geometry(*src);
    auto arch = maya::loader::create(mod, nullptr, &mfs->files);
    maya::loader::role_binder binder(*src, mfs->files.n_layer);
    require(binder.bind(mod, arch.get(), geom) == 0, label + ": bind failed: " + binder.error());

    maya::e2e::cpu_model cpu(mod, arch.get(), *src, binder, mfs->files.n_layer, geom);
    GtState gt_st{};

    const auto got0 = cpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
    const auto ref0 = gt_forward(m, gt_st, prompt.data(), static_cast<uint32_t>(prompt.size()));
    uint32_t ag0 = 0, ar0 = 0;
    const auto [err0, eq0] = compare_gt_logits(got0, ref0, ag0, ar0);
    require(err0 < 5e-4 && eq0 == 1u,
            label + " prefill parity failed: max_abs=" + std::to_string(err0) +
                " argmax_got=" + std::to_string(ag0) + " argmax_ref=" + std::to_string(ar0));
    if (first_logits_out) *first_logits_out = got0;

    uint32_t tok = ag0;
    for (uint32_t s = 0; s < decode_steps; ++s) {
        const auto gots = cpu.forward(&tok, 1);
        const auto refs = gt_forward(m, gt_st, &tok, 1);
        uint32_t ags = 0, ars = 0;
        const auto [errs, eqs] = compare_gt_logits(gots, refs, ags, ars);
        require(errs < 5e-4 && eqs == 1u,
                label + " decode[" + std::to_string(s) + "] parity failed: max_abs=" + std::to_string(errs));
        tok = ags;
    }

    if (check_chunk_parity) {
        cpu.reset();
        const auto got0_b = cpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
        uint32_t a1 = 0, a2 = 0;
        const auto [edet, eqdet] = compare_gt_logits(got0, got0_b, a1, a2);
        require(edet < 1e-6 && eqdet == 1u, label + " determinism failed");
        const auto got_chunk = cpu.forward(&ag0, 1);
        cpu.reset();
        std::vector<uint32_t> all = prompt;
        all.push_back(ag0);
        const auto got_full = cpu.forward(all.data(), static_cast<uint32_t>(all.size()));
        const auto [echk, eqchk] = compare_gt_logits(got_chunk, got_full, a1, a2);
        require(echk < 5e-4 && eqchk == 1u, label + " chunked prefill parity failed: max_abs=" + std::to_string(echk));
    }
}

void test_executor_ground_truth_parity(const maya::loader::Module & mod) {
    // 1. Full hybrid M-*EME- end-to-end parity against independent nc_ref/nc_model ground truth.
    // Deliberately sets distinct rms_eps (1e-2) != dsa_norm_eps (1e-4) != GDP L2 eps (1e-6),
    // non-default max_forget (0.25), sparse DSA (top_k=3 < prefill=5), MXFP4 3D experts + BF16.
    GtModel full{};
    full.pattern = "M-*EME-";
    full.E = 64; full.FF = 96; full.H = 4; full.KVH = 1; full.HD = 16;
    full.G_NH = 4; full.G_QKD = 16; full.G_VD = 16; full.G_HH = 3; full.G_CK = 4;
    full.D_IH = 4; full.D_ID = 16; full.D_TOPK = 3;
    full.NE = 8; full.NEU = 2; full.EL = 32; full.EFF = 64; full.WR = 3; full.V = 48;
    full.rms_eps = 1e-2f;
    full.dsa_norm_eps = 1e-4f;
    full.max_forget = 0.25f;
    full.sq_relu_clamp = 16.0f;
    full.routed_scale = 3.16f;
    full.router_bias_space = "score";
    build_gt_gguf_and_verify(mod, full, {}, {1u, 5u, 11u, 19u, 27u}, 3, false, true, "hybrid_score");

    // 2. router_bias_space = "logit" via flat nemochonk.params.* keys: verify it selects different experts
    // than "score" space and matches independent "logit" ground truth.
    GtModel logit_m = full;
    logit_m.pattern = "ME";
    logit_m.router_bias_space = "logit";
    logit_m.NE = 4; logit_m.NEU = 1;
    // Craft router_biases so logit-space and score-space disagree strongly:
    // bias = {+0.8, 0.0, 0.0, 0.0} with large gate weights -> score space shifts sigmoid by +0.8 (huge),
    // while logit space only shifts raw logit by +0.8!
    std::unordered_map<std::string, std::vector<float>> ov_rbs;
    ov_rbs["layers.0.router_biases"] = {0.8f, 0.0f, -0.2f, 0.1f};
    ov_rbs["layers.0.gate.weight"] = gen_vals("layers.0.gate.weight", {logit_m.E, logit_m.NE}, 2.5);
    std::vector<float> logits_logit, logits_score;
    build_gt_gguf_and_verify(mod, logit_m, ov_rbs, {3u, 9u}, 1, true, false, "rbs_logit", &logits_logit);
    GtModel score_m = logit_m;
    score_m.router_bias_space = "score";
    build_gt_gguf_and_verify(mod, score_m, ov_rbs, {3u, 9u}, 1, true, false, "rbs_score", &logits_score);
    double rbs_diff = 0.0;
    for (size_t i = 0; i < logits_logit.size(); ++i)
        rbs_diff = std::max(rbs_diff, std::fabs(static_cast<double>(logits_logit[i]) - static_cast<double>(logits_score[i])));
    require(rbs_diff > 1e-3, "router_bias_space logit vs score must change routing output");

    // 3. P0-30a isolation: wide-residual init (streams 1..WR-1 must equal tok_embd, NOT 0).
    // Zero dense FFN weights -> streams remain unchanged; readout selects ONLY streams 1 and 2.
    GtModel init_m = full;
    init_m.pattern = "-";
    std::unordered_map<std::string, std::vector<float>> ov_init;
    ov_init["layers.0.ffn.ffn.w1.weight"] = std::vector<float>(static_cast<size_t>(init_m.E) * init_m.FF, 0.0f);
    ov_init["layers.0.ffn.ffn.w2.weight"] = std::vector<float>(static_cast<size_t>(init_m.FF) * init_m.E, 0.0f);
    ov_init["wide_residual_readout.read_logit"] = {-50.0f, 50.0f, 50.0f};
    std::vector<float> init_logits;
    build_gt_gguf_and_verify(mod, init_m, ov_init, {7u}, 0, false, false, "p0_30a_wide_init", &init_logits);
    double max_mag = 0.0;
    for (float v : init_logits) max_mag = std::max(max_mag, std::fabs(static_cast<double>(v)));
    require(max_mag > 1e-2, "P0-30a: streams 1..2 must carry non-zero tok_embd");

    // 4. P0-30b/c/d isolation: wide-residual sigmoid read + max_forget=0.35 + 2*sigmoid write +
    // squared-ReLU clamp asymptote 256.0 (large pre-activations x ~ 40..80).
    GtModel sq_m = full;
    sq_m.pattern = "-";
    sq_m.max_forget = 0.35f;
    std::unordered_map<std::string, std::vector<float>> ov_sq;
    ov_sq["layers.0.ffn_connection.reader.read_logit"] = {0.0f, 0.0f, 0.0f};
    ov_sq["layers.0.ffn_connection.writer.discount.retention_logit"] = {-3.0f, 0.0f, 3.0f};
    ov_sq["layers.0.ffn_connection.writer.write_logit"] = {-2.0f, 0.0f, 2.0f};
    ov_sq["layers.0.ffn.ffn.w1.weight"] = gen_vals("large_w1", {sq_m.E, sq_m.FF}, 25.0);
    build_gt_gguf_and_verify(mod, sq_m, ov_sq, {2u, 4u}, 0, true, false, "p0_30bcd_wide_sqrelu");

    // 5. P0-30e/f/g isolation: GDP [h][hh][sub] layout + 1/sqrt(QKD) Q scale + 1e-6 L2 eps +
    // per-head (group_size = VD) RMSNorm AFTER y * silu(gate).
    GtModel gdp_m = full;
    gdp_m.pattern = "M";
    gdp_m.rms_eps = 5e-2f;  // starkly distinct from L2 eps = 1e-6f
    std::unordered_map<std::string, std::vector<float>> ov_gdp;
    // Scale head 0 much larger than head 3 in wo_gate and o_norm so per-head vs full-dim norm diverges strongly.
    auto og = gen_vals("asym_og", {gdp_m.E, static_cast<int64_t>(gdp_m.G_NH) * gdp_m.G_VD}, 0.8);
    for (uint32_t r = 0; r < gdp_m.G_VD; ++r) {
        for (uint32_t c = 0; c < gdp_m.E; ++c) og[static_cast<size_t>(r) * gdp_m.E + c] *= 8.0f;
    }
    ov_gdp["layers.0.attention.wo_gate.weight"] = std::move(og);
    build_gt_gguf_and_verify(mod, gdp_m, ov_gdp, {1u, 3u, 6u}, 2, false, true, "p0_30efg_gdp");

    // 6. P0-30h/i isolation: paired MoE pre-attention shortcut read + post-accumulation routed_expert_norm.
    GtModel moe_m = full;
    moe_m.pattern = "ME";
    std::unordered_map<std::string, std::vector<float>> ov_moe;
    ov_moe["layers.0.attention.wo.weight"] = gen_vals("big_attn_wo", {static_cast<int64_t>(moe_m.G_NH) * moe_m.G_VD, moe_m.E}, 2.0);
    std::vector<float> lnorm(moe_m.EL);
    for (uint32_t i = 0; i < moe_m.EL; ++i) lnorm[i] = 0.2f + 0.1f * static_cast<float>(i);
    ov_moe["layers.0.routed_expert_norm.weight"] = std::move(lnorm);
    build_gt_gguf_and_verify(mod, moe_m, ov_moe, {2u, 8u}, 1, false, false, "p0_30hi_moe");

    // 7. Bounds / config validation checks in cpu_model::init_nc_real (WR & CK outside 1..8).
    for (uint32_t bad_ck : {0u, 9u}) {
        GtModel bad = full;
        bad.pattern = "-";
        bad.G_CK = bad_ck;
        bool threw = false;
        try {
            build_gt_gguf_and_verify(mod, bad, {}, {1u}, 0, false, false, "bad_ck");
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw, "cpu_model must reject CK=" + std::to_string(bad_ck));
    }
}

// =============================================================================
// Direct CPU-Emulated GPU Kernel Parity & Safety Suite (maya-core/gpu/q4k_w8.h)
// =============================================================================

template <int NT> __global__ void emu_wide_init(const q4a_nc a) { q4k_nc_wide_init_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_wide_read(const q4a_nc a) { q4k_nc_wide_read_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_wide_write(const q4a_nc a) { q4k_nc_wide_write_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_sq_relu(const q4a_nc a) { q4k_nc_sq_relu_clamp_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_conv_silu(const q4a_nc a) { q4k_nc_gdp_conv_silu_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_l2_norm(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_l2_head_norm_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_gdp_step(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_gdp_step_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_rms_silu(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_rms_mul_silu_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_dsa_score(const q4a_nc a) { q4k_nc_dsa_score_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_dsa_topk(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_dsa_topk_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_dsa_attn(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_dsa_attn_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_moe_route(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_moe_route_body<NT>(q4_item(), lds, a);
}

void check_emu_ok(const char * what) {
    const auto err = hipGetLastError();
    require(err == hipSuccess, std::string("emu kernel failed (") + what + "): " + q4emu::last_message());
}

void test_q4k_w8_kernels_emu() {
    auto ceil_u = [](size_t n, size_t d) -> unsigned { return static_cast<unsigned>((n + d - 1u) / d); };
    auto align16 = [](size_t b) -> size_t { return (b + 15u) & ~static_cast<size_t>(15u); };

    // 1. Wide residual init / read / write (P0-30a/b/c + WR bounds guard).
    {
        const int32_t T = 2, WR = 3, E = 16;
        std::vector<float> emb(static_cast<size_t>(T) * E);
        for (size_t i = 0; i < emb.size(); ++i) emb[i] = static_cast<float>(i + 1) * 0.25f;
        std::vector<float> streams(static_cast<size_t>(T) * WR * E, -999.0f);
        q4a_nc a{};
        a.T = T; a.WR = WR; a.E = E; a.x = emb.data(); a.state = streams.data();
        Q4_LAUNCH((&emu_wide_init<q4k_nc_nt>), dim3(ceil_u(streams.size(), q4k_nc_nt)), dim3(q4k_nc_nt), 0, nullptr, a);
        check_emu_ok("wide_init");
        for (int32_t t = 0; t < T; ++t)
            for (int32_t s = 0; s < WR; ++s)
                for (int32_t e = 0; e < E; ++e)
                    require(streams[(static_cast<size_t>(t) * WR + s) * E + e] == emb[static_cast<size_t>(t) * E + e],
                            "emu wide_init copies all WR streams");

        // Write with max_forget = 0.25, asymmetric retain & write logits.
        const float ret_l[3] = {-2.0f, 0.0f, 3.0f};
        const float wr_l[3] = {-1.0f, 0.0f, 2.0f};
        std::vector<float> delta(static_cast<size_t>(T) * E, 1.5f);
        a.max_forget = 0.25f; a.x2 = delta.data(); a.w = ret_l; a.w2 = wr_l;
        Q4_LAUNCH((&emu_wide_write<q4k_nc_nt>), dim3(ceil_u(E, q4k_nc_nt), T), dim3(q4k_nc_nt), 0, nullptr, a);
        check_emu_ok("wide_write");
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t s = 0; s < WR; ++s) {
                const double r = 1.0 - 0.25 / (1.0 + std::exp(static_cast<double>(ret_l[s])));
                const double w = 2.0 * gt_sigmoid(wr_l[s]);
                for (int32_t e = 0; e < E; ++e) {
                    const double want = r * emb[static_cast<size_t>(t) * E + e] + w * 1.5;
                    require(std::fabs(streams[(static_cast<size_t>(t) * WR + s) * E + e] - want) < 1e-5,
                            "emu wide_write exact");
                }
            }
        }

        // Read with independent sigmoid (NOT softmax).
        const float rd_l[3] = {0.0f, 1.0f, -1.0f};
        std::vector<float> out(static_cast<size_t>(T) * E, 0.0f);
        a.w = rd_l; a.out = out.data();
        Q4_LAUNCH((&emu_wide_read<q4k_nc_nt>), dim3(ceil_u(E, q4k_nc_nt), T), dim3(q4k_nc_nt), 0, nullptr, a);
        check_emu_ok("wide_read");
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t e = 0; e < E; ++e) {
                double want = 0.0;
                for (int32_t s = 0; s < WR; ++s)
                    want += gt_sigmoid(rd_l[s]) * streams[(static_cast<size_t>(t) * WR + s) * E + e];
                require(std::fabs(out[static_cast<size_t>(t) * E + e] - want) < 1e-5, "emu wide_read exact");
            }
        }

        // Guard: WR = 0 and WR = 9 must safely return without OOB.
        a.WR = 0; a.w = nullptr;
        Q4_LAUNCH((&emu_wide_read<q4k_nc_nt>), dim3(1, 1), dim3(q4k_nc_nt), 0, nullptr, a);
        check_emu_ok("wide_read WR=0 guard");
        a.WR = 9;
        Q4_LAUNCH((&emu_wide_read<q4k_nc_nt>), dim3(1, 1), dim3(q4k_nc_nt), 0, nullptr, a);
        check_emu_ok("wide_read WR=9 guard");
    }

    // 2. Squared ReLU soft clamp (P0-30d).
    {
        const float xs[5] = {-5.0f, 0.0f, 8.0f, 100.0f, 1000.0f};
        float ys[5] = {};
        q4a_nc a{};
        a.T = 1; a.E = 5; a.clamp_scale = 16.0f; a.x = xs; a.out = ys;
        Q4_LAUNCH((&emu_sq_relu<q4k_nc_nt>), dim3(1), dim3(q4k_nc_nt), 0, nullptr, a);
        check_emu_ok("sq_relu");
        require(ys[0] == 0.0f && ys[1] == 0.0f, "emu sq_relu negative/zero");
        require(std::fabs(ys[2] - gt_clamped_relu2(8.0, 16.0)) < 1e-4, "emu sq_relu mid");
        require(std::fabs(ys[3] - gt_clamped_relu2(100.0, 16.0)) < 1e-3, "emu sq_relu x=100 exact");
        require(std::fabs(ys[4] - 256.0) < 1e-4, "emu sq_relu asymptote 256");
    }

    // 3. GDP conv_silu + l2_head_norm (P0-30f + CK bounds guard) + gdp_step (P0-30e) + rms_mul_silu (P0-30g).
    {
        const int32_t T = 2, H = 2, D = 8, VD = 4, HH = 3, CK = 4;
        std::vector<float> q(static_cast<size_t>(T) * H * D);
        std::vector<float> k(static_cast<size_t>(T) * H * HH * D);
        std::vector<float> v(static_cast<size_t>(T) * H * HH * VD);
        std::vector<float> dec(static_cast<size_t>(T) * H);
        std::vector<float> bet(static_cast<size_t>(T) * H * HH);
        for (size_t i = 0; i < q.size(); ++i) q[i] = 0.2f * std::sin(static_cast<float>(i + 1));
        for (size_t i = 0; i < k.size(); ++i) k[i] = 0.3f * std::cos(static_cast<float>(i + 2));
        for (size_t i = 0; i < v.size(); ++i) v[i] = 0.4f * std::sin(static_cast<float>(i * 3 + 1));
        for (size_t i = 0; i < dec.size(); ++i) dec[i] = -0.3f + 0.2f * static_cast<float>(i);
        for (size_t i = 0; i < bet.size(); ++i) bet[i] = -0.5f + 0.25f * static_cast<float>(i);
        const float a_log[2] = {-0.2f, 0.3f};
        const float dt_b[2] = {0.1f, -0.4f};

        // L2 norm Q with eps=1e-6 and attn_scale=1/sqrt(D); K with eps=1e-6 and attn_scale=0.
        q4a_nc l2q{};
        l2q.T = T; l2q.E = H * D; l2q.D = D; l2q.eps = 1e-6f;
        l2q.attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
        l2q.out = q.data();
        const size_t red_lds = align16(static_cast<size_t>(Q4_RED_FLOATS(q4k_nc_gdp_nt)) * sizeof(float));
        Q4_LAUNCH((&emu_l2_norm<q4k_nc_gdp_nt>), dim3(H, T), dim3(q4k_nc_gdp_nt), red_lds, nullptr, l2q);
        check_emu_ok("l2_norm q");
        // Verify Q vector norm is ~ 1/sqrt(D) (not 1.0).
        double qn2 = 0.0;
        for (int32_t d = 0; d < D; ++d) qn2 += static_cast<double>(q[d]) * q[d];
        require(std::fabs(qn2 - (1.0 / static_cast<double>(D))) < 1e-4, "emu l2_norm Q scaled by 1/sqrt(D)");

        q4a_nc l2k{};
        l2k.T = T; l2k.E = H * HH * D; l2k.D = D; l2k.eps = 1e-6f; l2k.attn_scale = 0.0f; l2k.out = k.data();
        Q4_LAUNCH((&emu_l2_norm<q4k_nc_gdp_nt>), dim3(H * HH, T), dim3(q4k_nc_gdp_nt), red_lds, nullptr, l2k);
        check_emu_ok("l2_norm k");

        // CK = 4 stateful causal conv1d + SiLU check over 2 steps.
        {
            const int32_t C = 4;
            std::vector<float> ring(static_cast<size_t>(CK - 1) * C, 0.0f);
            std::vector<float> cw(static_cast<size_t>(C) * CK);
            for (int32_t c = 0; c < C; ++c)
                for (int32_t j = 0; j < CK; ++j) cw[static_cast<size_t>(c) * CK + j] = 0.25f * static_cast<float>(j + 1);
            std::vector<float> cx(static_cast<size_t>(T) * C);
            for (size_t i = 0; i < cx.size(); ++i) cx[i] = 0.5f * static_cast<float>(i + 1);
            std::vector<float> co(static_cast<size_t>(T) * C, 0.0f);
            q4a_nc ck4{};
            ck4.T = T; ck4.E = C; ck4.CK = CK;
            ck4.x = cx.data(); ck4.w = cw.data(); ck4.state = ring.data(); ck4.out = co.data();
            Q4_LAUNCH((&emu_conv_silu<q4k_nc_nt>), dim3(1), dim3(q4k_nc_nt), 0, nullptr, ck4);
            check_emu_ok("conv_silu CK=4");
            for (int32_t c = 0; c < C; ++c) {
                const double y0 = gt_silu(static_cast<double>(cx[c]) * cw[c * CK + 3]);
                const double y1 = gt_silu(static_cast<double>(cx[c]) * cw[c * CK + 2] +
                                          static_cast<double>(cx[C + c]) * cw[c * CK + 3]);
                require(std::fabs(co[c] - y0) < 1e-5 && std::fabs(co[C + c] - y1) < 1e-5, "emu conv_silu CK=4 exact");
            }
        }

        // CK = 0 and CK = 9 guards in conv_silu.
        q4a_nc bad_c{};
        bad_c.T = 1; bad_c.E = 4; bad_c.CK = 0;
        Q4_LAUNCH((&emu_conv_silu<q4k_nc_nt>), dim3(1), dim3(q4k_nc_nt), 0, nullptr, bad_c);
        check_emu_ok("conv_silu CK=0 guard");
        bad_c.CK = 9;
        Q4_LAUNCH((&emu_conv_silu<q4k_nc_nt>), dim3(1), dim3(q4k_nc_nt), 0, nullptr, bad_c);
        check_emu_ok("conv_silu CK=9 guard");
        // CK = 1 with nullptr ring state.
        float c1_x[4] = {1.0f, -2.0f, 3.0f, 0.5f}, c1_w[4] = {0.5f, 0.5f, 0.5f, 0.5f}, c1_o[4] = {};
        q4a_nc ck1{};
        ck1.T = 1; ck1.E = 4; ck1.CK = 1; ck1.x = c1_x; ck1.w = c1_w; ck1.out = c1_o; ck1.state = nullptr;
        Q4_LAUNCH((&emu_conv_silu<q4k_nc_nt>), dim3(1), dim3(q4k_nc_nt), 0, nullptr, ck1);
        check_emu_ok("conv_silu CK=1 null state");
        for (int i = 0; i < 4; ++i)
            require(std::fabs(c1_o[i] - gt_silu(c1_x[i] * c1_w[i])) < 1e-5, "emu conv_silu CK=1 exact");

        // GDP step: compare kernel [t][h][hh][sub] against independent reference.
        std::vector<float> state_emu(static_cast<size_t>(H) * VD * D, 0.0f);
        std::vector<float> y_emu(static_cast<size_t>(T) * H * VD, 0.0f);
        q4a_nc gs{};
        gs.T = T; gs.H = H; gs.D = D; gs.VD = VD; gs.HH = HH;
        gs.x = q.data(); gs.x2 = k.data(); gs.x3 = v.data(); gs.x4 = dec.data(); gs.x5 = bet.data();
        gs.x6 = a_log; gs.x7 = dt_b; gs.state = state_emu.data(); gs.out = y_emu.data();
        Q4_LAUNCH((&emu_gdp_step<q4k_nc_gdp_nt>), dim3(H), dim3(q4k_nc_gdp_nt), align16(static_cast<size_t>(D) * 4u),
                  nullptr, gs);
        check_emu_ok("gdp_step");

        std::vector<float> state_ref(static_cast<size_t>(H) * VD * D, 0.0f);
        for (int32_t h = 0; h < H; ++h) {
            float * sm = state_ref.data() + static_cast<size_t>(h) * VD * D;
            for (int32_t t = 0; t < T; ++t) {
                const double g = -std::exp(static_cast<double>(a_log[h])) *
                                 gt_softplus(static_cast<double>(dec[t * H + h]) + dt_b[h]);
                const double df = std::exp(std::max(g, -80.0));
                for (int32_t i = 0; i < VD * D; ++i) sm[i] = static_cast<float>(sm[i] * df);
                for (int32_t hh = 0; hh < HH; ++hh) {
                    const size_t idx = (static_cast<size_t>(t) * H + h) * HH + hh;
                    const float * kh = k.data() + idx * D;
                    const float * vh = v.data() + idx * VD;
                    const double b = gt_sigmoid(bet[idx]);
                    for (int32_t r = 0; r < VD; ++r) {
                        double dot = 0.0;
                        for (int32_t c = 0; c < D; ++c) dot += static_cast<double>(sm[r * D + c]) * kh[c];
                        const double diff = b * (static_cast<double>(vh[r]) - dot);
                        for (int32_t c = 0; c < D; ++c) sm[r * D + c] = static_cast<float>(sm[r * D + c] + diff * kh[c]);
                    }
                }
                const float * qh = q.data() + (static_cast<size_t>(t) * H + h) * D;
                for (int32_t r = 0; r < VD; ++r) {
                    double dot = 0.0;
                    for (int32_t c = 0; c < D; ++c) dot += static_cast<double>(sm[r * D + c]) * qh[c];
                    const float got = y_emu[(static_cast<size_t>(t) * H + h) * VD + r];
                    require(std::fabs(got - dot) < 1e-5, "emu gdp_step exact");
                }
            }
        }

        // Per-head gated RMSNorm (P0-30g): group_size = VD = 4, norm_before_gate = false.
        std::vector<float> og(static_cast<size_t>(T) * H * VD);
        std::vector<float> ow(static_cast<size_t>(H) * VD);
        for (size_t i = 0; i < og.size(); ++i) og[i] = (i % (H * VD) < static_cast<size_t>(VD)) ? 4.0f : 0.2f;
        for (size_t i = 0; i < ow.size(); ++i) ow[i] = 0.5f + 0.1f * static_cast<float>(i);
        std::vector<float> yn(static_cast<size_t>(T) * H * VD, 0.0f);
        q4a_nc rm{};
        rm.T = T; rm.E = H * VD; rm.VD = VD; rm.eps = 1e-3f;
        rm.x = y_emu.data(); rm.x2 = og.data(); rm.w = ow.data(); rm.out = yn.data();
        Q4_LAUNCH((&emu_rms_silu<q4k_nc_gdp_nt>), dim3(H, T), dim3(q4k_nc_gdp_nt), red_lds, nullptr, rm);
        check_emu_ok("rms_mul_silu");
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t h = 0; h < H; ++h) {
                const size_t bf = static_cast<size_t>(h) * VD;
                const size_t ro = static_cast<size_t>(t) * H * VD + bf;
                double sq = 0.0;
                double xg[4];
                for (int32_t i = 0; i < VD; ++i) {
                    xg[i] = static_cast<double>(y_emu[ro + i]) * gt_silu(og[ro + i]);
                    sq += xg[i] * xg[i];
                }
                const double inv = 1.0 / std::sqrt(sq / static_cast<double>(VD) + 1e-3);
                for (int32_t i = 0; i < VD; ++i) {
                    const double want = (xg[i] * inv) * ow[bf + i];
                    require(std::fabs(yn[ro + i] - want) < 1e-5, "emu per-head rms_mul_silu exact");
                }
            }
        }
    }

    // 4. DSA idx_scale (P1-30c) + NaN/-inf top-K safety (P1-30b) + dsa_attn safety.
    {
        const int32_t T = 1, IH = 4, ID = 16, n_kv = 8, top_k = 3;
        std::vector<float> ki(static_cast<size_t>(n_kv) * ID);
        std::vector<float> qi(static_cast<size_t>(IH) * ID);
        std::vector<float> iw(IH);
        for (size_t i = 0; i < ki.size(); ++i) ki[i] = std::sin(static_cast<float>(i + 1) * 0.3f);
        for (size_t i = 0; i < qi.size(); ++i) qi[i] = std::cos(static_cast<float>(i + 1) * 0.2f);
        for (int32_t ih = 0; ih < IH; ++ih) iw[ih] = 0.5f + 0.3f * static_cast<float>(ih);
        std::vector<float> scores(n_kv, 0.0f);
        q4a_nc sc{};
        sc.T = T; sc.IH = IH; sc.ID = ID; sc.pos0 = n_kv - 1; sc.kv_cap = n_kv;
        sc.x4 = iw.data(); sc.x5 = qi.data(); sc.state3 = ki.data(); sc.scores = scores.data();
        Q4_LAUNCH((&emu_dsa_score<q4k_nc_nt>), dim3(1, 1), dim3(q4k_nc_nt), 0, nullptr, sc);
        check_emu_ok("dsa_score");
        const double idx_scale = 1.0 / (std::sqrt(static_cast<double>(ID)) * std::sqrt(static_cast<double>(IH)));
        for (int32_t j = 0; j < n_kv; ++j) {
            double want = 0.0;
            for (int32_t ih = 0; ih < IH; ++ih) {
                double dot = 0.0;
                for (int32_t d = 0; d < ID; ++d) dot += static_cast<double>(qi[ih * ID + d]) * ki[j * ID + d];
                if (dot > 0.0) want += (static_cast<double>(iw[ih]) * idx_scale) * dot;
            }
            require(std::fabs(scores[j] - want) < 1e-5, "emu dsa_score idx_scale exact");
        }

        // All-NaN & -inf scores in dsa_topk MUST produce valid indices in [0, n_kv) (NEVER -1!).
        std::vector<float> nan_sc(n_kv, std::numeric_limits<float>::quiet_NaN());
        nan_sc[2] = -std::numeric_limits<float>::infinity();
        nan_sc[5] = -3.402823466e+38f;
        std::vector<int32_t> sel(top_k, -99);
        q4a_nc tk{};
        tk.T = 1; tk.pos0 = n_kv - 1; tk.kv_cap = n_kv; tk.top_k = top_k;
        tk.scores = nan_sc.data(); tk.sel_idx = sel.data();
        const size_t tk_lds = align16(static_cast<size_t>(q4k_nc_nt) * sizeof(float)) +
                              align16(static_cast<size_t>(q4k_nc_nt) * sizeof(int32_t));
        Q4_LAUNCH((&emu_dsa_topk<q4k_nc_nt>), dim3(1), dim3(q4k_nc_nt), tk_lds, nullptr, tk);
        check_emu_ok("dsa_topk NaN");
        for (int32_t k = 0; k < top_k; ++k) {
            require(sel[k] >= 0 && sel[k] < n_kv, "emu dsa_topk NaN guard produced valid index");
        }
        // Feed directly into dsa_attn (plus test corrupted -1 index guard in dsa_attn).
        sel[0] = -1;
        const int32_t AH = 2, AKVH = 1, AD = 8;
        std::vector<float> aq(static_cast<size_t>(AH) * AD, 0.1f);
        std::vector<float> ak(static_cast<size_t>(n_kv) * AKVH * AD, 0.2f);
        std::vector<float> av(static_cast<size_t>(n_kv) * AKVH * AD, 0.3f);
        std::vector<float> ao(static_cast<size_t>(AH) * AD, 0.0f);
        q4a_nc da{};
        da.T = 1; da.H = AH; da.KVH = AKVH; da.D = AD; da.pos0 = n_kv - 1; da.top_k = top_k;
        da.x = aq.data(); da.state = ak.data(); da.state2 = av.data(); da.sel_idx = sel.data(); da.out = ao.data();
        const size_t da_lds = align16(static_cast<size_t>(Q4_RED_FLOATS(q4k_nc_gdp_nt)) * sizeof(float)) +
                              2u * align16(static_cast<size_t>(AD) * sizeof(float));
        Q4_LAUNCH((&emu_dsa_attn<q4k_nc_gdp_nt>), dim3(AH, 1), dim3(q4k_nc_gdp_nt), da_lds, nullptr, da);
        check_emu_ok("dsa_attn guarded");
        for (float v : ao) require(std::isfinite(v), "emu dsa_attn finite");
    }

    // 5. MoE route: top_k = 20 > 16 (no silent truncation / uninitialized oi[]), score vs logit mode, NaN guard.
    {
        const int32_t NE = 32, K = 20;
        std::vector<float> lg(NE), rb(NE);
        for (int32_t e = 0; e < NE; ++e) {
            lg[e] = -2.0f + 0.15f * static_cast<float>(e);
            rb[e] = (e == 0) ? 1.5f : 0.0f;  // lifts e=0 above all others in score space, NOT in logit space
        }
        std::vector<int32_t> oi(K, -77);
        std::vector<float> ow(K, -77.0f);
        const size_t mr_lds = 2u * align16(static_cast<size_t>(q4k_nc_nt) * sizeof(float)) +
                              align16(static_cast<size_t>(q4k_nc_nt) * sizeof(int32_t)) +
                              align16(static_cast<size_t>(K) * sizeof(int32_t)) +
                              align16(static_cast<size_t>(K) * sizeof(float));

        q4a_nc mr{};
        mr.T = 1; mr.n_expert = NE; mr.top_k = K; mr.routed_scale = 3.16f;
        mr.mode = 0;  // score space
        mr.x = lg.data(); mr.x2 = rb.data(); mr.sel_idx = oi.data(); mr.scores = ow.data();
        Q4_LAUNCH((&emu_moe_route<q4k_nc_nt>), dim3(1), dim3(q4k_nc_nt), mr_lds, nullptr, mr);
        check_emu_ok("moe_route score top_k=20");
        require(oi[0] == 0, "emu moe_route score space lifts expert 0");
        std::set<int32_t> uniq;
        double wsum = 0.0;
        for (int32_t k = 0; k < K; ++k) {
            require(oi[k] >= 0 && oi[k] < NE, "emu moe_route top_k=20 valid index");
            uniq.insert(oi[k]);
            wsum += ow[k];
        }
        require(static_cast<int32_t>(uniq.size()) == K, "emu moe_route top_k=20 all distinct");
        require(std::fabs(wsum - 3.16) < 1e-4, "emu moe_route top_k=20 weights sum to routed_scale");

        mr.mode = 1;  // logit space: e=0 has -2.0+1.5=-0.5 < e=31 (+2.65) -> top1 must be 31!
        Q4_LAUNCH((&emu_moe_route<q4k_nc_nt>), dim3(1), dim3(q4k_nc_nt), mr_lds, nullptr, mr);
        check_emu_ok("moe_route logit top_k=20");
        require(oi[0] == NE - 1, "emu moe_route logit space picks highest raw logit+bias");

        // All-NaN logits MUST produce valid indices in [0, NE) and finite weights (NEVER -1!).
        std::vector<float> nan_lg(NE, std::numeric_limits<float>::quiet_NaN());
        std::fill(oi.begin(), oi.end(), -99);
        std::fill(ow.begin(), ow.end(), std::numeric_limits<float>::quiet_NaN());
        mr.x = nan_lg.data(); mr.x2 = nullptr; mr.mode = 0;
        Q4_LAUNCH((&emu_moe_route<q4k_nc_nt>), dim3(1), dim3(q4k_nc_nt), mr_lds, nullptr, mr);
        check_emu_ok("moe_route NaN");
        for (int32_t k = 0; k < K; ++k) {
            require(oi[k] >= 0 && oi[k] < NE && std::isfinite(ow[k]), "emu moe_route NaN guard");
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        std::string real_path;
        if (const char * env = std::getenv("MAYA_TEST_NEMOCHONK_REAL")) {
            if (*env) real_path = env;
        }
        for (int i = 1; i + 1 < argc; ++i) {
            if (std::strcmp(argv[i], "--real-nemochonk") == 0) real_path = argv[++i];
        }

        auto registry = maya::loader::builtin_registry({});
        require(registry.manifest("nemochonk").id == "nemochonk", "nemochonk manifest loaded");
        auto mod = registry.open("nemochonk");

        test_synthetic_real_gguf(mod);
        test_metadata_parsing_variants();
        test_clean_room_math_helpers();
        test_executor_ground_truth_parity(mod);
        test_q4k_w8_kernels_emu();

        if (!real_path.empty()) {
            audit_gguf_bindings(mod, real_path, 72, 32, 8);
            std::cout << "Wave W8 NemoChonk real GGUF audit passed (72 layers, 0 unmapped): " << real_path << "\n";
        }
        std::cout << "Wave W8 NemoChonk CPU + emulated-kernel ground-truth parity tests passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
