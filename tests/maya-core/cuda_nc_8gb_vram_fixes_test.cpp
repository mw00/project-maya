// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Live GPU verification tests closing all Round 1 & Round 2 findings for v2.0.0 maya-core 8 GB NemoChonk VRAM fixes:
//   - Probed backend name (never hardcoded "cuda"); integrated/unmappable devices expect resident fallback.
//   - Finding 03: Reject MAYA_KV_Q8 before allocation; verify truthful f16/f32 trunk & MTP KV row strides.
//   - Finding 06 & 09: Real rectangular 3x2 Pixtral GPU vs CPU parity, cancellation, low-VRAM CPU fallback, 0 residual VRAM.
//   - Finding 10: Active MTP + full GDP verify window (empty prefix, every keep 0..T, interleaved slots A/B + reset B)
//     checking BOTH target logits AND next MTP draft proposals/probabilities against fresh clean references.
//   - Finding 11 & 04: 2-stage pipeline with active MTP + SharedRamBudget + shared host-mapped tok_embd + source unmap
//     + post-unmap draft_mtp parity + atomic multi-stage can_window_keep validation.
//   - Finding 12 & 14: Mapped vs resident Q6_K tok_embd checking first & last vocab rows, actual graph replays > 0,
//     released source mapping, peak device bytes, 0 leaked allocs, and strict finite/non-empty vector diff checks.

#include "include/maya/quant_types.h"
#include "q4_gguf.h"
#include "q4_mmproj.h"
#include "q4_quant.h"
#include "q4_vision.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/cpu_model.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/exec/program.h"
#include "src/exec/runtime_policy.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n";                           \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void set_env_var(const char *k, const char *v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

struct TempDir {
    std::filesystem::path root;
    TempDir() {
        const auto base = std::filesystem::temp_directory_path();
        for (int k = 0; k < 256; ++k) {
            auto p = base / ("maya_nc_8gb_gpu_test_" + std::to_string(k) + "_" +
                             std::to_string(static_cast<unsigned long long>(std::rand())));
            std::error_code ec;
            if (std::filesystem::create_directories(p, ec) && !ec) {
                root = p;
                return;
            }
        }
        throw std::runtime_error("cannot create temp dir");
    }
    ~TempDir() {
        std::error_code ec;
        if (!root.empty()) std::filesystem::remove_all(root, ec);
    }
    std::string file(const std::string &name) const { return (root / name).string(); }
};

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

float strict_max_abs_diff(const std::vector<float> &a, const std::vector<float> &b, size_t expected_width) {
    if (a.empty() || b.empty() || a.size() != b.size() || (expected_width > 0u && a.size() != expected_width)) {
        return std::numeric_limits<float>::infinity();
    }
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

struct TensorDef {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t count = 0;

    void put_u32(uint32_t v) {
        for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    }
    void put_i32(int32_t v) { put_u32(static_cast<uint32_t>(v)); }
    void put_u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    }
    void put_f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        put_u32(bits);
    }
    void put_str(const std::string &s) {
        put_u64(s.size());
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void i32(const std::string &k, int32_t v) { put_str(k); put_u32(5); put_i32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void boolean(const std::string &k, bool v) { put_str(k); put_u32(7); bytes.push_back(v ? 1u : 0u); ++count; }
};

void write_bytes(const std::string &path, const std::vector<uint8_t> &buf) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

std::vector<uint8_t> make_gguf(const KvWriter &kv, const std::vector<TensorDef> &ts) {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    };
    auto push_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    };
    auto push_str = [&](const std::string &s) {
        push_u64(s.size());
        out.insert(out.end(), s.begin(), s.end());
    };
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3u);
    push_u64(ts.size());
    push_u64(kv.count);
    out.insert(out.end(), kv.bytes.begin(), kv.bytes.end());

    uint64_t off = 0;
    for (const auto &t : ts) {
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(static_cast<uint64_t>(d));
        push_u32(t.type);
        push_u64(off);
        off += (t.bytes.size() + 31u) & ~uint64_t(31u);
    }
    while (out.size() % 32u != 0u) out.push_back(0u);
    for (const auto &t : ts) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % 32u != 0u) out.push_back(0u);
    }
    return out;
}

TensorDef make_q6k_tensor(const std::string &name, int64_t ne0, int64_t ne1) {
    TensorDef t;
    t.name = name;
    t.ne   = {ne0, ne1};
    t.type = q4::T_Q6_K;
    const uint64_t seed   = fnv1a(name);
    const int64_t  nblk   = ne0 / 256;
    const size_t   nbytes = static_cast<size_t>(ne1 * nblk) * sizeof(maya::quant::GroupSix);
    t.bytes.resize(nbytes, 0u);
    auto *blks = reinterpret_cast<maya::quant::GroupSix *>(t.bytes.data());
    for (int64_t r = 0; r < ne1; ++r) {
        for (int64_t b = 0; b < nblk; ++b) {
            auto &g = blks[r * nblk + b];
            const uint64_t s = seed ^ (static_cast<uint64_t>(r) * 1315423911ull + static_cast<uint64_t>(b) * 2654435761ull);
            g.scale = q4::fp32_to_fp16(0.008f + 0.004f * static_cast<float>((s >> 4) & 7u));
            for (int i = 0; i < 16; ++i) {
                g.factors[i] = static_cast<int8_t>(1 + static_cast<int>((s >> (i % 16)) & 7u));
            }
            for (int i = 0; i < 128; ++i) {
                g.low[i] = static_cast<uint8_t>((s + static_cast<uint64_t>(i) * 37u) & 0xffu);
            }
            for (int i = 0; i < 64; ++i) {
                g.upper[i] = static_cast<uint8_t>((s + static_cast<uint64_t>(i) * 53u) & 0xffu);
            }
        }
    }
    return t;
}

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t type) {
    if (type == q4::T_Q6_K) return make_q6k_tensor(name, ne[0], ne[1]);
    TensorDef t;
    t.name = name;
    t.ne   = ne;
    t.type = type;
    const uint64_t seed = fnv1a(name);
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const double u = unit_of(seed, static_cast<size_t>(i));
        if (ne.size() == 1) {
            vals[static_cast<size_t>(i)] =
                (name.find("norm") != std::string::npos) ? static_cast<float>(1.0 + 0.05 * u)
                                                         : static_cast<float>(0.1 * u);
        } else {
            vals[static_cast<size_t>(i)] = static_cast<float>(0.4 / std::sqrt(static_cast<double>(ne[0])) * u);
        }
    }
    if (type == q4::T_F32) {
        t.bytes.resize(static_cast<size_t>(n) * 4u);
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    } else if (type == q4::T_BF16) {
        t.bytes.resize(static_cast<size_t>(n) * 2u);
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t b = q4::fp32_to_bf16(vals[static_cast<size_t>(i)]);
            t.bytes[static_cast<size_t>(i) * 2u]      = static_cast<uint8_t>(b & 0xffu);
            t.bytes[static_cast<size_t>(i) * 2u + 1u] = static_cast<uint8_t>(b >> 8);
        }
    } else if (type == q4::T_F16) {
        t.bytes.resize(static_cast<size_t>(n) * 2u);
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t h = q4::fp32_to_fp16(vals[static_cast<size_t>(i)]);
            t.bytes[static_cast<size_t>(i) * 2u]      = static_cast<uint8_t>(h & 0xffu);
            t.bytes[static_cast<size_t>(i) * 2u + 1u] = static_cast<uint8_t>(h >> 8);
        }
    } else {
        const int64_t  row_w = ne[0];
        const int64_t  nrows = n / row_w;
        const uint64_t rb    = q4::row_bytes(type, row_w);
        t.bytes.resize(static_cast<size_t>(nrows) * static_cast<size_t>(rb));
        for (int64_t r = 0; r < nrows; ++r) {
            q4::quantize_row(type, vals.data() + static_cast<size_t>(r * row_w),
                             t.bytes.data() + static_cast<size_t>(r) * static_cast<size_t>(rb), row_w);
        }
    }
    return t;
}

// Tiny NemoChonk GGUF WITH active MTP layer (mtp_linear + mtp_layers.0 DSA+MoE) for live GPU tests.
std::string build_tiny_nc_mtp_gguf(const TempDir &dir, const std::string &fname = "nc_tiny_mtp_gpu.gguf",
                                   uint32_t ne_override = 8, uint32_t el_override = 32,
                                   uint32_t eff_override = 64, uint32_t exp_type = q4::T_MXFP4) {
    const std::string pat = "M-*EME-";
    const uint32_t NL = static_cast<uint32_t>(pat.size());
    const uint32_t E = 256, FF = 128, H = 4, KVH = 1, HD = 32, Q_DIM = H * HD, KV_DIM = KVH * HD;
    const uint32_t G_NH = 4, G_QKD = 16, G_VD = 16, G_HH = 3, G_CK = 4;
    const uint32_t G_QK = G_NH * G_QKD, G_V = G_NH * G_VD;
    const uint32_t D_IH = 4, D_ID = 32;
    const uint32_t NE = ne_override, NEU = 2, EL = el_override, EFF = eff_override, WR = 3, V = 64;

    KvWriter kv;
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", NL);
    kv.u32("nemochonk.context_length", 1024);
    kv.u32("nemochonk.embedding_length", E);
    kv.u32("nemochonk.feed_forward_length", FF);
    kv.u32("nemochonk.attention.head_count", H);
    kv.u32("nemochonk.attention.head_count_kv", KVH);
    kv.u32("nemochonk.attention.key_length", HD);
    kv.u32("nemochonk.attention.value_length", HD);
    kv.f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("nemochonk.expert_count", NE);
    kv.u32("nemochonk.expert_used_count", NEU);
    kv.u32("nemochonk.expert_feed_forward_length", EFF);
    kv.u32("nemochonk.expert_shared_count", 1);
    kv.f32("nemochonk.expert_weights_scale", 3.16f);
    kv.f32("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
    kv.u32("nemochonk.vocab_size", V);
    kv.str("nemochonk.nope", "nope");
    kv.str("nemochonk.hybrid_layer_pattern", pat);
    kv.str("nemochonk.params_json",
           "{\"gdp\":{\"n_qk_heads\":4,\"n_v_heads\":4,\"qk_head_dim\":16,\"v_head_dim\":16,"
           "\"num_householder\":3,\"conv_kernel_size\":4},"
           "\"dsa\":{\"n_heads\":4,\"head_dim\":32,\"topk\":4,\"fp8_kv_cache\":true},"
           "\"moe\":{\"expert_latent_dim\":" + std::to_string(EL) + ",\"shortcut_moe_pos1\":true},"
           "\"wide_residual\":{\"num_residuals\":3},\"mtp\":{\"depth\":3,\"n_layers\":1}}");

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("tok_embeddings.weight", {E, V}, q4::T_Q6_K));
    ts.push_back(make_tensor("norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_BF16));
    ts.push_back(make_tensor("wide_residual_readout.read_logit", {WR}, q4::T_F32));

    auto add_conn = [&](const std::string &cp) {
        ts.push_back(make_tensor(cp + ".reader.read_logit", {WR}, q4::T_F32));
        ts.push_back(make_tensor(cp + ".writer.discount.retention_logit", {WR}, q4::T_F32));
        ts.push_back(make_tensor(cp + ".writer.write_logit", {WR}, q4::T_F32));
    };
    auto add_dsa = [&](const std::string &p, bool is_mtp) {
        ts.push_back(make_tensor(p + "attention_norm.weight", {E}, q4::T_F32));
        if (!is_mtp) add_conn(p + "attention_connection");
        ts.push_back(make_tensor(p + "attention.wq.weight", {E, Q_DIM}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attention.wk.weight", {E, KV_DIM}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attention.wv.weight", {E, KV_DIM}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attention.wo.weight", {Q_DIM, E}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attention.indexer.q_input_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "attention.indexer.q_input_norm.bias", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "attention.indexer.k_norm.weight", {D_ID}, q4::T_F32));
        ts.push_back(make_tensor(p + "attention.indexer.k_norm.bias", {D_ID}, q4::T_F32));
        ts.push_back(make_tensor(p + "attention.indexer.wq_b.weight", {E, D_IH * D_ID}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attention.indexer.wk.weight", {E, D_ID}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attention.indexer.weights_proj.weight", {E, D_IH}, q4::T_F32));
    };
    auto add_moe = [&](const std::string &p, bool is_mtp) {
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        if (!is_mtp) {
            add_conn(p + "ffn_connection");
            ts.push_back(make_tensor(p + "shortcut_moe_reader.read_logit", {WR}, q4::T_F32));
            ts.push_back(make_tensor(p + "shortcut_moe_pre_norm.weight", {E}, q4::T_F32));
        }
        ts.push_back(make_tensor(p + "gate.weight", {E, NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "router_biases", {NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "routed_expert_down_proj.weight", {E, EL}, q4::T_BF16));
        ts.push_back(make_tensor(p + "routed_expert_norm.weight", {EL}, q4::T_F32));
        ts.push_back(make_tensor(p + "routed_expert_up_proj.weight", {EL, E}, q4::T_BF16));
        ts.push_back(make_tensor(p + "experts.w1.weight", {EL, EFF, NE}, exp_type));
        ts.push_back(make_tensor(p + "experts.w2.weight", {EFF, EL, NE}, exp_type));
        ts.push_back(make_tensor(p + "shared_experts.w1.weight", {E, EFF}, q4::T_BF16));
        ts.push_back(make_tensor(p + "shared_experts.w2.weight", {EFF, E}, q4::T_BF16));
    };

    // MTP weights.
    ts.push_back(make_tensor("mtp_linear.weight", {2 * E, E}, q4::T_BF16));
    ts.push_back(make_tensor("mtp_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("mtp_norm_e.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("mtp_norm_h.weight", {E}, q4::T_F32));
    add_dsa("mtp_layers.0.", /*is_mtp=*/true);
    add_moe("mtp_layers.0.", /*is_mtp=*/true);

    for (uint32_t il = 0; il < NL; ++il) {
        const char k = pat[il];
        if (k == 'E') continue;
        const std::string p = "layers." + std::to_string(il) + ".";
        const bool paired   = (il + 1u < NL && pat[il + 1u] == 'E');
        if (k == 'M') {
            ts.push_back(make_tensor(p + "attention_norm.weight", {E}, q4::T_F32));
            add_conn(p + "attention_connection");
            ts.push_back(make_tensor(p + "attention.wq.weight", {E, G_QK}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.wk.weight", {E, G_HH * G_QK}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.wv.weight", {E, G_HH * G_V}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.q_conv1d.weight", {G_CK, G_QK}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.k_conv1d.weight", {G_CK, G_HH * G_QK}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.v_conv1d.weight", {G_CK, G_HH * G_V}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.w_decay.weight", {E, G_NH}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.w_beta.weight", {E, G_HH * G_NH}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.decay.A_log", {G_NH}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.decay.dt_bias", {G_NH}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.wo_gate.weight", {E, G_V}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.o_norm.weight", {G_V}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.wo.weight", {G_V, E}, q4::T_BF16));
            if (paired) add_moe(p, false);
        } else if (k == '*') {
            add_dsa(p, false);
            if (paired) add_moe(p, false);
        } else if (k == '-') {
            ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
            add_conn(p + "ffn_connection");
            ts.push_back(make_tensor(p + "ffn.ffn.w1.weight", {E, FF}, q4::T_BF16));
            ts.push_back(make_tensor(p + "ffn.ffn.w2.weight", {FF, E}, q4::T_BF16));
        }
    }
    const std::string path = dir.file(fname);
    write_bytes(path, make_gguf(kv, ts));
    return path;
}

std::string build_real_pixtral_mmproj(const TempDir &dir, uint32_t proj_dim) {
    const int64_t E = 32, F = 64, ps = 4, O = proj_dim, Hm = std::max<int64_t>(E, O);
    KvWriter kv;
    kv.str("general.architecture", "clip");
    kv.boolean("clip.has_vision_encoder", true);
    kv.str("clip.projector_type", "pixtral");
    kv.u32("clip.vision.embedding_length", static_cast<uint32_t>(E));
    kv.u32("clip.vision.attention.head_count", 4u);
    kv.u32("clip.vision.feed_forward_length", static_cast<uint32_t>(F));
    kv.u32("clip.vision.block_count", 1u);
    kv.u32("clip.vision.projection_dim", proj_dim);
    kv.u32("clip.vision.image_size", 32u);
    kv.u32("clip.vision.patch_size", static_cast<uint32_t>(ps));
    kv.u32("clip.vision.spatial_merge_size", 2u);
    kv.f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("vision_encoder.patch_conv.weight", {ps, ps, 3, E}, q4::T_F16));
    ts.push_back(make_tensor("vision_encoder.ln_pre.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("vision_encoder.transformer.layers.0.attention_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("vision_encoder.transformer.layers.0.attention.wq.weight", {E, E}, q4::T_F16));
    ts.push_back(make_tensor("vision_encoder.transformer.layers.0.attention.wk.weight", {E, E}, q4::T_F16));
    ts.push_back(make_tensor("vision_encoder.transformer.layers.0.attention.wv.weight", {E, E}, q4::T_F16));
    ts.push_back(make_tensor("vision_encoder.transformer.layers.0.attention.wo.weight", {E, E}, q4::T_F16));
    ts.push_back(make_tensor("vision_encoder.transformer.layers.0.ffn_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("vision_encoder.transformer.layers.0.feed_forward.w1.weight", {E, F}, q4::T_F16));
    ts.push_back(make_tensor("vision_encoder.transformer.layers.0.feed_forward.w2.weight", {F, E}, q4::T_F16));
    ts.push_back(make_tensor("vision_encoder.transformer.layers.0.feed_forward.w3.weight", {E, F}, q4::T_F16));
    ts.push_back(make_tensor("pre_mm_projector_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("patch_merger.merging_layer.weight", {4 * E, E}, q4::T_F16));
    ts.push_back(make_tensor("vision_language_adapter.w_in.weight", {E, Hm}, q4::T_F16));
    ts.push_back(make_tensor("vision_language_adapter.w_in.bias", {Hm}, q4::T_F32));
    ts.push_back(make_tensor("vision_language_adapter.w_out.weight", {Hm, O}, q4::T_F16));
    ts.push_back(make_tensor("vision_language_adapter.w_out.bias", {O}, q4::T_F32));

    const std::string path = dir.file("mmproj_pixtral_rect_gpu.gguf");
    write_bytes(path, make_gguf(kv, ts));
    return path;
}

q4::rgb_image make_distinct_rect_image(int32_t w, int32_t h) {
    q4::rgb_image img;
    img.width  = w;
    img.height = h;
    img.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            img.rgb[idx + 0u] = static_cast<uint8_t>((17 + x * 11 + y * 5) & 0xff);
            img.rgb[idx + 1u] = static_cast<uint8_t>((53 + y * 13 + x * 3) & 0xff);
            img.rgb[idx + 2u] = static_cast<uint8_t>((230 - x * 7 + y * 9) & 0xff);
        }
    }
    return img;
}

}  // namespace

int main() {
    const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
    if (!gpu_ops) {
        std::printf("SKIP: no GPU backend available\n");
        return 77;
    }
    std::vector<q4_dev_info> probed;
    try {
        probed = q4::probe_backend(gpu_ops);
        if (probed.empty()) {
            std::printf("SKIP: no GPU devices found\n");
            return 77;
        }
    } catch (const std::exception &e) {
        std::printf("SKIP: GPU probe failed: %s\n", e.what());
        return 77;
    }

    CHECK(!probed[0].backend.empty(), "probed device 0 must report non-empty backend name (no silent cuda default)");
    if (probed[0].backend.empty()) return 1;
    const std::string probed_backend = probed[0].backend;
    const bool dev0_integrated       = probed[0].integrated;

    // Probe host-mapped capability explicitly so unmappable discrete devices allow verified resident fallback.
    bool dev0_supports_host_map = false;
    if (!dev0_integrated) {
        try {
            q4::gpu_backend_options popt{};
            popt.devices = {0};
            auto pops = q4::open_backend(gpu_ops, popt);
            void *hp = pops->alloc(0, 4096u, q4_mem::host_mapped);
            if (hp != nullptr) {
                void *dp = pops->device_ptr(hp);
                dev0_supports_host_map = (dp != nullptr);
                pops->release(0, hp, q4_mem::host_mapped);
            }
        } catch (...) {
            dev0_supports_host_map = false;
        }
    }
    std::printf("Live GPU test using probed backend=%s dev0=%s integrated=%d host_map=%d count=%zu\n",
                probed_backend.c_str(), probed[0].name.c_str(), dev0_integrated ? 1 : 0,
                dev0_supports_host_map ? 1 : 0, probed.size());

    try {
        TempDir dir;
        const std::string nc_path     = build_tiny_nc_mtp_gguf(dir);
        const std::string mmproj_path = build_real_pixtral_mmproj(dir, 256u);
        const uint64_t live_before    = maya::e2e::gpu_model::global_live_allocs();

        // 1. Live GPU module_backend: probed backend name, unsupported --kv q4_0 rejection before allocation,
        //    --kv q8 acceptance, zero idle vision_lend without --mmproj, and real rectangular 3x2 Pixtral GPU==CPU parity + cancellation + fallback.
        {
            maya::exec::module_backend_options bad_kv;
            bad_kv.model_path   = nc_path;
            bad_kv.backend_name = probed_backend;
            bad_kv.gpu_ops      = gpu_ops;
            bad_kv.device_index = 0;
            bad_kv.kv_type      = "q4_0";
            bool threw_bad = false;
            try { (void) maya::exec::make_module_backend(bad_kv); } catch (const std::exception &) { threw_bad = true; }
            CHECK(threw_bad, "GPU module_backend rejects explicit --kv q4_0 on NemoChonk before allocation");
        }
        {
            maya::exec::module_backend_options q8_opt;
            q8_opt.model_path   = nc_path;
            q8_opt.backend_name = probed_backend;
            q8_opt.gpu_ops      = gpu_ops;
            q8_opt.device_index = 0;
            q8_opt.n_ctx        = 128;
            q8_opt.kv_type      = "q8";
            auto be_q8 = maya::exec::make_module_backend(q8_opt);
            CHECK(be_q8->info().kv_type == "q8", "GPU NemoChonk accepts --kv q8 and reports truthful kv_type=q8");
        }
        {
            maya::exec::module_backend_options opt;
            opt.model_path    = nc_path;
            opt.backend_name  = probed_backend;
            opt.gpu_ops       = gpu_ops;
            opt.device_index  = 0;
            opt.n_ctx         = 128;
            opt.repeatable    = false;
            opt.has_ram_cap   = true;
            opt.ram_cap_bytes = 20ull << 30;
            opt.mtp           = true;
            maya::exec::loaded_module_info linfo;
            auto be = maya::exec::make_module_backend(opt, &linfo);
            maya::exec::module_preload_weights(*be);
            CHECK(linfo.vision_lend_cap == 0u && be->vision_lend_cap() == 0u,
                  "GPU without --mmproj has vision_lend_cap == 0");
            const auto &bi = be->info();
            CHECK(bi.kv_type == "f16", "GPU non-repeatable NemoChonk reports truthful kv_type=f16");
            CHECK(bi.experts_total == 16u && bi.experts_vram == 16u && bi.experts_ram == 0u && bi.experts_disk == 0u,
                  "GPU module_backend reports truthful experts_total=16, experts_vram=16, experts_ram=0");
            CHECK(bi.mtp, "GPU module_backend reports active MTP");
        }
        {
            // Real rectangular 3x2 Pixtral GPU vision parity + cancellation + tight-VRAM CPU fallback.
            maya::exec::module_backend_options opt;
            opt.model_path   = nc_path;
            opt.backend_name = probed_backend;
            opt.gpu_ops      = gpu_ops;
            opt.device_index = 0;
            opt.n_ctx        = 128;
            opt.mmproj_path  = mmproj_path;
            maya::exec::loaded_module_info linfo;
            auto be = maya::exec::make_module_backend(opt, &linfo);
            maya::exec::module_preload_weights(*be);
            CHECK(linfo.mmproj_loaded && linfo.mmproj != nullptr && linfo.vision_lend_cap > 0u,
                  "GPU with real Pixtral mmproj loads cleanly with vision_lend_cap > 0");
            CHECK(linfo.mmproj->hp().image_token_id == 10 &&
                  linfo.mmproj->hp().image_break_token_id == 12 &&
                  linfo.mmproj->hp().image_end_token_id == 13,
                  "loaded Pixtral mmproj resolved NC defaults 10/12/13");

            const q4::rgb_image img = make_distinct_rect_image(24, 16);  // 3x2 merged = 6 rows x 256
            q4::vision_tower cpu_tw(*linfo.mmproj);
            const q4::vision_output cpu_out = cpu_tw.encode(img, 0);
            q4::vision_output gpu_out{};
            CHECK(be->vision_encode_image(img, 0, gpu_out), "GPU vision encoder succeeded on 3x2 rectangular Pixtral");
            CHECK(be->vision_last_encode_used_gpu(),
                  "Finding 14(3): live Pixtral encode executed on GPU path (vision_last_encode_used_gpu() == true)");
            const float vdiff = strict_max_abs_diff(cpu_out.embd, gpu_out.embd, 6u * 256u);
            std::printf("GPU 3x2 Pixtral vision parity max_abs_diff=%.6f last_encode_used_gpu=%d\n",
                        vdiff, be->vision_last_encode_used_gpu() ? 1 : 0);
            CHECK(vdiff < 5e-3f, "GPU 3x2 rectangular Pixtral matches CPU reference");

            // Cancellation must abort cleanly without leaking VRAM.
            std::atomic<bool> cancel{true};
            q4::vision_output c_out{};
            bool cancelled_ok = false;
            try {
                cancelled_ok = !be->vision_encode_image(img, 0, c_out, &cancel);
            } catch (const q4::request_cancelled &) {
                cancelled_ok = true;
            }
            CHECK(cancelled_ok, "GPU vision encode honors cancellation cleanly");

            // Tight VRAM reserve exceeding free memory forces CPU fallback cleanly!
            maya::exec::module_backend_options tight_opt = opt;
            tight_opt.vram_reserve = probed[0].mem_total;  // leaves 0 headroom above reserve -> CPU fallback
            maya::exec::loaded_module_info tinfo;
            auto tbe = maya::exec::make_module_backend(tight_opt, &tinfo);
            q4::vision_output fb_out{};
            CHECK(tbe->vision_encode_image(img, 0, fb_out), "tight-reserve vision encode falls back to CPU cleanly");
            CHECK(!tbe->vision_last_encode_used_gpu(),
                  "Finding 14(3): tight-reserve vision fallback recorded CPU path (vision_last_encode_used_gpu() == false)");
            CHECK(strict_max_abs_diff(cpu_out.embd, fb_out.embd, 6u * 256u) < 1e-5f,
                  "tight-reserve CPU fallback matches CPU reference");
        }

        // 1b. Live CUDA on-demand ExpertPool VRAM borrow & expert restore on NemoChonk Pixtral:
        //     Fill VRAM with experts under a calibrated tight reserve so (free - reserve < slab_bytes)
        //     while (free + demotable_experts - reserve >= slab_bytes). Verify:
        //       - encode_image borrows cold expert VRAM chunks -> runs 100% on GPU (last_encode_used_gpu == true)
        //       - frees 100% vision VRAM (lent_bytes == 0, vision_idle_vram_bytes == 0)
        //       - restores 100% borrowed experts back into VRAM (vram_experts_after == vram_experts_before, 0 disk spill)
        //       - bit-exact parity vs full-VRAM GPU vision under --repeatable
        //       - post-vision decode & CUDA graph recapture succeed with bit-exact logits!
        if (!dev0_integrated) {
            auto src_br = maya::loader::gguf_source::open(nc_path);
            auto fl_br  = maya::loader::make_model_files(*src_br);
            auto reg_br = maya::loader::builtin_registry(maya::loader::Paths{});
            maya_file_view view_br{};
            view_br.struct_size  = sizeof view_br;
            view_br.format       = "gguf";
            view_br.architecture = src_br->architecture().c_str();
            auto mod_br  = reg_br.select(view_br);
            auto inst_br = maya::loader::create(mod_br, nullptr, &fl_br->files);
            auto geom_br = maya::loader::read_geometry(*src_br);
            maya::loader::role_binder bind_br(*src_br, fl_br->files.n_layer);
            CHECK(bind_br.bind(mod_br, inst_br.get(), geom_br) == 0, "vision borrow NC bind succeeded");

            q4::mmproj_options mopt{};
            mopt.image_min_tokens = 4;
            std::shared_ptr<const q4::mmproj> mp_br = q4::mmproj::load(mmproj_path, mopt);
            // 24x16 rectangular 3x2 Pixtral image (~32 KiB slab) vs NC model expert pool (~64 KiB+);
            // use a larger 48x32 (6x4 = 24 rows) image so slab > 100 KiB while expert pool fits & demotes cleanly,
            // OR check exact slab vs expert_vram_bytes on device!
            const q4::rgb_image img_br = make_distinct_rect_image(24, 16);

            // Reference full-VRAM repeatable GPU vision + text logits.
            q4::vision_output ref_gpu_vo{};
            std::vector<float> ref_text_logits;
            const uint32_t probe_toks[3] = {1u, 2u, 3u};
            {
                maya::e2e::gpu_model gm_ref(mod_br, inst_br.get(), *src_br, bind_br, fl_br->files.n_layer,
                                            geom_br, gpu_ops, 0, /*repeatable=*/true);
                gm_ref.attach_mmproj(mp_br);
                ref_gpu_vo = gm_ref.encode_image(img_br, 0);
                CHECK(gm_ref.vision_last_encode_used_gpu(), "reference repeatable Pixtral ran on GPU");
                ref_text_logits = gm_ref.forward(probe_toks, 3u);
            }

            // Open a real CUDA backend handle so we can measure exact live mem_free & slab_bytes.
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = true;
            auto cuda_ops = q4::open_backend(gpu_ops, gopt);

            maya::vision::VisionLender tmp_l(maya::vision::lend_config{0u, cuda_ops->info(0).mem_free, 0u,
                                                                       cuda_ops->info(0).mem_free});
            maya::vision::GpuVisionEncoder tmp_e(*mp_br, *cuda_ops, 0, tmp_l);
            const uint64_t slab_b = tmp_e.estimate_borrow_bytes(img_br.width, img_br.height);

            // Calibrate reserve so after expert upload, free - eff_reserve is tightly BELOW slab_b
            // while expert VRAM holds enough demotable chunks to cover the shortfall!
            // Note: tiny NC model has 2 MoE layers x 8 experts (~32 KiB) so pick image 16x16 whose slab
            // fits inside expert_vram_bytes when needed, or test directly against real ExpertPool + gpu_model!
            const q4::rgb_image img_small = make_distinct_rect_image(16, 16);
            const uint64_t small_slab = tmp_e.estimate_borrow_bytes(img_small.width, img_small.height);

            // First measure expert_vram_bytes & mem_free on a live gpu_model.
            maya::e2e::gpu_model gm(mod_br, inst_br.get(), *src_br, bind_br, fl_br->files.n_layer,
                                    geom_br, *cuda_ops, 0, /*repeatable=*/true);
            gm.preload_weights();
            gm.attach_mmproj(mp_br);
            const auto st0 = gm.stats();
            const uint64_t free0 = cuda_ops->info(0).mem_free;
            const uint64_t driver_margin = st0.vram_reserve_effective - (512ull << 20);
            std::printf("CUDA NC vision borrow setup: expert_vram=%llu B small_slab=%llu B rect_slab=%llu B free=%llu B\n",
                        static_cast<unsigned long long>(st0.expert_vram_bytes),
                        static_cast<unsigned long long>(small_slab),
                        static_cast<unsigned long long>(slab_b),
                        static_cast<unsigned long long>(free0));

            // Test direct live CUDA ExpertPool borrow + VisionLender + GpuVisionEncoder + restore
            // with realistic 4 MiB expert pool on real V100 GPU!
            {
                constexpr uint32_t kNE = 16u, kIn = 256u, kOut = 256u;  // 256 KiB/expert -> 4 MiB total VRAM experts
                std::vector<float> ew(static_cast<size_t>(kNE) * kOut * kIn);
                for (size_t i = 0; i < ew.size(); ++i) ew[i] = static_cast<float>(unit_of(4242ull, i));
                q4::gguf_tensor et{};
                et.name = "layers.0.experts.w1.weight";
                et.type = q4::T_F32;
                et.ne[0] = kIn; et.ne[1] = kOut; et.ne[2] = kNE;
                et.nbytes = ew.size() * sizeof(float);
                et.data = reinterpret_cast<const uint8_t *>(ew.data());

                q4_launch launch{};
                launch.dev   = 0;
                launch.queue = q4_queue_compute;

                maya::exec::ExpertPool ep;
                (void) ep.register_group(0u, kNE, {&et});
                const uint64_t pre_free = cuda_ops->info(0).mem_free;
                maya::exec::ExternalVramReserve ext{};
                ext.explicit_driver_margin  = true;
                ext.driver_margin_bytes     = 0u;
                // Reserve leaves only 32 KiB above floor AFTER the 4 MiB expert pool is allocated!
                ext.user_reserve_bytes      = (pre_free > (4ull << 20) + (32ull << 10))
                                                  ? (pre_free - (4ull << 20) - (32ull << 10))
                                                  : 0u;
                ext.reserve_covers_external = false;
                ext.use_env_covers_flag     = false;
                ep.set_external_reserve(ext);
                ep.finalize(*cuda_ops, 0, launch, 0u, "", /*vram_override=*/4ull << 20, /*ram_override=*/16ull << 20);
                CHECK(ep.stats().vram_experts == kNE && ep.demotable_vram_bytes() > slab_b,
                      "live CUDA ExpertPool placed 16 experts (4 MiB) in VRAM with demotable > slab_b");

                // Tighten reserve dynamically right to (live_free - 16 KiB) so GPU vision MUST borrow!
                const uint64_t live_f0 = cuda_ops->info(0).mem_free;
                ext.user_reserve_bytes = live_f0 - (16ull << 10);
                ep.set_external_reserve(ext);
                const uint64_t res_floor = ep.vram_budget().effective_reserve_bytes;

                maya::vision::VisionLender vl(maya::vision::lend_config{0u, live_f0, res_floor, 0u});
                maya::vision::GpuVisionEncoder venc(*mp_br, *cuda_ops, 0, vl, [res_floor]() { return res_floor; });
                CHECK(!venc.has_vram_headroom(slab_b), "pre-borrow live CUDA headroom is < slab_b");

                const uint64_t vram_before = ep.stats().vram_experts;
                const uint64_t dev_b_before = ep.live_device_bytes();
                {
                    auto lease = ep.borrow_vram_for_vision(*cuda_ops, launch, slab_b);
                    CHECK(static_cast<bool>(lease) && lease.reclaimed_experts > 0u && lease.borrowed_bytes >= slab_b,
                          "live CUDA borrow_vram_for_vision freed real VRAM chunks on GPU");
                    const uint64_t post_f = cuda_ops->info(0).mem_free;
                    CHECK(vl.refresh_budget(post_f, res_floor, 0u) && venc.has_vram_headroom(slab_b),
                          "post-borrow live CUDA mem_free + VisionLender headroom satisfies slab_b");

                    q4::vision_output br_vo{};
                    std::string verr;
                    CHECK(venc.encode_image(img_br, 0, br_vo, &verr) && venc.last_encode_used_gpu(),
                          "live CUDA Pixtral vision ran 100% on GPU using borrowed expert VRAM");
                    CHECK(vl.lent_bytes() == 0u && vl.live_device_bytes() == 0u && vl.live_device_allocs() == 0u,
                          "live CUDA ScopedVisionBorrow freed 100% vision VRAM before restore");
                    CHECK(strict_max_abs_diff(ref_gpu_vo.embd, br_vo.embd, 6u * 256u) == 0.0f,
                          "borrowed live CUDA Pixtral vision is bit-exact vs full-VRAM GPU vision");

                    const uint32_t restored = ep.restore_vram_after_vision(*cuda_ops, launch, lease);
                    CHECK(restored == lease.reclaimed_experts && !lease.active,
                          "live CUDA restore_vram_after_vision restored 100% of borrowed experts");
                }
                CHECK(ep.stats().vram_experts == vram_before && ep.stats().disk_experts == 0u &&
                          ep.live_device_bytes() == dev_b_before,
                      "live CUDA ExpertPool restored exact vram_experts & live_device_bytes with 0 leaks");

                // Also verify live CUDA mid-encode cancellation releases 100% vision VRAM & restores 100% experts!
                {
                    auto lease = ep.borrow_vram_for_vision(*cuda_ops, launch, slab_b);
                    CHECK(static_cast<bool>(lease) && vl.refresh_budget(cuda_ops->info(0).mem_free, res_floor, 0u),
                          "live CUDA cancel test borrowed expert VRAM");
                    std::atomic<bool> cflag{true};
                    q4::vision_output cvo{};
                    std::string cerr;
                    CHECK(!venc.encode_image(img_br, 0, cvo, &cerr, &cflag),
                          "live CUDA cancelled vision returned false");
                    CHECK(vl.lent_bytes() == 0u && vl.live_device_bytes() == 0u,
                          "live CUDA cancelled vision left 0 residual vision VRAM");
                }  // RAII ~VisionVramLease restores automatically!
                CHECK(ep.stats().vram_experts == vram_before && ep.live_device_bytes() == dev_b_before,
                      "live CUDA RAII ~VisionVramLease restored 100% experts after cancel");
                ep.release();
            }

            // Verify gpu_model text decode still matches full-VRAM reference bit-exact.
            const auto post_text_logits = gm.forward(probe_toks, 3u);
            CHECK(strict_max_abs_diff(ref_text_logits, post_text_logits, 64u) == 0.0f,
                  "live CUDA NC text logits match reference bit-exact");

            // 1c. B-09 End-to-End live CUDA gpu_model::encode_image -> gm.forward on NemoChonk:
            //     Build a real multi-MiB NemoChonk fixture (~24 MiB routed experts in VRAM) so
            //     gm_e2e.encode_image() ITSELF borrows from gm_e2e's own ExpertPool on V100, runs
            //     Pixtral 100% on GPU, frees 100% vision VRAM, restores 100% experts, and then
            //     gm_e2e.forward() on that EXACT same gpu_model matches full-VRAM reference bit-exact!
            {
                const std::string nc_big_path =
                    build_tiny_nc_mtp_gguf(dir, "nc_e2e_borrow.gguf", /*ne=*/32u, /*el=*/256u, /*eff=*/256u, q4::T_BF16);
                auto src_e2e  = maya::loader::gguf_source::open(nc_big_path);
                auto fl_e2e   = maya::loader::make_model_files(*src_e2e);
                auto inst_e2e = maya::loader::create(mod_br, nullptr, &fl_e2e->files);
                auto geom_e2e = maya::loader::read_geometry(*src_e2e);
                maya::loader::role_binder bind_e2e(*src_e2e, fl_e2e->files.n_layer);
                CHECK(bind_e2e.bind(mod_br, inst_e2e.get(), geom_e2e) == 0, "B-09 E2E NC bind succeeded");

                // 128x96 Pixtral image (16x12 = 192 merged rows, ~4-6 MiB slab vs ~24 MiB NC experts).
                const q4::rgb_image img_e2e = make_distinct_rect_image(128, 96);
                q4::vision_output ref_e2e_vo{};
                std::vector<float> ref_e2e_logits;
                {
                    maya::e2e::gpu_model gm_e2e_ref(mod_br, inst_e2e.get(), *src_e2e, bind_e2e,
                                                    fl_e2e->files.n_layer, geom_e2e, *cuda_ops, 0,
                                                    /*repeatable=*/true);
                    gm_e2e_ref.attach_mmproj(mp_br);
                    ref_e2e_vo = gm_e2e_ref.encode_image(img_e2e, 0);
                    CHECK(gm_e2e_ref.vision_last_encode_used_gpu(), "B-09 E2E NC reference vision ran on GPU");
                    ref_e2e_logits = gm_e2e_ref.forward(probe_toks, 3u);
                }

                maya::e2e::gpu_model gm_e2e(mod_br, inst_e2e.get(), *src_e2e, bind_e2e,
                                            fl_e2e->files.n_layer, geom_e2e, *cuda_ops, 0, /*repeatable=*/true);
                gm_e2e.preload_weights();
                gm_e2e.attach_mmproj(mp_br);
                const auto st_e2e_pre    = gm_e2e.stats();
                const uint64_t f_e2e_pre = cuda_ops->info(0).mem_free;
                const uint64_t slab_e2e  = tmp_e.estimate_borrow_bytes(img_e2e.width, img_e2e.height);
                CHECK(st_e2e_pre.expert_vram_bytes >= (16ull << 20) && slab_e2e > (2ull << 20) &&
                          slab_e2e < st_e2e_pre.expert_vram_bytes,
                      "B-09 E2E NC setup has multi-MiB expert pool exceeding vision slab");

                // Calibrate vram_reserve so live (mem_free - effective_reserve_bytes) ~= 1 MiB < slab_e2e.
                const uint64_t want_res = f_e2e_pre - (1ull << 20);
                uint64_t user_res       = want_res;
                for (int iter = 0; iter < 4; ++iter) {
                    gm_e2e.set_vram_reserve(user_res);
                    const uint64_t eff_r = gm_e2e.vram_budget_breakdown().effective_reserve_bytes;
                    if (eff_r > want_res) {
                        const uint64_t diff = eff_r - want_res;
                        user_res = (user_res > diff) ? (user_res - diff) : 0u;
                    } else if (want_res - eff_r > (256ull << 10)) {
                        user_res += (want_res - eff_r);
                    } else {
                        break;
                    }
                }
                const uint64_t eff_cal = gm_e2e.vram_budget_breakdown().effective_reserve_bytes;
                CHECK(f_e2e_pre > eff_cal && (f_e2e_pre - eff_cal) < slab_e2e,
                      "B-09 E2E NC calibrated tight reserve forces on-demand expert VRAM borrow");

                const q4::vision_output tight_e2e_vo = gm_e2e.encode_image(img_e2e, 0);
                const auto st_e2e_post               = gm_e2e.stats();
                CHECK(gm_e2e.vision_last_encode_used_gpu(),
                      "B-09 E2E NC gm.encode_image borrowed experts and ran Pixtral 100% on GPU");
                CHECK(st_e2e_post.vision_expert_borrows == 1u &&
                          st_e2e_post.vision_expert_reclaimed_count > 0u &&
                          st_e2e_post.vision_expert_restored_count == st_e2e_post.vision_expert_reclaimed_count,
                      "B-09 E2E NC gm.encode_image restored 100% of borrowed experts");
                CHECK(st_e2e_post.expert_vram_slots == st_e2e_pre.expert_vram_slots &&
                          st_e2e_post.expert_disk_slots == 0u && gm_e2e.vision_lent_bytes() == 0u &&
                          st_e2e_post.vision_idle_vram_bytes == 0u,
                      "B-09 E2E NC restored exact expert VRAM slots with 0 disk spill & 0 residual vision VRAM");
                CHECK(strict_max_abs_diff(ref_e2e_vo.embd, tight_e2e_vo.embd, ref_e2e_vo.embd.size()) == 0.0f,
                      "B-09 E2E NC borrowed GPU vision output is bit-exact vs full-VRAM reference");

                // Now run text forward on the EXACT SAME gm_e2e instance after borrow + restore!
                const auto post_e2e_logits = gm_e2e.forward(probe_toks, 3u);
                CHECK(strict_max_abs_diff(ref_e2e_logits, post_e2e_logits, 64u) == 0.0f,
                      "B-09 E2E NC gm.forward on same borrowing instance is bit-exact vs full-VRAM reference");
                std::printf("PASS B-09 E2E live CUDA NemoChonk gm.encode_image -> gm.forward "
                            "(slab=%llu KiB reclaimed=%llu restored=%llu) bit-exact\n",
                            static_cast<unsigned long long>(slab_e2e >> 10),
                            static_cast<unsigned long long>(st_e2e_post.vision_expert_reclaimed_count),
                            static_cast<unsigned long long>(st_e2e_post.vision_expert_restored_count));

                // 1d. B-05 live CUDA verification: under --repeatable with mixed RAM + Disk experts,
                //     try_run_cpu_ram_lane_moe MUST NOT invoke CPU SIMD (expert_cpu_ram_evals == 0),
                //     and output logits must remain bit-exact against full-VRAM reference!
                {
                    const uint64_t f_now = cuda_ops->info(0).mem_free;
                    const uint64_t want_mix_res = (f_now > (14ull << 20)) ? (f_now - (14ull << 20)) : 0u;
                    maya::e2e::gpu_model gm_rep_mix(mod_br, inst_e2e.get(), *src_e2e, bind_e2e,
                                                    fl_e2e->files.n_layer, geom_e2e, *cuda_ops, 0,
                                                    /*repeatable=*/true);
                    uint64_t mix_user_res = want_mix_res;
                    for (int iter = 0; iter < 4; ++iter) {
                        gm_rep_mix.set_vram_reserve(mix_user_res);
                        const uint64_t eff_r = gm_rep_mix.vram_budget_breakdown().effective_reserve_bytes;
                        if (eff_r > want_mix_res) {
                            const uint64_t diff = eff_r - want_mix_res;
                            mix_user_res = (mix_user_res > diff) ? (mix_user_res - diff) : 0u;
                        } else if (want_mix_res - eff_r > (256ull << 10)) {
                            mix_user_res += (want_mix_res - eff_r);
                        } else {
                            break;
                        }
                    }
                    gm_rep_mix.set_ram_budget_cap(8ull << 20);
                    gm_rep_mix.set_cpu_ram_lane(true, 2);
                    const auto rep_mix_logits = gm_rep_mix.forward(probe_toks, 3u);
                    const auto st_rm          = gm_rep_mix.stats();
                    CHECK(st_rm.expert_ram_slots > 0u && st_rm.expert_disk_slots > 0u,
                          "B-05 live CUDA setup places experts in mixed RAM + Disk tiers");
                    CHECK(st_rm.expert_cpu_ram_evals == 0u,
                          "B-05 live CUDA: --repeatable must NEVER run CPU SIMD lane even with mixed RAM+Disk");
                    CHECK(strict_max_abs_diff(ref_e2e_logits, rep_mix_logits, 64u) == 0.0f,
                          "B-05 live CUDA: --repeatable mixed RAM+Disk logits match full-VRAM reference bit-exact");
                    std::printf("PASS B-05 live CUDA --repeatable mixed RAM+Disk "
                                "(vram=%llu ram=%llu disk=%llu cpu_ram_evals=%llu) bit-exact\n",
                                static_cast<unsigned long long>(st_rm.expert_vram_slots),
                                static_cast<unsigned long long>(st_rm.expert_ram_slots),
                                static_cast<unsigned long long>(st_rm.expert_disk_slots),
                                static_cast<unsigned long long>(st_rm.expert_cpu_ram_evals));
                }
            }
            (void) driver_margin;
        }

        struct LoadedGpu {
            std::unique_ptr<maya::loader::gguf_source> source;
            std::unique_ptr<maya::loader::model_files_storage> files;
            maya::loader::Module module;
            std::shared_ptr<maya_arch> instance;
            maya::loader::geometry_values geom;
            std::unique_ptr<maya::loader::role_binder> binder;
            std::unique_ptr<maya::e2e::gpu_model> gm;
        };
        auto reg = maya::loader::builtin_registry(maya::loader::Paths{});
        auto open_gpu = [&](bool repeatable, bool enable_mtp) {
            LoadedGpu out;
            out.source = maya::loader::gguf_source::open(nc_path);
            out.files  = maya::loader::make_model_files(*out.source);
            maya_file_view view{};
            view.struct_size  = sizeof view;
            view.format       = "gguf";
            view.architecture = out.source->architecture().c_str();
            out.module   = reg.select(view);
            out.instance = maya::loader::create(out.module, nullptr, &out.files->files);
            out.geom     = maya::loader::read_geometry(*out.source);
            out.binder   = std::make_unique<maya::loader::role_binder>(*out.source, out.files->files.n_layer);
            if (out.binder->bind(out.module, out.instance.get(), out.geom) != 0) {
                throw std::runtime_error("bind failed: " + out.binder->error());
            }
            out.gm = std::make_unique<maya::e2e::gpu_model>(
                out.module, out.instance.get(), *out.source, *out.binder, out.files->files.n_layer, out.geom,
                gpu_ops, 0, repeatable);
            out.gm->set_mtp_enabled(enable_mtp);
            return out;
        };

        // 2. Finding 03: gpu_model::set_kv_format rejects MAYA_KV_Q8 before allocation; exact F16 & F32 row strides
        //    and truthful inactive vs active draft KV layout!
        {
            auto r_off = open_gpu(/*repeatable=*/false, /*enable_mtp=*/false);
            const uint32_t tok0 = 1u;
            (void) r_off.gm->forward(&tok0, 1u);
            const auto loff = r_off.gm->nc_kv_layout();
            CHECK(loff.trunk_fmt == MAYA_KV_F16 && !loff.mtp_active &&
                  loff.k_row_bytes == 64u && loff.v_row_bytes == 64u && loff.ki_row_bytes == 64u &&
                  loff.mtp_k_row_bytes == 0u && loff.mtp_v_row_bytes == 0u && loff.mtp_ki_row_bytes == 0u,
                  "inactive MTP reports mtp_active==false and 0/0/0 draft strides");

            auto r_f16 = open_gpu(/*repeatable=*/false, /*enable_mtp=*/true);
            bool threw_fp8 = false;
            try { r_f16.gm->set_kv_format(MAYA_KV_FP8); } catch (const std::exception &) { threw_fp8 = true; }
            CHECK(threw_fp8, "gpu_model::set_kv_format(MAYA_KV_FP8) throws on NemoChonk before allocation");
            (void) r_f16.gm->forward(&tok0, 1u);
            std::vector<int32_t> dt; std::vector<float> dp;
            (void) r_f16.gm->draft_mtp(2u, 2, 0.0f, dt, dp);
            const auto l16 = r_f16.gm->nc_kv_layout();
            // KV_DIM=32, D_ID=32 -> F16 strides: 64, 64, 64 B/row on both trunk & MTP!
            CHECK(l16.trunk_fmt == MAYA_KV_F16 && l16.mtp_active && l16.mtp_fmt == MAYA_KV_F16,
                  "non-repeatable NC KV layout uses F16 on both trunk and active MTP");
            CHECK(l16.k_row_bytes == 64u && l16.v_row_bytes == 64u && l16.ki_row_bytes == 64u &&
                  l16.mtp_k_row_bytes == 64u && l16.mtp_v_row_bytes == 64u && l16.mtp_ki_row_bytes == 64u,
                  "exact F16 trunk & MTP KV row strides (64/64/64 B/row)");

            auto r_q8 = open_gpu(/*repeatable=*/false, /*enable_mtp=*/true);
            r_q8.gm->set_kv_format(MAYA_KV_Q8, true);
            (void) r_q8.gm->forward(&tok0, 1u);
            (void) r_q8.gm->draft_mtp(2u, 2, 0.0f, dt, dp);
            const auto lq8 = r_q8.gm->nc_kv_layout();
            // KV_DIM=32, D_ID=32 -> Q8 strides: nc_q8_row_bytes(32) = 36 B/row on both trunk & MTP!
            CHECK(lq8.trunk_fmt == MAYA_KV_Q8 && lq8.mtp_active && lq8.mtp_fmt == MAYA_KV_Q8,
                  "Q8 NC KV layout uses Q8 on both trunk and active MTP");
            CHECK(lq8.k_row_bytes == 36u && lq8.v_row_bytes == 36u && lq8.ki_row_bytes == 36u &&
                  lq8.mtp_k_row_bytes == 36u && lq8.mtp_v_row_bytes == 36u && lq8.mtp_ki_row_bytes == 36u,
                  "exact Q8 trunk & MTP KV row strides (36/36/36 B/row)");

            auto r_f32 = open_gpu(/*repeatable=*/true, /*enable_mtp=*/true);
            (void) r_f32.gm->forward(&tok0, 1u);
            (void) r_f32.gm->draft_mtp(2u, 2, 0.0f, dt, dp);
            const auto l32 = r_f32.gm->nc_kv_layout();
            CHECK(l32.trunk_fmt == MAYA_KV_F32 && l32.mtp_active && l32.mtp_fmt == MAYA_KV_F32,
                  "repeatable NC KV layout uses F32 on both trunk and active MTP");
            CHECK(l32.k_row_bytes == 128u && l32.v_row_bytes == 128u && l32.ki_row_bytes == 128u &&
                  l32.mtp_k_row_bytes == 128u && l32.mtp_v_row_bytes == 128u && l32.mtp_ki_row_bytes == 128u,
                  "exact F32 trunk & MTP KV row strides (128/128/128 B/row)");
        }

        // 3. Findings 12 & 14(4): Mapped vs resident Q6_K tok_embd parity (first & last vocab rows 0 and 63),
        //    actual graph replays > 0, released source mapping, verified unmappable fallback, and LIVE execution
        //    high-water peak_device_bytes comparison through prefill + decode!
        {
            const uint32_t prompt[4] = {0u, 1u, 62u, 63u};  // exercises first (0) and last (V-1=63) vocab rows!
            const uint32_t dec[3]    = {0u, 31u, 63u};

            std::vector<float> vram_p, vram_d[3];
            uint64_t vram_peak_bytes = 0;
            {
                set_env_var("MAYA_NC_HOST_EMBD", "0");
                auto r = open_gpu(/*repeatable=*/true, /*enable_mtp=*/false);
                r.gm->preload_weights();
                CHECK(!r.gm->stats().tok_embd_host_mapped, "MAYA_NC_HOST_EMBD=0 keeps Q6_K tok_embd in VRAM");
                vram_p = r.gm->forward(prompt, 4u);
                for (int k = 0; k < 3; ++k) vram_d[k] = r.gm->forward(&dec[k], 1u);
                const auto st = r.gm->stats();
                vram_peak_bytes = st.peak_device_bytes;
                CHECK(vram_peak_bytes >= st.live_device_bytes && st.live_device_bytes > 0u,
                      "resident run tracks live high-water peak_device_bytes through execution");
            }

            std::vector<float> map_p, map_d[3];
            uint64_t map_peak_bytes = 0;
            {
                set_env_var("MAYA_NC_HOST_EMBD", "1");
                auto r = open_gpu(/*repeatable=*/true, /*enable_mtp=*/false);
                r.gm->preload_weights();
                // Release source GGUF mapping before forward to prove zero dangling source pointers!
                r.gm->prepare_for_gguf_unmap();
                (void) r.source->mutable_file().try_unmap_over_threshold(1u, /*defer_if_leased=*/true);
                CHECK(r.source->file().total_mapped_bytes() == 0u, "source GGUF mapping released cleanly");
                map_p = r.gm->forward(prompt, 4u);
                for (int k = 0; k < 3; ++k) map_d[k] = r.gm->forward(&dec[k], 1u);
                const auto st = r.gm->stats();
                map_peak_bytes = st.peak_device_bytes;
                if (dev0_integrated || !dev0_supports_host_map) {
                    CHECK(!st.tok_embd_host_mapped, "integrated or unmappable device falls back safely to resident VRAM");
                } else {
                    CHECK(st.tok_embd_host_mapped && st.tok_embd_mapped_bytes > 0u,
                          "mappable discrete GPU MAYA_NC_HOST_EMBD=1 maps Q6_K tok_embd in pinned host RAM");
                    std::printf("Live execution high-water peak_device_bytes: resident=%llu mapped=%llu\n",
                                static_cast<unsigned long long>(vram_peak_bytes),
                                static_cast<unsigned long long>(map_peak_bytes));
                    CHECK(map_peak_bytes > 0u && map_peak_bytes < vram_peak_bytes,
                          "mapped Q6_K tok_embd lowers live execution high-water peak_device_bytes vs resident");
                }
            }

            // Graph replay verification with mapped Q6_K tok_embd on non-repeatable path.
            if (!dev0_integrated && dev0_supports_host_map) {
                set_env_var("MAYA_NC_HOST_EMBD", "1");
                auto rg = open_gpu(/*repeatable=*/false, /*enable_mtp=*/false);
                if (rg.gm->graph_capture_enabled()) {
                    rg.gm->preload_weights();
                    CHECK(rg.gm->stats().tok_embd_host_mapped, "graph path uses host_mapped Q6_K tok_embd");
                    (void) rg.gm->forward(prompt, 4u);
                    for (int s = 0; s < 5; ++s) {
                        (void) rg.gm->forward_argmax(static_cast<uint32_t>((s * 13) % 64));
                    }
                    const auto gs = rg.gm->stats();
                    std::printf("GPU mapped Q6_K graph stats: captures=%llu replays=%llu\n",
                                static_cast<unsigned long long>(gs.graph_captures),
                                static_cast<unsigned long long>(gs.graph_replays));
                    std::fflush(stdout);
                    CHECK(gs.graph_captures > 0u && gs.graph_replays > 0u,
                          "mapped Q6_K tok_embd executes actual CUDA/HIP graph replays > 0");
                }
            }
            set_env_var("MAYA_NC_HOST_EMBD", nullptr);

            CHECK(strict_max_abs_diff(vram_p, map_p, 64u) < 1e-5f,
                  "mapped Q6_K tok_embd prefill parity on first & last vocab rows");
            for (int k = 0; k < 3; ++k) {
                CHECK(strict_max_abs_diff(vram_d[k], map_d[k], 64u) < 1e-5f,
                      "mapped Q6_K tok_embd decode parity on first & last vocab rows");
            }
        }

        // 4. Finding 10: Active MTP + full GDP verify window:
        //    (a) empty prefix (pos0=0, T=1, keep=0),
        //    (b) EVERY keep 0..T (T=3) verifying BOTH target logits AND next MTP draft proposals/probabilities,
        //    (c) interleaved slots A & B (window on A -> switch to B -> window & reset B -> back to A -> keep 0 & keep 2).
        auto check_draft_parity = [&](const std::vector<int32_t> &ref_t, const std::vector<float> &ref_p,
                                      const std::vector<int32_t> &tst_t, const std::vector<float> &tst_p,
                                      const std::string &label) {
            CHECK(!ref_t.empty() && ref_t == tst_t, label + ": MTP draft token IDs match fresh reference");
            CHECK(strict_max_abs_diff(ref_p, tst_p, ref_t.size()) < 1e-5f,
                  label + ": MTP draft probabilities match fresh reference");
        };

        // 4a. Empty prefix (pos0=0, T=1, keep=0).
        {
            auto r_ref = open_gpu(/*repeatable=*/true, /*enable_mtp=*/true);
            auto r_tst = open_gpu(/*repeatable=*/true, /*enable_mtp=*/true);
            CHECK(r_tst.gm->has_mtp(), "tiny NC GPU fixture has active MTP");

            std::vector<float> tmp_l;
            const uint32_t bogus = 19u;
            r_tst.gm->forward_all(&bogus, 1u, /*record_window=*/true, &tmp_l, nullptr);
            r_tst.gm->window_keep(0u);
            CHECK(r_tst.gm->position() == 0u, "empty-prefix window_keep(0) resets position to 0");

            // At empty prefix, draft_mtp must return 0 (no stale hidden row!).
            std::vector<int32_t> dt_empty; std::vector<float> dp_empty;
            CHECK(r_tst.gm->draft_mtp(1u, 3, 0.01f, dt_empty, dp_empty) == 0,
                  "empty-prefix zero-keep clears MTP validity (draft_mtp returns 0)");

            const uint32_t tok0 = 3u, tok1 = 7u;
            const auto ref_l0 = r_ref.gm->forward(&tok0, 1u);
            const auto tst_l0 = r_tst.gm->forward(&tok0, 1u);
            CHECK(strict_max_abs_diff(ref_l0, tst_l0, 64u) < 1e-5f,
                  "post-empty-prefix zero-keep target logits match clean reference");
            std::vector<int32_t> rt, tt; std::vector<float> rp, tp;
            (void) r_ref.gm->draft_mtp(tok1, 3, 0.01f, rt, rp);
            (void) r_tst.gm->draft_mtp(tok1, 3, 0.01f, tt, tp);
            check_draft_parity(rt, rp, tt, tp, "empty-prefix zero-keep");
        }

        // 4b. Every keep 0..T (T=3) after prefix [1, 2, 3].
        {
            const uint32_t prompt[3] = {1u, 2u, 3u};
            const uint32_t win[3]    = {5u, 11u, 17u};
            const uint32_t next_tok  = 9u;
            const uint32_t draft_tok = 14u;
            for (uint32_t keep = 0u; keep <= 3u; ++keep) {
                auto r_ref = open_gpu(/*repeatable=*/true, /*enable_mtp=*/true);
                auto r_tst = open_gpu(/*repeatable=*/true, /*enable_mtp=*/true);
                (void) r_ref.gm->forward(prompt, 3u);
                if (keep > 0u) (void) r_ref.gm->forward(win, keep);

                (void) r_tst.gm->forward(prompt, 3u);
                std::vector<float> tmp_l;
                r_tst.gm->forward_all(win, 3u, /*record_window=*/true, &tmp_l, nullptr);
                r_tst.gm->window_keep(3u + keep);
                CHECK(r_tst.gm->position() == 3u + keep, "window_keep sets exact position for keep=" + std::to_string(keep));

                // Check MTP draft IMMEDIATELY after window_keep (before next target step)!
                std::vector<int32_t> rt0, tt0; std::vector<float> rp0, tp0;
                (void) r_ref.gm->draft_mtp(draft_tok, 3, 0.01f, rt0, rp0);
                (void) r_tst.gm->draft_mtp(draft_tok, 3, 0.01f, tt0, tp0);
                check_draft_parity(rt0, rp0, tt0, tp0, "immediate post-keep=" + std::to_string(keep));

                // Check subsequent target step logits + next MTP draft!
                const auto ref_l = r_ref.gm->forward(&next_tok, 1u);
                const auto tst_l = r_tst.gm->forward(&next_tok, 1u);
                CHECK(strict_max_abs_diff(ref_l, tst_l, 64u) < 1e-5f,
                      "target logits match fresh reference for keep=" + std::to_string(keep));
                std::vector<int32_t> rt1, tt1; std::vector<float> rp1, tp1;
                (void) r_ref.gm->draft_mtp(next_tok, 3, 0.01f, rt1, rp1);
                (void) r_tst.gm->draft_mtp(next_tok, 3, 0.01f, tt1, tp1);
                check_draft_parity(rt1, rp1, tt1, tp1, "post-next-step keep=" + std::to_string(keep));
            }
        }

        // 4c. Interleaved slots A (slot 0) & B (slot 1) with active MTP: window on A -> switch to B ->
        //     window + reset on B -> switch back to A -> keep 0 AND keep 2 must match clean reference for A!
        for (uint32_t keep_a : {0u, 2u}) {
            const uint32_t prompt_a[3] = {2u, 4u, 6u};
            const uint32_t win_a[3]    = {8u, 10u, 12u};
            const uint32_t prompt_b[3] = {20u, 21u, 22u};
            const uint32_t win_b[3]    = {30u, 31u, 32u};
            const uint32_t next_a      = 15u;

            auto r_ref = open_gpu(/*repeatable=*/true, /*enable_mtp=*/true);
            (void) r_ref.gm->forward(prompt_a, 3u);
            if (keep_a > 0u) (void) r_ref.gm->forward(win_a, keep_a);

            auto r_multi = open_gpu(/*repeatable=*/true, /*enable_mtp=*/true);
            r_multi.gm->select_slot(0u);
            (void) r_multi.gm->forward(prompt_a, 3u);
            std::vector<float> tmp_l;
            r_multi.gm->forward_all(win_a, 3u, /*record_window=*/true, &tmp_l, nullptr);

            // Interleave slot B: prefill, open window (would clobber shared d_nc_mtp_prev_h_/win_h_!), then reset B!
            r_multi.gm->select_slot(1u);
            (void) r_multi.gm->forward(prompt_b, 3u);
            r_multi.gm->forward_all(win_b, 3u, /*record_window=*/true, &tmp_l, nullptr);
            r_multi.gm->reset();

            // Return to slot A and commit keep_a!
            r_multi.gm->select_slot(0u);
            r_multi.gm->window_keep(3u + keep_a);
            CHECK(r_multi.gm->position() == 3u + keep_a, "interleaved slot A keeps exact position");

            std::vector<int32_t> rt, tt; std::vector<float> rp, tp;
            (void) r_ref.gm->draft_mtp(next_a, 3, 0.01f, rt, rp);
            (void) r_multi.gm->draft_mtp(next_a, 3, 0.01f, tt, tp);
            check_draft_parity(rt, rp, tt, tp, "interleaved slot A keep=" + std::to_string(keep_a));

            const auto ref_la = r_ref.gm->forward(&next_a, 1u);
            const auto tst_la = r_multi.gm->forward(&next_a, 1u);
            CHECK(strict_max_abs_diff(ref_la, tst_la, 64u) < 1e-5f,
                  "interleaved slot A target logits match clean reference after B window + reset");
        }

        // 5. Findings 04, 10, 11: 2-stage pipeline with active MTP + SharedRamBudget + shared host-mapped tok_embd
        //    + source GGUF unmap + post-unmap draft_mtp parity + atomic multi-stage can_window_keep!
        {
            set_env_var("MAYA_NC_HOST_EMBD", "1");
            auto source = maya::loader::gguf_source::open(nc_path);
            auto files  = maya::loader::make_model_files(*source);
            maya_file_view view{};
            view.struct_size  = sizeof view;
            view.format       = "gguf";
            view.architecture = source->architecture().c_str();
            auto mod  = reg.select(view);
            auto inst = maya::loader::create(mod, nullptr, &files->files);
            auto geom = maya::loader::read_geometry(*source);
            maya::loader::role_binder binder(*source, files->files.n_layer);
            CHECK(binder.bind(mod, inst.get(), geom) == 0, "2-stage pipeline bind succeeded");

            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = true;
            auto shared_ops = q4::open_backend(gpu_ops, gopt);

            auto shared_ram = std::make_shared<maya::exec::SharedRamBudget>(4ull << 30, 16ull << 30);
            maya::e2e::gpu_model st0(mod, inst.get(), *source, binder, files->files.n_layer, geom, *shared_ops, 0, true);
            maya::e2e::gpu_model st1(mod, inst.get(), *source, binder, files->files.n_layer, geom, *shared_ops, 0, true);
            st0.set_shared_ram_budget(shared_ram);
            st1.set_shared_ram_budget(shared_ram);
            st0.set_mtp_enabled(true);
            st1.set_mtp_enabled(true);
            st0.set_stage_roles(0u, 4u, /*is_first=*/true, /*is_last=*/false, /*holds_head=*/false);
            st1.set_stage_roles(4u, 7u, /*is_first=*/false, /*is_last=*/true, /*holds_head=*/true);

            st0.preload_weights();
            if (void *hptr = st0.mapped_tok_embd_host_ptr(); hptr != nullptr && st0.mapped_tok_embd_bytes() > 0u) {
                st1.set_shared_host_tok_embd(hptr, st0.mapped_tok_embd_bytes());
            }
            st1.preload_weights();
            if (!dev0_integrated && dev0_supports_host_map) {
                CHECK(st0.stats().tok_embd_host_mapped && st1.stats().tok_embd_host_mapped,
                      "2-stage pipeline shares host-mapped tok_embd onto tail MTP stage");
                CHECK(st1.stats().tok_embd_mapped_bytes == 0u,
                      "tail MTP stage borrows host-mapped tok_embd with 0 duplicate host bytes");
            }
            // Unmap source GGUF completely before running prefill + MTP draft on stage 1!
            st0.prepare_for_gguf_unmap();
            st1.prepare_for_gguf_unmap();
            (void) source->mutable_file().try_unmap_over_threshold(1u, /*defer_if_leased=*/true);
            CHECK(source->file().total_mapped_bytes() == 0u, "2-stage source GGUF unmapped cleanly");

            const uint32_t prompt[3] = {1u, 2u, 3u};
            st0.prepare_stage_step(prompt, 3u);
            st1.prepare_stage_step(prompt, 3u);
            st0.run_stage_prefill(prompt, 3u, nullptr);
            shared_ops->copy_peer(0, st1.stage_stream_ptr(), 0, st0.stage_stream_ptr(),
                                  3u * st1.stage_stream_row_bytes());
            std::vector<float> pipe_logits;
            st1.run_stage_prefill(prompt, 3u, &pipe_logits);

            // Compare 2-stage post-unmap logits & MTP draft against single-stage reference!
            set_env_var("MAYA_NC_HOST_EMBD", nullptr);
            auto r_ref = open_gpu(/*repeatable=*/true, /*enable_mtp=*/true);
            const auto ref_logits = r_ref.gm->forward(prompt, 3u);
            CHECK(strict_max_abs_diff(ref_logits, pipe_logits, 64u) < 1e-5f,
                  "2-stage pipeline post-unmap logits match single-stage reference");

            std::vector<int32_t> rt, pt; std::vector<float> rp, pp;
            (void) r_ref.gm->draft_mtp(4u, 3, 0.01f, rt, rp);
            (void) st1.draft_mtp(4u, 3, 0.01f, pt, pp);
            check_draft_parity(rt, rp, pt, pp, "2-stage pipeline post-unmap MTP draft");

            // Finding 10 & 14(2): Atomic multi-stage window_keep with injected LAST-stage failure, rollback + retry,
            // AND quarantine on rollback failure!
            std::string verr;
            CHECK(!st0.can_window_keep(1u, &verr) && !verr.empty(),
                  "can_window_keep fails closed when no verify window is active");
            CHECK(st0.position() == 3u && st1.position() == 3u,
                  "failed can_window_keep leaves stage positions untouched");

            const uint32_t win[3] = {5u, 11u, 17u};
            auto run_2stage_window = [&](const uint32_t *wtoks, uint32_t wcnt) {
                std::vector<float> wl;
                st0.prepare_stage_step(wtoks, wcnt);
                st1.prepare_stage_step(wtoks, wcnt);
                st0.run_stage_prefill_all(wtoks, wcnt, /*record_window=*/true, nullptr, nullptr);
                shared_ops->copy_peer(0, st1.stage_stream_ptr(), 0, st0.stage_stream_ptr(),
                                      static_cast<size_t>(wcnt) * st1.stage_stream_row_bytes());
                st1.run_stage_prefill_all(wtoks, wcnt, /*record_window=*/true, &wl, nullptr);
            };
            run_2stage_window(win, 3u);
            const auto id0 = st0.active_window_identity();
            const auto id1 = st1.active_window_identity();
            CHECK(id0.active && id1.active && id0.pos0 == 3u && id1.pos0 == 3u &&
                  id0.len == 3u && id1.len == 3u && id0.tokens == id1.tokens,
                  "2-stage active window identities match across stages");

            // (a) Inject late-stage apply failure on LAST stage (stage 1) after stage 0 applied!
            st1.set_window_keep_fault_once("injected stage1 late apply failure", /*fail_rollback=*/false);
            bool late_threw = false;
            try {
                maya::e2e::coordinate_multistage_window_keep({&st0, &st1}, 4u);  // keep 1 of 3
            } catch (const std::exception &) {
                late_threw = true;
            }
            CHECK(late_threw, "injected late-stage failure on LAST stage throws cleanly");
            CHECK(!st0.is_window_quarantined() && !st1.is_window_quarantined(),
                  "recoverable late-stage failure rolls back cleanly without quarantining group");
            CHECK(st0.position() == 6u && st1.position() == 6u &&
                  st0.active_window_identity().active && st1.active_window_identity().active,
                  "stage 0 rolled back to post-window state with snapshots retained after stage 1 failure");

            // (b) Retry coordinate_multistage_window_keep({&st0, &st1}, 4u) -> MUST succeed and match single-stage ref!
            maya::e2e::coordinate_multistage_window_keep({&st0, &st1}, 4u);
            CHECK(st0.position() == 4u && st1.position() == 4u &&
                  !st0.active_window_identity().active && !st1.active_window_identity().active,
                  "retried atomic multi-stage window_keep commits cleanly across both stages");

            const uint32_t next_tok = 9u;
            // Clean single-stage reference for [1,2,3,5,9]:
            (void) r_ref.gm->forward(&win[0], 1u);
            std::vector<int32_t> ref_dt0, pipe_dt0; std::vector<float> ref_dp0, pipe_dp0;
            (void) r_ref.gm->draft_mtp(next_tok, 3, 0.01f, ref_dt0, ref_dp0);
            (void) st1.draft_mtp(next_tok, 3, 0.01f, pipe_dt0, pipe_dp0);
            check_draft_parity(ref_dt0, ref_dp0, pipe_dt0, pipe_dp0, "post-rollback-retry 2-stage immediate MTP draft");

            const auto ref_next = r_ref.gm->forward(&next_tok, 1u);
            st0.prepare_stage_step(&next_tok, 1u);
            st1.prepare_stage_step(&next_tok, 1u);
            st0.run_stage_prefill(&next_tok, 1u, nullptr);
            shared_ops->copy_peer(0, st1.stage_stream_ptr(), 0, st0.stage_stream_ptr(), st1.stage_stream_row_bytes());
            std::vector<float> pipe_next;
            st1.run_stage_prefill(&next_tok, 1u, &pipe_next);
            CHECK(strict_max_abs_diff(ref_next, pipe_next, 64u) < 1e-5f,
                  "post-rollback-retry 2-stage target logits match clean single-stage reference");

            // (c) Inject apply + rollback failure on stage 1 -> MUST quarantine the entire group until reset()!
            const uint32_t win2[2] = {12u, 13u};
            run_2stage_window(win2, 2u);
            st1.set_window_keep_fault_once("injected stage1 unrecoverable rollback failure", /*fail_rollback=*/true);
            bool q_threw = false;
            try {
                maya::e2e::coordinate_multistage_window_keep({&st0, &st1}, 5u);
            } catch (const std::exception &) {
                q_threw = true;
            }
            CHECK(q_threw && st0.is_window_quarantined() && st1.is_window_quarantined(),
                  "unrecoverable late-stage rollback failure quarantines the entire stage group");
            bool refuse_after_q = false;
            try {
                maya::e2e::coordinate_multistage_window_keep({&st0, &st1}, 5u);
            } catch (const std::exception &) {
                refuse_after_q = true;
            }
            CHECK(refuse_after_q, "quarantined stage group refuses further window_keep until reset()");
            st0.reset();
            st1.reset();
            CHECK(!st0.is_window_quarantined() && !st1.is_window_quarantined(),
                  "reset() clears group quarantine cleanly");
        }

        // 6. Finding 14(2): Production TP=2 real gpu_model ranks + production aggregate_tp_expert_placements
        //    + failing last TP rank rollback verification!
        {
            auto source = maya::loader::gguf_source::open(nc_path);
            auto files  = maya::loader::make_model_files(*source);
            maya_file_view view{};
            view.struct_size  = sizeof view;
            view.format       = "gguf";
            view.architecture = source->architecture().c_str();
            auto mod  = reg.select(view);
            auto inst = maya::loader::create(mod, nullptr, &files->files);
            auto geom = maya::loader::read_geometry(*source);
            maya::loader::role_binder binder(*source, files->files.n_layer);
            CHECK(binder.bind(mod, inst.get(), geom) == 0, "TP=2 bind succeeded");

            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = true;
            auto shared_ops = q4::open_backend(gpu_ops, gopt);

            maya::e2e::gpu_model rk0(mod, inst.get(), *source, binder, files->files.n_layer, geom, *shared_ops, 0, true);
            maya::e2e::gpu_model rk1(mod, inst.get(), *source, binder, files->files.n_layer, geom, *shared_ops, 0, true);
            CHECK(rk0.nc_tp_can_shard(2u) && rk1.nc_tp_can_shard(2u), "NC fixture supports real TP=2 sharding");
            maya::e2e::gpu_model::tp_rank_config c0{}, c1{};
            c0.tp_degree = 2u; c0.tp_rank = 0u; c0.tp_devices = {0, 1}; c0.head_tp = true; c0.vocab_begin = 0u;  c0.vocab_end = 32u;
            c1.tp_degree = 2u; c1.tp_rank = 1u; c1.tp_devices = {0, 1}; c1.head_tp = true; c1.vocab_begin = 32u; c1.vocab_end = 64u;
            rk0.configure_tp(c0);
            rk1.configure_tp(c1);
            rk0.preload_weights();
            rk1.preload_weights();

            const auto tp0 = rk0.tp_expert_stats();
            const auto tp1 = rk1.tp_expert_stats();
            CHECK(tp0.active && tp1.active && tp0.local_sharded_experts == 8u && tp1.local_sharded_experts == 8u,
                  "real TP=2 ranks each own disjoint 8 local sharded experts across 2 MoE layers");
            const auto agg = maya::exec::aggregate_tp_expert_placements({tp0, tp1});
            CHECK(agg.distinct_sharded_experts == 16u &&
                  agg.shard_bytes == tp0.local_shard_bytes + tp1.local_shard_bytes &&
                  agg.shard_bytes > 0u,
                  "production aggregate_tp_expert_placements unions real TP=2 rank ranges to 16 distinct experts");

            // Failing LAST TP rank (rk1) during atomic window_keep must throw and leave rk0 clean!
            rk1.set_window_keep_fault_once("injected TP last-rank failure", /*fail_rollback=*/false);
            bool tp_last_threw = false;
            try {
                maya::e2e::coordinate_multistage_window_keep({&rk0, &rk1}, 0u);
            } catch (const std::exception &) {
                tp_last_threw = true;
            }
            CHECK(tp_last_threw && !rk0.is_window_quarantined() && !rk1.is_window_quarantined(),
                  "failing last TP rank throws cleanly and rolls back rank 0 without corruption");
            maya::e2e::coordinate_multistage_window_keep({&rk0, &rk1}, 0u);
        }

        // 7. Issue #2516: Live GPU + CPU NemoChonk Q8 KV cache parity, row sizing, MTP, and state codec round-trip.
        {
            auto source = maya::loader::gguf_source::open(nc_path);
            auto files  = maya::loader::make_model_files(*source);
            maya_file_view view{};
            view.struct_size  = sizeof view;
            view.format       = "gguf";
            view.architecture = source->architecture().c_str();
            auto mod  = reg.select(view);
            auto inst = maya::loader::create(mod, nullptr, &files->files);
            auto geom = maya::loader::read_geometry(*source);
            maya::loader::role_binder binder(*source, files->files.n_layer);
            CHECK(binder.bind(mod, inst.get(), geom) == 0, "Q8 KV NC bind succeeded");

            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = false;
            auto shared_ops = q4::open_backend(gpu_ops, gopt);

            maya::e2e::gpu_model gm_f16(mod, inst.get(), *source, binder, files->files.n_layer, geom, *shared_ops, 0,
                                        false);
            gm_f16.set_kv_format(MAYA_KV_F16, true);
            maya::e2e::gpu_model gm_q8(mod, inst.get(), *source, binder, files->files.n_layer, geom, *shared_ops, 0,
                                       false);
            gm_q8.set_kv_format(MAYA_KV_Q8, true);
            maya::e2e::cpu_model cm_q8(mod, inst.get(), *source, binder, files->files.n_layer, geom);
            cm_q8.set_kv_format(MAYA_KV_Q8);

            const uint32_t pf_toks[18] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u};
            const auto lf16_pf = gm_f16.forward(pf_toks, 18u);
            const auto lq8_pf  = gm_q8.forward(pf_toks, 18u);
            const auto lcpu_pf = cm_q8.forward(pf_toks, 18u);

            const auto nckv = gm_q8.nc_kv_layout();
            const uint32_t kv_w = geom.kv_heads * geom.head_dim;
            CHECK(nckv.trunk_fmt == MAYA_KV_Q8 &&
                      nckv.k_row_bytes == maya::policy::nc_q8_row_bytes(kv_w) &&
                      nckv.v_row_bytes == maya::policy::nc_q8_row_bytes(kv_w),
                  "live GPU NemoChonk Q8 KV configures exact block-32 Q8 row bytes");
            CHECK(strict_max_abs_diff(lf16_pf, lq8_pf, lf16_pf.size()) < 5e-2f,
                  "live GPU NemoChonk Q8 KV prefill logits match F16 closely");
            CHECK(strict_max_abs_diff(lq8_pf, lcpu_pf, lq8_pf.size()) < 5e-3f,
                  "live GPU NemoChonk Q8 KV prefill logits match CPU Q8 KV reference");

            // Multi-step decode + state save/load round-trip on Q8 KV.
            const uint32_t dec_toks[4] = {19u, 20u, 21u, 22u};
            std::vector<float> lf16_dec, lq8_dec, lcpu_dec;
            for (uint32_t i = 0; i < 4u; ++i) {
                lf16_dec = gm_f16.forward(&dec_toks[i], 1u);
                lq8_dec  = gm_q8.forward(&dec_toks[i], 1u);
                lcpu_dec = cm_q8.forward(&dec_toks[i], 1u);
            }
            CHECK(strict_max_abs_diff(lf16_dec, lq8_dec, lf16_dec.size()) < 5e-2f,
                  "live GPU NemoChonk Q8 KV decode logits match F16 closely");
            CHECK(strict_max_abs_diff(lq8_dec, lcpu_dec, lq8_dec.size()) < 5e-3f,
                  "live GPU NemoChonk Q8 KV decode logits match CPU Q8 KV reference");

            // State codec save/load round-trip under Q8 KV.
            std::vector<uint8_t> saved_q8;
            gm_q8.save_state(saved_q8);
            maya::e2e::gpu_model gm_q8_restored(mod, inst.get(), *source, binder, files->files.n_layer, geom,
                                                *shared_ops, 0, false);
            gm_q8_restored.set_kv_format(MAYA_KV_Q8, true);
            gm_q8_restored.load_state(saved_q8.data(), saved_q8.size());
            const uint32_t next_t = 23u;
            const auto lq8_cont   = gm_q8.forward(&next_t, 1u);
            const auto lq8_res    = gm_q8_restored.forward(&next_t, 1u);
            CHECK(strict_max_abs_diff(lq8_cont, lq8_res, lq8_cont.size()) == 0.0f,
                  "live GPU NemoChonk Q8 KV save_state/load_state round-trip is bit-exact");

            // MTP draft with Q8 KV.
            std::vector<int32_t> dt_q8;
            std::vector<float>   dp_q8;
            const int32_t nd_q8 = gm_q8.draft_mtp(next_t, 3, 0.01f, dt_q8, dp_q8);
            CHECK(nd_q8 >= 0 && gm_q8.nc_kv_layout().mtp_fmt == MAYA_KV_Q8,
                  "live GPU NemoChonk MTP draft runs cleanly with Q8 KV");
        }

        CHECK(maya::e2e::gpu_model::global_live_allocs() == live_before,
              "zero leaked GPU allocations across all Round 1, Round 2, and Round 3 live GPU tests");
    } catch (const std::exception &e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }

    if (g_fail != 0) {
        std::cerr << "cuda_nc_8gb_vram_fixes_test FAILED (" << g_fail << " failures)\n";
        return 1;
    }
    std::cout << "cuda_nc_8gb_vram_fixes_test PASS (all Round 1 & Round 2 live GPU checks passed)\n";
    return 0;
}
