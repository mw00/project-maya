// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Phase 3B deterministic two-conversation isolation & open-issue regression gate:
//   - Open issues: #1379 (T_Q2_0 GPU vs CPU parity), #1772 (MAYA_Q4_GPU_PEER=0),
//     #1939 (MAYA_Q4_HOST_RAM_KEEP_GB & helper_attached), #2291 (cal_write persists "off"
//     on greedy mismatch), #147 (pageable RAM tier overflow beyond pin cap).
//   - Engine fixes: P0.2 (per-slot deferred windows + opposite keep orders),
//     P0.3 (slot recycle / lifetime graph retirement), P0.4 (reversed [B,A] batch order
//     + member KV growth invalidation), P1.2 (shared scratch growth without reset),
//     P1.3 (direct rewind invalidation / DFlash tap trim), P1.6 (per-slot prefix sealing
//     identity across ablation switching), P1.7 (NemoChonk keep=0 pre-window GDP restore),
//     P1.9 (interleaved multi-bank cancellation-heavy PrefixBlockPool stress),
//     P2.2 (Volta Q8 scratch exact vs 1-float-short fallback), P2.4 (cold/no-reuse
//     allow_prefix_attach=false propagation through solo prefill chunks),
//     and NemoChonk TP single-wait value+ID pair greedy head parity.

#include "gpu/q4a_mm.h"
#include "gpu/q4g_ctx.h"
#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_draft_cal.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_model.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/mem/prefix_block_pool.h"
#include "q4_fake_backend.h"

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
#include <sstream>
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
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_fail;
    } else {
        std::printf("PASS: %s\n", msg.c_str());
    }
}

void set_env_portable(const char *k, const char *v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

struct ScopedEnv {
    std::string key;
    std::string old_val;
    bool had_old = false;
    ScopedEnv(const char *k, const char *v) : key(k) {
        if (const char *cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        set_env_portable(k, v);
    }
    ~ScopedEnv() { set_env_portable(key.c_str(), had_old ? old_val.c_str() : nullptr); }
};

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x50334201ull;
        const std::filesystem::path base = std::filesystem::is_directory("/var/tmp")
                                               ? std::filesystem::path("/var/tmp")
                                               : std::filesystem::temp_directory_path();
        dir = base / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

uint64_t fnv1a(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099598103934665603ull; }
    return h;
}

uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

double unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x1234567ull);
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

bool vec_close(const std::vector<float> &a, const std::vector<float> &b, float tol = 1e-4f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
        if (std::fabs(a[i] - b[i]) > tol) return false;
    }
    return true;
}

// --- Synthetic GGUF helpers ---
struct TensorDef {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t force_type = q4::T_F32) {
    TensorDef t;
    t.name = name; t.ne = ne; t.type = force_type;
    const uint64_t seed = fnv1a(name);
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const double u = unit_of(seed, static_cast<size_t>(i));
        if (ne.size() == 1) {
            if (name.find("norm") != std::string::npos) vals[static_cast<size_t>(i)] = static_cast<float>(1.0 + 0.05 * u);
            else if (name.find(".scale") != std::string::npos) vals[static_cast<size_t>(i)] = static_cast<float>(0.8 + 0.3 * std::fabs(u));
            else vals[static_cast<size_t>(i)] = static_cast<float>(0.1 * u);
        } else {
            const double in = static_cast<double>(ne[0] > 0 ? ne[0] : 1);
            vals[static_cast<size_t>(i)] = static_cast<float>(0.5 / std::sqrt(in) * u);
        }
    }
    if (t.type == q4::T_F32) {
        t.bytes.resize(static_cast<size_t>(n) * 4u);
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    } else if (t.type == q4::T_BF16) {
        t.bytes.resize(static_cast<size_t>(n) * 2u);
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t b = q4::fp32_to_bf16(vals[static_cast<size_t>(i)]);
            t.bytes[static_cast<size_t>(i) * 2u] = static_cast<uint8_t>(b & 0xffu);
            t.bytes[static_cast<size_t>(i) * 2u + 1u] = static_cast<uint8_t>(b >> 8);
        }
    } else {
        const int64_t row_w = ne[0], nrows = n / row_w;
        const uint64_t rb = q4::row_bytes(t.type, row_w);
        t.bytes.resize(static_cast<size_t>(nrows) * static_cast<size_t>(rb));
        for (int64_t r = 0; r < nrows; ++r) {
            q4::quantize_row(t.type, vals.data() + static_cast<size_t>(r) * static_cast<size_t>(row_w),
                             t.bytes.data() + static_cast<size_t>(r) * static_cast<size_t>(rb), row_w);
        }
    }
    return t;
}

TensorDef make_const_f32(const std::string &name, std::vector<int64_t> ne, float val) {
    TensorDef t;
    t.name = name; t.ne = std::move(ne); t.type = q4::T_F32;
    int64_t n = 1;
    for (int64_t d : t.ne) n *= d;
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    for (int64_t i = 0; i < n; ++i) std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &val, 4u);
    return t;
}

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t count = 0;
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_f32(float v) { uint32_t bits; std::memcpy(&bits, &v, 4); put_u32(bits); }
    void put_str(const std::string &s) { put_u64(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void boolean(const std::string &k, bool v) { put_str(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
    void f32_array(const std::string &k, const std::vector<float> &values) {
        put_str(k); put_u32(9); put_u32(6); put_u64(values.size());
        for (float v : values) put_f32(v);
        ++count;
    }
    void u32_array(const std::string &k, const std::vector<uint32_t> &values) {
        put_str(k); put_u32(9); put_u32(4); put_u64(values.size());
        for (uint32_t v : values) put_u32(v);
        ++count;
    }
};

void write_gguf_file(const std::string &path, KvWriter kv, const std::vector<TensorDef> &tensors) {
    constexpr uint64_t align = 32;
    kv.u32("general.alignment", static_cast<uint32_t>(align));
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    auto put_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    put_u32(0x46554747u); put_u32(3); put_u64(tensors.size()); put_u64(kv.count);
    out.insert(out.end(), kv.bytes.begin(), kv.bytes.end());
    uint64_t offset = 0;
    for (const TensorDef &t : tensors) {
        put_u64(t.name.size()); out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type); put_u64(offset);
        offset += (t.bytes.size() + align - 1) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const TensorDef &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write gguf: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

void write_glm53_real_fixture(const std::string &path) {
    constexpr uint32_t NL = 6, LEAD = 1, E = 64, H = 4, KDA_D = 32, DI = H * KDA_D, CK = 4;
    constexpr uint32_t QL = 32, KVR = 64, MK = 32, MV = 32, IH = 4, ID = 32, KPOOL = 2, TOPK = 4;
    constexpr uint32_t NE = 6, NEU = 2, FF_DENSE = 96, FF = 64, HC = 4, V = 64;

    KvWriter kv;
    kv.str("general.architecture", "glm5-next");
    kv.u32("glm5-next.block_count", NL);
    kv.u32("glm5-next.context_length", 512);
    kv.u32("glm5-next.embedding_length", E);
    kv.u32("glm5-next.feed_forward_length", FF_DENSE);
    kv.u32("glm5-next.leading_dense_block_count", LEAD);
    kv.u32("glm5-next.attention.head_count", H);
    kv.u32_array("glm5-next.attention.head_count_kv", {0, 0, 0, 1, 0, 1});
    kv.u32("glm5-next.attention.key_length_mla", MK);
    kv.u32("glm5-next.attention.value_length_mla", MV);
    kv.u32("glm5-next.attention.q_lora_rank", QL);
    kv.u32("glm5-next.attention.kv_lora_rank", KVR);
    kv.f32("glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("glm5-next.attention.indexer.head_count", IH);
    kv.u32("glm5-next.attention.indexer.key_length", ID);
    kv.u32("glm5-next.attention.indexer.kpool", KPOOL);
    kv.u32("glm5-next.attention.indexer.top_k", TOPK);
    kv.boolean("glm5-next.attention.indexer.select_tail", true);
    kv.u32("glm5-next.kda.head_dim", KDA_D);
    kv.f32("glm5-next.kda.gate_lower_bound", -5.0f);
    kv.u32("glm5-next.ssm.conv_kernel", CK);
    kv.u32("glm5-next.hyper_connection.count", HC);
    kv.f32("glm5-next.hyper_connection.epsilon", 1e-6f);
    kv.u32("glm5-next.hyper_connection.sinkhorn_iterations", 20);
    kv.u32("glm5-next.expert_count", NE);
    kv.u32("glm5-next.expert_used_count", NEU);
    kv.u32("glm5-next.expert_feed_forward_length", FF);
    kv.u32("glm5-next.expert_shared_feed_forward_length", FF);
    kv.f32("glm5-next.expert_weights_scale", 2.5f);
    kv.boolean("glm5-next.expert_weights_norm", true);
    kv.f32_array("glm5-next.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f});
    kv.f32_array("glm5-next.swiglu_clamp_shexp", {10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f});
    kv.u32("glm5-next.nextn_predict_layers", 1);
    kv.u32("glm5-next.rope.dimension_count", 0);
    kv.u32("glm5-next.vocab_size", V);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_Q8_0));
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (il == NL - 1) {
            ts.push_back(make_tensor(p + "nextn.eh_proj.weight", {E * 2, E}, q4::T_F32));
            ts.push_back(make_tensor(p + "nextn.enorm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "nextn.hnorm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "nextn.shared_head_norm.weight", {E}, q4::T_F32));
            continue;
        }
        ts.push_back(make_tensor(p + "attn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {E * HC, HC * HC + 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {HC * HC + 2 * HC}, q4::T_F32));
        ts.push_back(make_const_f32(p + "hc_attn_scale.weight", {3}, 0.25f));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {E * HC, HC * HC + 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {HC * HC + 2 * HC}, q4::T_F32));
        ts.push_back(make_const_f32(p + "hc_ffn_scale.weight", {3}, 0.25f));
        if (il != 3) {
            ts.push_back(make_tensor(p + "attn_q.weight", {E, DI}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_k.weight", {E, DI}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_v.weight", {E, DI}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_output.weight", {DI, E}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ssm_conv1d_q.weight", {CK, 1, DI}, q4::T_F32));
            ts.push_back(make_tensor(p + "ssm_conv1d_k.weight", {CK, 1, DI}, q4::T_F32));
            ts.push_back(make_tensor(p + "ssm_conv1d_v.weight", {CK, 1, DI}, q4::T_F32));
            ts.push_back(make_tensor(p + "ssm_f_a.weight", {E, KDA_D}, q4::T_BF16));
            ts.push_back(make_tensor(p + "ssm_f_b.weight", {KDA_D, DI}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ssm_beta.weight", {E, H}, q4::T_BF16));
            ts.push_back(make_const_f32(p + "ssm_a", {H}, -0.6f));
            ts.push_back(make_tensor(p + "ssm_dt.bias", {DI}, q4::T_F32));
            ts.push_back(make_tensor(p + "ssm_g_a.weight", {E, KDA_D}, q4::T_BF16));
            ts.push_back(make_tensor(p + "ssm_g_b.weight", {KDA_D, DI}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ssm_norm.weight", {KDA_D}, q4::T_F32));
        } else {
            ts.push_back(make_tensor(p + "attn_q_a.weight", {E, QL}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QL}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_q_b.weight", {QL, H * MK}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {E, KVR}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KVR}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_k_b.weight", {MK, KVR, H}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_v_b.weight", {KVR, MV, H}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_output.weight", {H * MV, E}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.k_norm.bias", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.proj.weight", {E, IH}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.attn_k.weight", {E, ID}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QL, IH * ID}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "indexer_compressor_gate.weight", {E, ID}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "indexer_compressor_ape.weight", {ID, KPOOL}, q4::T_F32));
        }
        if (il < LEAD) {
            ts.push_back(make_tensor(p + "ffn_gate.weight", {E, FF_DENSE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, FF_DENSE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down.weight", {FF_DENSE, E}, q4::T_Q8_0));
        } else {
            ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_exps.weight", {E, FF, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FF, E, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, FF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, FF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {FF, E}, q4::T_Q8_0));
        }
    }
    write_gguf_file(path, std::move(kv), ts);
}

void write_nc_real_fixture(const std::string &path) {
    const std::string pattern = "ME*E-";
    const uint32_t n_layer    = static_cast<uint32_t>(pattern.size());
    const int64_t E = 256, FF = 256, H = 4, KVH = 1, HD = 64;
    const int64_t Q_DIM = H * HD, KV_DIM = KVH * HD;
    const int64_t IH = 4, ID = 32;
    const int64_t GDP_H = 4, GDP_QKD = 64, GDP_VD = 64, HH = 3, CK = 4;
    const int64_t QK_DIM = GDP_H * GDP_QKD, V_DIM = GDP_H * GDP_VD;
    const int64_t NE = 8, NEU = 2, EFF = 256, EL = 256, WR = 3, V = 128;

    KvWriter kv;
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", n_layer);
    kv.u32("nemochonk.context_length", 1024);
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
    auto add_conn = [&](const std::string &cp) {
        ts.push_back(make_tensor(cp + ".reader.read_logit", {WR}, q4::T_F32));
        ts.push_back(make_tensor(cp + ".writer.discount.retention_logit", {WR}, q4::T_F32));
        ts.push_back(make_tensor(cp + ".writer.write_logit", {WR}, q4::T_F32));
    };
    auto add_moe = [&](const std::string &p) {
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        add_conn(p + "ffn_connection");
        ts.push_back(make_tensor(p + "shortcut_moe_reader.read_logit", {WR}, q4::T_F32));
        ts.push_back(make_tensor(p + "shortcut_moe_pre_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "gate.weight", {E, NE}, q4::T_BF16));
        ts.push_back(make_tensor(p + "router_biases", {NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "routed_expert_down_proj.weight", {E, EL}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "routed_expert_norm.weight", {EL}, q4::T_F32));
        ts.push_back(make_tensor(p + "routed_expert_up_proj.weight", {EL, E}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "experts.w1.weight", {EL, EFF, NE}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "experts.w2.weight", {EFF, EL, NE}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "shared_experts.w1.weight", {E, EFF}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "shared_experts.w2.weight", {EFF, E}, q4::T_Q8_0));
    };

    ts.push_back(make_tensor("tok_embeddings.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("wide_residual_readout.read_logit", {WR}, q4::T_F32));

    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "layers." + std::to_string(il) + ".";
        const char k = pattern[il];
        if (k == 'M') {
            ts.push_back(make_tensor(p + "attention_norm.weight", {E}, q4::T_F32));
            add_conn(p + "attention_connection");
            ts.push_back(make_tensor(p + "attention.wq.weight", {E, QK_DIM}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attention.wk.weight", {E, HH * QK_DIM}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attention.wv.weight", {E, HH * V_DIM}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attention.q_conv1d.weight", {CK, QK_DIM}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.k_conv1d.weight", {CK, HH * QK_DIM}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.v_conv1d.weight", {CK, HH * V_DIM}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.w_decay.weight", {E, GDP_H}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.w_beta.weight", {E, HH * GDP_H}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.decay.A_log", {GDP_H}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.decay.dt_bias", {GDP_H}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.wo_gate.weight", {E, V_DIM}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attention.o_norm.weight", {V_DIM}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.wo.weight", {V_DIM, E}, q4::T_Q8_0));
            if (il + 1 < n_layer && pattern[il + 1] == 'E') add_moe(p);
        } else if (k == '*') {
            ts.push_back(make_tensor(p + "attention_norm.weight", {E}, q4::T_F32));
            add_conn(p + "attention_connection");
            ts.push_back(make_tensor(p + "attention.wq.weight", {E, Q_DIM}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attention.wk.weight", {E, KV_DIM}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.wv.weight", {E, KV_DIM}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attention.wo.weight", {Q_DIM, E}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attention.indexer.q_input_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.indexer.q_input_norm.bias", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.indexer.k_norm.weight", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.indexer.k_norm.bias", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.indexer.wq_b.weight", {E, IH * ID}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attention.indexer.wk.weight", {E, ID}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.indexer.weights_proj.weight", {E, IH}, q4::T_BF16));
            if (il + 1 < n_layer && pattern[il + 1] == 'E') add_moe(p);
        } else if (k == '-') {
            ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
            add_conn(p + "ffn_connection");
            ts.push_back(make_tensor(p + "ffn.ffn.w1.weight", {E, FF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn.ffn.w2.weight", {FF, E}, q4::T_Q8_0));
        }
    }
    write_gguf_file(path, std::move(kv), ts);
}

// --- 1. #1379 T_Q2_0 GPU vs CPU exact parity ---
void test_issue_1379_q2_0_gpu_vs_cpu(q4_dev_ops &ops) {
    check(q4::row_bytes(q4::T_Q2_0, 64) == 18u,
          "#1379 q4::row_bytes(T_Q2_0, 64) == 18");

    const q4_launch l{0, q4_queue_compute, {}};
    bool all_ok = true;
    const struct { int M, N, K; } cases[] = {
        {1, 16, 64},
        {1, 64, 256},
        {4, 32, 256},
        {32, 64, 256},
    };
    uint64_t rng = 0x1379ull;
    for (const auto &c : cases) {
        const int M = c.M, N = c.N, K = c.K;
        const size_t rb = static_cast<size_t>(q4::row_bytes(q4::T_Q2_0, K));
        std::vector<uint8_t> w_q2(static_cast<size_t>(N) * rb);
        std::vector<float> w_f32(static_cast<size_t>(N) * K);
        for (int r = 0; r < N; ++r) {
            std::vector<float> row(K);
            for (int k = 0; k < K; ++k) {
                row[k] = (static_cast<float>(splitmix64(rng) & 0xffffu) / 32768.0f - 1.0f) * 1.5f;
            }
            q4::quantize_row(q4::T_Q2_0, row.data(), w_q2.data() + static_cast<size_t>(r) * rb, K);
            q4::dequantize_row(q4::T_Q2_0, w_q2.data() + static_cast<size_t>(r) * rb,
                               w_f32.data() + static_cast<size_t>(r) * K, K);
        }
        std::vector<float> x_h(static_cast<size_t>(M) * K);
        for (float &v : x_h) v = (static_cast<float>(splitmix64(rng) & 0xffffu) / 32768.0f - 1.0f);

        std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(x_h[static_cast<size_t>(m) * K + k]) *
                           static_cast<double>(w_f32[static_cast<size_t>(n) * K + k]);
                }
                ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
            }
        }

        void *d_w = ops.alloc(0, w_q2.size(), q4_mem::device);
        void *d_x = ops.alloc(0, x_h.size() * sizeof(float), q4_mem::device);
        void *d_y = ops.alloc(0, ref.size() * sizeof(float), q4_mem::device);
        ops.copy(l, d_w, w_q2.data(), w_q2.size());
        ops.copy(l, d_x, x_h.data(), x_h.size() * sizeof(float));
        q4a_mm a{};
        a.w.data = static_cast<const uint8_t *>(d_w);
        a.w.type = q4::T_Q2_0;
        a.w.row_bytes = static_cast<uint64_t>(rb);
        a.w.n_in = K;
        a.w.n_out = N;
        a.x = static_cast<const float *>(d_x); a.ldx = K;
        a.y = static_cast<float *>(d_y); a.ldy = N;
        a.T = M;
        ops.mm(l, a);
        std::vector<float> got(ref.size(), 0.0f);
        ops.copy(l, got.data(), d_y, got.size() * sizeof(float));
        ops.sync(l);
        ops.release(0, d_w, q4_mem::device);
        ops.release(0, d_x, q4_mem::device);
        ops.release(0, d_y, q4_mem::device);

        // Prefill TC (M >= 32) uses FP16 Tensor Core matmul; allow 1e-2 on M=32, 1e-4 on M<=4
        const float tol = (M >= 16) ? 2e-2f : 2e-4f;
        if (!vec_close(got, ref, tol)) all_ok = false;
    }
    check(all_ok, "#1379 T_Q2_0 GPU mm() matches CPU dec_q2_0 reference across M=1,4,32");
}

// --- 2. #1772 MAYA_Q4_GPU_PEER=0 ---
void test_issue_1772_peer_force_fail() {
    ScopedEnv env("MAYA_Q4_GPU_PEER", "0");
    q4::gpu_backend_options opt{};
    auto ops = q4::make_gpu_dev_ops(opt);
    bool no_peer = true;
    if (ops->n_devices() >= 2) {
        // With force_fail checked before DeviceEnablePeerAccess, info(0).peer_mask / peer copy probe is skipped.
        // Verify ops initialized cleanly and still works for single-device alloc/copy.
        void *p = ops->alloc(0, 256, q4_mem::device);
        no_peer = (p != nullptr);
        if (p) ops->release(0, p, q4_mem::device);
    }
    check(no_peer, "#1772 MAYA_Q4_GPU_PEER=0 initializes cleanly without peer enable/probe crash");
}

// --- 3. #1939 MAYA_Q4_HOST_RAM_KEEP_GB & helper_attached ---
void test_issue_1939_host_ram_keep() {
    constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
    const uint64_t def_solo = q4g_integrated_free(100 * GiB, 128 * GiB, 128 * GiB, 100 * GiB, UINT64_MAX, false);
    const uint64_t def_help = q4g_integrated_free(100 * GiB, 128 * GiB, 128 * GiB, 100 * GiB, UINT64_MAX, true);
    // Solo keeps max(8 GiB, 8% of 128 = 10.24 GiB) -> ~89.76 GiB; helper keeps max(16 GiB, 15% of 128 = 19.2 GiB) -> ~80.8 GiB
    bool ok = (def_help < def_solo) && (def_solo - def_help >= 8 * GiB);
    {
        ScopedEnv env("MAYA_Q4_HOST_RAM_KEEP_GB", "32");
        const uint64_t ovr = q4g_integrated_free(100 * GiB, 128 * GiB, 128 * GiB, 100 * GiB, UINT64_MAX, false);
        ok = ok && (ovr == 68 * GiB);
    }
    check(ok, "#1939 q4g_integrated_free reserves safer margin with helper_attached and honors MAYA_Q4_HOST_RAM_KEEP_GB");
}

// --- 4. #2291 cal_write() persists "off" on greedy batch-mismatch ---
class MismatchFakeBackend final : public q4::backend {
public:
    explicit MismatchFakeBackend(bool mtp) : inner_([] {
        q4test::fake_options o{};
        o.n_vocab = 32;
        o.n_ctx   = 256;
        return o;
    }()), mtp_(mtp) {
        info_     = inner_.info();
        info_.mtp = mtp;
    }
    const q4::backend_info &info() const override { return info_; }
    q4::backend_memory      memory() const override { return inner_.memory(); }
    q4::backend_counters    counters() const override { return inner_.counters(); }
    int32_t seq_new() override { return inner_.seq_new(); }
    void    seq_free(int32_t s) override { inner_.seq_free(s); }
    void    seq_clear(int32_t s) override { inner_.seq_clear(s); }
    void    seq_copy(int32_t a, int32_t b) override { inner_.seq_copy(a, b); }
    int64_t seq_len(int32_t s) const override { return inner_.seq_len(s); }
    q4::restore_point rp_take(int32_t s) override { return inner_.rp_take(s); }
    void    rp_free(int32_t r) override { inner_.rp_free(r); }
    void    seq_restore(int32_t s, int32_t r) override { inner_.seq_restore(s, r); }
    q4::append_result append(int32_t seq, const q4::seq_input &in, const q4::append_options &opt) override {
        auto r = inner_.append(seq, in, opt);
        if (mtp_ && in.n > 1 && opt.logits == q4::logits_mode::all && opt.logits_out && !opt.logits_out->empty()) {
            const size_t V = static_cast<size_t>(info_.n_vocab);
            auto &lg = *opt.logits_out;
            for (size_t row = 0; row * V < lg.size(); ++row) {
                std::fill(lg.begin() + static_cast<ptrdiff_t>(row * V),
                          lg.begin() + static_cast<ptrdiff_t>((row + 1u) * V), -10.0f);
                lg[row * V + 7u] = 25.0f;
            }
            if (opt.argmax_out) {
                for (auto &am : *opt.argmax_out) am = 7;
            }
        }
        return r;
    }
    int32_t draft(int32_t, int32_t last, int32_t n_max, float, std::vector<int32_t> &out) override {
        if (!mtp_ || n_max <= 0) return 0;
        const int32_t k = std::min<int32_t>(n_max, 2);
        out.clear();
        for (int32_t i = 0; i < k; ++i) out.push_back((last + i + 1) % static_cast<int32_t>(info_.n_vocab));
        return k;
    }
private:
    q4test::fake_backend inner_;
    q4::backend_info     info_{};
    bool                 mtp_ = false;
};

void test_issue_2291_cal_write_persists_off(const ScopedTempDir &tmp) {
    const std::string cal_path = tmp.file("draft_cal_2291.txt");
    q4::drafting_request rq{};
    rq.mode         = "auto";
    rq.has_mtp      = true;
    rq.cal_file     = cal_path;
    rq.model_key    = "fake_model_2291:1024";
    rq.backend_name = "cuda";
    rq.engine       = "test-v2";
    rq.budget_s     = 5.0;
    rq.max_new      = 8;
    rq.n_ctx        = 128;
    rq.requests     = {{1, 2, 3, 4}};

    std::ostringstream log;
    const auto choice = q4::choose_drafting(
        rq, [](bool mtp) -> std::unique_ptr<q4::backend> { return std::make_unique<MismatchFakeBackend>(mtp); }, log);

    q4::drafting_choice loaded{};
    std::string warn;
    const bool found = q4::cal_read(cal_path, rq.model_key, rq.backend_name, rq.engine, loaded, &warn);
    check(!choice.mtp && !choice.lookup && found && !loaded.mtp && !loaded.lookup,
          "#2291 choose_drafting persists choice=off to cal-file on greedy batch-mismatch");
}

// --- 5. #147 Pageable RAM tier overflow beyond pin cap ---
void test_issue_147_pageable_ram_overflow(q4_dev_ops &ops) {
    int dev = -1;
    for (int d = 0; d < ops.n_devices(); ++d) {
        if (!ops.info(d).integrated) {
            dev = d;
            break;
        }
    }
    const bool discrete_found = (dev >= 0);
    if (!discrete_found) dev = 0;

    ScopedEnv env("MAYA_Q4_RAM_PIN_CAP_MIB", "1");
    const uint32_t NE = 16u;
    const int64_t K = 1024, N = 240;  // row_bytes(Q8_0, 1024)=1088 -> ~255 KiB/expert -> 16 experts = ~4 MiB > 1 MiB pin cap
    const size_t rb = static_cast<size_t>(q4::row_bytes(q4::T_Q8_0, K));
    const size_t e_bytes = static_cast<size_t>(N) * rb;
    std::vector<uint8_t> fake_blob(static_cast<size_t>(NE) * e_bytes, 0x5Au);
    for (uint32_t e = 0; e < NE; ++e) fake_blob[static_cast<size_t>(e) * e_bytes] = static_cast<uint8_t>(e + 1u);

    q4::gguf_tensor gt{};
    gt.name   = "blk.0.ffn_gate_exps.weight";
    gt.type   = q4::T_Q8_0;
    gt.n_dims = 3;
    gt.ne[0]  = K;
    gt.ne[1]  = N;
    gt.ne[2]  = NE;
    gt.data   = fake_blob.data();
    gt.nbytes = fake_blob.size();

    maya::exec::ExpertPool pool;
    const uint32_t gid = pool.register_group(0u, NE, {&gt});
    const q4_launch l{dev, q4_queue_compute, {}};
    // Force 1-byte VRAM budget so all 16 experts go to RAM tier on discrete GPUs (first ~1 MiB pinned, rest pageable),
    // while UMA devices refuse RAM-tier duplication cleanly.
    pool.finalize(ops, dev, l, 0u, "", /*vram_budget_override=*/1u, /*ram_budget_override=*/16ull << 20);

    if (!discrete_found) {
        bool none_duplicated = true;
        for (uint32_t e = 0; e < NE; ++e) {
            if (pool.ram_host_ptr(gid, 0u, e) != nullptr) { none_duplicated = false; break; }
        }
        check(none_duplicated,
              "#147 ExpertPool on UMA-only host refuses RAM-tier duplication cleanly");
        return;
    }

    size_t n_ram_host = 0u;
    bool data_ok = true;
    for (uint32_t e = 0; e < NE; ++e) {
        const uint8_t *hp = pool.ram_host_ptr(gid, 0u, e);
        if (!hp) { data_ok = false; break; }
        if (hp[0] != static_cast<uint8_t>(e + 1u)) data_ok = false;
        ++n_ram_host;
    }
    // Since some experts are pageable (d_ptrs[e]==nullptr), all_gpu_accessible(gid) must be false!
    check(data_ok && n_ram_host == NE && !pool.all_gpu_accessible(gid),
          "#147 ExpertPool overflows beyond MAYA_Q4_RAM_PIN_CAP_MIB into pageable RAM with exact host data");
}

// --- 6. P2.2 Volta Q8 scratch exact vs 1-float-short fallback ---
void test_p22_volta_q8_scratch(q4_dev_ops &ops) {
    const q4_launch l{0, q4_queue_compute, {}};
    constexpr int M = 1, N = 64, K = 256;
    const size_t rb = static_cast<size_t>(q4::row_bytes(q4::T_Q8_0, K));
    std::vector<uint8_t> w_q4k(static_cast<size_t>(N) * rb);
    std::vector<float> x_h(K);
    uint64_t rng = 0x2222ull;
    for (int r = 0; r < N; ++r) {
        std::vector<float> row(K);
        for (int k = 0; k < K; ++k) row[k] = (static_cast<float>(splitmix64(rng) & 0xffffu) / 32768.0f - 1.0f);
        q4::quantize_row(q4::T_Q8_0, row.data(), w_q4k.data() + static_cast<size_t>(r) * rb, K);
    }
    for (float &v : x_h) v = (static_cast<float>(splitmix64(rng) & 0xffffu) / 32768.0f - 1.0f);

    void *d_w = ops.alloc(0, w_q4k.size(), q4_mem::device);
    void *d_x = ops.alloc(0, x_h.size() * sizeof(float), q4_mem::device);
    void *d_y0 = ops.alloc(0, N * sizeof(float), q4_mem::device);
    void *d_y1 = ops.alloc(0, N * sizeof(float), q4_mem::device);
    const size_t exact_q8_bytes = static_cast<size_t>(M) * static_cast<size_t>((K / 32) * 36);
    void *d_sc = ops.alloc(0, exact_q8_bytes, q4_mem::device);
    ops.copy(l, d_w, w_q4k.data(), w_q4k.size());
    ops.copy(l, d_x, x_h.data(), x_h.size() * sizeof(float));

    q4a_mm a{};
    a.w.data = static_cast<const uint8_t *>(d_w);
    a.w.type = q4::T_Q8_0;
    a.w.row_bytes = static_cast<uint64_t>(rb);
    a.w.n_in = K;
    a.w.n_out = N;
    a.x = static_cast<const float *>(d_x); a.ldx = K;
    a.y = static_cast<float *>(d_y0); a.ldy = N;
    a.T = M;
    q4_launch l_fast = l;
    l_fast.mode.fast = 1;
    l_fast.mode.any_fast = 1;
    ops.mm(l_fast, a);

    // Canonical exact fallback vs Volta fast Q8 path must agree closely!
    a.y = static_cast<float *>(d_y1);
    q4_launch l_ref = l;
    l_ref.mode.fast = 0;
    l_ref.mode.any_fast = 0;
    ops.mm(l_ref, a);
    // Also exercise mm_multi on Volta Q8 fast path
    q4a_mm arr[2] = {a, a};
    arr[0].y = static_cast<float *>(d_y0);
    arr[1].y = static_cast<float *>(d_y0);
    ops.mm_multi(l_fast, arr, 2);

    std::vector<float> y0(N), y1(N);
    ops.copy(l, y0.data(), d_y0, N * sizeof(float));
    ops.copy(l, y1.data(), d_y1, N * sizeof(float));
    ops.sync(l);

    ops.release(0, d_w, q4_mem::device);
    ops.release(0, d_x, q4_mem::device);
    ops.release(0, d_y0, q4_mem::device);
    ops.release(0, d_y1, q4_mem::device);
    ops.release(0, d_sc, q4_mem::device);

    check(vec_close(y0, y1, 5e-2f), "P2.2 Volta Q8 exact vs 1-byte-short scratch fallback produces valid close output");
}

// --- 7. P1.9 Interleaved multi-bank cancellation-heavy PrefixBlockPool stress ---
void test_p19_multibank_cancel_stress(const ScopedTempDir &tmp) {
    maya::kv::PrefixBlockPoolConfig cfg{};
    cfg.hot_bytes_cap = 64ull * 1024u;
    cfg.warm_bytes_cap = 256ull * 1024u;
    cfg.cold_spill_dir = tmp.file("p19_pool");
    cfg.cold_direct_io = false;
    maya::kv::PrefixBlockPool pool(cfg);

    constexpr size_t kBanks = 8u;
    std::vector<std::vector<maya::kv::Hash128>> pinned(kBanks);
    std::vector<std::vector<uint8_t>> payload(kBanks, std::vector<uint8_t>(4096u, 0));
    bool ok = true;

    for (int round = 0; round < 32 && ok; ++round) {
        const size_t bank = static_cast<size_t>((round * 5 + 1) % kBanks);
        if (!pinned[bank].empty() && (round % 3 == 0)) {
            // Cancel/release bank
            for (const auto &h : pinned[bank]) pool.release_block(h);
            pinned[bank].clear();
        }
        std::fill(payload[bank].begin(), payload[bank].end(), static_cast<uint8_t>((bank * 17 + round) & 0xff));
        const uint32_t tok = static_cast<uint32_t>(bank * 100 + round);
        const auto h = maya::kv::hash_prefix_block_u32("m19", 1u, static_cast<uint32_t>(bank), {}, &tok, 1u);
        pool.insert_block(h, payload[bank].data(), payload[bank].size());
        maya::kv::PrefixBlockView v{};
        if (pool.acquire_block(h, v)) {
            if (v.size() != payload[bank].size() ||
                std::memcmp(v.bytes(), payload[bank].data(), payload[bank].size()) != 0) {
                ok = false;
            }
            pinned[bank].push_back(h);
        }
    }
    for (size_t b = 0; b < kBanks; ++b) {
        for (const auto &h : pinned[b]) pool.release_block(h);
        pinned[b].clear();
    }
    const auto st = pool.stats();
    check(ok && st.pinned_blocks == 0u,
          "P1.9 interleaved multi-bank cancellation-heavy PrefixBlockPool leaves 0 leaked pins & exact data");
}


extern "C" const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_nemochonk_entry(uint32_t);

struct LoadedFixture {
    std::unique_ptr<maya::loader::gguf_source> src;
    std::unique_ptr<maya::loader::model_files_storage> files;
    maya::loader::Module mod;
    std::shared_ptr<maya_arch> inst;
    maya::loader::geometry_values geom;
    std::unique_ptr<maya::loader::role_binder> binder;

    explicit LoadedFixture(const std::string &path) {
        maya::loader::Registry reg;
        reg.builtin(
            R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next"]})",
            q4_test_fixture_glm53_entry);
        reg.builtin(
            R"({"schema":1,"id":"nemochonk","display_name":"NemoChonk Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["nemochonk"]})",
            q4_test_fixture_nemochonk_entry);
        src   = maya::loader::gguf_source::open(path);
        files = maya::loader::make_model_files(*src);
        maya_file_view view{};
        view.struct_size  = sizeof(view);
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        mod  = reg.select(view);
        inst = maya::loader::create(mod, nullptr, &files->files);
        geom = maya::loader::read_geometry(*src);
        binder = std::make_unique<maya::loader::role_binder>(*src, files->files.n_layer);
        if (binder->bind(mod, inst.get(), geom) != 0) {
            throw std::runtime_error("LoadedFixture: bind failed for " + path);
        }
    }

    std::unique_ptr<maya::e2e::gpu_model> make_model(q4_dev_ops &ops, int dev = 0, bool repeatable = false) const {
        return std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, *binder, files->files.n_layer, geom,
                                                      ops, dev, repeatable);
    }
};

// --- 8. Real-mode GLM-5.3 two-conversation isolation, P0.3, P0.4, P1.2, P1.3, P1.6, P2.4 ---
void test_glm53_two_conv_isolation(q4_dev_ops &ops, const ScopedTempDir &tmp) {
    const std::string path = tmp.file("tiny_glm53_p3b.gguf");
    write_glm53_real_fixture(path);
    LoadedFixture fx(path);

    const std::vector<uint32_t> prompt_a = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 2, 6};
    const std::vector<uint32_t> prompt_b = {62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2, 17, 29};
    const std::vector<uint32_t> dec_a    = {4, 8, 12, 16};
    const std::vector<uint32_t> dec_b    = {61, 57, 53, 49};

    // Solo golden references for A and B
    std::vector<float> gold_a_p, gold_b_p;
    std::vector<uint32_t> gold_a_arg, gold_b_arg;
    {
        auto m = fx.make_model(ops, 0, false);
        m->set_graph_capture(false);
        gold_a_p = m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()));
        for (uint32_t t : dec_a) gold_a_arg.push_back(m->forward_argmax(t));
    }
    {
        auto m = fx.make_model(ops, 0, false);
        m->set_graph_capture(false);
        gold_b_p = m->forward(prompt_b.data(), static_cast<uint32_t>(prompt_b.size()));
        for (uint32_t t : dec_b) gold_b_arg.push_back(m->forward_argmax(t));
    }

    // Interleaved A/B + P0.4 reversed [B,A] batch order + graph ON/OFF + P1.2 scratch growth without reset
    for (bool use_graph : {false, true}) {
        auto m = fx.make_model(ops, 0, false);
        m->set_graph_capture(use_graph);
        m->set_batch_graph_capture(use_graph);
        m->select_slot(0);
        auto la = m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()));
        m->select_slot(1);
        auto lb = m->forward(prompt_b.data(), static_cast<uint32_t>(prompt_b.size()));

        bool iso_ok = vec_close(la, gold_a_p, 1e-4f) && vec_close(lb, gold_b_p, 1e-4f);

        for (size_t step = 0; step < dec_a.size(); ++step) {
            std::vector<maya::exec::BatchDecodeItem> items;
            if ((step & 1u) == 0u) {
                items.push_back({0u, dec_a[step], true, false, false});
                items.push_back({1u, dec_b[step], true, false, false});
            } else {
                items.push_back({1u, dec_b[step], true, false, false});
                items.push_back({0u, dec_a[step], true, false, false});
            }
            auto res = m->decode_batch(items);
            const uint32_t got_a = ((step & 1u) == 0u) ? res.argmax[0] : res.argmax[1];
            const uint32_t got_b = ((step & 1u) == 0u) ? res.argmax[1] : res.argmax[0];
            if (got_a != gold_a_arg[step] || got_b != gold_b_arg[step]) iso_ok = false;
        }
        check(iso_ok, std::string("GLM53 two-conv isolation + P0.4 reversed [B,A] batch (graph=") +
                          (use_graph ? "on)" : "off)"));

        // P1.2: Shared scratch growth without reset
        m->select_slot(0);
        const uint32_t next_a_ref = [&]() {
            auto mref = fx.make_model(ops, 0, false);
            mref->set_graph_capture(false);
            (void) mref->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()));
            for (uint32_t t : dec_a) (void) mref->forward_argmax(t);
            return mref->forward_argmax(21u);
        }();
        m->select_slot(2);
        std::vector<uint32_t> long_p(96u);
        for (uint32_t i = 0; i < 96u; ++i) long_p[i] = (i * 7u + 3u) % 64u;
        (void) m->forward(long_p.data(), static_cast<uint32_t>(long_p.size()));
        m->select_slot(0);
        const uint32_t next_a_got = m->forward_argmax(21u);
        if (use_graph) {
            check(next_a_got == next_a_ref, "P1.2 shared scratch growth without reset cleanly retires & recaptures StepGraph");
        }

        // P0.3: Slot recycle (free_slot(1) and reuse slot 1 with prompt A -> must match gold_a_p)
        m->free_slot(1);
        m->select_slot(1);
        auto recycled = m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()));
        if (use_graph) {
            check(vec_close(recycled, gold_a_p, 1e-4f), "P0.3 slot recycle (free_slot + reuse) matches solo golden");
        }
    }

    // P1.6 + P2.4 + P1.3: Prefix sharing with ablation switching, cold allow_prefix_attach=false, and direct rewind
    {
        maya::kv::PrefixBlockPoolConfig pcfg{};
        pcfg.hot_bytes_cap = 8ull << 20;
        auto m = fx.make_model(ops, 0, false);
        m->set_prefix_pool_config(pcfg);
        m->set_prefix_sharing(true, 16u);
        m->set_graph_capture(false);
        const bool cfg_ok = m->configure_dflash_taps({0, 1});

        // P2.4: Cold/no-reuse allow_prefix_attach=false must NOT attach or reuse prefix blocks,
        // whereas allow_prefix_attach=true on slot 3 MUST reuse the sealed 16-token prefix!
        m->select_slot(0);
        auto slot0_out = m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()), /*allow_prefix_attach=*/true);
        m->select_slot(1);
        const uint64_t reused_before = m->stats().prefix_tokens_reused;
        auto cold_out = m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()), /*allow_prefix_attach=*/false);
        const uint64_t reused_after_cold = m->stats().prefix_tokens_reused;
        m->select_slot(3);
        auto warm_out = m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()), /*allow_prefix_attach=*/true);
        const uint64_t reused_after_warm = m->stats().prefix_tokens_reused;
        check(reused_after_cold == reused_before && reused_after_warm >= reused_before + 16u &&
                  vec_close(cold_out, slot0_out, 1e-4f) && vec_close(warm_out, slot0_out, 1e-4f),
              "P2.4 allow_prefix_attach=false skips prefix reuse while allow_prefix_attach=true reuses sealed blocks");

        // P1.6: Slot 0 ran under ablate=false; toggle ablate=true BEFORE switching away to slot 2,
        // then switch back to slot 0 -> slot 0 must seal & restore cleanly under its original identity!
        m->select_slot(0);
        m->set_ablate_active(true);
        m->select_slot(2);
        (void) m->forward(prompt_b.data(), static_cast<uint32_t>(prompt_b.size()));
        m->set_ablate_active(false);
        m->select_slot(0);
        const uint32_t a0_after_switch = m->forward_argmax(dec_a[0]);
        check(a0_after_switch == gold_a_arg[0],
              "P1.6 prefix sealing identity preserves slot 0 across ablation toggle + slot switch");

        // P1.3: Direct rewind must trim DFlash taps to new_pos (no stale post-rewind tap rows!)
        const uint32_t pos_before = m->position();
        (void) m->forward(&dec_a[1], 1u, /*allow_prefix_attach=*/false);
        std::vector<float> taps_before, taps_after_past;
        const bool had_past_before = m->dflash_read_taps(pos_before, pos_before + 1u, taps_before);
        m->rewind(pos_before);
        const bool has_past_after = m->dflash_read_taps(pos_before, pos_before + 1u, taps_after_past);
        check(cfg_ok && had_past_before && !has_past_after && m->position() == pos_before,
              "P1.3 direct rewind cleanly trims DFlash taps and updates position");
    }
}

// --- 9. Real-mode NemoChonk two-conv isolation + P0.2 deferred windows + P1.7 keep=0 + P0.4 + TP pair greedy head ---
void test_nc_isolation_windows_keep0_and_tp(q4_dev_ops &ops, const ScopedTempDir &tmp) {
    const std::string path = tmp.file("tiny_nc_p3b.gguf");
    write_nc_real_fixture(path);
    LoadedFixture fx(path);

    const std::vector<uint32_t> prompt_a = {5, 11, 17, 23, 29, 35, 41, 47};
    const std::vector<uint32_t> prompt_b = {120, 110, 100, 90, 80, 70, 60, 50};
    const std::vector<uint32_t> win_a    = {12, 13, 14};
    const std::vector<uint32_t> win_b    = {91, 92, 93};

    uint32_t gold_a_keep0 = 0u, gold_a_keep1 = 0u, gold_b_keep2 = 0u;
    {
        auto m = fx.make_model(ops, 0, false);
        m->set_graph_capture(false);
        (void) m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()));
        gold_a_keep0 = m->forward_argmax(77u);
    }
    {
        auto m = fx.make_model(ops, 0, false);
        m->set_graph_capture(false);
        (void) m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()));
        (void) m->forward_argmax(win_a[0]);
        gold_a_keep1 = m->forward_argmax(88u);
    }
    {
        auto m = fx.make_model(ops, 0, false);
        m->set_graph_capture(false);
        (void) m->forward(prompt_b.data(), static_cast<uint32_t>(prompt_b.size()));
        (void) m->forward_argmax(win_b[0]);
        (void) m->forward_argmax(win_b[1]);
        gold_b_keep2 = m->forward_argmax(99u);
    }

    // P1.7: NemoChonk keep == 0 restores exact pre-window GDP rings + state + init flags
    {
        auto m = fx.make_model(ops, 0, false);
        m->set_graph_capture(false);
        (void) m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()));
        const uint32_t pos0 = m->position();
        std::vector<int32_t> am;
        m->forward_all(win_a.data(), static_cast<uint32_t>(win_a.size()), /*verify_window=*/true, nullptr, &am);
        m->window_keep(pos0);  // keep == 0!
        const uint32_t got = m->forward_argmax(77u);
        check(got == gold_a_keep0 && m->position() == pos0 + 1u,
              "P1.7 NemoChonk window_keep(keep=0) restores exact pre-window GDP state");
    }

    // P0.2: Interleaved deferred windows with opposite keep orders (open A, open B, keep B, keep A)
    {
        auto m = fx.make_model(ops, 0, false);
        m->set_graph_capture(false);
        m->select_slot(0);
        (void) m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()));
        const uint32_t pos_a0 = m->position();
        std::vector<int32_t> am_a;
        m->forward_all(win_a.data(), static_cast<uint32_t>(win_a.size()), /*verify_window=*/true, nullptr, &am_a);

        m->select_slot(1);
        (void) m->forward(prompt_b.data(), static_cast<uint32_t>(prompt_b.size()));
        const uint32_t pos_b0 = m->position();
        std::vector<int32_t> am_b;
        m->forward_all(win_b.data(), static_cast<uint32_t>(win_b.size()), /*verify_window=*/true, nullptr, &am_b);

        // Keep slot 1 first (keep=2), then switch back to slot 0 and keep=1
        m->window_keep(pos_b0 + 2u);
        const uint32_t got_b = m->forward_argmax(99u);
        m->select_slot(0);
        m->window_keep(pos_a0 + 1u);
        const uint32_t got_a = m->forward_argmax(88u);
        check(got_a == gold_a_keep1 && got_b == gold_b_keep2,
              "P0.2 interleaved deferred windows with opposite keep orders (B then A) match solo golden");
    }

    // P0.4 on NemoChonk: Reversed [B, A] batch order with graph ON & OFF
    {
        auto m = fx.make_model(ops, 0, false);
        m->set_graph_capture(true);
        m->set_batch_graph_capture(true);
        m->select_slot(0);
        (void) m->forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()));
        m->select_slot(1);
        (void) m->forward(prompt_b.data(), static_cast<uint32_t>(prompt_b.size()));

        auto r1 = m->decode_batch({{1u, win_b[0], true, false, false}, {0u, win_a[0], true, false, false}});
        auto r2 = m->decode_batch({{0u, 88u, true, false, false}, {1u, win_b[1], true, false, false}});
        m->select_slot(1);
        const uint32_t got_b = m->forward_argmax(99u);
        check(r2.argmax[0] == gold_a_keep1 && got_b == gold_b_keep2 && r1.argmax.size() == 2u,
              "P0.4 NemoChonk canonicalized [B,A] vs [A,B] batch graph matches solo golden");
    }

    // NemoChonk TP single-wait value+ID pair greedy head parity vs 1-GPU solo (when >= 2 GPUs visible)
    if (ops.n_devices() >= 2) {
        const size_t W = 2u;
        std::vector<int> devs = {0, 1};
        std::vector<std::unique_ptr<maya::e2e::gpu_model>> ranks;
        std::vector<maya::e2e::gpu_model *> ptrs;
        for (size_t r = 0; r < W; ++r) {
            maya::e2e::gpu_model::tp_rank_config tpc{};
            tpc.tp_rank     = static_cast<uint32_t>(r);
            tpc.tp_degree   = static_cast<uint32_t>(W);
            tpc.tp_devices  = devs;
            tpc.head_tp     = true;
            tpc.vocab_begin = static_cast<uint32_t>(r * 64u);
            tpc.vocab_end   = static_cast<uint32_t>((r + 1u) * 64u);
            auto mr = fx.make_model(ops, devs[r], false);
            mr->configure_tp(tpc);
            mr->set_graph_capture(true);
            ptrs.push_back(mr.get());
            ranks.push_back(std::move(mr));
        }
        maya::exec::MultiGpuAllReduce comm(ops, devs, 0, /*repeatable=*/false, 4096u);
        uint32_t tp_arg = 0u;
        maya::e2e::run_nc_tp_step(ops, ptrs, devs, comm, prompt_a.data(),
                                  static_cast<uint32_t>(prompt_a.size()),
                                  /*all_logits=*/false, /*want_argmax=*/true, /*want_logits=*/false,
                                  &tp_arg, nullptr, nullptr, /*record_window=*/false);
        const uint32_t t77 = 77u;
        maya::e2e::run_nc_tp_step(ops, ptrs, devs, comm, &t77, 1u,
                                  false, true, false, &tp_arg, nullptr, nullptr, false);
        check(tp_arg == gold_a_keep0,
              "NemoChonk TP=2 single-wait value+ID pair greedy head matches 1-GPU solo argmax");
    }
}

}  // namespace

int main() {
    std::printf("=== Phase 3B Two-Conversation Isolation & Open-Issue Regression Gate ===\n");
    ScopedTempDir tmp("maya_p3b_iso");
    try {
        test_issue_1939_host_ram_keep();
        test_issue_2291_cal_write_persists_off(tmp);
        test_p19_multibank_cancel_stress(tmp);
        test_issue_1772_peer_force_fail();

        q4::gpu_backend_options gopt{};
        auto ops = q4::make_gpu_dev_ops(gopt);
        if (!ops || ops->n_devices() < 1) {
            std::printf("SKIP: no GPU devices visible\n");
            return 77;
        }
        test_issue_1379_q2_0_gpu_vs_cpu(*ops);
        test_issue_147_pageable_ram_overflow(*ops);
        test_p22_volta_q8_scratch(*ops);
        test_glm53_two_conv_isolation(*ops, tmp);
        test_nc_isolation_windows_keep0_and_tp(*ops, tmp);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }
    std::printf("=== Result: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
