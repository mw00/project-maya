// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Host/CPU unit tests closing all Round 1 & Round 2 findings for v2.0.0 maya-core 8 GB NemoChonk VRAM fixes:
//   - Finding 01 & 07: NCEPROF1 20-byte w/ & w/o MTP, 24-byte CRC32C, bad lengths rejected before read,
//     CRC mismatch, auto vs explicit profile & env precedence, zero-hit middle MoE layer, stage split, width check.
//   - Finding 02: Partial host pinned-slab failure reconciliation (unplaced -> Disk, slot=-1, reset_cold, safe run).
//   - Finding 03: NemoChonk --kv q8 & asymmetric K/V rejection before allocation; truthful f16/f32 reporting.
//   - Finding 04 & 15: --ram-gb 0 enforced on initial placement AND late demotions; SharedRamBudget across 2 stages;
//     contiguous W1/W2 group scored once with reclaimed bytes and separate trunk/draft RAM reporting.
//   - Finding 05 & 08: Disk staging ring pre-budgeting, bounded run_gpu_disk_staged batches, ring alloc-fail safety,
//     and automatic vs explicit --prefill-chunk gating (RAM offload, disk offload, resident TP).
//   - Finding 06: Unified VRAM reserve accounting, runtime_headroom_bytes exact delta check, external_coverage
//     preserving driver_margin, and vision zero-free / tight-VRAM CPU fallback.
//   - Finding 09 & 16: Real rectangular 3x2 Pixtral fixture with distinct channels/rows, NC defaults (10/12/13,
//     tanh GELU) + independent overrides, negative/zero std rejection, break/end layout validation, plan-owned
//     4-component sequential positions leaving cached output intact, cancellation, CPU fallback, cache reuse.
//   - Finding 12: Mapped tok_embd RAII rollback on alloc/alias/budget failure + subsequent GGUF unmap.
//   - Finding 13: Strict decimal --ram-gb parser, exact round-to-nearest-even bytes, CLI error exit codes.
//   - Finding 10 (CPU side): CPU empty-prefix & multi-row GDP verify-window zero/partial/full keep rollback.

#include "include/maya/quant_types.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"
#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_kv_config.h"
#include "q4_mmproj.h"
#include "q4_quant.h"
#include "q4_serve.h"
#include "q4_vision.h"
#include "src/exec/cold_start_policy.h"
#include "src/exec/cpu_model.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/exec/program.h"
#include "src/exec/runtime_policy.h"
#include "src/exec/state_tx_guards.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/vision/vision_live.h"

#include <algorithm>
#include <atomic>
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
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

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

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;
    ScopedEnv(const char *k, const char *v) : key(k) {
        if (const char *cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        set_env_var(k, v);
    }
    ~ScopedEnv() {
        set_env_var(key.c_str(), had_old ? old_val.c_str() : nullptr);
    }
};

struct TempDir {
    std::filesystem::path root;
    TempDir() {
        const auto base = std::filesystem::temp_directory_path();
        for (int k = 0; k < 256; ++k) {
            auto p = base / ("maya_nc_8gb_fix_test_" + std::to_string(k) + "_" +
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

float strict_max_abs_diff(const std::vector<float> &a, const std::vector<float> &b, size_t expected_size) {
    if (a.empty() || b.empty() || a.size() != b.size() || (expected_size > 0u && a.size() != expected_size)) {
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
    void f32_arr(const std::string &k, const std::vector<float> &arr) {
        put_str(k);
        put_u32(9);
        put_u32(6);
        put_u64(arr.size());
        for (float v : arr) put_f32(v);
        ++count;
    }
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
    if (type == q4::T_Q6_K) {
        return make_q6k_tensor(name, ne[0], ne[1]);
    }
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

std::string build_tiny_nc_gguf(const TempDir &dir, const std::string &pat, uint32_t E = 256, uint32_t NE = 8,
                               const std::string &fname = "") {
    const uint32_t NL = static_cast<uint32_t>(pat.size());
    const uint32_t FF = 128, H = 4, KVH = 1, HD = 32, Q_DIM = H * HD, KV_DIM = KVH * HD;
    const uint32_t G_NH = 4, G_QKD = 16, G_VD = 16, G_HH = 3, G_CK = 4;
    const uint32_t G_QK = G_NH * G_QKD, G_V = G_NH * G_VD;
    const uint32_t D_IH = 4, D_ID = 32;
    const uint32_t NEU = 2, EL = 32, EFF = 64, WR = 3, V = 64;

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
           "\"moe\":{\"expert_latent_dim\":32,\"shortcut_moe_pos1\":true},"
           "\"wide_residual\":{\"num_residuals\":3},\"mtp\":{\"depth\":0,\"n_layers\":0}}");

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
    auto add_moe = [&](const std::string &p) {
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        add_conn(p + "ffn_connection");
        ts.push_back(make_tensor(p + "shortcut_moe_reader.read_logit", {WR}, q4::T_F32));
        ts.push_back(make_tensor(p + "shortcut_moe_pre_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "gate.weight", {E, NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "router_biases", {NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "routed_expert_down_proj.weight", {E, EL}, q4::T_BF16));
        ts.push_back(make_tensor(p + "routed_expert_norm.weight", {EL}, q4::T_F32));
        ts.push_back(make_tensor(p + "routed_expert_up_proj.weight", {EL, E}, q4::T_BF16));
        ts.push_back(make_tensor(p + "experts.w1.weight", {EL, EFF, NE}, q4::T_MXFP4));
        ts.push_back(make_tensor(p + "experts.w2.weight", {EFF, EL, NE}, q4::T_MXFP4));
        ts.push_back(make_tensor(p + "shared_experts.w1.weight", {E, EFF}, q4::T_BF16));
        ts.push_back(make_tensor(p + "shared_experts.w2.weight", {EFF, E}, q4::T_BF16));
    };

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
            if (paired) add_moe(p);
        } else if (k == '*') {
            ts.push_back(make_tensor(p + "attention_norm.weight", {E}, q4::T_F32));
            add_conn(p + "attention_connection");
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
            if (paired) add_moe(p);
        } else if (k == '-') {
            ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
            add_conn(p + "ffn_connection");
            ts.push_back(make_tensor(p + "ffn.ffn.w1.weight", {E, FF}, q4::T_BF16));
            ts.push_back(make_tensor(p + "ffn.ffn.w2.weight", {FF, E}, q4::T_BF16));
        }
    }
    const std::string path = dir.file(fname.empty() ? ("nc_tiny_" + std::to_string(NL) + ".gguf") : fname);
    write_bytes(path, make_gguf(kv, ts));
    return path;
}

struct PixtralFixtureOpts {
    uint32_t patch = 4;
    uint32_t n_embd = 32;
    uint32_t n_head = 4;
    uint32_t n_ff = 64;
    uint32_t n_layer = 1;
    uint32_t n_out = 256;
    bool write_mean = false;
    std::vector<float> mean = {0.48145466f, 0.4578275f, 0.40821073f};
    bool write_std = false;
    std::vector<float> stdv = {0.26862954f, 0.26130258f, 0.27577711f};
    bool write_gelu_tanh = false;
    bool gelu_tanh = true;
    bool write_ids = false;
    int32_t img_id = 10;
    int32_t brk_id = 12;
    int32_t end_id = 13;
};

std::string build_real_pixtral_mmproj(const TempDir &dir, const std::string &name, const PixtralFixtureOpts &o) {
    const int64_t E = o.n_embd;
    const int64_t F = o.n_ff;
    const int64_t ps = o.patch;
    const int64_t O = o.n_out;
    const int64_t Hm = std::max<int64_t>(E, O);

    KvWriter kv;
    kv.str("general.architecture", "clip");
    kv.boolean("clip.has_vision_encoder", true);
    kv.str("clip.projector_type", "pixtral");
    kv.u32("clip.vision.embedding_length", o.n_embd);
    kv.u32("clip.vision.attention.head_count", o.n_head);
    kv.u32("clip.vision.feed_forward_length", o.n_ff);
    kv.u32("clip.vision.block_count", o.n_layer);
    kv.u32("clip.vision.projection_dim", o.n_out);
    kv.u32("clip.vision.image_size", o.patch * 8u);
    kv.u32("clip.vision.patch_size", o.patch);
    kv.u32("clip.vision.spatial_merge_size", 2u);
    kv.f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    if (o.write_mean) kv.f32_arr("clip.vision.image_mean", o.mean);
    if (o.write_std) kv.f32_arr("clip.vision.image_std", o.stdv);
    if (o.write_gelu_tanh) kv.boolean("nemochonk.vision_encoder.projector_gelu_tanh_approximate", o.gelu_tanh);
    if (o.write_ids) {
        kv.i32("nemochonk.vision_encoder.image_token_id", o.img_id);
        kv.i32("nemochonk.vision_encoder.image_break_token_id", o.brk_id);
        kv.i32("nemochonk.vision_encoder.image_end_token_id", o.end_id);
    }

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("vision_encoder.patch_conv.weight", {ps, ps, 3, E}, q4::T_F32));
    ts.push_back(make_tensor("vision_encoder.ln_pre.weight", {E}, q4::T_F32));
    for (uint32_t il = 0; il < o.n_layer; ++il) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(il) + ".";
        ts.push_back(make_tensor(p + "attention_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "attention.wq.weight", {E, E}, q4::T_F32));
        ts.push_back(make_tensor(p + "attention.wk.weight", {E, E}, q4::T_F32));
        ts.push_back(make_tensor(p + "attention.wv.weight", {E, E}, q4::T_F32));
        ts.push_back(make_tensor(p + "attention.wo.weight", {E, E}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "feed_forward.w1.weight", {E, F}, q4::T_F32));
        ts.push_back(make_tensor(p + "feed_forward.w2.weight", {F, E}, q4::T_F32));
        ts.push_back(make_tensor(p + "feed_forward.w3.weight", {E, F}, q4::T_F32));
    }
    ts.push_back(make_tensor("pre_mm_projector_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("patch_merger.merging_layer.weight", {4 * E, E}, q4::T_F32));
    ts.push_back(make_tensor("vision_language_adapter.w_in.weight", {E, Hm}, q4::T_F32));
    ts.push_back(make_tensor("vision_language_adapter.w_in.bias", {Hm}, q4::T_F32));
    ts.push_back(make_tensor("vision_language_adapter.w_out.weight", {Hm, O}, q4::T_F32));
    ts.push_back(make_tensor("vision_language_adapter.w_out.bias", {O}, q4::T_F32));

    const std::string path = dir.file(name);
    write_bytes(path, make_gguf(kv, ts));
    return path;
}

q4::rgb_image make_distinct_rect_image(int32_t w, int32_t h) {
    q4::rgb_image img;
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            img.rgb[idx + 0u] = static_cast<uint8_t>((15 + x * 9 + y * 3) & 0xff);
            img.rgb[idx + 1u] = static_cast<uint8_t>((40 + y * 13 + x * 2) & 0xff);
            img.rgb[idx + 2u] = static_cast<uint8_t>((220 - x * 7 + y * 5) & 0xff);
        }
    }
    return img;
}

void write_mmi1_single(const std::string &path, int64_t start, const q4::rgb_image &img) {
    std::vector<uint8_t> buf;
    auto push_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    };
    auto push_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
    };
    buf.insert(buf.end(), {'M', 'M', 'I', '1'});
    push_u32(1u);
    push_u64(static_cast<uint64_t>(start));
    push_u32(static_cast<uint32_t>(img.width));
    push_u32(static_cast<uint32_t>(img.height));
    buf.insert(buf.end(), img.rgb.begin(), img.rgb.end());
    write_bytes(path, buf);
}

// Configurable host mock q4_dev_ops supporting live vision encode, ExpertPool placement/demotion,
// disk staging rings, and failure injection (alloc fail, null device_ptr, zero free VRAM).
class MockHostDevOps final : public q4_dev_ops {
public:
    uint64_t total_vram         = 512ull << 20;
    bool     force_zero_free    = false;
    bool     integrated         = false;
    bool     null_device_ptr    = false;
    int      fail_host_after    = -1;
    int      fail_device_after  = -1;
    int      host_alloc_calls   = 0;
    int      device_alloc_calls = 0;
    uint64_t live_allocs        = 0;
    uint64_t live_device_bytes  = 0;
    uint64_t live_host_bytes    = 0;
    uint64_t double_frees       = 0;

    int n_devices() const override { return 1; }
    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index      = dev;
        di.backend    = "mock";
        di.name       = "MockHostDevOps";
        di.arch       = "mock32";
        di.integrated = integrated;
        di.mem_total  = total_vram;
        di.mem_free   = force_zero_free ? 0ull
                                        : (total_vram > live_device_bytes ? (total_vram - live_device_bytes) : 0ull);
        di.max_alloc  = 256ull << 20;
        return di;
    }

    void *alloc(int, size_t bytes, q4_mem kind) override {
        if (kind == q4_mem::host_mapped) {
            if (fail_host_after >= 0 && host_alloc_calls >= fail_host_after) {
                throw q4::error("MockHostDevOps: injected host_mapped alloc failure");
            }
            ++host_alloc_calls;
        } else if (kind == q4_mem::device) {
            if (fail_device_after >= 0 && device_alloc_calls >= fail_device_after) {
                throw q4::error("MockHostDevOps: injected device alloc failure");
            }
            ++device_alloc_calls;
        }
        const size_t n = std::max<size_t>(bytes, 16u);
        auto *p = new uint8_t[n]();
        allocs_[p] = {n, kind};
        ++live_allocs;
        if (kind == q4_mem::device) live_device_bytes += n;
        else live_host_bytes += n;
        return p;
    }

    void release(int, void *p, q4_mem) override {
        if (!p) return;
        auto it = allocs_.find(p);
        if (it == allocs_.end()) {
            ++double_frees;
            return;
        }
        if (it->second.second == q4_mem::device) live_device_bytes -= it->second.first;
        else live_host_bytes -= it->second.first;
        --live_allocs;
        delete[] static_cast<uint8_t *>(p);
        allocs_.erase(it);
    }

    void *device_ptr(void *host_mapped) const override {
        return null_device_ptr ? nullptr : host_mapped;
    }

    void copy(const q4_launch &, void *dst, const void *src, size_t n) override {
        if (n > 0) std::memmove(dst, src, n);
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0) std::memmove(dst, src, n);
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }
    int  event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 0; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    void mm(const q4_launch &, const q4a_mm &a) override {
        const int32_t n_in  = a.w.n_in;
        const int32_t n_out = a.w.n_out;
        const int32_t T     = a.T;
        std::vector<float> row(static_cast<size_t>(n_in));
        for (int32_t o = 0; o < n_out; ++o) {
            const uint8_t *wp = a.w.data + static_cast<size_t>(o) * a.w.row_bytes;
            if (a.w.type == q4::T_F32) {
                std::memcpy(row.data(), wp, static_cast<size_t>(n_in) * sizeof(float));
            } else {
                q4::dequantize_row(a.w.type, wp, row.data(), n_in);
            }
            for (int32_t t = 0; t < T; ++t) {
                const float *x = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.ldx);
                double acc = 0.0;
                for (int32_t i = 0; i < n_in; ++i) {
                    acc += static_cast<double>(row[static_cast<size_t>(i)]) * static_cast<double>(x[i]);
                }
                float v = static_cast<float>(acc);
                if (a.epi == q4_epi_scale) v *= a.alpha;
                a.y[static_cast<size_t>(t) * static_cast<size_t>(a.ldy) + static_cast<size_t>(o)] = v;
            }
        }
    }
    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void norm(const q4_launch &, const q4a_norm &a) override {
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *x = a.x + static_cast<size_t>(r) * static_cast<size_t>(a.ldx);
            float *y       = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            double sq = 0.0;
            for (int32_t i = 0; i < a.n; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(a.n)) + a.eps);
            const int32_t wg = std::max(1, a.w_groups);
            const float *w   = a.w ? (a.w + static_cast<size_t>(r % wg) * static_cast<size_t>(a.n)) : nullptr;
            for (int32_t i = 0; i < a.n; ++i) {
                float v = x[i] * inv;
                if (w) v *= w[i];
                v *= a.post;
                y[i] = v;
            }
        }
    }
    void rope(const q4_launch &, const q4a_rope &a) override {
        const int32_t half = a.n_rot / 2;
        const int32_t rpr  = std::max(1, a.rope_rows_per);
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *x = a.x + static_cast<size_t>(r) * static_cast<size_t>(a.ldx);
            float *y       = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            const float *c = a.rope + static_cast<size_t>(r / rpr) * static_cast<size_t>(a.rope_ld);
            for (int32_t i = 0; i < half; ++i) {
                const float cs = c[2 * i + 0], sn = c[2 * i + 1];
                const float x0 = x[i], x1 = x[i + half];
                y[i]        = x0 * cs - x1 * sn;
                y[i + half] = x0 * sn + x1 * cs;
            }
            for (int32_t i = a.n_rot; i < a.n; ++i) y[i] = x[i];
        }
    }
    void elem(const q4_launch &, const q4a_elem &a) override {
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *pa = a.a ? a.a + static_cast<size_t>(r) * static_cast<size_t>(a.lda) : nullptr;
            const float *pb = a.b ? a.b + static_cast<size_t>(r) * static_cast<size_t>(a.ldb) : nullptr;
            float *py       = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            for (int32_t i = 0; i < a.n; ++i) {
                switch (a.op) {
                    case q4_elem_copy: py[i] = pa[i]; break;
                    case q4_elem_scale: py[i] = pa[i] * a.alpha; break;
                    case q4_elem_add: py[i] = pa[i] + pb[i]; break;
                    case q4_elem_mul: py[i] = pa[i] * pb[i]; break;
                    case q4_elem_silu: py[i] = pa[i] / (1.0f + std::exp(-pa[i])); break;
                    case q4_elem_sigmoid: py[i] = 1.0f / (1.0f + std::exp(-pa[i])); break;
                    case q4_elem_swiglu: py[i] = (pa[i] / (1.0f + std::exp(-pa[i]))) * pb[i]; break;
                    case q4_elem_mul_sigmoid: py[i] = pa[i] / (1.0f + std::exp(-pb[i])); break;
                    default: break;
                }
            }
        }
    }
    void steer(const q4_launch &, const q4a_steer &) override {}
    void hc_up_mix(const q4_launch &, const q4a_hc &) override {}
    void hc_combine(const q4_launch &, const q4a_hc &) override {}
    void router(const q4_launch &, const q4a_router &) override {}
    void moe_count(const q4_launch &, const q4a_moe &) override {}
    void moe_scan(const q4_launch &, const q4a_moe &) override {}
    void moe_fill(const q4_launch &, const q4a_moe &) override {}
    void moe_up(const q4_launch &, const q4a_moe &) override {}
    void moe_down(const q4_launch &, const q4a_moe &) override {}
    void attn_prep(const q4_launch &, const q4a_attn_prep &) override {}
    void qsa_pool(const q4_launch &, const q4a_qsa &) override {}
    void qsa_score(const q4_launch &, const q4a_qsa &) override {}
    void qsa_topk(const q4_launch &, const q4a_qsa &) override {}
    void attn(const q4_launch &, const q4a_attn &) override {}
    void attn_merge(const q4_launch &, const q4a_attn &) override {}
    void gdn_conv(const q4_launch &, const q4a_gdn &) override {}
    void gdn_prep(const q4_launch &, const q4a_gdn &) override {}
    void gdn_scan(const q4_launch &, const q4a_gdn &) override {}
    void gdn_wy(const q4_launch &, const q4a_gdn &) override {}
    void gdn_out(const q4_launch &, const q4a_gdn &) override {}
    void ple_gate(const q4_launch &, const q4a_ple &) override {}
    void ple_conv(const q4_launch &, const q4a_ple &) override {}
    void embed(const q4_launch &, const q4a_head &) override {}
    void mtp_in(const q4_launch &, const q4a_head &) override {}
    void draft_pick(const q4_launch &, const q4a_head &) override {}
    void decode_rows(const q4_launch &, const q4a_mm &) override {}
    void selftest(const q4_launch &, const q4a_selftest &) override {}

private:
    std::unordered_map<void *, std::pair<size_t, q4_mem>> allocs_;
};

// Minimal recording backend for q4::serve_session GENI tests (records positions & pieces).
class RecordingVisionBackend final : public q4::backend {
public:
    struct RecordedCall {
        bool is_embd = false;
        std::vector<int32_t> tokens;
        std::vector<int32_t> pos;
        int64_t n = 0;
    };
    std::vector<RecordedCall> calls;
    uint32_t encode_calls = 0;
    uint32_t gpu_encodes  = 0;
    uint32_t cpu_encodes  = 0;

    RecordingVisionBackend(std::shared_ptr<const q4::mmproj> proj, MockHostDevOps &ops, uint32_t n_embd)
        : proj_(std::move(proj)), ops_(ops) {
        info_.name       = "mock";
        info_.n_vocab    = 64;
        info_.n_embd     = n_embd;
        info_.n_ctx      = 256;
        info_.n_seq_max  = 1;
        info_.n_threads  = 1;
        info_.kv_type    = "f16";
        info_.gpus       = 1;
        info_.embd_input = true;
        maya::vision::lend_config lcfg{};
        lcfg.device_free_bytes    = ops_.total_vram;
        lcfg.engine_reserve_bytes = 64ull << 20;
        lcfg.max_lend_bytes       = 256ull << 20;
        lender_ = std::make_unique<maya::vision::VisionLender>(lcfg);
        enc_    = std::make_unique<maya::vision::GpuVisionEncoder>(*proj_, ops_, 0, *lender_);
    }

    const q4::backend_info &info() const override { return info_; }
    q4::backend_memory memory() const override { return {}; }
    q4::backend_counters counters() const override { return {}; }

    int32_t seq_new() override { return 0; }
    void seq_free(int32_t) override {}
    void seq_clear(int32_t) override { pos_ = 0; }
    void seq_copy(int32_t, int32_t) override {}
    int64_t seq_len(int32_t) const override { return pos_; }
    q4::append_result append(int32_t, const q4::seq_input &in, const q4::append_options &opt) override {
        RecordedCall rc;
        rc.is_embd = (in.embd != nullptr);
        rc.n       = in.n;
        if (in.tokens) rc.tokens.assign(in.tokens, in.tokens + in.n);
        if (in.pos) rc.pos.assign(in.pos, in.pos + (rc.is_embd ? in.n * 4 : in.n));
        calls.push_back(std::move(rc));
        pos_ += in.n;
        if (opt.logits != q4::logits_mode::none && opt.logits_out) {
            opt.logits_out->assign(info_.n_vocab, 0.0f);
            (*opt.logits_out)[5] = 10.0f;
        }
        q4::append_result ar{};
        ar.n_done = in.n;
        for (int64_t p : opt.snap_at) {
            if (p <= pos_) {
                const int32_t rid = next_rp_++;
                rps_[rid] = p;
                ar.snaps.push_back(q4::restore_point{rid, p, 16u});
            }
        }
        return ar;
    }
    q4::restore_point rp_take(int32_t) override {
        const int32_t rid = next_rp_++;
        rps_[rid] = pos_;
        return q4::restore_point{rid, pos_, 16u};
    }
    void rp_free(int32_t rp) override { rps_.erase(rp); }
    void seq_restore(int32_t, int32_t rp) override {
        auto it = rps_.find(rp);
        if (it != rps_.end()) pos_ = it->second;
    }
    uint64_t vision_lend_cap() const override { return lender_->available() + lender_->lent_bytes(); }
    uint64_t vision_lend(uint64_t req) override { return lender_->lend(req); }
    uint64_t vision_reclaim(uint64_t req) override { return lender_->reclaim(req); }
    bool vision_encode_image(const q4::rgb_image &picture, int32_t p0, q4::vision_output &out,
                             const std::atomic<bool> *cancel = nullptr) override {
        ++encode_calls;
        std::string err;
        if (!enc_->encode_image(picture, p0, out, &err, cancel)) return false;
        if (enc_->last_encode_used_gpu()) ++gpu_encodes;
        else ++cpu_encodes;
        return true;
    }

private:
    q4::backend_info info_{};
    std::shared_ptr<const q4::mmproj> proj_;
    MockHostDevOps &ops_;
    std::unique_ptr<maya::vision::VisionLender> lender_;
    std::unique_ptr<maya::vision::GpuVisionEncoder> enc_;
    int64_t pos_ = 0;
    int32_t next_rp_ = 1;
    std::unordered_map<int32_t, int64_t> rps_;
};

// -----------------------------------------------------------------------------
// Test 1: Findings 01 & 07 - NCEPROF1 20B/24B/MTP, bad lengths, CRC, auto vs
// explicit env precedence, zero-hit middle MoE layer, stage split, width check.
// -----------------------------------------------------------------------------
void test_nceprof1_and_layer_mapping(const TempDir &dir) {
    // 1a. Legacy 20-byte NCEPROF1 without MTP (40 * 512 = 163,860 B) & with MTP (167,956 B).
    auto write_legacy_20b = [](const std::string &path, uint32_t nl, uint32_t ne, uint32_t has_mtp,
                               const std::vector<uint64_t> &body) {
        std::vector<uint8_t> raw;
        raw.insert(raw.end(), {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'});
        auto put32 = [&](uint32_t v) {
            for (int b = 0; b < 4; ++b) raw.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
        };
        auto put64 = [&](uint64_t v) {
            for (int b = 0; b < 8; ++b) raw.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff));
        };
        put32(nl);
        put32(ne);
        put32(has_mtp);
        for (uint64_t x : body) put64(x);
        write_bytes(path, raw);
    };

    {
        std::vector<uint64_t> body(40u * 512u, 0u);
        body[1u * 512u + 7u]  = 999u;
        body[39u * 512u + 3u] = 42u;
        const std::string p20 = dir.file("legacy_no_mtp.nc_eprof");
        write_legacy_20b(p20, 40u, 512u, 0u, body);
        CHECK(std::filesystem::file_size(p20) == 163860u, "20-byte NCEPROF1 w/o MTP exact size 163,860 B");
        maya::exec::NcExpertProfile prof;
        CHECK(maya::exec::load_nceprof1_file(p20, prof), "load_nceprof1_file accepts 20-byte w/o MTP");
        CHECK(prof.n_layer == 40u && prof.n_expert == 512u && !prof.has_mtp && prof.mtp_counts.empty(),
              "20-byte NCEPROF1 w/o MTP parsed cleanly");
        CHECK(prof.counts[1u * 512u + 7u] == 999u && prof.counts[39u * 512u + 3u] == 42u,
              "20-byte NCEPROF1 w/o MTP counts preserved");
    }
    {
        std::vector<uint64_t> body(41u * 512u, 0u);
        body[0u * 512u + 5u]  = 777u;
        body[40u * 512u + 9u] = 12345u;
        const std::string p20m = dir.file("legacy_with_mtp.nc_eprof");
        write_legacy_20b(p20m, 40u, 512u, 1u, body);
        CHECK(std::filesystem::file_size(p20m) == 167956u, "20-byte NCEPROF1 w/ MTP exact size 167,956 B");
        maya::exec::NcExpertProfile prof;
        CHECK(maya::exec::load_nceprof1_file(p20m, prof), "load_nceprof1_file accepts 20-byte w/ MTP");
        CHECK(prof.n_layer == 40u && prof.n_expert == 512u && prof.has_mtp,
              "20-byte NCEPROF1 w/ MTP sets has_mtp=true");
        CHECK(prof.counts.size() == 40u * 512u && prof.mtp_counts.size() == 512u,
              "20-byte NCEPROF1 w/ MTP keeps MTP row separate");
        CHECK(prof.counts[5u] == 777u && prof.mtp_counts[9u] == 12345u,
              "20-byte NCEPROF1 w/ MTP trunk & MTP counts preserved");
    }

    // 1b. 24-byte CRC32C round-trip & CRC mismatch rejection.
    {
        maya::exec::NcExpertProfile orig;
        orig.n_layer  = 4;
        orig.n_expert = 8;
        orig.counts.assign(32u, 1u);
        orig.counts[10u] = 555u;
        const std::string p24 = dir.file("v24.nc_eprof");
        CHECK(maya::exec::save_nceprof1_file(p24, orig), "save_nceprof1_file writes 24-byte CRC32C");
        CHECK(std::filesystem::file_size(p24) == 24u + 32u * 8u, "24-byte CRC32C NCEPROF1 exact size");
        maya::exec::NcExpertProfile loaded;
        CHECK(maya::exec::load_nceprof1_file(p24, loaded), "load_nceprof1_file accepts 24-byte CRC32C");
        CHECK(loaded.n_layer == 4u && loaded.n_expert == 8u && !loaded.has_mtp && loaded.counts[10u] == 555u,
              "24-byte CRC32C round-trip matches");

        // Flip a payload byte -> CRC mismatch must fail.
        std::vector<uint8_t> corrupt;
        {
            std::ifstream in(p24, std::ios::binary);
            corrupt.assign(std::istreambuf_iterator<char>(in), {});
        }
        corrupt.back() ^= 0x55u;
        const std::string pbad_crc = dir.file("v24_bad_crc.nc_eprof");
        write_bytes(pbad_crc, corrupt);
        maya::exec::NcExpertProfile bad_out;
        CHECK(!maya::exec::load_nceprof1_file(pbad_crc, bad_out), "24-byte NCEPROF1 CRC mismatch rejected");
    }

    // 1c. Bad lengths, bad has_mtp, and huge declared dimensions rejected BEFORE reading body.
    {
        maya::exec::NcExpertProfile bad_out;
        const std::string p_bad_mtp = dir.file("bad_has_mtp.nc_eprof");
        write_legacy_20b(p_bad_mtp, 2u, 4u, 2u, std::vector<uint64_t>(8u, 1u));
        CHECK(!maya::exec::load_nceprof1_file(p_bad_mtp, bad_out), "20-byte NCEPROF1 rejects has_mtp==2");

        const std::string p_trunc = dir.file("trunc.nc_eprof");
        write_legacy_20b(p_trunc, 40u, 512u, 0u, std::vector<uint64_t>(10u, 1u));
        CHECK(!maya::exec::load_nceprof1_file(p_trunc, bad_out),
              "20-byte NCEPROF1 rejects truncated file before reading full body");

        const std::string p_huge = dir.file("huge_hdr.nc_eprof");
        write_legacy_20b(p_huge, 1000000u, 1000000u, 0u, std::vector<uint64_t>(1u, 1u));
        CHECK(!maya::exec::load_nceprof1_file(p_huge, bad_out),
              "huge header dimensions rejected before allocation/read");
    }

    // 1d. Finding 07: Full-model ProfileLayerMap with zero-hit middle MoE layer + stage split + MTP + width check.
    {
        // Pattern: M (0), - (1), M+E (2,3), M+E (4,5), *+E (6,7), - (8)
        // Logical rows: 0->M(0), 1->M+E(2), 2->M+E(4), 3->*+E(6)
        const std::string pat = "M-MEME*E-";
        const auto build_map = [&]() {
            maya::exec::ExpertPoolPolicy::ProfileLayerMap m;
            uint32_t log_idx = 0;
            for (uint32_t il = 0; il < pat.size(); ++il) {
                const char k = pat[il];
                if (k == 'E') continue;
                if (k == 'M' || k == '*') {
                    m.phys_to_logical[il] = log_idx;
                    ++log_idx;
                }
            }
            m.logical_layers  = log_idx;
            m.physical_layers = static_cast<uint32_t>(pat.size());
            m.mtp_phys_layer  = static_cast<uint32_t>(pat.size());
            return m;
        };
        const auto pmap = build_map();
        CHECK(pmap.logical_layers == 4u, "pattern M-MEME*E- has 4 logical attention/MoE blocks");

        // Write the 20-byte legacy profile with MTP + zero-hit middle MoE layer (logical row 2 -> phys 4) to disk
        // and verify ExpertPoolPolicy::load_profile + ProfileLayerMap maps stage 1 cleanly!
        std::vector<uint64_t> body(5u * 4u, 0u);
        body[1u * 4u + 2u] = 500u;  // phys 2, expert 2 hottest
        // logical row 2 (phys 4): ALL ZERO HITS!
        body[3u * 4u + 3u] = 900u;  // phys 6, expert 3 hottest
        body[4u * 4u + 0u] = 10u;
        body[4u * 4u + 1u] = 800u;  // MTP expert 1 hottest
        body[4u * 4u + 2u] = 20u;
        body[4u * 4u + 3u] = 30u;
        const std::string p_stage = dir.file("stage1_zero_hit.nc_eprof");
        write_legacy_20b(p_stage, 4u, 4u, 1u, body);

        // Stage 1 only holds physical layers [4, 9) -> phys 4 (zero-hit), phys 6 (row 3), and MTP (phys 9)!
        maya::exec::ExpertPoolPolicy pol;
        pol.add_group(maya::exec::ExpertPoolPolicy::GroupSpec{4u, 4u, 8192u});
        pol.add_group(maya::exec::ExpertPoolPolicy::GroupSpec{6u, 4u, 8192u});
        pol.add_group(maya::exec::ExpertPoolPolicy::GroupSpec{9u, 4u, 8192u});  // MTP
        pol.set_profile_layer_map(pmap);
        const auto scores = pol.load_profile(p_stage);
        CHECK(scores.size() == 12u, "stage 1 scores covers 3 groups x 4 experts");
        // Group 0 (phys 4) had 0 hits -> score 0; Group 1 (phys 6) MUST get row 3's score (900 on expert 3), NOT shifted!
        CHECK(scores[0u * 4u + 3u] == 0u, "zero-hit middle MoE layer (phys 4) stays at score 0");
        CHECK(scores[1u * 4u + 3u] == 900u, "stage-split phys 6 maps accurately to logical row 3 (no shift)");
        CHECK(scores[2u * 4u + 1u] == 800u, "MTP layer maps independently to mtp_counts");

        // Width mismatch MUST throw instead of silently truncating.
        const std::string p_badw = dir.file("bad_width.nc_eprof");
        write_legacy_20b(p_badw, 4u, 8u, 0u, std::vector<uint64_t>(32u, 1u));
        bool threw = false;
        try { (void) pol.load_profile(p_badw); } catch (const std::exception &) { threw = true; }
        CHECK(threw, "load_profile rejects mismatched n_expert width");

        // Finding 07: Partial physical-length profile (longer than stage 0 slice, shorter than full physical_layers=9)
        // MUST be rejected uniformly by BOTH stage 0 AND stage 1 (no partial-stage acceptance!).
        const std::string p_partial = dir.file("partial_phys_7.nc_eprof");
        write_legacy_20b(p_partial, 7u, 4u, 0u, std::vector<uint64_t>(7u * 4u, 1u));
        maya::exec::ExpertPoolPolicy pol_st0;
        pol_st0.add_group(maya::exec::ExpertPoolPolicy::GroupSpec{2u, 4u, 8192u});
        pol_st0.set_profile_layer_map(pmap);
        bool st0_threw = false, st1_threw = false;
        try { (void) pol_st0.load_profile(p_partial); } catch (const std::exception &) { st0_threw = true; }
        try { (void) pol.load_profile(p_partial); } catch (const std::exception &) { st1_threw = true; }
        CHECK(st0_threw && st1_threw,
              "partial physical-length profile (7 vs 9 physical_layers) rejected by BOTH stage 0 and stage 1");

        // Full physical-length profile (n_layer == physical_layers == 9, has_mtp=1) accepted by BOTH stages.
        std::vector<uint64_t> full_body(10u * 4u, 0u);
        full_body[2u * 4u + 1u] = 444u;
        full_body[6u * 4u + 2u] = 777u;
        full_body[9u * 4u + 3u] = 999u;
        const std::string p_full_phys = dir.file("full_phys_9.nc_eprof");
        write_legacy_20b(p_full_phys, 9u, 4u, 1u, full_body);
        const auto s_st0 = pol_st0.load_profile(p_full_phys);
        const auto s_st1 = pol.load_profile(p_full_phys);
        CHECK(s_st0[1u] == 444u && s_st1[1u * 4u + 2u] == 777u && s_st1[2u * 4u + 3u] == 999u,
              "full physical-length profile (9 == physical_layers + MTP) accepted accurately on both stages");
    }

    // 1e. Auto-discovered corrupt/missing sidecar warns & falls back; explicit missing/corrupt profile & env fail hard.
    {
        const std::string corrupt_prof = dir.file("corrupt.nc_eprof");
        write_bytes(corrupt_prof, {'B', 'A', 'D', '!'});
        const std::string missing_prof = dir.file("does_not_exist_explicit.nc_eprof");

        std::vector<uint8_t> dummy_w(4u * 4096u, 0x33u);
        q4::gguf_tensor w1{};
        w1.type   = q4::T_F32;
        w1.n_dims = 3;
        w1.ne[0]  = 32;
        w1.ne[1]  = 32;
        w1.ne[2]  = 4;
        w1.data   = dummy_w.data();
        w1.nbytes = dummy_w.size();
        q4::gguf_tensor w2 = w1;

        MockHostDevOps ops;
        q4_launch launch{0, q4_queue_compute, {}};
        // Auto-discovered corrupt & missing profile -> must NOT throw!
        for (const std::string &ap : {corrupt_prof, missing_prof}) {
            maya::exec::ExpertPool pool;
            pool.register_group(0u, 4u, {&w1, &w2});
            pool.finalize(ops, 0, launch, /*reserve_bytes=*/0u, ap,
                          /*vram_override=*/128ull << 20, /*ram_override=*/0u, {}, {}, nullptr,
                          /*profile_is_auto=*/true);
            CHECK(pool.is_finalized() && pool.stats().vram_experts == 4u,
                  "unusable auto-discovered profile falls back cleanly to default placement");
            pool.release();
        }
        // Explicit corrupt OR missing profile -> MUST throw hard!
        for (const std::string &ep : {corrupt_prof, missing_prof}) {
            maya::exec::ExpertPool pool;
            pool.register_group(0u, 4u, {&w1, &w2});
            bool threw = false;
            try {
                pool.finalize(ops, 0, launch, 0u, ep, 128ull << 20, 0u, {}, {}, nullptr,
                              /*profile_is_auto=*/false);
            } catch (const std::exception &) {
                threw = true;
            }
            CHECK(threw, "explicit corrupt or missing --profile fails hard");
            pool.release();
        }
        // MAYA_Q4_EXPERT_PROFILE env precedence (missing or corrupt) stays hard.
        for (const std::string &ep : {corrupt_prof, missing_prof}) {
            ScopedEnv env_guard("MAYA_Q4_EXPERT_PROFILE", ep.c_str());
            maya::exec::ExpertPool pool;
            pool.register_group(0u, 4u, {&w1, &w2});
            bool threw = false;
            try {
                pool.finalize(ops, 0, launch, 0u, "", 128ull << 20, 0u, {}, {}, nullptr,
                              /*profile_is_auto=*/false);
            } catch (const std::exception &) {
                threw = true;
            }
            CHECK(threw, "explicit MAYA_Q4_EXPERT_PROFILE env fails hard on corrupt or missing path");
            pool.release();
        }
        CHECK(ops.live_allocs == 0u && ops.double_frees == 0u, "zero leaks after profile tests");
    }
}

// -----------------------------------------------------------------------------
// Test 2: Findings 02, 04, 05, 06, 08, 15 - Budget delta, external_coverage,
// --ram-gb 0 late demotions, SharedRamBudget across 2 stages, partial pinning
// reconciliation, disk ring pre-budget/bounded execution/alloc-fail safety,
// contiguous W1/W2 demotion scoring, and prefill chunk gating.
// -----------------------------------------------------------------------------
void test_budget_ram_disk_and_demotion() {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kGiB = 1ull << 30;

    // 2a. Finding 06: Vary ONLY runtime_headroom_bytes -> identical effective_reserve_bytes, exact -delta on usable_vram_bytes.
    {
        q4_dev_info di{};
        di.backend    = "cuda";
        di.integrated = false;
        di.mem_total  = 32u * kGiB;
        di.mem_free   = 29u * kGiB;
        q4::os::memory_info mi{};
        mi.ram_total           = 64u * kGiB;
        mi.ram_available       = 48u * kGiB;
        mi.ram_available_known = true;

        maya::exec::ExternalVramReserve e0{};
        e0.user_reserve_bytes     = 24u * kGiB;
        e0.runtime_headroom_bytes = 256u * kMiB;
        maya::exec::ExternalVramReserve e1 = e0;
        e1.runtime_headroom_bytes += 128u * kMiB;

        const auto b0 = maya::exec::compute_vram_budget(di, mi, e0);
        const auto b1 = maya::exec::compute_vram_budget(di, mi, e1);
        CHECK(b0.effective_reserve_bytes == b1.effective_reserve_bytes,
              "varying only runtime_headroom_bytes leaves late effective_reserve_bytes identical");
        CHECK(b0.usable_vram_bytes - b1.usable_vram_bytes == 128u * kMiB,
              "varying only runtime_headroom_bytes reduces initial usable_vram_bytes by exact delta");

        // external_coverage must NOT double-eliminate driver_margin_bytes on initial placement.
        // Note: di.mem_total - di.mem_free = 3 GiB external usage.
        maya::exec::ExternalVramReserve ec{};
        ec.user_reserve_bytes            = 4u * kGiB;
        ec.reserve_covers_external       = true;
        ec.use_env_covers_flag           = false;
        ec.runtime_headroom_bytes        = 256u * kMiB;
        const auto bc = maya::exec::compute_vram_budget(di, mi, ec);
        CHECK(bc.driver_margin_bytes > 0u, "external_coverage preserves non-zero driver_margin_bytes");
        const uint64_t expect_usable = di.mem_free - bc.effective_reserve_bytes - ec.runtime_headroom_bytes;
        CHECK(bc.usable_vram_bytes == expect_usable,
              "external_coverage usable_vram_bytes = free - effective_reserve - runtime_headroom (no double elimination)");
    }

    // Helper: create F32 expert weights [n_in=64, n_out=64, n_expert=8] -> 16 KiB per matrix, 32 KiB per pair.
    constexpr uint32_t kE = 64u, kNE = 8u;
    const size_t mat_bytes = static_cast<size_t>(kE) * kE * sizeof(float);
    std::vector<float> w1_data(static_cast<size_t>(kNE) * kE * kE);
    std::vector<float> w2_data(static_cast<size_t>(kNE) * kE * kE);
    for (size_t i = 0; i < w1_data.size(); ++i) {
        w1_data[i] = static_cast<float>(0.05 * unit_of(101u, i));
        w2_data[i] = static_cast<float>(0.05 * unit_of(202u, i));
    }
    auto make_3d = [&](float *ptr) {
        q4::gguf_tensor t{};
        t.type   = q4::T_F32;
        t.n_dims = 3;
        t.ne[0]  = kE;
        t.ne[1]  = kE;
        t.ne[2]  = kNE;
        t.data   = reinterpret_cast<const uint8_t *>(ptr);
        t.nbytes = static_cast<uint64_t>(kNE) * mat_bytes;
        return t;
    };
    const q4::gguf_tensor t_w1 = make_3d(w1_data.data());
    const q4::gguf_tensor t_w2 = make_3d(w2_data.data());
    const q4_launch launch{0, q4_queue_compute, {}};

    // 2b. Finding 04: Zero host cap (--ram-gb 0) enforced on initial placement AND late demotion.
    {
        MockHostDevOps ops;
        maya::exec::ExpertPool pool;
        pool.register_group(0u, kNE, {&t_w1, &t_w2});
        pool.register_group(1u, kNE, {&t_w1, &t_w2});
        auto budget = std::make_shared<maya::exec::SharedRamBudget>(0u, 64u * kGiB);
        pool.set_shared_ram_budget(budget);
        pool.set_ram_budget_cap(0u);
        // VRAM fits ~1 group (256 KiB), second group must go to Disk, NOT RAM.
        pool.finalize(ops, 0, launch, /*reserve_bytes=*/0u, "", /*vram_override=*/320u * 1024u, /*ram_override=*/0u);
        const auto s0 = pool.stats();
        CHECK(s0.ram_experts == 0u && s0.ram_bytes == 0u && s0.disk_experts > 0u,
              "--ram-gb 0 places 0 RAM experts and uses Disk tier");
        // Late demotion under --ram-gb 0 MUST NOT acquire any RAM experts!
        (void) pool.demote_cold_vram_experts(ops, launch, 128u * 1024u);
        const auto s1 = pool.stats();
        CHECK(s1.ram_experts == 0u && s1.ram_bytes == 0u && budget->used_bytes() == 0u,
              "late demotion under --ram-gb 0 keeps ram_experts==0 and ram_bytes==0");
        pool.release();
        CHECK(ops.live_allocs == 0u && ops.double_frees == 0u, "zero leaks after --ram-gb 0 test");
    }

    // 2c. Finding 04: SharedRamBudget across 2 stages caps combined RAM across both pools.
    {
        MockHostDevOps ops;
        const uint64_t cap = 300u * 1024u;  // Enough for ~1 group of 8 pairs (~256 KiB), NOT 2 groups (~512 KiB)!
        auto shared = std::make_shared<maya::exec::SharedRamBudget>(cap, 64u * kGiB);
        maya::exec::ExpertPool p0, p1;
        p0.register_group(0u, kNE, {&t_w1, &t_w2});
        p1.register_group(1u, kNE, {&t_w1, &t_w2});
        p0.set_shared_ram_budget(shared);
        p1.set_shared_ram_budget(shared);
        p0.set_ram_budget_cap(cap);
        p1.set_ram_budget_cap(cap);
        // Tiny VRAM -> forces offload to RAM/Disk across both pools.
        p0.finalize(ops, 0, launch, 0u, "", 64u * 1024u, cap);
        p1.finalize(ops, 0, launch, 0u, "", 64u * 1024u, cap);
        const uint64_t combined_ram = p0.stats().ram_bytes + p1.stats().ram_bytes;
        CHECK(combined_ram <= cap, "SharedRamBudget caps combined RAM bytes across 2 stages");
        CHECK(shared->used_bytes() <= cap, "SharedRamBudget tracked usage stays <= cap");
        CHECK(p1.stats().disk_experts > 0u, "second stage spills excess experts to Disk once shared RAM cap fills");
        p0.release();
        p1.release();
        CHECK(shared->used_bytes() == 0u && shared->aux_pinned_bytes() == 0u &&
              ops.live_allocs == 0u && ops.double_frees == 0u,
              "SharedRamBudget returns all bytes on pool release");
    }

    // 2c2. Finding 04: Physical OS pin budget accounts for PinnedStager (2x16MiB) AND temporary selection buffers.
    {
        // Tight OS pin cap (< 32 MiB) prevents PinnedStager from breaching physical pin limit,
        // while a >= 32 MiB OS pin cap records the 32 MiB peak during finalize and releases cleanly after.
        std::vector<uint8_t> big_w(64u * kMiB, 0x11u);
        q4::gguf_tensor t_big{};
        t_big.type   = q4::T_F32;
        t_big.n_dims = 3;
        t_big.ne[0]  = 1024;
        t_big.ne[1]  = 1024;
        t_big.ne[2]  = 16;  // 16 * 4 MiB = 64 MiB -> triggers PinnedStager enable (>= 64 MiB)
        t_big.data   = big_w.data();
        t_big.nbytes = big_w.size();

        {
            MockHostDevOps ops;
            ops.total_vram = 512u * kMiB;
            const uint64_t tight_os_cap = 8u * kMiB;
            auto shared = std::make_shared<maya::exec::SharedRamBudget>(tight_os_cap, tight_os_cap);
            maya::exec::ExpertPool pool;
            pool.register_group(0u, 16u, {&t_big});
            pool.set_shared_ram_budget(shared);
            pool.finalize(ops, 0, launch, 0u, "", 128u * kMiB, 0u);
            CHECK(shared->peak_pinned_bytes() <= tight_os_cap,
                  "PinnedStager respects tight OS pin cap (never exceeds 8 MiB physical limit)");
            CHECK(shared->aux_pinned_bytes() == 0u, "aux_pinned_bytes == 0 after finalize");
            pool.release();
            CHECK(ops.live_allocs == 0u && ops.double_frees == 0u, "zero leaks after tight PinnedStager test");
        }
        {
            MockHostDevOps ops;
            ops.total_vram = 512u * kMiB;
            const uint64_t cap64 = 64u * kMiB;
            auto shared = std::make_shared<maya::exec::SharedRamBudget>(cap64, cap64);
            maya::exec::ExpertPool pool;
            pool.register_group(0u, 16u, {&t_big});
            pool.set_shared_ram_budget(shared);
            pool.finalize(ops, 0, launch, 0u, "", 128u * kMiB, 0u);
            CHECK(shared->peak_pinned_bytes() >= 32u * kMiB && shared->peak_pinned_bytes() <= cap64,
                  "PinnedStager 2x16MiB buffers are charged against SharedRamBudget peak_pinned_bytes");
            CHECK(shared->aux_pinned_bytes() == 0u, "PinnedStager releases 32 MiB aux pin charge on finalize exit");
            pool.release();
            CHECK(ops.live_allocs == 0u && ops.double_frees == 0u, "zero leaks after accounted PinnedStager test");
        }
        // Selection buffers in run_gpu_disk_staged are charged to aux_pinned_bytes when OS pin cap allows,
        // and fall back cleanly to pageable host buffers when OS pin cap is tight (e.g. 16 B).
        {
            MockHostDevOps ops;
            const uint64_t tiny_os_cap = 16u;  // Too small for 256-byte aligned pinned sel buffer!
            auto shared = std::make_shared<maya::exec::SharedRamBudget>(0u, tiny_os_cap);
            maya::exec::ExpertPool pool;
            pool.register_group(0u, kNE, {&t_w1, &t_w2});
            pool.set_shared_ram_budget(shared);
            pool.set_ram_budget_cap(0u);
            pool.finalize(ops, 0, launch, 0u, "", 48u * 1024u, 0u);
            const std::vector<int32_t> sel = {0, 1, 2};
            bool ran = pool.run_gpu_disk_staged(
                ops, launch, 0u, sel.data(), sel.size(), 1u,
                [&](const int32_t *, const std::vector<q4_wdesc> &, bool) {});
            CHECK(ran, "run_gpu_disk_staged succeeds with pageable fallback when OS pin cap is exhausted");
            CHECK(shared->peak_pinned_bytes() <= tiny_os_cap,
                  "selection buffers never breach SharedRamBudget physical OS pin cap");
            pool.release();
            CHECK(ops.live_allocs == 0u && ops.double_frees == 0u, "zero leaks after selection pin-cap test");
        }
    }

    // 2d. Findings 02 & 14(1): Partial host pinned-slab failure reconciliation + ACTUAL W1/W2 execution
    //     of the first unplaced pair against CPU reference before and after reset_cold!
    {
        MockHostDevOps ops;
        // Allow ONLY 1 host_mapped allocation (for group 0's first slab), then fail host allocs for group 1!
        ops.fail_host_after = 1;
        maya::exec::ExpertPool pool;
        pool.register_group(0u, kNE, {&t_w1, &t_w2});
        pool.register_group(1u, kNE, {&t_w1, &t_w2});
        pool.finalize(ops, 0, launch, 0u, "", 64u * 1024u, 64u * kMiB);
        const auto st = pool.stats();
        CHECK(pool.is_finalized(), "partial host pinning failure still finalizes cleanly");
        CHECK(st.disk_experts > 0u, "unplaced RAM pairs reconciled to Disk tier");
        int32_t first_unplaced_g = -1, first_unplaced_e = -1;
        for (uint32_t g = 0; g < 2u; ++g) {
            for (uint32_t e = 0; e < kNE; ++e) {
                const auto tier = pool.policy().tier(g, e);
                const int32_t sl = pool.policy().slot(g, e);
                if (tier == maya::exec::ExpertTier::Disk) {
                    CHECK(sl == -1, "reconciled Disk pair has slot == -1");
                    if (first_unplaced_g < 0) {
                        first_unplaced_g = static_cast<int32_t>(g);
                        first_unplaced_e = static_cast<int32_t>(e);
                    }
                } else {
                    CHECK(sl >= 0, "VRAM/RAM pair has valid non-negative slot");
                }
            }
        }
        CHECK(first_unplaced_g >= 0 && first_unplaced_e >= 0, "located first unplaced pair moved to Disk");

        // Route the first unplaced pair through ACTUAL W1 and W2 via run_gpu_disk_staged and verify output == CPU ref!
        std::vector<float> x_in(kE);
        for (uint32_t i = 0; i < kE; ++i) x_in[i] = static_cast<float>(0.25 * unit_of(555u, i));
        auto cpu_ref_expert = [&](uint32_t e) {
            const float *w1e = w1_data.data() + static_cast<size_t>(e) * kE * kE;
            const float *w2e = w2_data.data() + static_cast<size_t>(e) * kE * kE;
            std::vector<float> h1(kE, 0.0f), y(kE, 0.0f);
            for (uint32_t o = 0; o < kE; ++o) {
                double acc = 0.0;
                for (uint32_t i = 0; i < kE; ++i) acc += static_cast<double>(w1e[o * kE + i]) * x_in[i];
                h1[o] = static_cast<float>(acc);
            }
            for (uint32_t o = 0; o < kE; ++o) {
                double acc = 0.0;
                for (uint32_t i = 0; i < kE; ++i) acc += static_cast<double>(w2e[o * kE + i]) * h1[i];
                y[o] = static_cast<float>(acc);
            }
            return y;
        };
        auto run_pair_w1_w2 = [&](uint32_t g, int32_t e_id) {
            std::vector<float> h1(kE, 0.0f), y_out(kE, 0.0f);
            const int32_t sel_one[1] = {e_id};
            bool ok = pool.run_gpu_disk_staged(
                ops, launch, g, sel_one, 1u, 1u,
                [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &ws, bool) {
                    CHECK(ws.size() == 2u && d_sel_use[0] == e_id, "W1/W2 dispatch received exact unplaced expert id");
                    const uint8_t *p1 = ws[0].experts[e_id];
                    const uint8_t *p2 = ws[1].experts[e_id];
                    CHECK(p1 != nullptr && p2 != nullptr, "staged unplaced pair has non-null W1 and W2 pointers");
                    q4a_mm m1{};
                    m1.w = ws[0]; m1.w.data = p1; m1.w.experts = nullptr;
                    m1.x = x_in.data(); m1.y = h1.data(); m1.T = 1; m1.ldx = kE; m1.ldy = kE;
                    ops.mm(launch, m1);
                    q4a_mm m2{};
                    m2.w = ws[1]; m2.w.data = p2; m2.w.experts = nullptr;
                    m2.x = h1.data(); m2.y = y_out.data(); m2.T = 1; m2.ldx = kE; m2.ldy = kE;
                    ops.mm(launch, m2);
                });
            CHECK(ok, "run_gpu_disk_staged executed unplaced pair cleanly");
            return y_out;
        };

        const auto y_ref = cpu_ref_expert(static_cast<uint32_t>(first_unplaced_e));
        const auto y_pre = run_pair_w1_w2(static_cast<uint32_t>(first_unplaced_g), first_unplaced_e);
        CHECK(strict_max_abs_diff(y_ref, y_pre, kE) < 1e-5f,
              "first unplaced pair routed through actual W1 and W2 matches CPU reference");

        // reset_cold() must keep reconciled Disk placements (never revive unallocated RAM slots!) AND still route W1/W2!
        pool.reset_cold(ops, launch);
        for (uint32_t g = 0; g < 2u; ++g) {
            for (uint32_t e = 0; e < kNE; ++e) {
                if (pool.policy().tier(g, e) == maya::exec::ExpertTier::Disk) {
                    CHECK(pool.policy().slot(g, e) == -1, "reset_cold preserves reconciled Disk slot == -1");
                }
            }
        }
        const auto y_post = run_pair_w1_w2(static_cast<uint32_t>(first_unplaced_g), first_unplaced_e);
        CHECK(strict_max_abs_diff(y_ref, y_post, kE) < 1e-5f,
              "first unplaced pair after reset_cold matches CPU reference through actual W1 and W2");
        pool.release();
        CHECK(ops.live_allocs == 0u && ops.double_frees == 0u, "zero leaks after partial host pinning reconciliation");
    }

    // 2e. Findings 05, 06, 14(1): Exact per-row summation order across disk/RAM/VRAM batches,
    //     strong replacement safety with live ring preservation + output comparison + retry,
    //     and live VRAM reserve floor checks (free == reserve, simultaneous peak, selection buffer).
    {
        // (i) Exact per-row left-to-right reduction order across mixed RAM + Disk overflow with 1-slot ring:
        // Expert 0 -> RAM (+1.0f), Expert 1 -> RAM (+1.0f), Experts 2..7 -> Disk:
        // Expert 2 contributes +1.0f, Expert 3 contributes +16777216.0f (2^24).
        // Row 0: [disk 2 (+1), RAM 0 (+1), disk 3 (+2^24)] -> exact ((1 + 1) + 2^24) = 16777218.0f, emitted [2, 0, 3]!
        // Row 1: [disk 2 (+1), disk 3 (+2^24), RAM 0 (+1)] -> exact ((1 + 2^24) + 1) = 16777216.0f, emitted [2, 3, 0]!
        //   (Buggy RAM-first ordering would compute ((1 + 1) + 2^24) = 16777218.0f on Row 1!)
        // Row 2: [RAM 0 (+1), disk 2 (+1), RAM 1 (+1), disk 3 (+2^24)] -> exact (((1 + 1) + 1) + 2^24) = 16777218.0f,
        //   emitted strictly in order [0, 2, 1, 3] without re-associating (RAM0 + (disk2 + RAM1))!
        MockHostDevOps ops;
        maya::exec::ExpertPool pool;
        pool.register_group(0u, kNE, {&t_w1, &t_w2});
        // 32 KiB VRAM -> 1-slot disk ring (32 KiB), 0 VRAM experts; 64 KiB RAM -> 2 RAM experts (0, 1), 6 Disk (2..7)!
        pool.set_ram_budget_cap(64u * 1024u);
        pool.finalize(ops, 0, launch, 0u, "", /*vram_override=*/32u * 1024u, /*ram_override=*/64u * 1024u);
        CHECK(pool.policy().tier(0u, 0u) == maya::exec::ExpertTier::Ram &&
              pool.policy().tier(0u, 1u) == maya::exec::ExpertTier::Ram &&
              pool.policy().tier(0u, 2u) == maya::exec::ExpertTier::Disk &&
              pool.policy().tier(0u, 3u) == maya::exec::ExpertTier::Disk,
              "mixed tier layout has experts 0,1 in RAM and 2..7 on Disk");
        CHECK(pool.disk_ring_slots(0u) == 1u, "bounded 1-slot disk ring for per-row order proof");

        auto val_for = [](int32_t e) -> float {
            if (e == 3) return 16777216.0f;  // 2^24
            return 1.0f;
        };
        const std::vector<int32_t> sel_3rows = {
            2, 0, 3, -1,  // Row 0: disk A, RAM B, disk C
            2, 3, 0, -1,  // Row 1: disk A, disk C, RAM B
            0, 2, 1, 3,   // Row 2: RAM0, disk A, RAM1, disk C
        };
        constexpr size_t kRows = 3u, kTopK = 4u;
        std::vector<float> accum(kRows, 0.0f);
        std::vector<std::vector<int32_t>> emitted_order(kRows);
        const bool ran_ord = pool.run_gpu_disk_staged(
            ops, launch, 0u, sel_3rows.data(), sel_3rows.size(), static_cast<uint32_t>(kRows),
            [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &ws, bool accumulate) {
                for (size_t r = 0; r < kRows; ++r) {
                    float partial = 0.0f;
                    for (size_t k = 0; k < kTopK; ++k) {
                        const int32_t e = d_sel_use[r * kTopK + k];
                        if (e < 0) continue;
                        CHECK(ws[0].experts[e] != nullptr && ws[1].experts[e] != nullptr,
                              "every active expert in ordered wave has valid staged W1/W2 pointers");
                        partial += val_for(e);
                        emitted_order[r].push_back(e);
                    }
                    accum[r] = accumulate ? (accum[r] + partial) : partial;
                }
            });
        CHECK(ran_ord, "ordered multi-wave run_gpu_disk_staged succeeded");
        CHECK((emitted_order[0] == std::vector<int32_t>{2, 0, 3}),
              "Row 0 [disk A, RAM B, disk C] reduced in exact A, B, C order (not B, A, C)");
        CHECK((emitted_order[1] == std::vector<int32_t>{2, 3, 0}),
              "Row 1 [disk A, disk C, RAM B] reduced in exact A, C, B order");
        CHECK((emitted_order[2] == std::vector<int32_t>{0, 2, 1, 3}),
              "Row 2 [RAM0, disk A, RAM1, disk C] reduced in exact 0, 2, 1, 3 order");
        CHECK(accum[0] == 16777218.0f && accum[1] == 16777216.0f && accum[2] == 16777220.0f,
              "non-associative FP32 sums match exact single-pass left-to-right reduction bit-for-bit");
        CHECK(pool.disk_ring_slots(0u) == 1u, "run_gpu_disk_staged never grows disk ring past cap");

        // (ii) Strong replacement safety + output comparison + retry after failure:
        // First stage disk expert 2 into the live 1-slot ring and capture its W1/W2 output.
        std::vector<float> x_probe(kE);
        for (uint32_t i = 0; i < kE; ++i) x_probe[i] = static_cast<float>(0.3 * unit_of(777u, i));
        auto eval_staged_expert = [&](uint32_t e) {
            std::vector<float> h1(kE, 0.0f), y(kE, 0.0f);
            const auto &wd1 = pool.wdesc(0u, 0u);
            const auto &wd2 = pool.wdesc(0u, 1u);
            const uint8_t *p1 = wd1.experts[e];
            const uint8_t *p2 = wd2.experts[e];
            CHECK(p1 != nullptr && p2 != nullptr, "staged expert pointers remain non-null");
            q4a_mm m1{}; m1.w = wd1; m1.w.data = p1; m1.w.experts = nullptr;
            m1.x = x_probe.data(); m1.y = h1.data(); m1.T = 1; m1.ldx = kE; m1.ldy = kE;
            ops.mm(launch, m1);
            q4a_mm m2{}; m2.w = wd2; m2.w.data = p2; m2.w.experts = nullptr;
            m2.x = h1.data(); m2.y = y.data(); m2.T = 1; m2.ldx = kE; m2.ldy = kE;
            ops.mm(launch, m2);
            return y;
        };
        const int32_t one_e2[1] = {2};
        pool.prepare_disk_experts(ops, launch, 0u, one_e2, 1u);
        const auto y_e2_before = eval_staged_expert(2u);

        // Inject device allocation failure during prepare_disk_experts ring replacement!
        ops.fail_device_after = ops.device_alloc_calls;
        const std::vector<int32_t> disk_all = {2, 3, 4, 5, 6, 7};
        bool threw = false;
        try {
            pool.prepare_disk_experts(ops, launch, 0u, disk_all.data(), disk_all.size());
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "prepare_disk_experts throws cleanly on ring allocation failure");
        CHECK(pool.disk_ring_slots(0u) == 1u,
              "strong replacement safety: failed alloc preserves existing live 1-slot ring intact");
        // Existing staged expert 2 MUST still produce bit-exact identical output immediately after failure!
        const auto y_e2_after_fail = eval_staged_expert(2u);
        CHECK(strict_max_abs_diff(y_e2_before, y_e2_after_fail, kE) == 0.0f,
              "existing live ring output unchanged bit-for-bit after failed ring replacement");

        // Clear fault injection and RETRY replacement -> must succeed, grow ring, and compute valid W1/W2!
        ops.fail_device_after = -1;
        pool.prepare_disk_experts(ops, launch, 0u, disk_all.data(), disk_all.size());
        CHECK(pool.disk_ring_slots(0u) >= 6u, "retry after replacement failure succeeds and grows ring");
        const auto y_e2_after_retry = eval_staged_expert(2u);
        CHECK(strict_max_abs_diff(y_e2_before, y_e2_after_retry, kE) == 0.0f,
              "retried ring replacement matches reference output bit-for-bit");
        pool.release();
        CHECK(ops.live_allocs == 0u && ops.double_frees == 0u,
              "ring replacement fail + retry leaves 0 leaks and 0 double-frees");

        // (iii) Finding 06: Live VRAM reserve floor enforcement across finalize, prepare_disk_experts simultaneous peak,
        //       and run_gpu_disk_staged selection buffer.
        {
            MockHostDevOps ops6;
            ops6.total_vram = 10u * kMiB;
            maya::exec::ExpertPool pool6;
            pool6.register_group(0u, kNE, {&t_w1, &t_w2});
            pool6.set_ram_budget_cap(0u);
            maya::exec::ExternalVramReserve ext6{};
            ext6.user_reserve_bytes     = 10u * kMiB;  // free == reserve!
            ext6.explicit_driver_margin = true;
            ext6.driver_margin_bytes    = 0u;
            ext6.use_env_covers_flag    = false;
            pool6.set_external_reserve(ext6);
            pool6.finalize(ops6, 0, launch, /*reserve_bytes=*/0u, "", /*vram_override=*/0u, /*ram_override=*/0u);
            CHECK(pool6.disk_ring_slots(0u) == 0u && pool6.disk_ring_bytes(0u) == 0u,
                  "finalize does NOT force a disk-ring pair when free <= reserve");
            // Overflow selection buffer / late ring must also decline when free <= reserve!
            const std::vector<int32_t> sel6 = {0, 1, 2};
            const bool ran6 = pool6.run_gpu_disk_staged(
                ops6, launch, 0u, sel6.data(), sel6.size(), 1u,
                [&](const int32_t *, const std::vector<q4_wdesc> &, bool) {});
            CHECK(!ran6, "run_gpu_disk_staged declines cleanly when free <= reserve (no reserve breach)");
            pool6.release();
            CHECK(ops6.live_allocs == 0u && ops6.double_frees == 0u, "zero leaks after free==reserve test");
        }
        {
            // Simultaneous peak check in prepare_disk_experts:
            // Give enough free VRAM for 1 ring (32 KiB) + reserve, plus ONLY 100 KiB extra above reserve:
            // Growing from 1 slot (32 KiB) to 6 slots (192 KiB) requires 192 KiB simultaneously with the old 32 KiB ring,
            // so even if free + old_ring - reserve >= 192 KiB were attempted, live free - reserve < 192 KiB must DENY!
            MockHostDevOps ops_pk;
            ops_pk.total_vram = 200u * 1024u;
            maya::exec::ExpertPool pool_pk;
            pool_pk.register_group(0u, kNE, {&t_w1, &t_w2});
            pool_pk.set_ram_budget_cap(0u);
            maya::exec::ExternalVramReserve ext_pk{};
            ext_pk.user_reserve_bytes     = 32u * 1024u;
            ext_pk.explicit_driver_margin = true;
            ext_pk.driver_margin_bytes    = 0u;
            ext_pk.use_env_covers_flag    = false;
            pool_pk.set_external_reserve(ext_pk);
            pool_pk.finalize(ops_pk, 0, launch, 0u, "", /*vram_override=*/32u * 1024u, 0u);
            CHECK(pool_pk.disk_ring_slots(0u) == 1u, "simultaneous peak setup has 1-slot 32 KiB ring");
            // Live free is ~167 KiB; free - reserve (32 KiB) = ~135 KiB < 192 KiB (6 slots).
            // Old buggy code added +32 KiB old_ring (= 167 KiB); tighten total_vram to test exact boundary:
            ops_pk.total_vram = ops_pk.live_device_bytes + 32u * 1024u + 170u * 1024u;  // free - reserve = 170 KiB < 192 KiB, while free + old_ring(32K) - reserve = 202 KiB >= 192 KiB!
            const std::vector<int32_t> need6 = {0, 1, 2, 3, 4, 5};
            bool peak_denied = false;
            try {
                pool_pk.prepare_disk_experts(ops_pk, launch, 0u, need6.data(), need6.size());
            } catch (const std::exception &) {
                peak_denied = true;
            }
            CHECK(peak_denied && pool_pk.disk_ring_slots(0u) == 1u,
                  "prepare_disk_experts admits simultaneous old+new peak against free-reserve (denies 170K < 192K)");
            pool_pk.release();
            CHECK(ops_pk.live_allocs == 0u && ops_pk.double_frees == 0u, "zero leaks after simultaneous peak test");
        }
    }

    // 2f. Finding 15: Net reclaim from contiguous W1/W2 groups (both RAM destination and exact 223 KiB Disk counterexample!).
    {
        // (i) RAM destination: 256 KiB group - 1 KiB tables = 255 KiB net >= 180 KiB target -> demotes ONLY 1 group!
        MockHostDevOps ops;
        maya::exec::ExpertPool pool;
        pool.register_group(0u, kNE, {&t_w1, &t_w2});
        pool.register_group(1u, kNE, {&t_w1, &t_w2});
        pool.finalize(ops, 0, launch, 0u, "", /*vram_override=*/16u * kMiB, /*ram_override=*/16u * kMiB);
        CHECK(pool.stats().vram_experts == 16u, "both contiguous W1/W2 groups initially resident in VRAM");
        const uint64_t live_before_ram = pool.live_device_bytes();
        uint64_t freed_ram = 0;
        const uint32_t demoted_ram = pool.demote_cold_vram_experts(ops, launch, 180u * 1024u, &freed_ram);
        const auto after_ram = pool.stats();
        const uint64_t live_drop_ram = live_before_ram - pool.live_device_bytes();
        CHECK(demoted_ram == 8u && freed_ram == 255u * 1024u && live_drop_ram == freed_ram,
              "RAM demotion reports exact net 255 KiB (256 KiB - 1 KiB tables) matching live_device_bytes drop");
        CHECK(after_ram.vram_experts == 8u && after_ram.ram_experts == 8u,
              "RAM destination demotes 1 group (8 experts), keeping 2nd group hot in VRAM");
        pool.release();
        CHECK(ops.live_allocs == 0u && ops.double_frees == 0u, "zero leaks after RAM contiguous demotion test");

        // (ii) Finding 15 exact counterexample: --ram-gb 0 (Disk destination), 256 KiB group, 1 KiB tables, 32 KiB ring = 223 KiB net!
        // Single-group reclaim reports exact 223 KiB net (not 256 KiB gross);
        // 240 KiB target across 2 groups sees 223 KiB < 240 KiB and demotes BOTH groups for exact 446 KiB net!
        {
            MockHostDevOps ops1;
            maya::exec::ExpertPool p1;
            p1.register_group(0u, kNE, {&t_w1, &t_w2});
            p1.set_ram_budget_cap(0u);
            p1.finalize(ops1, 0, launch, 0u, "", /*vram_override=*/16u * kMiB, /*ram_override=*/0u);
            const uint64_t lb1 = p1.live_device_bytes();
            uint64_t net1 = 0;
            const uint32_t d1 = p1.demote_cold_vram_experts(ops1, launch, 100u * 1024u, &net1);
            const uint64_t drop1 = lb1 - p1.live_device_bytes();
            CHECK(d1 == 8u && net1 == 223u * 1024u && drop1 == 223u * 1024u,
                  "256 KiB contiguous group to Disk reports exact 223 KiB net (256 - 1 tables - 32 ring)");
            p1.release();
            CHECK(ops1.live_allocs == 0u && ops1.double_frees == 0u, "zero leaks after 223 KiB net test");
        }
        {
            MockHostDevOps ops2;
            maya::exec::ExpertPool p2;
            p2.register_group(0u, kNE, {&t_w1, &t_w2});
            p2.register_group(1u, kNE, {&t_w1, &t_w2});
            p2.set_ram_budget_cap(0u);
            p2.finalize(ops2, 0, launch, 0u, "", /*vram_override=*/16u * kMiB, /*ram_override=*/0u);
            const uint64_t lb2 = p2.live_device_bytes();
            uint64_t net2 = 0;
            const uint32_t d2 = p2.demote_cold_vram_experts(ops2, launch, 240u * 1024u, &net2);
            const uint64_t drop2 = lb2 - p2.live_device_bytes();
            CHECK(d2 == 16u && net2 == 446u * 1024u && drop2 == 446u * 1024u,
                  "240 KiB target deducts ring+tables (223 KiB < 240 KiB) so planner demotes both groups (446 KiB net)");
            p2.release();
            CHECK(ops2.live_allocs == 0u && ops2.double_frees == 0u, "zero leaks after 240 KiB counterexample test");
        }
    }

    // 2g. Findings 05, 08 & 14(2): Exercise PRODUCTION resolve_auto_prefill_chunk and PRODUCTION aggregate_tp_expert_placements!
    {
        // Production TP union (disjoint shards, overlapping ranges, and replica bytes).
        maya::e2e::gpu_model::tp_expert_placement r0{}, r1{};
        r0.active = true; r0.local_shard_bytes = 2ull << 30; r0.replica_bytes = 128ull << 20;
        r0.shard_ranges = {{2u, 0u, 256u, 1ull << 30}, {4u, 0u, 256u, 1ull << 30}};
        r1.active = true; r1.local_shard_bytes = 2ull << 30; r1.replica_bytes = 128ull << 20;
        r1.shard_ranges = {{2u, 256u, 256u, 1ull << 30}, {4u, 256u, 256u, 1ull << 30}};
        const auto agg_disjoint = maya::exec::aggregate_tp_expert_placements({r0, r1});
        CHECK(agg_disjoint.distinct_sharded_experts == 1024u &&
              agg_disjoint.shard_bytes == (4ull << 30) &&
              agg_disjoint.replica_bytes == (256ull << 20),
              "production aggregate_tp_expert_placements unions disjoint TP shards accurately");

        // Overlapping ranges across ranks must NOT double-count expert IDs.
        maya::e2e::gpu_model::tp_expert_placement r_ov = r0;
        r_ov.shard_ranges = {{2u, 128u, 256u, 1ull << 30}};  // overlaps [0..256) and [256..512) -> union still 512!
        const auto agg_ov = maya::exec::aggregate_tp_expert_placements({r0, r1, r_ov});
        CHECK(agg_ov.distinct_sharded_experts == 1024u,
              "production aggregate_tp_expert_placements deduplicates overlapping TP ranges");

        // Production resolve_auto_prefill_chunk (no copied predicate!).
        CHECK(maya::policy::resolve_auto_prefill_chunk(false, 2048, false, 100u, 2ull << 30, 0u, 0u, 0u) == 512,
              "production resolve_auto_prefill_chunk caps automatic prefill to 512 under RAM offload");
        CHECK(maya::policy::resolve_auto_prefill_chunk(true, 1024, false, 100u, 2ull << 30, 0u, 0u, 0u) == 1024,
              "production resolve_auto_prefill_chunk preserves explicit --prefill-chunk");
        CHECK(maya::policy::resolve_auto_prefill_chunk(false, 2048, false, 0u, 0u, 100u, 2ull << 30, 0u) == 512,
              "production resolve_auto_prefill_chunk caps automatic prefill to 512 under disk-only offload");
        CHECK(maya::policy::resolve_auto_prefill_chunk(false, 2048, false, 0u, 0u, 0u, 0u, agg_disjoint.shard_bytes) == 2048,
              "production resolve_auto_prefill_chunk keeps 2048 chunk for resident TP without offload");
    }

    // 2h. On-demand Vision VRAM borrow & restore under partial RAM + Disk split (simulating 8 GB --ram-gb 21
    //     high-res vision borrow where RAM cap absorbs part of the borrowed experts and Disk absorbs the rest).
    {
        MockHostDevOps ops;
        ops.total_vram = 16u * kMiB;
        maya::exec::ExpertPool pool;
        pool.register_group(0u, kNE, {&t_w1, &t_w2});
        pool.register_group(1u, kNE, {&t_w1, &t_w2});
        // Cap RAM to 300 KiB: fits group 0 (256 KiB) in RAM, forcing group 1 (256 KiB) to Disk during borrow!
        auto srb = std::make_shared<maya::exec::SharedRamBudget>(300u * 1024u, 4u * kMiB);
        pool.set_shared_ram_budget(srb);
        maya::exec::ExternalVramReserve ext{};
        ext.explicit_driver_margin = true; ext.driver_margin_bytes = 0u;
        ext.user_reserve_bytes = 1u * kMiB; ext.use_env_covers_flag = false;
        pool.set_external_reserve(ext);
        pool.finalize(ops, 0, launch, 0u, "", /*vram_override=*/8u * kMiB, /*ram_override=*/300u * 1024u);
        CHECK(pool.stats().vram_experts == 16u && pool.stats().ram_experts == 0u && pool.stats().disk_experts == 0u,
              "vision borrow split setup: all 16 W1/W2 experts resident in VRAM");
        CHECK(pool.demotable_vram_bytes() == 510u * 1024u,
              "demotable_vram_bytes reports exact net 510 KiB across 2 contiguous W1/W2 groups");

        const uint64_t live_before = pool.live_device_bytes();
        {
            auto lease = pool.borrow_vram_for_vision(ops, launch, 400u * 1024u);
            CHECK(lease.reclaimed_experts == 16u && lease.borrowed_bytes == 510u * 1024u,
                  "partial RAM + Disk vision borrow reclaims both groups (510 KiB net)");
            CHECK(pool.stats().ram_experts == 8u && pool.stats().disk_experts == 8u &&
                      pool.disk_ring_slots(0u) == 0u && pool.disk_ring_slots(1u) == 0u,
                  "vision borrow splits 8 experts to temp RAM and 8 to Disk with 0 disk rings allocated");
            CHECK(srb->used_bytes() == 256u * 1024u, "SharedRamBudget tracks exact 256 KiB temp borrow RAM");
            const uint32_t rest = pool.restore_vram_after_vision(ops, launch, lease);
            CHECK(rest == 16u && !lease.active, "restore_vram_after_vision restores all 16 experts from RAM + Disk");
        }
        CHECK(pool.stats().vram_experts == 16u && pool.stats().ram_experts == 0u && pool.stats().disk_experts == 0u,
              "post-restore residency returns to 16 VRAM / 0 RAM / 0 Disk (0 disk spill)");
        CHECK(srb->used_bytes() == 0u && pool.live_device_bytes() == live_before,
              "post-restore releases 100% of temp RAM budget and restores exact live_device_bytes");
        pool.release();
        CHECK(ops.live_allocs == 0u && ops.double_frees == 0u,
              "zero leaks and zero double-frees after partial RAM+Disk vision borrow test");
    }
}

// -----------------------------------------------------------------------------
// Test 3: Findings 06, 09, 14, 16 - Real rectangular 3x2 Pixtral fixture with
// distinct channels/rows, NC defaults & independent overrides, negative std
// rejection, GPU vs CPU parity, cancellation, zero-free CPU fallback, break/end
// layout validation, sequential 4-component positions, and cache reuse.
// -----------------------------------------------------------------------------
void test_real_pixtral_vision_and_serve(const TempDir &dir, const std::string &nc_path) {
    // 3a. Zero idle vision_lend without --mmproj.
    {
        maya::exec::module_backend_options opt;
        opt.model_path   = nc_path;
        opt.backend_name = "cpu";
        opt.n_ctx        = 128;
        maya::exec::loaded_module_info linfo;
        auto be = maya::exec::make_module_backend(opt, &linfo);
        CHECK(linfo.vision_supported && !linfo.mmproj_loaded && linfo.vision_lend_cap == 0u,
              "no --mmproj leaves vision_lend_cap == 0");
        CHECK(be->vision_lend(4096u) == 0u, "vision_lend refuses without mmproj");
    }

    // 3b. NC/Pixtral defaults (img=10, break=12, end=13, tanh GELU, CLIP mean/std) + independent overrides + negative std rejection.
    {
        PixtralFixtureOpts def_opts{};
        const std::string p_def = build_real_pixtral_mmproj(dir, "pixtral_defaults.gguf", def_opts);
        q4::mmproj_options mo{};
        mo.image_min_tokens = 4;
        auto mp = q4::mmproj::load(p_def, mo);
        CHECK(mp->hp().is_pixtral(), "projector identified as pixtral");
        CHECK(!mp->hp().use_erf_gelu, "NC/Pixtral defaults to tanh GELU (use_erf_gelu == false)");
        CHECK(mp->hp().image_token_id == 10 && mp->hp().image_break_token_id == 12 && mp->hp().image_end_token_id == 13,
              "NC/Pixtral defaults to image=10, break=12, end=13");
        CHECK(std::fabs(mp->hp().image_mean[0] - 0.48145466f) < 1e-6f &&
              std::fabs(mp->hp().image_std[0] - 0.26862954f) < 1e-6f,
              "NC/Pixtral defaults to CLIP mean/std when absent");

        // Supply ONLY image_mean -> image_std keeps CLIP default; override gelu_tanh=false and custom int32 IDs.
        PixtralFixtureOpts ov_opts{};
        ov_opts.write_mean      = true;
        ov_opts.mean            = {0.25f, 0.50f, 0.75f};
        ov_opts.write_std       = false;
        ov_opts.write_gelu_tanh = true;
        ov_opts.gelu_tanh       = false;
        ov_opts.write_ids       = true;
        ov_opts.img_id          = 20;
        ov_opts.brk_id          = 22;
        ov_opts.end_id          = 23;
        const std::string p_ov = build_real_pixtral_mmproj(dir, "pixtral_overrides.gguf", ov_opts);
        auto mp_ov = q4::mmproj::load(p_ov, mo);
        CHECK(mp_ov->hp().use_erf_gelu, "metadata projector_gelu_tanh_approximate=false overrides to erf GELU");
        CHECK(std::fabs(mp_ov->hp().image_mean[0] - 0.25f) < 1e-6f &&
              std::fabs(mp_ov->hp().image_std[0] - 0.26862954f) < 1e-6f,
              "independent image_mean override preserves default image_std");
        CHECK(mp_ov->hp().image_token_id == 20 && mp_ov->hp().image_break_token_id == 22 && mp_ov->hp().image_end_token_id == 23,
              "int32 metadata token IDs override defaults independently");

        // Negative & zero image_std MUST throw.
        for (float bad_s : {-0.25f, 0.0f}) {
            PixtralFixtureOpts bad_opts{};
            bad_opts.write_std = true;
            bad_opts.stdv      = {0.25f, bad_s, 0.25f};
            const std::string p_bad = build_real_pixtral_mmproj(dir, bad_s < 0 ? "bad_neg_std.gguf" : "bad_zero_std.gguf", bad_opts);
            bool threw = false;
            try { (void) q4::mmproj::load(p_bad, mo); } catch (const std::exception &) { threw = true; }
            CHECK(threw, bad_s < 0 ? "negative image_std rejected" : "zero image_std rejected");
        }

        // Finding 09: Negative signed int32 token ID metadata MUST throw in mmproj::load!
        for (int which = 0; which < 3; ++which) {
            PixtralFixtureOpts neg_opts{};
            neg_opts.write_ids = true;
            neg_opts.img_id    = (which == 0) ? -5 : 10;
            neg_opts.brk_id    = (which == 1) ? -2 : 12;
            neg_opts.end_id    = (which == 2) ? -3 : 13;
            const std::string p_neg = build_real_pixtral_mmproj(dir, "bad_neg_id_" + std::to_string(which) + ".gguf", neg_opts);
            bool threw = false;
            try { (void) q4::mmproj::load(p_neg, mo); } catch (const std::exception &) { threw = true; }
            CHECK(threw, "negative signed int32 vision token ID metadata rejected by mmproj::load");
        }
    }

    // 3c. Real rectangular 3x2 Pixtral encode parity (CPU vs GpuVisionEncoder), cancellation, zero-free CPU fallback,
    //     serve INFO + sequential 4-component positions + cache reuse + malformed layout rejection.
    {
        PixtralFixtureOpts opts{};
        const std::string p_mp = build_real_pixtral_mmproj(dir, "pixtral_rect.gguf", opts);
        q4::mmproj_options mo{};
        mo.image_min_tokens = 4;
        std::shared_ptr<const q4::mmproj> mp = q4::mmproj::load(p_mp, mo);

        // 24x16 px with patch=4, merge=2 -> factor=8 -> nx=3, ny=2 -> 6 merged rows!
        const q4::rgb_image img = make_distinct_rect_image(24, 16);
        q4::vision_tower cpu_tw(*mp);
        const q4::vision_output cpu_out = cpu_tw.encode(img, /*p0=*/2);
        CHECK(cpu_out.n_rows() == 6 && cpu_out.n_embd == 256, "rectangular 3x2 Pixtral yields 6x256 embeddings");
        // Verify distinct rows (row 0 vs row 3 differ significantly).
        float row_diff = 0.0f;
        for (int32_t c = 0; c < cpu_out.n_embd; ++c) {
            row_diff = std::max(row_diff, std::fabs(cpu_out.embd[(size_t) c] - cpu_out.embd[(size_t) (3 * cpu_out.n_embd + c)]));
        }
        CHECK(row_diff > 1e-3f, "distinct rectangular image rows produce distinct embeddings");

        // Live GPU encoder via MockHostDevOps -> must use GPU and match CPU!
        MockHostDevOps ops;
        maya::vision::lend_config lcfg{};
        lcfg.device_free_bytes    = ops.total_vram;
        lcfg.engine_reserve_bytes = 64ull << 20;
        lcfg.max_lend_bytes       = 256ull << 20;
        maya::vision::VisionLender lender(lcfg);
        maya::vision::GpuVisionEncoder genc(*mp, ops, 0, lender, []() { return 64ull << 20; });

        q4::vision_output gpu_out{};
        std::string err;
        CHECK(genc.encode_image(img, 2, gpu_out, &err), "GpuVisionEncoder succeeds on 3x2 rectangular Pixtral");
        CHECK(genc.last_encode_used_gpu(), "GpuVisionEncoder completed on GPU when headroom available");
        CHECK(strict_max_abs_diff(cpu_out.embd, gpu_out.embd, 6u * 256u) < 1e-4f,
              "rectangular 3x2 Pixtral GPU == CPU projection parity");
        CHECK(ops.live_allocs == 0u && ops.live_device_bytes == 0u && lender.lent_bytes() == 0u,
              "zero residual GPU vision allocations after encode");

        // Cancellation returns false cleanly with 0 leaks.
        std::atomic<bool> cancel{true};
        q4::vision_output canc_out{};
        CHECK(!genc.encode_image(img, 2, canc_out, &err, &cancel), "cancelled encode returns false");
        CHECK(ops.live_allocs == 0u && lender.lent_bytes() == 0u, "cancelled encode leaves 0 residual VRAM");

        // Zero-free VRAM MUST NOT skip headroom check -> falls back to CPU cleanly with 0 GPU allocs!
        ops.force_zero_free = true;
        const int dev_allocs_before = ops.device_alloc_calls;
        q4::vision_output fb_out{};
        CHECK(genc.encode_image(img, 2, fb_out, &err), "zero-free VRAM falls back to CPU vision cleanly");
        CHECK(!genc.last_encode_used_gpu(), "zero-free VRAM recorded CPU fallback (not GPU)");
        CHECK(ops.device_alloc_calls == dev_allocs_before, "zero-free CPU fallback made 0 GPU slab allocations");
        CHECK(strict_max_abs_diff(cpu_out.embd, fb_out.embd, 6u * 256u) < 1e-6f,
              "CPU fallback output matches CPU tower bit-for-bit");
        ops.force_zero_free = false;

        // End-to-end q4::serve_session GENI: INFO publishes 10/12/13, valid interleaved 3x2 emits exact
        // sequential 4-component positions, 2nd identical turn reuses LRU cache, and malformed layouts fail closed!
        const std::string mmi_path = dir.file("rect3x2.mmi1");
        write_mmi1_single(mmi_path, /*start=*/2, img);

        RecordingVisionBackend rbe(mp, ops, 256u);
        q4::serve_options so;
        so.engine_kind        = "nemochonk";
        so.arch               = "nemochonk";
        so.kv                 = "f16";
        so.n_ctx              = 256;
        so.vision_proj        = mp;
        so.vision_enabled     = true;
        so.vision_patch       = 4;
        so.vision_merge       = 2;
        so.vision_min_pixels  = mp->hp().image_min_pixels;
        so.vision_max_pixels  = mp->hp().image_max_pixels;
        so.image_token        = mp->hp().image_token_id;
        so.image_break        = mp->hp().image_break_token_id;
        so.image_end          = mp->hp().image_end_token_id;
        so.vision_cache_bytes = 64ull << 20;

        // Verify INFO line publishes all 3 resolved IDs.
        const auto info_lines = q4::serve_info_lines(rbe, so);
        std::string info_all;
        for (const auto &l : info_lines) info_all += l + "\n";
        CHECK(info_all.find("image_token=10") != std::string::npos &&
              info_all.find("image_break=12") != std::string::npos &&
              info_all.find("image_end=13") != std::string::npos,
              "serve INFO publishes image_token=10 image_break=12 image_end=13");

        // Synchronized stream buffers so q4::serve_session finishes each GENI before QUIT arrives.
        class SyncPipeBuf final : public maya::exec::InterruptibleStreamBuf {
        public:
            void push(const std::string &s) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    buf_.insert(buf_.end(), s.begin(), s.end());
                }
                cv_.notify_one();
            }
            void close() {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    closed_ = true;
                }
                cv_.notify_all();
            }
            void interrupt_read() noexcept override {
                try { close(); } catch (...) {}
            }
        protected:
            int_type underflow() override {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return !buf_.empty() || closed_; });
                if (buf_.empty()) return traits_type::eof();
                ch_ = buf_.front();
                buf_.pop_front();
                setg(&ch_, &ch_, &ch_ + 1);
                return traits_type::to_int_type(ch_);
            }
        private:
            std::mutex mu_;
            std::condition_variable cv_;
            std::deque<char> buf_;
            bool closed_ = false;
            char ch_ = 0;
        };
        class SyncOutBuf final : public std::streambuf {
        public:
            bool wait_count(size_t want, const std::string &prefix) {
                std::unique_lock<std::mutex> lk(mu_);
                return cv_.wait_for(lk, std::chrono::seconds(10), [&] {
                    size_t n = 0;
                    for (const auto &l : lines_) {
                        if (l.rfind(prefix, 0) == 0) ++n;
                    }
                    return n >= want || closed_;
                });
            }
            void close() {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    closed_ = true;
                }
                cv_.notify_all();
            }
            std::vector<std::string> snapshot() {
                std::lock_guard<std::mutex> lk(mu_);
                return lines_;
            }
        protected:
            int_type overflow(int_type c) override {
                if (traits_type::eq_int_type(c, traits_type::eof())) return traits_type::not_eof(c);
                const char ch = traits_type::to_char_type(c);
                std::lock_guard<std::mutex> lk(mu_);
                if (ch == '\n') {
                    lines_.push_back(cur_);
                    cur_.clear();
                    cv_.notify_all();
                } else {
                    cur_.push_back(ch);
                }
                return c;
            }
        private:
            std::mutex mu_;
            std::condition_variable cv_;
            std::string cur_;
            std::vector<std::string> lines_;
            bool closed_ = false;
        };

        SyncPipeBuf in_buf;
        SyncOutBuf out_buf;
        std::istream in(&in_buf);
        std::ostream out(&out_buf);
        std::ostringstream log;
        int rc = -1;
        std::thread worker([&] {
            q4::serve_session sess(rbe, so, in, out, log);
            rc = sess.run();
            out_buf.close();
        });
        struct ThreadGuard {
            SyncPipeBuf &ib;
            std::thread &th;
            ~ThreadGuard() {
                if (th.joinable()) {
                    ib.push("QUIT\n");
                    ib.close();
                    th.join();
                }
            }
        } tguard{in_buf, worker};

        CHECK(out_buf.wait_count(1u, "READY "), "serve_session reached READY");
        in_buf.push("GENI 1 temperature=0 " + mmi_path + " 1,2,10,10,10,12,10,10,10,13,7\n");
        CHECK(out_buf.wait_count(1u, "DONE "), "Turn 1 valid 3x2 Pixtral GENI completed");
        in_buf.push("GENI 1 temperature=0 cold=1 " + mmi_path + " 1,2,10,10,10,12,10,10,10,13,7\n");
        CHECK(out_buf.wait_count(2u, "DONE "), "Turn 2 cold=1 identical 3x2 Pixtral GENI completed");

        const std::vector<std::string> bad_prompts = {
            "1,2,10,10,10,42,10,10,10,13,7",  // corrupted break (valid in-vocab id 42 != 12)
            "1,2,10,42,10,12,10,10,10,13,7",  // wrong placeholder (valid in-vocab id 42 != 10)
            "1,2,10,10,10,12,10,10,10,42,7",  // wrong end token (valid in-vocab id 42 != 13)
            "1,2,10,10,10,12,10,10,10",       // missing end token at prompt end
            "1,2,10,10,10,10,10,13,7",        // missing break (5 placeholders)
        };
        for (size_t bi = 0; bi < bad_prompts.size(); ++bi) {
            in_buf.push("GENI 1 temperature=0 " + mmi_path + " " + bad_prompts[bi] + "\n");
            CHECK(out_buf.wait_count(bi + 1u, "ERR "), "malformed Pixtral prompt rejected with ERR");
            CHECK(out_buf.wait_count(2u + bi + 1u, "DONE "), "malformed Pixtral prompt emitted refusal DONE");
        }
        in_buf.push("QUIT\n");
        in_buf.close();
        worker.join();
        CHECK(rc == 0, "serve_session exited cleanly after QUIT");

        int done_ok_count = 0, done_cancel_count = 0, err_geni_count = 0;
        for (const auto &line : out_buf.snapshot()) {
            if (line.rfind("DONE 1 ", 0) == 0) ++done_ok_count;
            if (line.rfind("DONE 0 ", 0) == 0 && line.find(" cancel ") != std::string::npos) ++done_cancel_count;
            if (line.rfind("ERR ", 0) == 0 && line.find("GENI:") != std::string::npos) ++err_geni_count;
        }
        if (done_ok_count != 2 || done_cancel_count != 5 || err_geni_count != 5) {
            std::cerr << "serve_session diag: done_ok=" << done_ok_count
                      << " done_cancel=" << done_cancel_count
                      << " err_geni=" << err_geni_count << "\n";
            for (const auto &line : out_buf.snapshot()) std::cerr << "  OUT: " << line << "\n";
        }
        CHECK(done_ok_count == 2, "both valid rectangular 3x2 Pixtral GENI turns succeeded");
        CHECK(done_cancel_count == 5 && err_geni_count == 5,
              "all 5 malformed Pixtral placeholder/break/end layouts rejected with ERR GENI:");
        CHECK(rbe.encode_calls == 1u && rbe.gpu_encodes == 1u,
              "2nd identical cold=1 turn hit LRU cache (encode_calls == 1, gpu_encodes == 1)");

        // Inspect recorded pieces of Turn 1:
        // Piece 0: text [1,2] at pos [0,1]
        // Piece 1: embd row 0 (3 rows) at 4-comp pos [2,2,2,2, 3,3,3,3, 4,4,4,4]
        // Piece 2: text break [12] at pos [5]
        // Piece 3: embd row 1 (3 rows) at 4-comp pos [6,6,6,6, 7,7,7,7, 8,8,8,8]
        // Piece 4: text [13,7] at pos [9,10]
        CHECK(rbe.calls.size() >= 5u, "recorded at least 5 pieces for Turn 1");
        if (rbe.calls.size() >= 5u) {
            const auto &row0 = rbe.calls[1];
            const auto &brk  = rbe.calls[2];
            const auto &row1 = rbe.calls[3];
            const auto &tail = rbe.calls[4];
            const std::vector<int32_t> exp_r0   = {2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4};
            const std::vector<int32_t> exp_r1   = {6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8};
            const std::vector<int32_t> exp_brk  = {12};
            const std::vector<int32_t> exp_bpos = {5};
            const std::vector<int32_t> exp_tail = {13, 7};
            const std::vector<int32_t> exp_tpos = {9, 10};
            CHECK(row0.is_embd && row0.pos == exp_r0, "row 0 4-component sequential positions == 2,3,4");
            CHECK(!brk.is_embd && brk.tokens == exp_brk && brk.pos == exp_bpos,
                  "row break token 12 at sequential position 5");
            CHECK(row1.is_embd && row1.pos == exp_r1,
                  "row 1 4-component sequential positions == 6,7,8 (accounts for break at 5!)");
            CHECK(!tail.is_embd && tail.tokens == exp_tail && tail.pos == exp_tpos,
                  "end token 13 and trailing text at positions 9,10");
        }

        // Finding 09: Unset opt.image_end (-1, inherited 13 from projector) MUST still validate end ID
        // on BOTH dense 2x2 AND single-row (ny == 1) Pixtral layouts, and negative overrides (< -1) must fail!
        {
            const q4::rgb_image img2x2 = make_distinct_rect_image(16, 16);  // 2x2 merged = 4 placeholders (>= min_tokens=4)
            const q4::rgb_image img4x1 = make_distinct_rect_image(32, 8);   // 4x1 merged = 4 placeholders (single-row, ny==1!)
            const std::string mmi_2x2 = dir.file("dense2x2.mmi1");
            const std::string mmi_4x1 = dir.file("row4x1.mmi1");
            write_mmi1_single(mmi_2x2, /*start=*/2, img2x2);
            write_mmi1_single(mmi_4x1, /*start=*/2, img4x1);

            RecordingVisionBackend rbe2(mp, ops, 256u);
            q4::serve_options so_inh;
            so_inh.engine_kind        = "nemochonk";
            so_inh.arch               = "nemochonk";
            so_inh.kv                 = "f16";
            so_inh.n_ctx              = 256;
            so_inh.vision_proj        = mp;
            so_inh.vision_enabled     = true;
            so_inh.vision_patch       = 4;
            so_inh.vision_merge       = 2;
            so_inh.vision_min_pixels  = mp->hp().image_min_pixels;
            so_inh.vision_max_pixels  = mp->hp().image_max_pixels;
            // Leave image_token, image_break, image_end UNSET (-1) -> inherit resolved 10, 12, 13 from projector!
            so_inh.image_token        = -1;
            so_inh.image_break        = -1;
            so_inh.image_end          = -1;
            so_inh.vision_cache_bytes = 64ull << 20;

            // Negative override (< -1) in serve_options MUST fail closed!
            for (int which = 0; which < 3; ++which) {
                q4::serve_options bad_so = so_inh;
                if (which == 0) bad_so.image_token = -2;
                if (which == 1) bad_so.image_break = -2;
                if (which == 2) bad_so.image_end   = -2;
                std::istringstream empty_in("QUIT\n");
                std::ostringstream empty_out, empty_log;
                bool threw_neg = false;
                try {
                    q4::serve_session bad_sess(rbe2, bad_so, empty_in, empty_out, empty_log);
                    (void) bad_sess.run();
                } catch (const std::exception &) {
                    threw_neg = true;
                }
                CHECK(threw_neg, "serve_session rejects negative (< -1) image token/break/end override");
            }

            SyncPipeBuf in2;
            SyncOutBuf out2;
            std::istream is2(&in2);
            std::ostream os2(&out2);
            std::ostringstream log2;
            int rc2 = -1;
            std::thread w2([&] {
                q4::serve_session sess2(rbe2, so_inh, is2, os2, log2);
                rc2 = sess2.run();
                out2.close();
            });
            ThreadGuard tg2{in2, w2};
            CHECK(out2.wait_count(1u, "READY "), "inherited-ID serve_session reached READY");

            // Dense 2x2 WITHOUT end token 13 ("1,2,10,10,10,10,42") MUST be rejected!
            in2.push("GENI 1 temperature=0 " + mmi_2x2 + " 1,2,10,10,10,10,42\n");
            CHECK(out2.wait_count(1u, "ERR "), "dense 2x2 missing inherited end token 13 rejected");
            CHECK(out2.wait_count(1u, "DONE "), "dense 2x2 rejection emitted DONE");

            // Dense 2x2 WITH end token 13 ("1,2,10,10,10,10,13,7") MUST be accepted!
            in2.push("GENI 1 temperature=0 " + mmi_2x2 + " 1,2,10,10,10,10,13,7\n");
            CHECK(out2.wait_count(2u, "DONE "), "dense 2x2 with inherited end token 13 accepted");

            // Single-row 4x1 (ny == 1) WITHOUT end token 13 ("1,2,10,10,10,10,42") MUST be rejected!
            in2.push("GENI 1 temperature=0 " + mmi_4x1 + " 1,2,10,10,10,10,42\n");
            CHECK(out2.wait_count(2u, "ERR "), "single-row 4x1 missing inherited end token 13 rejected");
            CHECK(out2.wait_count(3u, "DONE "), "single-row 4x1 rejection emitted DONE");

            // Single-row 4x1 WITH end token 13 ("1,2,10,10,10,10,13,7") MUST be accepted!
            in2.push("GENI 1 temperature=0 " + mmi_4x1 + " 1,2,10,10,10,10,13,7\n");
            CHECK(out2.wait_count(4u, "DONE "), "single-row 4x1 with inherited end token 13 accepted");

            in2.push("QUIT\n");
            in2.close();
            w2.join();
            CHECK(rc2 == 0, "inherited-ID serve_session exited cleanly");
            int ok2 = 0, err2 = 0;
            for (const auto &line : out2.snapshot()) {
                if (line.rfind("DONE 1 ", 0) == 0) ++ok2;
                if (line.rfind("ERR ", 0) == 0 && line.find("GENI:") != std::string::npos) ++err2;
            }
            CHECK(ok2 == 2 && err2 == 2,
                  "inherited end ID validated uniformly across dense 2x2 and single-row 3x1 Pixtral branches");
        }
    }
}

// -----------------------------------------------------------------------------
// Test 4: Findings 03, 12, 13, 10(CPU) - NC --kv q8 rejection, mapped tok_embd
// RAII rollback on alloc/alias/budget failure + unmap, strict --ram-gb parser,
// CLI validation, dynamic MoE counts, and CPU GDP empty/zero/partial rollback.
// -----------------------------------------------------------------------------
void test_kv_raii_ram_gb_and_cpu_gdp(const TempDir &dir, const std::string &nc_path, const char *maya_core_bin) {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kGiB = 1ull << 30;

    // 4a. Finding 03 / #2516: NemoChonk supports --kv q8/f16/f32 and rejects unsupported or asymmetric K/V before allocation.
    {
        for (const char *bad_kv : {"q4_0", "fp8"}) {
            maya::exec::module_backend_options opt;
            opt.model_path   = nc_path;
            opt.backend_name = "cpu";
            opt.kv_type      = bad_kv;
            bool threw = false;
            try { (void) maya::exec::make_module_backend(opt); } catch (const std::exception &) { threw = true; }
            CHECK(threw, std::string("nemochonk rejects unsupported --kv ") + bad_kv + " before allocation");
        }
        {
            maya::exec::module_backend_options opt;
            opt.model_path   = nc_path;
            opt.backend_name = "cpu";
            opt.kv_type      = "q8";
            auto be = maya::exec::make_module_backend(opt);
            CHECK(be->info().kv_type == "q8", "nemochonk CPU accepts --kv q8 and reports truthful kv_type=q8");
        }
        {
            maya::exec::module_backend_options opt;
            opt.model_path   = nc_path;
            opt.backend_name = "cpu";
            opt.kv_k_type    = "f16";
            opt.kv_v_type    = "f32";
            bool threw = false;
            try { (void) maya::exec::make_module_backend(opt); } catch (const std::exception &) { threw = true; }
            CHECK(threw, "nemochonk rejects asymmetric K/V types before allocation");
        }
        {
            maya::exec::module_backend_options opt;
            opt.model_path   = nc_path;
            opt.backend_name = "cpu";
            opt.kv_type      = "f32";
            auto be = maya::exec::make_module_backend(opt);
            CHECK(be->info().kv_type == "f32", "nemochonk CPU reports truthful kv_type=f32");
            CHECK(be->info().experts_total == 16u, "M-*EME- NE=8 reports 16 trunk experts (not 56)");
        }
    }

    // 4b. Dynamic MoE count on 72-slot Nano ratio (28 MoE layers * 4 = 112, not 288).
    {
        std::string pat72;
        pat72.reserve(72);
        for (int i = 0; i < 10; ++i) pat72.push_back('-');
        for (int i = 0; i < 6; ++i) { pat72.push_back('*'); pat72.push_back('E'); }
        for (int i = 0; i < 22; ++i) { pat72.push_back('M'); pat72.push_back('E'); }
        for (int i = 0; i < 6; ++i) pat72.push_back('M');
        const std::string p72 = build_tiny_nc_gguf(dir, pat72, /*E=*/256, /*NE=*/4, "nc_72.gguf");
        maya::exec::module_backend_options opt;
        opt.model_path   = p72;
        opt.backend_name = "cpu";
        auto be = maya::exec::make_module_backend(opt);
        CHECK(be->info().experts_total == 28u * 4u, "72-slot 28-MoE pattern reports 28*NE (not 72*NE)");
    }

    // 4c. Findings 12 & 14(1): Mapped tok_embd RAII rollback on alloc fail, null device_ptr, aux pin budget exhaustion,
    //     injected metadata-copy fault, AND injected mat_cache insertion fault + subsequent prepare_for_gguf_unmap() + unmap!
    {
        auto reg = maya::loader::builtin_registry(maya::loader::Paths{});
        for (int mode = 0; mode < 5; ++mode) {
            ScopedEnv force_env("MAYA_NC_HOST_EMBD", "1");
            MockHostDevOps ops;
            if (mode == 0) ops.fail_host_after = 0;      // alloc(host_mapped) throws
            if (mode == 1) ops.null_device_ptr = true;   // device_ptr() returns nullptr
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
            CHECK(binder.bind(mod, inst.get(), geom) == 0, "bind succeeded for RAII rollback test");

            auto shared_b = std::make_shared<maya::exec::SharedRamBudget>(
                (mode == 2) ? 64u : (64u * kMiB),
                (mode == 2) ? 64u : (64u * kMiB));
            {
                maya::e2e::gpu_model gm(mod, inst.get(), *source, binder, files->files.n_layer, geom, ops, 0, true);
                gm.set_shared_ram_budget(shared_b);
                if (mode == 3) gm.set_tok_embd_map_fault_once(maya::e2e::gpu_model::tok_embd_map_fault::after_copy);
                if (mode == 4) gm.set_tok_embd_map_fault_once(maya::e2e::gpu_model::tok_embd_map_fault::on_cache_insert);
                gm.preload_weights();
                CHECK(!gm.stats().tok_embd_host_mapped && gm.stats().tok_embd_mapped_bytes == 0u,
                      "failed mapped tok_embd leaves tok_embd_host_mapped==false and mapped_bytes==0");
                CHECK(gm.mapped_tok_embd_host_ptr() == nullptr, "failed mapped tok_embd exports null host ptr");
                CHECK(shared_b->aux_pinned_bytes() == 0u,
                      "failed mapped tok_embd releases aux_pinned reservation cleanly (mode=" + std::to_string(mode) + ")");
                // Subsequent prepare_for_gguf_unmap + unmap MUST succeed without referencing released host memory.
                gm.prepare_for_gguf_unmap();
                (void) source->mutable_file().try_unmap_over_threshold(1u, /*defer_if_leased=*/true);
                std::vector<float> row(256u, 0.0f);
                gm.decode_tok_embd_row(0u, row.data());
                CHECK(std::isfinite(row[0]) && std::isfinite(row[255]),
                      "post-fallback prepare_for_gguf_unmap retains valid host decode row");
            }
            CHECK(shared_b->aux_pinned_bytes() == 0u && ops.live_allocs == 0u && ops.double_frees == 0u,
                  "zero leaked allocs and zero double-frees after mapped tok_embd RAII rollback");
        }
    }

    // 4d. Findings 03 & 13: Unified NemoChonk KV resolver + exact decimal --ram-gb parser & exact ties-to-even boundary!
    {
        const auto nc_auto = maya::policy::resolve_nemochonk_kv_format("auto", "", "", /*repeatable=*/false);
        CHECK(nc_auto.ok && nc_auto.format == "f16" && nc_auto.total_row_bytes == 1280u,
              "resolve_nemochonk_kv_format(auto, repeatable=false) -> f16, 1280 B/row");
        const auto nc_rep = maya::policy::resolve_nemochonk_kv_format("auto", "", "", /*repeatable=*/true);
        CHECK(nc_rep.ok && nc_rep.format == "f32" && nc_rep.total_row_bytes == 2560u,
              "resolve_nemochonk_kv_format(auto, repeatable=true) -> f32, 2560 B/row");
        const auto nc_q8 = maya::policy::resolve_nemochonk_kv_format("q8", "", "", false);
        CHECK(nc_q8.ok && nc_q8.format == "q8" && nc_q8.k_row_bytes == 272u && nc_q8.v_row_bytes == 272u &&
                  nc_q8.ki_row_bytes == 136u && nc_q8.total_row_bytes == 680u,
              "resolve_nemochonk_kv_format(q8) -> q8, 272/272/136 = 680 B/row");
        CHECK(!maya::policy::resolve_nemochonk_kv_format("fp4", "", "", false).ok,
              "resolve_nemochonk_kv_format refuses unsupported fp4");
        CHECK(!maya::policy::resolve_nemochonk_kv_format("auto", "f16", "f32", false).ok,
              "resolve_nemochonk_kv_format refuses asymmetric K/V");
        CHECK(!maya::policy::resolve_nemochonk_kv_format("auto", "q8", "f16", false).ok,
              "resolve_nemochonk_kv_format refuses asymmetric q8/f16");

        uint64_t bytes = 0;
        std::string err;
        CHECK(maya::policy::parse_ram_gb("0", bytes, err) && bytes == 0u, "parse_ram_gb(0) == 0");
        CHECK(maya::policy::parse_ram_gb("0.0", bytes, err) && bytes == 0u, "parse_ram_gb(0.0) == 0");
        CHECK(maya::policy::parse_ram_gb("20", bytes, err) && bytes == 20u * kGiB, "parse_ram_gb(20) == 20 GiB");
        CHECK(maya::policy::parse_ram_gb("20.5", bytes, err) && bytes == 20u * kGiB + (kGiB / 2u),
              "parse_ram_gb(20.5) == 20.5 GiB");
        CHECK(maya::policy::parse_ram_gb(" 16 ", bytes, err) && bytes == 16u * kGiB, "parse_ram_gb trims spaces");
        CHECK(maya::policy::parse_ram_gb("1.5", bytes, err) && bytes == 1610612736ull, "parse_ram_gb(1.5) exact");
        CHECK(maya::policy::parse_ram_gb("0.1", bytes, err) && bytes == 107374182ull,
              "parse_ram_gb(0.1) round-to-nearest-even matches Python");
        CHECK(maya::policy::parse_ram_gb("0.0000000005", bytes, err) && bytes == 1ull,
              "parse_ram_gb(0.0000000005) rounds to 1 byte");
        CHECK(maya::policy::parse_ram_gb("1.0000000004656612873077392578125", bytes, err) && bytes == kGiB,
              "Finding 13 exact 31-digit tie (1 GiB + 0.5 B) ties-to-even -> exact 1,073,741,824 B");
        CHECK(maya::policy::parse_ram_gb("1.0000000013969838619232177734375", bytes, err) && bytes == kGiB + 2u,
              "Finding 13 exact 31-digit odd tie (1 GiB + 1.5 B) ties-to-even -> exact 1,073,741,826 B");
        CHECK(maya::policy::parse_ram_gb("1048576", bytes, err) && bytes == 1048576ull * kGiB,
              "parse_ram_gb(1048576) upper bound accepted");

        for (const char *bad : {
                 "", "  ", "-1", "-0.5", "+20", "0x10", "1e-999", "1e2", "1_0", "20x", ".5", "5.",
                 "1048577", "1048576.1", "0.0000000004656612873077392578125", "20\n", "abc", "20,10", "inf", "nan"}) {
            err.clear();
            CHECK(!maya::policy::parse_ram_gb(bad, bytes, err) && !err.empty(),
                  std::string("parse_ram_gb rejects invalid: ") + bad);
        }

        // resolve_ram_expert_budget precedence.
        const uint64_t os_cap = 64u * kGiB;
        const uint64_t tot_ex = 40u * kGiB;
        CHECK(maya::policy::resolve_ram_expert_budget(os_cap, true, 20u * kGiB, "4096", -1, tot_ex) == 20u * kGiB,
              "CLI --ram-gb overrides MAYA_Q4_RAM_PIN_CAP_MIB");
        CHECK(maya::policy::resolve_ram_expert_budget(os_cap, true, 0u, "20480", -1, tot_ex) == 0u,
              "CLI --ram-gb 0 overrides MAYA_Q4_RAM_PIN_CAP_MIB -> 0 bytes");
        CHECK(maya::policy::resolve_ram_expert_budget(os_cap, true, 100u * kGiB, nullptr, -1, tot_ex) == os_cap,
              "CLI --ram-gb clamped to OS pin_cap");
        CHECK(maya::policy::resolve_ram_expert_budget(os_cap, false, 0u, "20480", -1, tot_ex) == 20480u * kMiB,
              "MAYA_Q4_RAM_PIN_CAP_MIB applied when --ram-gb unset");

        if (maya_core_bin && maya_core_bin[0] != '\0') {
            auto run_cli_rc = [&](const std::string &cmd_args) -> int {
#if defined(_WIN32)
                const std::string full = std::string("\"\"") + maya_core_bin + "\" " + cmd_args + " >NUL 2>&1\"";
                return std::system(full.c_str());
#else
                const std::string full = std::string("\"") + maya_core_bin + "\" " + cmd_args + " >/dev/null 2>&1";
                const int st = std::system(full.c_str());
                return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#endif
            };
            CHECK(run_cli_rc("--ram-gb -5 --help") == 2, "CLI rejects --ram-gb -5 with exit code 2");
            CHECK(run_cli_rc("--ram-gb 0x10 --help") == 2, "CLI rejects --ram-gb 0x10 with exit code 2");
            CHECK(run_cli_rc("--ram-gb 1e-999 --help") == 2, "CLI rejects --ram-gb 1e-999 with exit code 2");
            CHECK(run_cli_rc("--ram-gb +20 --help") == 2, "CLI rejects --ram-gb +20 with exit code 2");
            CHECK(run_cli_rc("--ram-gb 1_0 --help") == 2, "CLI rejects --ram-gb 1_0 with exit code 2");
            CHECK(run_cli_rc("--ram-gb 20x --help") == 2, "CLI rejects --ram-gb 20x with exit code 2");
            CHECK(run_cli_rc("--ram-gb") == 2, "CLI rejects bare --ram-gb with exit code 2");
            CHECK(run_cli_rc("--ram-gb 0 --help") == 0, "CLI accepts --ram-gb 0 with --help");
            CHECK(run_cli_rc("--ram-gb 20 --help") == 0, "CLI accepts --ram-gb 20 with --help");

            // A-01: --repeatable --k f32 without --v must align between --plan and inference!
            CHECK(run_cli_rc("--plan nemochonk --repeatable --k f32 --json") == 0,
                  "A-01: --plan accepts --repeatable --k f32 without --v");
            CHECK(run_cli_rc("--model \"" + nc_path + "\" --backend cpu --repeatable --k f32 --ids 1,2 -n 1") == 0,
                  "A-01: inference accepts --repeatable --k f32 without --v matching --plan");
            CHECK(run_cli_rc("--plan nemochonk --repeatable --k f16 --json") == 2,
                  "A-01: --plan rejects asymmetric --repeatable --k f16 without --v");
            CHECK(run_cli_rc("--model \"" + nc_path + "\" --backend cpu --repeatable --k f16 --ids 1,2 -n 1") == 2,
                  "A-01: inference rejects asymmetric --repeatable --k f16 without --v matching --plan");
        }
    }

    // 4f. A-01 (window_quarantined_ on run_stage_prefill, forward_embd, draft_glm53_mtp, draft_hy4_mtp),
    //     B-06c (early-exit persistent_mmap_lease_ release), and B-08 (multi-rank TP peer graph invalidation).
    {
        auto reg    = maya::loader::builtin_registry(maya::loader::Paths{});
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
        CHECK(binder.bind(mod, inst.get(), geom) == 0, "A-01/B-08 bind succeeded");

        // A-01: window_quarantined_ must block run_stage_prefill and forward_embd on NemoChonk gpu_model.
        {
            MockHostDevOps ops;
            maya::e2e::gpu_model gm(mod, inst.get(), *source, binder, files->files.n_layer, geom, ops, 0, true);
            gm.mark_window_quarantined();
            const uint32_t tok = 1u;
            std::vector<float> logits;
            bool prefill_threw = false;
            try {
                gm.run_stage_prefill(&tok, 1u, &logits);
            } catch (const std::runtime_error &e) {
                prefill_threw = (std::string(e.what()).find("quarantined") != std::string::npos);
            }
            CHECK(prefill_threw, "A-01: run_stage_prefill must throw when window_quarantined_ is set");

            std::vector<float> fake_emb(256u, 0.0f);
            bool embd_threw = false;
            try {
                (void) gm.forward_embd(fake_emb.data(), 1u);
            } catch (const std::runtime_error &e) {
                embd_threw = (std::string(e.what()).find("quarantined") != std::string::npos);
            }
            CHECK(embd_threw, "A-01: forward_embd must throw when window_quarantined_ is set");

            std::vector<int32_t> draft_toks;
            std::vector<float>   draft_p;
            bool mtp_threw = false;
            try {
                (void) gm.draft_mtp(1u, 2, 0.0f, draft_toks, draft_p);
            } catch (const std::runtime_error &e) {
                mtp_threw = (std::string(e.what()).find("quarantined") != std::string::npos);
            }
            CHECK(mtp_threw, "A-01: draft_mtp must throw when window_quarantined_ is set");
        }

        // B-06c: Early-exit borrow_vram_for_vision with plans.empty() must release any newly acquired
        // persistent_mmap_lease_ so GGUF unmap is not permanently pinned!
        {
            auto src_mm = maya::loader::gguf_source::open(nc_path);
            auto &gf    = src_mm->mutable_file();
            const q4::gguf_tensor *w1 = nullptr;
            const q4::gguf_tensor *w2 = nullptr;
            for (const auto &t : gf.tensors()) {
                const std::string suffix = ".experts.w1.weight";
                if (t.name.size() > suffix.size() &&
                    t.name.compare(t.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
                    w1 = &t;
                    w2 = gf.tensor(t.name.substr(0u, t.name.size() - suffix.size()) + ".experts.w2.weight");
                    if (w2 != nullptr) break;
                }
            }
            CHECK(w1 != nullptr && w2 != nullptr, "B-06c found real NC expert tensors in GGUF");

            MockHostDevOps ops;
            ops.total_vram      = 64u * kMiB;
            q4_launch launch{};
            maya::exec::ExpertPool pool;
            pool.set_ram_budget_cap(0u);  // disk-only fallback
            (void) pool.register_group(3u, static_cast<uint32_t>(w1->ne[2]), {w1, w2});
            // Finalize with all experts in VRAM, passing source_file = &gf and non-zero RAM cap first
            // so persistent_mmap_lease_ is NOT held initially!
            pool.clear_ram_budget_cap();
            pool.finalize(ops, 0, launch, 0u, "", /*vram_override=*/32u * kMiB, /*ram_override=*/32u * kMiB, {}, {},
                          &gf, false);
            CHECK(pool.all_vram_resident() && !pool.needs_source_mmap(),
                  "B-06c setup: all experts in VRAM with no persistent mmap lease");
            // Force zero host RAM headroom + fail device pre-table alloc so contiguous plan skips -> plans.empty()!
            pool.set_host_memory_query_for_test([]() {
                q4::os::memory_info mi{};
                mi.ram_total = 16ull << 30; mi.ram_available = 1ull << 30; mi.ram_available_known = true;
                return mi;
            });
            ops.fail_device_after = ops.device_alloc_calls;
            auto lease = pool.borrow_vram_for_vision(ops, launch, 4096u);
            CHECK(!static_cast<bool>(lease) && lease.reclaimed_experts == 0u,
                  "B-06c: empty plans exits early with inactive lease");
            // Prove persistent_mmap_lease_ was NOT leaked by checking unmap succeeds!
            CHECK(gf.try_unmap_over_threshold(1u, /*defer_if_leased=*/true),
                  "B-06c: early-exit plans.empty() must not leak persistent_mmap_lease_");
            pool.release();
        }

        // B-08: Multi-rank TP peer graph invalidation & coordinator generation wiring across ranks.
        {
            MockHostDevOps ops;
            maya::e2e::gpu_model r0(mod, inst.get(), *source, binder, files->files.n_layer, geom, ops, 0, false);
            maya::e2e::gpu_model r1(mod, inst.get(), *source, binder, files->files.n_layer, geom, ops, 0, false);
            maya::exec::TpGraphCoordinator coord(ops, {0, 0}, nullptr, /*enabled=*/true);

            const auto nc_k0_a  = r0.nc_tp_graph_key(0u, false, true, coord.generation());
            const auto nc_k1_a  = r1.nc_tp_graph_key(0u, false, true, coord.generation());
            const auto glm_k0_a = r0.glm53_tp_graph_key(true, false, coord.generation());
            const auto glm_k1_a = r1.glm53_tp_graph_key(true, false, coord.generation());
            const uint64_t r1_tp_gen_before = r1.tp_graph_generation();

            // Simulate TpGenSync after rank 0 vision borrow: bump coordinator + invalidate ALL stages!
            coord.bump_generation();
            r0.invalidate_cached_graphs();
            r1.invalidate_cached_graphs();

            const auto nc_k0_b  = r0.nc_tp_graph_key(0u, false, true, coord.generation());
            const auto nc_k1_b  = r1.nc_tp_graph_key(0u, false, true, coord.generation());
            const auto glm_k0_b = r0.glm53_tp_graph_key(true, false, coord.generation());
            const auto glm_k1_b = r1.glm53_tp_graph_key(true, false, coord.generation());

            CHECK(r1.tp_graph_generation() > r1_tp_gen_before,
                  "B-08: peer TP rank 1 invalidate_cached_graphs() bumps peer tp_graph_generation");
            CHECK(nc_k0_b != nc_k0_a && nc_k1_b != nc_k1_a,
                  "B-08: nc_tp_graph_key invalidates across BOTH rank 0 and peer rank 1");
            CHECK(glm_k0_b != glm_k0_a && glm_k1_b != glm_k1_a,
                  "B-08: glm53_tp_graph_key invalidates across BOTH rank 0 and peer rank 1");
        }
    }

    // 4e. CPU empty-prefix & multi-row GDP verify-window keep 0..T rollback guard.
    {
        struct LoadedCpu {
            std::unique_ptr<maya::loader::gguf_source> source;
            std::unique_ptr<maya::loader::model_files_storage> files;
            maya::loader::Module module;
            std::shared_ptr<maya_arch> instance;
            maya::loader::geometry_values geom;
            std::unique_ptr<maya::loader::role_binder> binder;
            std::unique_ptr<maya::e2e::cpu_model> cm;
        };
        auto reg = maya::loader::builtin_registry(maya::loader::Paths{});
        auto open_cpu = [&]() {
            LoadedCpu out;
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
            out.cm = std::make_unique<maya::e2e::cpu_model>(
                out.module, out.instance.get(), *out.source, *out.binder, out.files->files.n_layer, out.geom);
            return out;
        };

        // Empty prefix (pos0=0, T=1, keep=0) -> clean continuation matches fresh reference.
        {
            auto r_ref = open_cpu();
            auto r_tst = open_cpu();
            std::vector<float> tmp;
            const uint32_t bogus = 19u;
            r_tst.cm->forward_all(&bogus, 1u, /*record_window=*/true, &tmp, nullptr);
            r_tst.cm->window_keep(0u);
            CHECK(r_tst.cm->position() == 0u, "CPU empty-prefix window_keep(0) resets position to 0");
            const uint32_t t0 = 3u;
            const auto l_ref = r_ref.cm->forward(&t0, 1u);
            const auto l_tst = r_tst.cm->forward(&t0, 1u);
            CHECK(strict_max_abs_diff(l_ref, l_tst, 64u) == 0.0f,
                  "CPU post-empty-prefix zero-keep matches clean continuation bit-for-bit");
        }

        // Every keep 0..T (T=3) after prefix [1, 2, 3].
        const uint32_t prompt[3] = {1u, 2u, 3u};
        const uint32_t win[3]    = {5u, 11u, 17u};
        const uint32_t next_tok  = 9u;
        for (uint32_t keep = 0; keep <= 3u; ++keep) {
            auto r_ref = open_cpu();
            auto r_tst = open_cpu();
            (void) r_ref.cm->forward(prompt, 3u);
            if (keep > 0u) (void) r_ref.cm->forward(win, keep);
            const auto l_ref = r_ref.cm->forward(&next_tok, 1u);

            (void) r_tst.cm->forward(prompt, 3u);
            std::vector<float> tmp;
            r_tst.cm->forward_all(win, 3u, /*record_window=*/true, &tmp, nullptr);
            r_tst.cm->window_keep(3u + keep);
            CHECK(r_tst.cm->position() == 3u + keep, "CPU window_keep sets exact position");
            const auto l_tst = r_tst.cm->forward(&next_tok, 1u);
            CHECK(strict_max_abs_diff(l_ref, l_tst, 64u) == 0.0f,
                  "CPU post-keep logits match fresh reference for every keep in 0..T");
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    try {
        TempDir dir;
        const std::string nc_path = build_tiny_nc_gguf(dir, "M-*EME-", /*E=*/256, /*NE=*/8);

        test_nceprof1_and_layer_mapping(dir);
        test_budget_ram_disk_and_demotion();
        test_real_pixtral_vision_and_serve(dir, nc_path);
        test_kv_raii_ram_gb_and_cpu_gdp(dir, nc_path, argc > 1 ? argv[1] : nullptr);
    } catch (const std::exception &e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
    if (g_fail != 0) {
        std::cerr << "test_nc_8gb_vram_fixes FAILED (" << g_fail << " failures)\n";
        return 1;
    }
    std::cout << "test_nc_8gb_vram_fixes PASS (all Round 1 & Round 2 host/CPU checks passed)\n";
    return 0;
}
