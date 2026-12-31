// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h41m2_ds4_exl3_fitq_latch_test.cpp - Wave-4C H41m2 GPU & shared-core verification suite:
//   1. DS4 EXL3 2.9 bpw heterogeneous mixed bit-width + GGUF dense batch GPU forward
//      (T=1 GEMV, T=8 and T=32 batched GEMM) vs exact FP64 reference, plus live
//      end-to-end DS4 gpu_model forward parity and 0 GPU allocation leaks.
//   2. Explicit clean FITQ refusal on DS4 and non-Qwen4MoE plug-in modules (T_FITQ,
//      T_FITQ_TABLE, fitq.* metadata, .fitq tensors/files) across gpu_model,
//      inspect_model, and open_module_backend, while preserving Qwen4MoE FITQ support.
//   3. FirstFaultLatch immutability against cascading faults, 16-thread race safety,
//      exact layer_idx + chunk_idx + token_offset + stage + op_name capture in live
//      gpu_model failure paths (chunked bounds, layer EXL3 mismatch, NaN logits),
//      and clean reset between runs.

#include "cpu/q4_cpu_exl3.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4t_tiny_fitq.h"
#include "src/exec/ds4_exl3_fitq_latch.h"
#include "src/exec/gpu_model.h"
#include "src/exec/inspect.h"
#include "src/exec/module_backend.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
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
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0xb7e151628aed2a6bull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return -1.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return mx;
}

std::vector<uint8_t> pack_exl3_matrix(const std::vector<float> &w_f32, uint32_t n_out, uint32_t n_in,
                                      uint32_t bits_x2, bool has_hadamard, uint16_t salt_base) {
    const uint32_t nt = n_in / 256u;
    const size_t   tb = maya::exl3::tile_bytes(bits_x2);
    std::vector<uint8_t> out(static_cast<size_t>(n_out) * nt * tb);
    for (uint32_t o = 0; o < n_out; ++o) {
        for (uint32_t ti = 0; ti < nt; ++ti) {
            const float *src = w_f32.data() + static_cast<size_t>(o) * n_in + static_cast<size_t>(ti) * 256u;
            uint8_t     *dst = out.data() + (static_cast<size_t>(o) * nt + ti) * tb;
            const uint16_t salt = static_cast<uint16_t>((salt_base + o * 31u + ti * 7u) & 0x7fffu);
            maya::exl3::pack_tile(src, dst, bits_x2, has_hadamard, salt);
        }
    }
    return out;
}

std::vector<float> dequant_exl3_matrix(const std::vector<uint8_t> &packed, uint32_t n_out, uint32_t n_in,
                                       uint32_t bits_x2) {
    const uint32_t nt = n_in / 256u;
    const size_t   tb = maya::exl3::tile_bytes(bits_x2);
    std::vector<float> out(static_cast<size_t>(n_out) * n_in);
    for (uint32_t o = 0; o < n_out; ++o) {
        for (uint32_t ti = 0; ti < nt; ++ti) {
            const uint8_t *src = packed.data() + (static_cast<size_t>(o) * nt + ti) * tb;
            float         *dst = out.data() + static_cast<size_t>(o) * n_in + static_cast<size_t>(ti) * 256u;
            maya::exl3::dequant_tile_scalar(src, bits_x2, dst);
        }
    }
    return out;
}

struct TensorDef {
    std::string          name;
    std::vector<int64_t> ne;
    uint32_t             type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_f32_tensor(const std::string &name, const std::vector<int64_t> &ne,
                          const std::vector<float> *override_vals = nullptr) {
    TensorDef t;
    t.name = name;
    t.ne   = ne;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    const uint64_t seed = fnv1a(name);
    const double   s    = (ne.size() == 1) ? 0.08 : (0.35 / std::sqrt(static_cast<double>(ne[0])));
    for (int64_t i = 0; i < n; ++i) {
        float v = 0.0f;
        if (override_vals != nullptr) {
            v = (*override_vals)[static_cast<size_t>(i)];
        } else {
            v = static_cast<float>(s * unit_of(seed, static_cast<size_t>(i)));
            if (ne.size() == 1 && name.find("norm") != std::string::npos) {
                v = static_cast<float>(1.0 + 0.04 * unit_of(seed, static_cast<size_t>(i)));
            }
        }
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        for (int b = 0; b < 4; ++b) {
            t.bytes[static_cast<size_t>(i) * 4u + static_cast<size_t>(b)] =
                static_cast<uint8_t>((bits >> (8 * b)) & 0xffu);
        }
    }
    return t;
}

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t             count = 0;
    void put_u32(uint32_t v) {
        for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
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
    void u32(const std::string &k, uint32_t v) {
        put_str(k);
        put_u32(4);
        put_u32(v);
        ++count;
    }
    void f32(const std::string &k, float v) {
        put_str(k);
        put_u32(6);
        put_f32(v);
        ++count;
    }
    void str(const std::string &k, const std::string &v) {
        put_str(k);
        put_u32(8);
        put_str(v);
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &vals) {
        put_str(k);
        put_u32(9);
        put_u32(7);
        put_u64(vals.size());
        for (uint8_t v : vals) bytes.push_back(v ? 1u : 0u);
        ++count;
    }
    void u32_array(const std::string &k, const std::vector<uint32_t> &vals) {
        put_str(k);
        put_u32(9);
        put_u32(4);
        put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
};

std::vector<uint8_t> make_gguf(const KvWriter &kv, const std::vector<TensorDef> &tensors, uint64_t align = 32) {
    KvWriter k = kv;
    k.u32("general.alignment", static_cast<uint32_t>(align));
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    auto put_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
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
        offset += (t.bytes.size() + align - 1u) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const TensorDef &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    return out;
}

void write_file_bytes(const std::string &path, const std::vector<uint8_t> &bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) throw std::runtime_error("short write " + path);
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ fnv1a(tag);
        path = std::filesystem::temp_directory_path() / ("maya_h41m2_" + tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const std::string &name) const { return (path / name).string(); }
};

struct Ds4TestShape {
    uint32_t n_layer = 3;
    uint32_t E       = 256;  // 256-aligned for direct EXL3 tiles
    uint32_t H       = 4;
    uint32_t KVR     = 64;
    uint32_t QR      = 64;
    uint32_t ROT     = 16;
    uint32_t IH      = 4;
    uint32_t ID      = 32;
    uint32_t NE      = 4;
    uint32_t NEU     = 2;
    uint32_t FF      = 64;
    uint32_t HC      = 4;
    uint32_t V       = 64;
};

struct Ds4BuildOpts {
    bool                                               inject_fitq_meta   = false;
    bool                                               inject_fitq_tensor = false;
    bool                                               inject_nan_outnorm = false;
    std::unordered_map<std::string, std::vector<float>> f32_overrides;
};

void build_ds4_gguf(const Ds4TestShape &s, const std::string &path, const Ds4BuildOpts &opts = {}) {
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
    kv.u32("deepseek41.attention.indexer.candidate_source_layer", 1);
    kv.u32_array("deepseek41.attention.kv_source_layers", {0, 1});
    kv.u32_array("deepseek41.attention.indexer.source_layers", {0, 1, 2});
    kv.u32("deepseek41.rope.dimension_count", s.ROT);
    kv.f32("deepseek41.rope.freq_base", 10000.0f);
    kv.f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.u32("deepseek41.expert_count", s.NE);
    kv.u32("deepseek41.expert_used_count", s.NEU);
    kv.u32("deepseek41.expert_feed_forward_length", s.FF);
    kv.f32("deepseek41.expert_weights_scale", 1.5f);
    kv.u32("deepseek41.hyper_connection.count", s.HC);
    kv.u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    kv.u32("deepseek41.vocab_size", s.V);
    kv.bool_array("maya.layer_is_recurrent", std::vector<uint8_t>(s.n_layer, 0));
    kv.bool_array("maya.layer_is_side", std::vector<uint8_t>(s.n_layer, 0));

    if (opts.inject_fitq_meta) {
        kv.str("fitq.version", "1.0");
        kv.str("fitq.code", "t3");
    }

    auto mk = [&](const std::string &name, const std::vector<int64_t> &ne) {
        auto it = opts.f32_overrides.find(name);
        return make_f32_tensor(name, ne, (it != opts.f32_overrides.end()) ? &it->second : nullptr);
    };

    std::vector<TensorDef> ts;
    const int64_t E = s.E, H = s.H, KVR = s.KVR, QR = s.QR, HC = s.HC, HC_OUT = HC * HC + 2 * HC;
    ts.push_back(mk("token_embd.weight", {E, s.V}));
    if (opts.inject_nan_outnorm) {
        std::vector<float> bad_norm(s.E, 1.0f);
        bad_norm[3] = std::numeric_limits<float>::quiet_NaN();
        ts.push_back(make_f32_tensor("output_norm.weight", {E}, &bad_norm));
    } else {
        ts.push_back(mk("output_norm.weight", {E}));
    }
    ts.push_back(mk("output.weight", {E, s.V}));

    for (uint32_t il = 0; il < s.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(mk(p + "attn_norm.weight", {E}));
        ts.push_back(mk(p + "ffn_norm.weight", {E}));
        ts.push_back(mk(p + "hc_attn_fn.weight", {HC * E, HC_OUT}));
        ts.push_back(mk(p + "hc_attn_base.weight", {HC_OUT}));
        ts.push_back(mk(p + "hc_attn_scale.weight", {3}));
        ts.push_back(mk(p + "hc_ffn_fn.weight", {HC * E, HC_OUT}));
        ts.push_back(mk(p + "hc_ffn_base.weight", {HC_OUT}));
        ts.push_back(mk(p + "hc_ffn_scale.weight", {3}));

        ts.push_back(mk(p + "attn_q_a.weight", {E, QR}));
        ts.push_back(mk(p + "attn_q_a_norm.weight", {QR}));
        ts.push_back(mk(p + "attn_q_b.weight", {QR, H * KVR}));
        ts.push_back(mk(p + "attn_kv.weight", {E, KVR}));
        ts.push_back(mk(p + "attn_kv_a_norm.weight", {KVR}));
        ts.push_back(mk(p + "attn_sinks.weight", {H}));
        ts.push_back(mk(p + "attn_output.weight", {H * KVR, E}));

        if (il == 0 || il == 1) {
            ts.push_back(mk(p + "attn_compressor_norm.weight", {KVR}));
            ts.push_back(mk(p + "attn_compressor_gate.weight", {E, KVR}));
            ts.push_back(mk(p + "attn_compressor_kv.weight", {E, KVR}));
        }
        ts.push_back(mk(p + "indexer.k_norm.weight", {s.ID}));
        ts.push_back(mk(p + "indexer.proj.weight", {E, s.IH}));
        ts.push_back(mk(p + "indexer.attn_k.weight", {KVR, s.ID}));
        ts.push_back(mk(p + "indexer.attn_q_b.weight", {QR, static_cast<int64_t>(s.IH) * s.ID}));

        ts.push_back(mk(p + "ffn_gate_inp.weight", {E, s.NE}));
        ts.push_back(mk(p + "exp_probs_b.bias", {s.NE}));
        ts.push_back(mk(p + "exp_probs_b_vl.bias", {s.NE}));
        ts.push_back(mk(p + "ffn_gate_exps.weight", {E, s.FF, s.NE}));
        ts.push_back(mk(p + "ffn_up_exps.weight", {E, s.FF, s.NE}));
        ts.push_back(mk(p + "ffn_down_exps.weight", {s.FF, E, s.NE}));
        ts.push_back(mk(p + "ffn_gate_shexp.weight", {E, s.FF}));
        ts.push_back(mk(p + "ffn_up_shexp.weight", {E, s.FF}));
        ts.push_back(mk(p + "ffn_down_shexp.weight", {s.FF, E}));
    }

    if (opts.inject_fitq_tensor) {
        ts.push_back(make_f32_tensor("blk.0.attn_q_a.fitq", {E, QR}));
    }

    write_file_bytes(path, make_gguf(kv, ts));
}

// ============================================================================
// Test 1: DS4 2.9 bpw heterogeneous EXL3 + GGUF mixed dense batch on GPU
// ============================================================================

void test_ds4_exl3_mixed_batch_gpu(q4_dev_ops &ops) {
    std::printf("--- Test 1: DS4 2.9 bpw Mixed EXL3 + GGUF Dense Batch GPU (T=1, 8, 32) ---\n");
    using namespace maya::exec;

    // 1a. Verify DS4 2.9 bpw profile spec
    const Ds4Exl3Spec prof = Ds4Exl3Spec::make_ds4_2p9bpw_profile(
        /*n_layer=*/6u, /*n_embd=*/512u, /*q_lora_rank=*/256u, /*kv_lora_rank=*/256u,
        /*n_head=*/4u, /*n_ff=*/256u, /*n_expert=*/16u);
    prof.validate_all();
    const double eff_bpw = prof.effective_bpw();
    check(prof.is_heterogeneous() && eff_bpw >= 2.70 && eff_bpw <= 3.10,
          "Ds4Exl3Spec 2.9 bpw profile is heterogeneous with effective_bpw=" + std::to_string(eff_bpw));

    // Verify invalid spec rejection
    bool bad_bx2_rejected = false;
    try {
        Ds4Exl3TensorSpec bad{};
        bad.name    = "bad.weight";
        bad.n_out   = 32u;
        bad.n_in    = 256u;
        bad.bits_x2 = 9u;  // unsupported
        bad.validate();
    } catch (const std::invalid_argument &) {
        bad_bx2_rejected = true;
    }
    check(bad_bx2_rejected, "Ds4Exl3TensorSpec rejects unsupported bits_x2=9");

    // 1b. Direct mixed dense batch: 5 EXL3 bit-widths (2.0, 3.0, 3.5, 4.0, 6.0 bpw; mixed plain/Hadamard)
    //     + 2 GGUF dense matrices (F32 + F16) sharing the same d_x[T, 512].
    const uint32_t n_in = 512u;
    struct Exl3Case {
        std::string name;
        uint32_t    n_out;
        uint32_t    bits_x2;
        bool        had;
    };
    const std::vector<Exl3Case> exl3_cases = {
        {"blk.0.attn_q_a.weight",       128u, 12u, true},   // 6.0 bpw Hadamard
        {"blk.0.attn_kv.weight",         64u,  8u, false},  // 4.0 bpw plain
        {"blk.0.ffn_gate_shexp.weight",  96u,  7u, true},   // 3.5 bpw Hadamard
        {"blk.0.ffn_up_shexp.weight",    96u,  6u, false},  // 3.0 bpw plain
        {"blk.0.ffn_down_shexp.weight",  64u,  4u, true},   // 2.0 bpw Hadamard
    };

    const uint32_t gguf_f32_out = 32u;
    const uint32_t gguf_f16_out = 48u;

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    // Upload EXL3 weights
    std::vector<std::vector<uint8_t>> exl3_host_packed(exl3_cases.size());
    std::vector<void *>               exl3_dev_w(exl3_cases.size(), nullptr);
    for (size_t i = 0; i < exl3_cases.size(); ++i) {
        const auto &c = exl3_cases[i];
        std::vector<float> wf(static_cast<size_t>(c.n_out) * n_in);
        const uint64_t seed = fnv1a(c.name);
        for (size_t k = 0; k < wf.size(); ++k) wf[k] = static_cast<float>(0.6 * unit_of(seed, k));
        exl3_host_packed[i] = pack_exl3_matrix(wf, c.n_out, n_in, c.bits_x2, c.had, static_cast<uint16_t>(17u + i));
        exl3_dev_w[i] = ops.alloc(0, exl3_host_packed[i].size(), q4_mem::device);
        ops.copy(launch, exl3_dev_w[i], exl3_host_packed[i].data(), exl3_host_packed[i].size());
    }

    // Upload GGUF F32 & F16 dense weights
    std::vector<float> w_gguf_f32(static_cast<size_t>(gguf_f32_out) * n_in);
    for (size_t k = 0; k < w_gguf_f32.size(); ++k) {
        w_gguf_f32[k] = static_cast<float>(0.5 * unit_of(fnv1a("gguf_f32"), k));
    }
    void *d_w_f32 = ops.alloc(0, w_gguf_f32.size() * sizeof(float), q4_mem::device);
    ops.copy(launch, d_w_f32, w_gguf_f32.data(), w_gguf_f32.size() * sizeof(float));

    std::vector<uint16_t> w_gguf_f16_bits(static_cast<size_t>(gguf_f16_out) * n_in);
    std::vector<float>    w_gguf_f16_ref(static_cast<size_t>(gguf_f16_out) * n_in);
    for (size_t k = 0; k < w_gguf_f16_bits.size(); ++k) {
        const float v = static_cast<float>(0.5 * unit_of(fnv1a("gguf_f16"), k));
        w_gguf_f16_bits[k] = q4::fp32_to_fp16(v);
        w_gguf_f16_ref[k]  = q4::fp16_to_fp32(w_gguf_f16_bits[k]);
    }
    void *d_w_f16 = ops.alloc(0, w_gguf_f16_bits.size() * sizeof(uint16_t), q4_mem::device);
    ops.copy(launch, d_w_f16, w_gguf_f16_bits.data(), w_gguf_f16_bits.size() * sizeof(uint16_t));
    ops.sync(launch);

    q4_wdesc wd_f32{};
    wd_f32.data      = static_cast<const uint8_t *>(d_w_f32);
    wd_f32.type      = q4::T_F32;
    wd_f32.n_in      = static_cast<int32_t>(n_in);
    wd_f32.n_out     = static_cast<int32_t>(gguf_f32_out);
    wd_f32.row_bytes = static_cast<uint64_t>(n_in) * sizeof(float);
    wd_f32.scale     = 1.0f;

    q4_wdesc wd_f16{};
    wd_f16.data      = static_cast<const uint8_t *>(d_w_f16);
    wd_f16.type      = q4::T_F16;
    wd_f16.n_in      = static_cast<int32_t>(n_in);
    wd_f16.n_out     = static_cast<int32_t>(gguf_f16_out);
    wd_f16.row_bytes = static_cast<uint64_t>(n_in) * sizeof(uint16_t);
    wd_f16.scale     = 1.0f;

    for (uint32_t T : {1u, 8u, 32u}) {
        std::vector<float> h_x(static_cast<size_t>(T) * n_in);
        const uint64_t xseed = fnv1a("x_T" + std::to_string(T));
        for (size_t k = 0; k < h_x.size(); ++k) h_x[k] = static_cast<float>(0.75 * unit_of(xseed, k));

        void *d_x = ops.alloc(0, h_x.size() * sizeof(float), q4_mem::device);
        ops.copy(launch, d_x, h_x.data(), h_x.size() * sizeof(float));

        std::vector<void *> d_exl3_y(exl3_cases.size(), nullptr);
        for (size_t i = 0; i < exl3_cases.size(); ++i) {
            d_exl3_y[i] = ops.alloc(0, static_cast<size_t>(T) * exl3_cases[i].n_out * sizeof(float), q4_mem::device);
        }
        void *d_y_f32 = ops.alloc(0, static_cast<size_t>(T) * gguf_f32_out * sizeof(float), q4_mem::device);
        void *d_y_f16 = ops.alloc(0, static_cast<size_t>(T) * gguf_f16_out * sizeof(float), q4_mem::device);

        Ds4Exl3MixedBatch batch;
        batch.reserve(exl3_cases.size() + 2u);
        for (size_t i = 0; i < exl3_cases.size(); ++i) {
            batch.add_exl3(exl3_cases[i].name, static_cast<const uint8_t *>(exl3_dev_w[i]),
                           exl3_cases[i].n_out, n_in, exl3_cases[i].bits_x2, exl3_cases[i].had,
                           static_cast<float *>(d_exl3_y[i]));
        }
        batch.add_gguf("blk.0.ffn_gate_inp.weight", wd_f32, static_cast<float *>(d_y_f32));
        batch.add_gguf("blk.0.dense_f16.weight", wd_f16, static_cast<float *>(d_y_f16));

        FirstFaultLatch latch;
        ExecutionContext ctx{};
        ctx.layer_idx    = 0;
        ctx.chunk_idx    = 0;
        ctx.n_tokens     = T;
        ctx.stage        = (T == 1u) ? "decode" : "prefill";
        ctx.op_name      = "ds4_mixed_dense";

        const Ds4MixedBatchStats st =
            batch.execute(ops, launch, static_cast<const float *>(d_x), T, /*repeatable=*/false,
                          /*ds4_exact_prefill_t32=*/true, &latch, &ctx);
        ops.sync(launch);

        check(!latch.has_fault() && batch.is_mixed() && st.exl3_items == 5u && st.gguf_items == 2u &&
                  st.distinct_exl3_bitwidths == 5u,
              "Mixed batch T=" + std::to_string(T) + " stats (5 EXL3 bit-widths + 2 GGUF dense, 0 faults)");

        double min_cos = 1.0;
        double worst_diff = 0.0;
        for (size_t i = 0; i < exl3_cases.size(); ++i) {
            const size_t n = static_cast<size_t>(T) * exl3_cases[i].n_out;
            std::vector<float> y_gpu(n), y_ref(n);
            ops.copy(launch, y_gpu.data(), d_exl3_y[i], n * sizeof(float));
            ops.sync(launch);
            exl3_gemm_fp64_ref(exl3_host_packed[i].data(), h_x.data(), y_ref.data(),
                               T, exl3_cases[i].n_out, n_in, exl3_cases[i].bits_x2);
            min_cos    = std::min(min_cos, cosine_sim(y_gpu, y_ref));
            worst_diff = std::max(worst_diff, max_abs_diff(y_gpu, y_ref));
        }
        {
            const size_t n = static_cast<size_t>(T) * gguf_f32_out;
            std::vector<float> y_gpu(n), y_ref(n);
            ops.copy(launch, y_gpu.data(), d_y_f32, n * sizeof(float));
            ops.sync(launch);
            f32_gemm_fp64_ref(w_gguf_f32.data(), h_x.data(), y_ref.data(), T, gguf_f32_out, n_in);
            min_cos    = std::min(min_cos, cosine_sim(y_gpu, y_ref));
            worst_diff = std::max(worst_diff, max_abs_diff(y_gpu, y_ref));
        }
        {
            const size_t n = static_cast<size_t>(T) * gguf_f16_out;
            std::vector<float> y_gpu(n), y_ref(n);
            ops.copy(launch, y_gpu.data(), d_y_f16, n * sizeof(float));
            ops.sync(launch);
            f32_gemm_fp64_ref(w_gguf_f16_ref.data(), h_x.data(), y_ref.data(), T, gguf_f16_out, n_in);
            min_cos    = std::min(min_cos, cosine_sim(y_gpu, y_ref));
            worst_diff = std::max(worst_diff, max_abs_diff(y_gpu, y_ref));
        }

        char msg[192];
        std::snprintf(msg, sizeof msg,
                      "Mixed batch T=%u GPU vs FP64 ref parity (min_cos=%.6f, max_abs=%.3e)",
                      T, min_cos, worst_diff);
        check(min_cos >= 0.99999 && worst_diff < 1e-3, msg);

        ops.release(0, d_x, q4_mem::device);
        for (void *p : d_exl3_y) ops.release(0, p, q4_mem::device);
        ops.release(0, d_y_f32, q4_mem::device);
        ops.release(0, d_y_f16, q4_mem::device);
    }

    for (void *p : exl3_dev_w) ops.release(0, p, q4_mem::device);
    ops.release(0, d_w_f32, q4_mem::device);
    ops.release(0, d_w_f16, q4_mem::device);
}

// ============================================================================
// Test 2: Live end-to-end DS4 gpu_model with mixed EXL3 + GGUF dense batches
// ============================================================================

void test_ds4_live_gpu_model_mixed_exl3(q4_dev_ops &ops) {
    std::printf("--- Test 2: Live DS4 gpu_model Mixed-BPW EXL3 Forward Parity (T=1, 8, 32) & 0 Leaks ---\n");
    using namespace maya::exec;

    TempDir tmp("ds4_live");
    const Ds4TestShape shape{};
    const std::string base_path = tmp.file("ds4_base.gguf");
    const std::string ref_path  = tmp.file("ds4_ref_dequant.gguf");

    // Pack 5 heterogeneous EXL3 dense weights across layers 0 and 1 (mixing 2.0, 3.0, 3.5, 4.0, 6.0 bpw),
    // leaving all other projections (router, Q_b, output, layer 2, etc.) as GGUF F32 so gpu_mm_multi_tensors
    // executes real mixed EXL3 + GGUF batches inside emit_ds4_step!
    struct OverrideSpec {
        std::string name;
        int32_t     layer_idx;
        uint32_t    n_out;
        uint32_t    n_in;
        uint32_t    bits_x2;
        bool        had;
    };
    const std::vector<OverrideSpec> ovs = {
        {"blk.0.attn_q_a.weight",       0, shape.QR,  shape.E,  8u, true},   // 4.0 bpw Hadamard (batched with attn_kv)
        {"blk.0.attn_kv.weight",        0, shape.KVR, shape.E,  6u, false},  // 3.0 bpw plain   (batched with attn_q_a)
        {"blk.0.ffn_gate_shexp.weight", 0, shape.FF,  shape.E,  7u, true},   // 3.5 bpw Hadamard (batched with gate_inp F32 + up_shexp EXL3!)
        {"blk.0.ffn_up_shexp.weight",   0, shape.FF,  shape.E,  4u, false},  // 2.0 bpw plain
        {"blk.1.attn_q_a.weight",       1, shape.QR,  shape.E, 12u, true},   // 6.0 bpw Hadamard (batched with blk.1.attn_kv F32!)
    };

    Ds4Exl3Spec spec{};
    spec.target_bpw = 2.9;
    Ds4BuildOpts ref_opts{};

    for (size_t i = 0; i < ovs.size(); ++i) {
        const auto &o = ovs[i];
        std::vector<float> orig(static_cast<size_t>(o.n_out) * o.n_in);
        const uint64_t seed = fnv1a(o.name);
        const double   s    = 0.35 / std::sqrt(static_cast<double>(o.n_in));
        for (size_t k = 0; k < orig.size(); ++k) orig[k] = static_cast<float>(s * unit_of(seed, k));

        Ds4Exl3TensorSpec ts{};
        ts.name         = o.name;
        ts.layer_idx    = o.layer_idx;
        ts.n_out        = o.n_out;
        ts.n_in         = o.n_in;
        ts.bits_x2      = o.bits_x2;
        ts.has_hadamard = o.had;
        ts.packed_bytes = pack_exl3_matrix(orig, o.n_out, o.n_in, o.bits_x2, o.had, static_cast<uint16_t>(100u + i));

        ref_opts.f32_overrides[o.name] = dequant_exl3_matrix(ts.packed_bytes, o.n_out, o.n_in, o.bits_x2);
        spec.add_tensor(std::move(ts));
    }

    build_ds4_gguf(shape, base_path);
    build_ds4_gguf(shape, ref_path, ref_opts);

    static const auto registry = maya::loader::builtin_registry({});
    auto open_ds4 = [&](const std::string &path, bool attach_exl3) {
        struct Loaded {
            std::unique_ptr<maya::loader::gguf_source>         src;
            std::unique_ptr<maya::loader::model_files_storage> files;
            maya::loader::Module                               mod;
            std::shared_ptr<maya_arch>                         inst;
            maya::loader::geometry_values                      geom;
            std::unique_ptr<maya::loader::role_binder>         binder;
            std::unique_ptr<maya::e2e::gpu_model>              model;
        };
        auto out = std::make_unique<Loaded>();
        out->src = maya::loader::gguf_source::open(path);
        maya_file_view view{};
        view.struct_size  = sizeof view;
        view.format       = "gguf";
        view.architecture = out->src->architecture().c_str();
        out->mod          = registry.select(view);
        out->files        = maya::loader::make_model_files(*out->src);
        out->inst         = maya::loader::create(out->mod, nullptr, &out->files->files);
        out->geom         = maya::loader::read_geometry(*out->src);
        out->binder       = std::make_unique<maya::loader::role_binder>(*out->src, out->files->files.n_layer);
        if (out->binder->bind(out->mod, out->inst.get(), out->geom) != 0) {
            throw std::runtime_error("bind failed: " + out->binder->error());
        }
        out->model = std::make_unique<maya::e2e::gpu_model>(
            out->mod, out->inst.get(), *out->src, *out->binder, out->files->files.n_layer,
            out->geom, ops, 0, /*repeatable=*/false);
        if (attach_exl3) {
            out->model->attach_ds4_exl3_spec(spec);
        }
        return out;
    };

    const uint64_t allocs_before = maya::e2e::gpu_model::global_live_allocs();
    {
        auto m_exl3 = open_ds4(base_path, /*attach_exl3=*/true);
        auto m_ref  = open_ds4(ref_path, /*attach_exl3=*/false);

        check(m_exl3->model->has_ds4_exl3_spec() && m_exl3->model->stats().ds4_exl3_weight_bytes_gpu > 0u,
              "gpu_model attached DS4 mixed-bpw EXL3 spec onto GPU");

        // T=1 decode parity
        const uint32_t tok0 = 7u;
        const std::vector<float> l_exl3_t1 = m_exl3->model->forward(&tok0, 1u);
        const std::vector<float> l_ref_t1  = m_ref->model->forward(&tok0, 1u);
        const double cos_t1 = cosine_sim(l_exl3_t1, l_ref_t1);
        const uint32_t arg_exl3_t1 = static_cast<uint32_t>(
            std::max_element(l_exl3_t1.begin(), l_exl3_t1.end()) - l_exl3_t1.begin());
        const uint32_t arg_ref_t1 = static_cast<uint32_t>(
            std::max_element(l_ref_t1.begin(), l_ref_t1.end()) - l_ref_t1.begin());
        check(cos_t1 >= 0.99995 && arg_exl3_t1 == arg_ref_t1,
              "Live DS4 gpu_model T=1 EXL3 mixed forward parity (cos=" + std::to_string(cos_t1) + ")");

        // T=8 prefill parity
        const std::vector<uint32_t> toks8 = {3, 11, 19, 27, 5, 41, 2, 17};
        const std::vector<float> l_exl3_t8 = m_exl3->model->forward(toks8.data(), static_cast<uint32_t>(toks8.size()));
        const std::vector<float> l_ref_t8  = m_ref->model->forward(toks8.data(), static_cast<uint32_t>(toks8.size()));
        const double cos_t8 = cosine_sim(l_exl3_t8, l_ref_t8);
        check(cos_t8 >= 0.99995, "Live DS4 gpu_model T=8 EXL3 mixed forward parity (cos=" + std::to_string(cos_t8) + ")");

        // T=32 prefill parity (reset first for clean sequence comparison)
        m_exl3->model->reset();
        m_ref->model->reset();
        std::vector<uint32_t> toks32(32u);
        for (uint32_t i = 0; i < 32u; ++i) toks32[i] = (i * 13u + 5u) % shape.V;
        const std::vector<float> l_exl3_t32 = m_exl3->model->forward(toks32.data(), 32u);
        const std::vector<float> l_ref_t32  = m_ref->model->forward(toks32.data(), 32u);
        const double cos_t32 = cosine_sim(l_exl3_t32, l_ref_t32);
        const auto st = m_exl3->model->stats();
        check(cos_t32 >= 0.99995 && st.ds4_exl3_mixed_batches > 0u && st.ds4_exl3_gemm_launches > 0u,
              "Live DS4 gpu_model T=32 EXL3 mixed forward parity (cos=" + std::to_string(cos_t32) +
                  ", mixed_batches=" + std::to_string(st.ds4_exl3_mixed_batches) +
                  ", exl3_launches=" + std::to_string(st.ds4_exl3_gemm_launches) + ")");
    }
    const uint64_t allocs_after = maya::e2e::gpu_model::global_live_allocs();
    check(allocs_after == allocs_before && allocs_after == 0u,
          "Live DS4 gpu_model EXL3 teardown leaked 0 GPU allocations (live=" + std::to_string(allocs_after) + ")");
}

// ============================================================================
// Test 3: Explicit clean FITQ refusal (DS4/plug-ins refused, Qwen4MoE allowed)
// ============================================================================

void test_fitq_refusal_policy(q4_dev_ops &ops) {
    std::printf("--- Test 3: Explicit Clean FITQ Refusal (DS4/plug-ins refused, Qwen4MoE allowed) ---\n");
    using namespace maya::exec;

    // 3a. Module policy table
    check(module_supports_fitq("qwen4moe") && !module_supports_fitq("ds4") && !module_supports_fitq("hy4") &&
              !module_supports_fitq("glm53") && !module_supports_fitq("ik2") && !module_supports_fitq("nemochonk"),
          "module_supports_fitq allows qwen4moe only and refuses ds4/hy4/glm53/ik2/nemochonk");

    // 3b. Single tensor checks (T_FITQ, T_FITQ_TABLE, .fitq suffix)
    q4::gguf_tensor t_fitq{};
    t_fitq.name = "blk.0.attn_q_a.weight";
    t_fitq.type = q4::T_FITQ;
    const auto r_ds4_tf = check_fitq_tensor("ds4", t_fitq);
    const auto r_q4_tf  = check_fitq_tensor("qwen4moe", t_fitq);
    check(!r_ds4_tf.allowed && r_ds4_tf.detected &&
              r_ds4_tf.message.find("blk.0.attn_q_a.weight") != std::string::npos &&
              r_ds4_tf.message.find("ds4") != std::string::npos &&
              r_ds4_tf.message.find("GGUF") != std::string::npos &&
              r_ds4_tf.message.find("EXL3") != std::string::npos,
          "T_FITQ tensor refused cleanly for ds4 with actionable message");
    check(r_q4_tf.allowed && r_q4_tf.detected, "T_FITQ tensor remains allowed for qwen4moe");

    // 3c. DS4 GGUF with fitq.* metadata -> refused by inspect_model, open_module_backend, and gpu_model
    TempDir tmp("fitq_refusal");
    const Ds4TestShape shape{};
    const std::string ds4_fitq_meta_path = tmp.file("ds4_fitq_meta.gguf");
    Ds4BuildOpts meta_opts{};
    meta_opts.inject_fitq_meta = true;
    build_ds4_gguf(shape, ds4_fitq_meta_path, meta_opts);

    const inspect_result ir_meta = inspect_model(ds4_fitq_meta_path);
    check(ir_meta.module.matched && ir_meta.module.id == "ds4" && !ir_meta.tensor_map.ok &&
              ir_meta.tensor_map.error.find("FITQ") != std::string::npos &&
              ir_meta.tensor_map.error.find("fitq.version") != std::string::npos &&
              ir_meta.tensor_map.error.find("GGUF") != std::string::npos &&
              ir_meta.tensor_map.error.find("EXL3") != std::string::npos,
          "inspect_model cleanly refuses DS4 GGUF carrying fitq.* metadata");

    bool mb_refused_meta = false;
    try {
        module_backend_options mb_opt{};
        mb_opt.model_path   = ds4_fitq_meta_path;
        mb_opt.backend_name = "cpu";
        (void) make_module_backend(mb_opt);
    } catch (const q4::error &e) {
        const std::string msg = e.what();
        mb_refused_meta = (msg.find("FITQ") != std::string::npos && msg.find("ds4") != std::string::npos &&
                           msg.find("EXL3") != std::string::npos);
    }
    check(mb_refused_meta, "make_module_backend cleanly refuses DS4 with fitq.* metadata");

    bool gm_refused_meta = false;
    try {
        static const auto registry = maya::loader::builtin_registry({});
        auto src = maya::loader::gguf_source::open(ds4_fitq_meta_path);
        maya_file_view view{};
        view.struct_size  = sizeof view;
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        auto mod          = registry.select(view);
        auto files        = maya::loader::make_model_files(*src);
        auto inst         = maya::loader::create(mod, nullptr, &files->files);
        auto geom         = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, files->files.n_layer);
        (void) binder.bind(mod, inst.get(), geom);
        maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, files->files.n_layer, geom, ops, 0, true);
    } catch (const q4::error &e) {
        const std::string msg = e.what();
        gm_refused_meta = (msg.find("FITQ") != std::string::npos && msg.find("fitq.version") != std::string::npos &&
                           msg.find("GGUF") != std::string::npos);
    }
    check(gm_refused_meta, "gpu_model constructor cleanly refuses DS4 with fitq.* metadata");

    // 3d. DS4 GGUF with .fitq tensor name -> refused cleanly
    const std::string ds4_fitq_tpath = tmp.file("ds4_fitq_tensor.gguf");
    Ds4BuildOpts t_opts{};
    t_opts.inject_fitq_tensor = true;
    build_ds4_gguf(shape, ds4_fitq_tpath, t_opts);
    const inspect_result ir_ten = inspect_model(ds4_fitq_tpath);
    check(ir_ten.module.matched && ir_ten.module.id == "ds4" && !ir_ten.tensor_map.ok &&
              ir_ten.tensor_map.error.find("blk.0.attn_q_a.fitq") != std::string::npos &&
              ir_ten.tensor_map.error.find("EXL3") != std::string::npos,
          "inspect_model cleanly refuses DS4 GGUF with .fitq tensor name");

    // 3e. Real synthetic Qwen4MoE FITQ 1.0 container -> ALLOWED on qwen4moe, REFUSED if presented to ds4/hy4!
    const std::filesystem::path q4_fitq_dir = tmp.path / "qwen4_tiny_fitq";
    const std::string q4_dir_str = q4t::make_tiny_fitq(q4_fitq_dir);
    auto q4_gf = q4::gguf_model_file::open(q4_dir_str);
    const auto q4_policy = check_fitq_policy("qwen4moe", *q4_gf);
    const auto ds4_on_q4 = check_fitq_policy("ds4", *q4_gf);
    const auto hy4_on_q4 = check_fitq_policy("hy4", *q4_gf);
    check(q4_gf->is_fitq() && q4_policy.detected && q4_policy.allowed,
          "Real FITQ 1.0 container remains ALLOWED for qwen4moe");
    check(!ds4_on_q4.allowed && ds4_on_q4.detected &&
              ds4_on_q4.message.find("ds4") != std::string::npos &&
              ds4_on_q4.message.find("GGUF") != std::string::npos &&
              ds4_on_q4.message.find("EXL3") != std::string::npos &&
              !hy4_on_q4.allowed,
          "Real FITQ 1.0 container cleanly refused for ds4 & hy4 plug-in modules");

    const inspect_result ir_q4 = inspect_model(q4_dir_str);
    check(ir_q4.format == "fitq" && ir_q4.module.matched && ir_q4.module.id == "qwen4moe" && ir_q4.tensor_map.ok,
          "inspect_model preserves Qwen4MoE FITQ 1.0 inspection intact");
}

// ============================================================================
// Test 4: FirstFaultLatch immutability, multi-threaded race safety, and live
//         gpu_model layer/chunk/stage/op_name capture + reset
// ============================================================================

void test_first_fault_latch_and_live_gpu_model(q4_dev_ops &ops) {
    std::printf("--- Test 4: FirstFaultLatch Immutability, Race Safety & Live gpu_model Faults ---\n");
    using namespace maya::exec;

    // 4a. First-fault immutability against cascading faults
    {
        FirstFaultLatch latch;
        check(!latch.has_fault() && latch.total_faults() == 0u, "Fresh FirstFaultLatch starts clear");

        const bool won0 = latch.record(3, 2, 16u, 8u, 1u, "mla", "sparse_attn",
                                       static_cast<int32_t>(FaultCode::NonFinite), "first NaN in sparse_attn");
        check(won0 && latch.has_fault() && latch.total_faults() == 1u, "First fault latches and returns true");

        for (int k = 0; k < 10; ++k) {
            const bool won_k = latch.record(3 + k, 2 + k, 99u, 1u, 5u, "decode", "cascading_op",
                                            static_cast<int32_t>(FaultCode::BackendError), "secondary fault");
            if (won_k) check(false, "Cascading fault must never return true");
        }
        const FaultRecord snap = latch.snapshot();
        const std::string fmt  = latch.format();
        check(snap.latched && snap.layer_idx == 3 && snap.chunk_idx == 2 && snap.token_offset == 16u &&
                  snap.n_tokens == 8u && snap.seq_slot == 1u && snap.stage == "mla" &&
                  snap.op_name == "sparse_attn" && snap.error_code == static_cast<int32_t>(FaultCode::NonFinite) &&
                  snap.detail == "first NaN in sparse_attn" && snap.total_faults == 11u &&
                  fmt.find("layer=3") != std::string::npos && fmt.find("chunk=2") != std::string::npos &&
                  fmt.find("cascading_faults=10") != std::string::npos,
              "FirstFaultLatch preserves exact first fault across 10 cascading secondary faults");

        latch.reset();
        check(!latch.has_fault() && latch.total_faults() == 0u && latch.format().empty(),
              "FirstFaultLatch::reset clears all state cleanly");
    }

    // 4b. Multi-threaded race safety (16 threads x 1000 concurrent record() calls)
    {
        FirstFaultLatch latch;
        constexpr int kThreads = 16;
        constexpr int kIters   = 1000;
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<int> winners{0};
        std::atomic<int> winner_tid{-1};

        std::vector<std::thread> pool;
        pool.reserve(kThreads);
        for (int tid = 0; tid < kThreads; ++tid) {
            pool.emplace_back([&, tid]() {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                for (int it = 0; it < kIters; ++it) {
                    const std::string stage = "thr_" + std::to_string(tid);
                    const std::string op    = "op_" + std::to_string(tid);
                    const std::string det   = "detail_tid_" + std::to_string(tid);
                    if (latch.record(tid, it, static_cast<uint32_t>(tid * 10), 4u, static_cast<uint32_t>(tid),
                                     stage, op, static_cast<int32_t>(FaultCode::BackendError), det)) {
                        winners.fetch_add(1, std::memory_order_acq_rel);
                        winner_tid.store(tid, std::memory_order_release);
                    }
                }
            });
        }
        while (ready.load(std::memory_order_acquire) < kThreads) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (auto &th : pool) th.join();

        const int wtid = winner_tid.load(std::memory_order_acquire);
        const FaultRecord snap = latch.snapshot();
        check(winners.load() == 1 && wtid >= 0 && snap.latched && snap.layer_idx == wtid &&
                  snap.seq_slot == static_cast<uint32_t>(wtid) && snap.stage == ("thr_" + std::to_string(wtid)) &&
                  snap.op_name == ("op_" + std::to_string(wtid)) &&
                  snap.detail == ("detail_tid_" + std::to_string(wtid)) &&
                  snap.total_faults == static_cast<uint64_t>(kThreads * kIters),
              "16-thread concurrent FirstFaultLatch race: exactly 1 winner, 0 torn fields, exact count");
    }

    // 4c. Live gpu_model failure paths:
    //     (i)  Chunked prefill bounds fault at chunk_idx=2, token_offset=9
    //     (ii) Clean reset & subsequent valid forward clears latch
    //     (iii) Live layer-specific EXL3 shape mismatch fault inside emit_ds4_step at layer_idx=1
    //     (iv) Live NaN / non-finite logits capture
    TempDir tmp("fault_live");
    const Ds4TestShape shape{};
    const std::string ok_path  = tmp.file("ds4_ok.gguf");
    const std::string nan_path = tmp.file("ds4_nan.gguf");
    build_ds4_gguf(shape, ok_path);
    Ds4BuildOpts nan_opts{};
    nan_opts.inject_nan_outnorm = true;
    build_ds4_gguf(shape, nan_path, nan_opts);

    static const auto registry = maya::loader::builtin_registry({});
    auto make_model = [&](const std::string &path) {
        struct Holder {
            std::unique_ptr<maya::loader::gguf_source>         src;
            std::unique_ptr<maya::loader::model_files_storage> files;
            maya::loader::Module                               mod;
            std::shared_ptr<maya_arch>                         inst;
            maya::loader::geometry_values                      geom;
            std::unique_ptr<maya::loader::role_binder>         binder;
            std::unique_ptr<maya::e2e::gpu_model>              model;
        };
        auto h = std::make_unique<Holder>();
        h->src = maya::loader::gguf_source::open(path);
        maya_file_view view{};
        view.struct_size  = sizeof view;
        view.format       = "gguf";
        view.architecture = h->src->architecture().c_str();
        h->mod            = registry.select(view);
        h->files          = maya::loader::make_model_files(*h->src);
        h->inst           = maya::loader::create(h->mod, nullptr, &h->files->files);
        h->geom           = maya::loader::read_geometry(*h->src);
        h->binder         = std::make_unique<maya::loader::role_binder>(*h->src, h->files->files.n_layer);
        if (h->binder->bind(h->mod, h->inst.get(), h->geom) != 0) {
            throw std::runtime_error("bind failed");
        }
        h->model = std::make_unique<maya::e2e::gpu_model>(
            h->mod, h->inst.get(), *h->src, *h->binder, h->files->files.n_layer,
            h->geom, ops, 0, /*repeatable=*/false);
        return h;
    };

    const uint64_t allocs_before = maya::e2e::gpu_model::global_live_allocs();
    {
        auto h = make_model(ok_path);
        h->model->set_prefill_chunk_size(4u);

        // (i) Chunked prefill bounds fault in chunk 2 (tokens 0..7 valid, token 9 invalid >= V)
        std::vector<uint32_t> bad_toks = {1, 2, 3, 4, 5, 6, 7, 8, 9, shape.V + 77u, 10, 11};
        std::string caught_msg;
        try {
            (void) h->model->forward(bad_toks.data(), static_cast<uint32_t>(bad_toks.size()));
        } catch (const std::exception &e) {
            caught_msg = e.what();
        }
        const FaultRecord f1 = h->model->last_fault();
        check(h->model->has_fault() && f1.latched && f1.chunk_idx == 2 && f1.token_offset == 9u &&
                  f1.n_tokens == 4u && f1.seq_slot == 0u && f1.stage == "prefill" &&
                  f1.op_name == "ds4_token_bounds" &&
                  f1.error_code == static_cast<int32_t>(FaultCode::BoundsError) &&
                  caught_msg.find("chunk=2") != std::string::npos &&
                  caught_msg.find("op=ds4_token_bounds") != std::string::npos,
              "Live gpu_model chunked prefill bounds fault captured chunk=2 tok_off=9 stage=prefill");

        // (ii) Clean reset between runs
        h->model->reset();
        check(!h->model->has_fault() && h->model->total_faults() == 0u, "gpu_model::reset clears FirstFaultLatch");
        const std::vector<uint32_t> good_toks = {1, 2, 3, 4};
        const std::vector<float> good_logits  = h->model->forward(good_toks.data(), 4u);
        check(good_logits.size() == shape.V && !h->model->has_fault(),
              "Subsequent valid forward succeeds cleanly with clear latch");

        // (iii) Live layer-level fault inside emit_ds4_step at layer_idx=1, chunk_idx=0, stage=mla
        Ds4Exl3Spec bad_spec{};
        bad_spec.target_bpw = 2.9;
        {
            Ds4Exl3TensorSpec ts{};
            ts.name         = "blk.1.attn_q_a.weight";
            ts.layer_idx    = 1;
            ts.n_out        = shape.QR + 16u;  // intentional shape mismatch vs GGUF QR!
            ts.n_in         = shape.E;
            ts.bits_x2      = 8u;
            ts.has_hadamard = false;
            ts.packed_bytes.assign(ts.expected_bytes(), 0u);
            bad_spec.add_tensor(std::move(ts));
        }
        h->model->reset();
        h->model->attach_ds4_exl3_spec(bad_spec);
        std::string layer_msg;
        try {
            (void) h->model->forward(good_toks.data(), 4u);
        } catch (const std::exception &e) {
            layer_msg = e.what();
        }
        const FaultRecord f2 = h->model->last_fault();
        check(f2.latched && f2.layer_idx == 1 && f2.chunk_idx == 0 && f2.stage == "mla" &&
                  f2.op_name == "ds4_exl3:blk.1.attn_q_a.weight" &&
                  f2.error_code == static_cast<int32_t>(FaultCode::ShapeMismatch) &&
                  layer_msg.find("layer=1") != std::string::npos &&
                  layer_msg.find("stage=mla") != std::string::npos,
              "Live gpu_model layer-1 EXL3 mismatch captured exact layer=1 chunk=0 stage=mla op_name");
    }

    // (iv) Live NaN / non-finite logits capture
    {
        auto h_nan = make_model(nan_path);
        const std::vector<uint32_t> toks = {1, 2, 3, 4};
        std::string nan_msg;
        try {
            (void) h_nan->model->forward(toks.data(), 4u);
        } catch (const std::exception &e) {
            nan_msg = e.what();
        }
        const FaultRecord f3 = h_nan->model->last_fault();
        check(f3.latched && f3.chunk_idx == 0 && f3.stage == "prefill" &&
                  f3.op_name == "ds4_non_finite_logits" &&
                  f3.error_code == static_cast<int32_t>(FaultCode::NonFinite) &&
                  nan_msg.find("NonFinite") != std::string::npos,
              "Live gpu_model NaN logits captured FaultCode::NonFinite with chunk/stage/op context");
    }

    const uint64_t allocs_after = maya::e2e::gpu_model::global_live_allocs();
    check(allocs_after == allocs_before && allocs_after == 0u,
          "Live gpu_model fault paths leaked 0 GPU allocations (live=" + std::to_string(allocs_after) + ")");
}

}  // namespace

int main() {
    std::printf("=== H41m2: DS4 EXL3 2.9 bpw Mixed Dense Batch, FITQ Refusal & FirstFaultLatch ===\n");
    const auto devs = q4::probe_gpu_devices();
    if (devs.empty()) {
        std::printf("  SKIP (no GPU devices)\n");
        return 77;
    }
    std::printf("  Device 0: %s (%s)\n", devs[0].name.c_str(), devs[0].arch.c_str());

    q4::gpu_backend_options opt{};
    opt.devices    = {0};
    opt.repeatable = false;
    auto ops = q4::make_gpu_dev_ops(opt);

    try {
        test_ds4_exl3_mixed_batch_gpu(*ops);
        test_ds4_live_gpu_model_mixed_exl3(*ops);
        test_fitq_refusal_policy(*ops);
        test_first_fault_latch_and_live_gpu_model(*ops);
    } catch (const std::exception &e) {
        ++g_fail;
        std::printf("  FATAL UNCAUGHT EXCEPTION: %s\n", e.what());
    }

    std::printf("=== Result: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
