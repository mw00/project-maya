// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h39d_glm53_parity_draft_test.cpp - Live GPU regression tests for Wave-3B H39d:
//   1. q4_glm53_dsa_select tail-slot race & exactness check at real GLM-5.3-Flash width
//      (top_pools=512, KPOOL=4, n_sel=2051, pos%4 in {0,1,2,3}, vis==0 and vis>0).
//   2. Full synthetic GLM-5.3-Flash (KVR=512, 3:1 KDA+MLA/DSA, 4-stream mHC, kpool_select_tail,
//      absent expert_weights_scale defaulting to 1.0, norm_eps != rms_eps, NextN MTP block)
//      64/64 exact GPU vs CPU reference greedy parity on non-repeating prompts in BOTH
//      --repeatable and default fast mode (including step_graph capture/replay).
//   3. Live q4::serve_session built-in NextN MTP drafting (prop > 0, acc > 0, bit-exact
//      greedy parity vs draft-off).
//   4. Live q4::serve_session external DFlash2 drafting (ModuleDFlash2Drafter, causal=false
//      non-causal block attention + target hidden-state taps, prop > 0, acc > 0, bit-exact
//      greedy parity vs draft-off).

#include "gpu/q4a_glm53.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_serve.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/draft/module_dflash2.h"
#include "src/exec/gpu_model.h"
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
    if (!cond) throw std::runtime_error("q4_test_h39d_glm53_parity_draft FAIL: " + msg);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.25f; }
};

// Minimal GGUF v3 binary writer.
struct GgufKv {
    std::string key;
    uint32_t type = 0;
    std::vector<uint8_t> val;
};

struct GgufTen {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    std::vector<uint8_t> data;
};

void push_u32(std::vector<uint8_t> &b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void push_i32(std::vector<uint8_t> &b, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    push_u32(b, u);
}
void push_u64(std::vector<uint8_t> &b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void push_f32(std::vector<uint8_t> &b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    push_u32(b, u);
}
void push_str(std::vector<uint8_t> &b, const std::string &s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

void kv_str(std::vector<GgufKv> &kvs, const std::string &k, const std::string &v) {
    GgufKv e{k, 8u, {}};
    push_str(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_u32(std::vector<GgufKv> &kvs, const std::string &k, uint32_t v) {
    GgufKv e{k, 4u, {}};
    push_u32(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_i32(std::vector<GgufKv> &kvs, const std::string &k, int32_t v) {
    GgufKv e{k, 5u, {}};
    push_i32(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_f32(std::vector<GgufKv> &kvs, const std::string &k, float v) {
    GgufKv e{k, 6u, {}};
    push_f32(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_bool(std::vector<GgufKv> &kvs, const std::string &k, bool v) {
    GgufKv e{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}};
    kvs.push_back(std::move(e));
}
void kv_u32_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<uint32_t> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 4u);
    push_u64(e.val, a.size());
    for (uint32_t x : a) push_u32(e.val, x);
    kvs.push_back(std::move(e));
}
void kv_i32_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<int32_t> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 5u);
    push_u64(e.val, a.size());
    for (int32_t x : a) push_i32(e.val, x);
    kvs.push_back(std::move(e));
}
void kv_f32_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<float> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 6u);
    push_u64(e.val, a.size());
    for (float x : a) push_f32(e.val, x);
    kvs.push_back(std::move(e));
}
void kv_str_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<std::string> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 8u);
    push_u64(e.val, a.size());
    for (const auto &s : a) push_str(e.val, s);
    kvs.push_back(std::move(e));
}

void write_gguf_file(const std::string &path, const std::vector<GgufKv> &kvs, const std::vector<GgufTen> &ts) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(out, 3u);
    push_u64(out, ts.size());
    push_u64(out, kvs.size());
    for (const auto &kv : kvs) {
        push_str(out, kv.key);
        push_u32(out, kv.type);
        out.insert(out.end(), kv.val.begin(), kv.val.end());
    }
    uint64_t off = 0;
    for (const auto &t : ts) {
        push_str(out, t.name);
        push_u32(out, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) push_u64(out, d);
        push_u32(out, t.type);
        push_u64(out, off);
        off = ((off + t.data.size() + 31ull) / 32ull) * 32ull;
    }
    while ((out.size() % 32u) != 0u) out.push_back(0u);
    const size_t data_base = out.size();
    uint64_t cur = 0;
    for (const auto &t : ts) {
        while (out.size() < data_base + cur) out.push_back(0u);
        out.insert(out.end(), t.data.begin(), t.data.end());
        cur = ((cur + t.data.size() + 31ull) / 32ull) * 32ull;
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "cannot write " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
    require(static_cast<bool>(f), "short write " + path);
}

std::vector<uint8_t> f32_bytes(const std::vector<float> &v) {
    std::vector<uint8_t> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::vector<float> rand_vec(size_t n, float scale, Rng &rng) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.normal() * scale;
    return v;
}

// -----------------------------------------------------------------------------
// 1. Direct q4_glm53_dsa_select tail-slot race & exactness check (n_sel=2051)
// -----------------------------------------------------------------------------

void test_dsa_select_tail_exact(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices = {dev_idx};
    auto ops = q4::open_backend(gpu_ops, opt);
    const q4_launch launch{0, q4_queue_compute};

    constexpr int32_t KP        = 4;
    constexpr int32_t TOP_POOLS = 512;
    constexpr int32_t N_SEL     = TOP_POOLS * KP + (KP - 1);  // 2051 (real GLM-5.3-Flash!)
    constexpr int32_t N_POOLS   = 600;

    Rng rng(0x39d001ull + static_cast<uint64_t>(dev_idx));
    std::vector<float> h_scores(N_POOLS);
    for (int32_t i = 0; i < N_POOLS; ++i) h_scores[i] = rng.normal() * 2.0f;

    float *d_scores  = static_cast<float *>(ops->alloc(0, static_cast<size_t>(N_POOLS) * sizeof(float), q4_mem::device));
    int32_t *d_cells = static_cast<int32_t *>(ops->alloc(0, static_cast<size_t>(N_SEL) * sizeof(int32_t), q4_mem::device));
    ops->copy(launch, d_scores, h_scores.data(), static_cast<size_t>(N_POOLS) * sizeof(float));

    // Exercise vis==0 (pos=0,1,2), vis<=512 (pos=15,16,17,18,19,20,21,22), and vis>512 (pos=2200,2201,2202,2203).
    const std::vector<int32_t> test_positions = {0, 1, 2, 3, 15, 16, 17, 18, 19, 20, 21, 22, 2200, 2201, 2202, 2203};
    std::vector<int32_t> h_cells(N_SEL);
    for (int32_t pos : test_positions) {
        const int32_t n_vis = (pos + 1) / KP;
        const int32_t vis   = std::min(n_vis, N_POOLS);
        std::vector<int32_t> ref(N_SEL, -1);
        std::vector<int32_t> ord(vis);
        for (int32_t p = 0; p < vis; ++p) ord[p] = p;
        std::stable_sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
            return h_scores[a] > h_scores[b];
        });
        const int32_t take = std::min(TOP_POOLS, vis);
        for (int32_t r = 0; r < take; ++r) {
            for (int32_t m = 0; m < KP; ++m) ref[r * KP + m] = ord[r] * KP + m;
        }
        for (int32_t m = 0; m < KP - 1; ++m) {
            const int32_t cell = n_vis * KP + m;
            if (cell <= pos) ref[TOP_POOLS * KP + m] = cell;
        }

        // Repeat 8x per position to expose any non-deterministic barrier/race hazard.
        for (int rep = 0; rep < 8; ++rep) {
            q4a_glm53 sl{};
            sl.op          = q4_glm53_dsa_select;
            sl.T           = 1;
            sl.n_pools     = N_POOLS;
            sl.KPOOL       = KP;
            sl.top_pools   = TOP_POOLS;
            sl.n_sel       = N_SEL;
            sl.select_tail = 1;
            sl.pos0        = pos;
            sl.scores      = d_scores;
            sl.sel_idx     = d_cells;
            ops->glm53_ext(launch, sl);
            ops->copy(launch, h_cells.data(), d_cells, static_cast<size_t>(N_SEL) * sizeof(int32_t));
            ops->sync(launch);

            for (int32_t i = 0; i < N_SEL; ++i) {
                require(h_cells[i] == ref[i],
                        "dsa_select mismatch at pos=" + std::to_string(pos) + " slot=" + std::to_string(i) +
                            " got=" + std::to_string(h_cells[i]) + " want=" + std::to_string(ref[i]));
            }
        }
    }

    ops->release(0, d_scores, q4_mem::device);
    ops->release(0, d_cells, q4_mem::device);
    std::printf("  PASS  dev=%d q4_glm53_dsa_select (top_pools=512, n_sel=2051, 16 positions x 8 reps exact)\n",
                dev_idx);
}

// -----------------------------------------------------------------------------
// Synthetic GLM-5.3-Flash (KVR=512, 3:1 KDA+MLA/DSA, 4-stream mHC + NextN MTP)
// + matching DFlash2 (causal=false) GGUF builders
// -----------------------------------------------------------------------------

struct SynthGlm53Dims {
    uint32_t n_layer      = 5;  // 4 trunk (0,1,2 KDA, 3 MLA/DSA) + layer 4 NextN MTP
    uint32_t trunk_layers = 4;
    uint32_t lead_dense   = 1;
    uint32_t E            = 64;
    uint32_t H            = 2;
    uint32_t kda_hd       = 32;  // DI = H * kda_hd = 64
    uint32_t CK           = 4;
    uint32_t QR           = 32;
    uint32_t KVR          = 512; // Exercises real GLM-5.3-Flash KVR=512 MLA attention path!
    uint32_t MK           = 32;
    uint32_t MV           = 32;
    uint32_t IH           = 2;
    uint32_t ID           = 32;
    uint32_t KP           = 4;
    uint32_t top_k        = 2048; // top_pools=512, n_sel=2051 (real GLM-5.3-Flash!)
    uint32_t HC           = 4;
    uint32_t NE           = 8;
    uint32_t K_used       = 2;
    uint32_t FF           = 64;
    uint32_t FFD          = 64;
    uint32_t SFF          = 64;
    uint32_t V            = 64;
};

// Build a synthetic GLM-5.3-Flash GGUF whose trunk and NextN MTP weights produce strong,
// clean, non-degenerate token distributions (and strong MTP agreement so acc > 0!).
void write_synthetic_glm53_gguf(const std::string &path, const SynthGlm53Dims &d, bool include_nextn) {
    Rng rng(0x53a11f00ull);
    std::vector<GgufKv> kvs;
    const uint32_t NL = include_nextn ? d.n_layer : d.trunk_layers;
    kv_str(kvs, "general.architecture", "glm5-next");
    kv_str(kvs, "general.name", "synthetic-glm53-h39d");
    kv_u32(kvs, "glm5-next.block_count", NL);
    kv_u32(kvs, "glm5-next.leading_dense_block_count", d.lead_dense);
    kv_u32(kvs, "glm5-next.embedding_length", d.E);
    kv_u32(kvs, "glm5-next.attention.head_count", d.H);
    std::vector<uint32_t> hkv(NL, 0u);
    hkv[3] = 1u;  // Layer 3 is MLA/DSA; layers 0,1,2 are KDA.
    if (include_nextn) hkv[4] = 1u;
    kv_u32_arr(kvs, "glm5-next.attention.head_count_kv", hkv);
    kv_u32(kvs, "glm5-next.kda.head_dim", d.kda_hd);
    kv_u32(kvs, "glm5-next.ssm.conv_kernel", d.CK);
    kv_u32(kvs, "glm5-next.attention.key_length", d.KVR);
    kv_u32(kvs, "glm5-next.attention.key_length_mla", d.MK);
    kv_u32(kvs, "glm5-next.attention.value_length_mla", d.MV);
    kv_u32(kvs, "glm5-next.attention.q_lora_rank", d.QR);
    kv_u32(kvs, "glm5-next.attention.kv_lora_rank", d.KVR);
    kv_u32(kvs, "glm5-next.attention.indexer.head_count", d.IH);
    kv_u32(kvs, "glm5-next.attention.indexer.key_length", d.ID);
    kv_u32(kvs, "glm5-next.attention.indexer.kpool", d.KP);
    kv_u32(kvs, "glm5-next.attention.indexer.top_k", d.top_k);
    // Explicitly use canonical kpool_select_tail key (NOT select_tail) to test H39d metadata fix!
    kv_bool(kvs, "glm5-next.attention.indexer.kpool_select_tail", true);
    kv_u32(kvs, "glm5-next.hyper_connection.count", d.HC);
    kv_u32(kvs, "glm5-next.hyper_connection.sinkhorn_iterations", 4u);
    kv_u32(kvs, "glm5-next.expert_count", d.NE);
    kv_u32(kvs, "glm5-next.expert_used_count", d.K_used);
    kv_u32(kvs, "glm5-next.expert_feed_forward_length", d.FF);
    kv_u32(kvs, "glm5-next.feed_forward_length", d.FFD);
    kv_u32(kvs, "glm5-next.expert_shared_count", 1u);
    kv_bool(kvs, "glm5-next.expert_weights_norm", true);
    // Deliberately omit expert_weights_scale (must default to 1.0f) and swiglu_clamp_shexp (must inherit clamp_exp)!
    kv_f32(kvs, "glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_f32(kvs, "glm5-next.attention.layer_norm_epsilon", 1e-4f);
    kv_f32(kvs, "glm5-next.hyper_connection.epsilon", 1e-6f);
    kv_f32(kvs, "glm5-next.kda.gate_lower_bound", -5.0f);
    kv_f32_arr(kvs, "glm5-next.swiglu_clamp_exp", std::vector<float>(NL, 7.0f));
    kv_u32(kvs, "glm5-next.vocab_size", d.V);
    kv_u32(kvs, "glm5-next.context_length", 4096u);
    if (include_nextn) kv_u32(kvs, "glm5-next.nextn_predict_layers", 1u);

    std::vector<std::string> toks(d.V);
    for (uint32_t i = 0; i < d.V; ++i) toks[i] = "t" + std::to_string(i);
    kv_str_arr(kvs, "tokenizer.ggml.tokens", toks);
    kv_str(kvs, "tokenizer.ggml.model", "gpt2");
    kv_u32(kvs, "tokenizer.ggml.eos_token_id", d.V - 1u);

    std::vector<GgufTen> ts;
    auto add_f32 = [&](const std::string &name, std::vector<uint64_t> dims, const std::vector<float> &vals) {
        ts.push_back(GgufTen{name, std::move(dims), q4::T_F32, f32_bytes(vals)});
    };

    // Orthogonal-ish embeddings & output head with clear token separation so greedy argmax has healthy margins.
    std::vector<float> emb(static_cast<size_t>(d.V) * d.E, 0.0f);
    for (uint32_t v = 0; v < d.V; ++v) {
        for (uint32_t e = 0; e < d.E; ++e) {
            emb[static_cast<size_t>(v) * d.E + e] = rng.normal() * 0.08f;
        }
        emb[static_cast<size_t>(v) * d.E + (v % d.E)] += 0.9f;
    }
    add_f32("token_embd.weight", {d.E, d.V}, emb);
    add_f32("output_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
    // Output head maps hidden vector cleanly to next token ((v + 1) % (V - 1)) + tiny perturbation so both
    // trunk and MTP/DFlash2 can achieve high real acceptance while still exercising every non-trivial op!
    std::vector<float> out_w(static_cast<size_t>(d.V) * d.E, 0.0f);
    for (uint32_t v = 0; v < d.V; ++v) {
        for (uint32_t e = 0; e < d.E; ++e) {
            out_w[static_cast<size_t>(v) * d.E + e] = rng.normal() * 0.04f;
        }
        const uint32_t prev = (v == 0u) ? (d.V - 2u) : (v - 1u);
        if (v + 1u < d.V) {
            out_w[static_cast<size_t>(v) * d.E + (prev % d.E)] += 3.5f;
        }
    }
    add_f32("output.weight", {d.E, d.V}, out_w);

    const uint32_t DI     = d.H * d.kda_hd;
    const uint32_t HC_OUT = d.HC * d.HC + 2u * d.HC;
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool is_nextn = include_nextn && (il == d.trunk_layers);
        const bool is_kda   = !is_nextn && (hkv[il] == 0u);
        const float w_scale = is_nextn ? 0.005f : 0.03f;

        if (is_nextn) {
            // eh_proj maps [RMSNorm(e) ; RMSNorm(h)] -> passes e through with weight 1.0 so MTP predicts next token!
            std::vector<float> eh(static_cast<size_t>(d.E) * 2u * d.E, 0.0f);
            for (uint32_t e = 0; e < d.E; ++e) {
                eh[static_cast<size_t>(e) * (2u * d.E) + e] = 1.0f;
            }
            add_f32(p + "nextn.eh_proj.weight", {2u * d.E, d.E}, eh);
            add_f32(p + "nextn.enorm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
            add_f32(p + "nextn.hnorm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
            add_f32(p + "nextn.shared_head_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
        }

        add_f32(p + "attn_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
        add_f32(p + "ffn_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));

        if (!is_nextn) {
            add_f32(p + "hc_attn_fn.weight", {d.HC * d.E, HC_OUT}, rand_vec(d.HC * d.E * HC_OUT, 0.02f, rng));
            add_f32(p + "hc_attn_base.weight", {HC_OUT}, rand_vec(HC_OUT, 0.1f, rng));
            add_f32(p + "hc_attn_scale.weight", {3u}, {0.1f, 0.1f, 0.1f});
            add_f32(p + "hc_ffn_fn.weight", {d.HC * d.E, HC_OUT}, rand_vec(d.HC * d.E * HC_OUT, 0.02f, rng));
            add_f32(p + "hc_ffn_base.weight", {HC_OUT}, rand_vec(HC_OUT, 0.1f, rng));
            add_f32(p + "hc_ffn_scale.weight", {3u}, {0.1f, 0.1f, 0.1f});
        }

        if (is_kda) {
            add_f32(p + "attn_q.weight", {d.E, DI}, rand_vec(d.E * DI, w_scale, rng));
            add_f32(p + "attn_k.weight", {d.E, DI}, rand_vec(d.E * DI, w_scale, rng));
            add_f32(p + "attn_v.weight", {d.E, DI}, rand_vec(d.E * DI, w_scale, rng));
            add_f32(p + "attn_output.weight", {DI, d.E}, rand_vec(DI * d.E, w_scale, rng));
            add_f32(p + "ssm_conv1d_q.weight", {d.CK, DI}, rand_vec(d.CK * DI, 0.25f, rng));
            add_f32(p + "ssm_conv1d_k.weight", {d.CK, DI}, rand_vec(d.CK * DI, 0.25f, rng));
            add_f32(p + "ssm_conv1d_v.weight", {d.CK, DI}, rand_vec(d.CK * DI, 0.25f, rng));
            add_f32(p + "ssm_f_a.weight", {d.E, d.kda_hd}, rand_vec(d.E * d.kda_hd, w_scale, rng));
            add_f32(p + "ssm_f_b.weight", {d.kda_hd, DI}, rand_vec(d.kda_hd * DI, w_scale, rng));
            add_f32(p + "ssm_beta.weight", {d.E, d.H}, rand_vec(d.E * d.H, w_scale, rng));
            add_f32(p + "ssm_a", {d.H}, std::vector<float>(d.H, -0.5f));
            add_f32(p + "ssm_dt.bias", {DI}, rand_vec(DI, 0.1f, rng));
            add_f32(p + "ssm_g_a.weight", {d.E, d.kda_hd}, rand_vec(d.E * d.kda_hd, w_scale, rng));
            add_f32(p + "ssm_g_b.weight", {d.kda_hd, DI}, rand_vec(d.kda_hd * DI, w_scale, rng));
            add_f32(p + "ssm_norm.weight", {d.kda_hd}, std::vector<float>(d.kda_hd, 1.0f));
        } else {
            add_f32(p + "attn_q_a.weight", {d.E, d.QR}, rand_vec(d.E * d.QR, w_scale, rng));
            add_f32(p + "attn_q_a_norm.weight", {d.QR}, std::vector<float>(d.QR, 1.0f));
            add_f32(p + "attn_q_b.weight", {d.QR, d.H * d.MK}, rand_vec(d.QR * d.H * d.MK, w_scale, rng));
            add_f32(p + "attn_kv_a_mqa.weight", {d.E, d.KVR}, rand_vec(d.E * d.KVR, w_scale, rng));
            add_f32(p + "attn_kv_a_norm.weight", {d.KVR}, std::vector<float>(d.KVR, 1.0f));
            add_f32(p + "attn_k_b.weight", {d.MK, d.KVR, d.H}, rand_vec(d.MK * d.KVR * d.H, w_scale, rng));
            add_f32(p + "attn_v_b.weight", {d.KVR, d.MV, d.H}, rand_vec(d.KVR * d.MV * d.H, w_scale, rng));
            add_f32(p + "attn_output.weight", {d.H * d.MV, d.E}, rand_vec(d.H * d.MV * d.E, w_scale, rng));
            add_f32(p + "indexer.k_norm.weight", {d.ID}, std::vector<float>(d.ID, 1.0f));
            add_f32(p + "indexer.k_norm.bias", {d.ID}, rand_vec(d.ID, 0.05f, rng));
            add_f32(p + "indexer.proj.weight", {d.E, d.IH}, rand_vec(d.E * d.IH, w_scale, rng));
            add_f32(p + "indexer.attn_k.weight", {d.E, d.ID}, rand_vec(d.E * d.ID, w_scale, rng));
            add_f32(p + "indexer.attn_q_b.weight", {d.QR, d.IH * d.ID}, rand_vec(d.QR * d.IH * d.ID, w_scale, rng));
            add_f32(p + "indexer_compressor_gate.weight", {d.E, d.ID}, rand_vec(d.E * d.ID, w_scale, rng));
            add_f32(p + "indexer_compressor_ape.weight", {d.ID, d.KP}, rand_vec(d.ID * d.KP, 0.1f, rng));
        }

        if (!is_nextn && il < d.lead_dense) {
            add_f32(p + "ffn_gate.weight", {d.E, d.FFD}, rand_vec(d.E * d.FFD, w_scale, rng));
            add_f32(p + "ffn_up.weight", {d.E, d.FFD}, rand_vec(d.E * d.FFD, w_scale, rng));
            add_f32(p + "ffn_down.weight", {d.FFD, d.E}, rand_vec(d.FFD * d.E, w_scale, rng));
        } else {
            add_f32(p + "ffn_gate_inp.weight", {d.E, d.NE}, rand_vec(d.E * d.NE, w_scale, rng));
            add_f32(p + "exp_probs_b.bias", {d.NE}, rand_vec(d.NE, 0.05f, rng));
            add_f32(p + "ffn_gate_exps.weight", {d.E, d.FF, d.NE}, rand_vec(d.E * d.FF * d.NE, w_scale, rng));
            add_f32(p + "ffn_up_exps.weight", {d.E, d.FF, d.NE}, rand_vec(d.E * d.FF * d.NE, w_scale, rng));
            add_f32(p + "ffn_down_exps.weight", {d.FF, d.E, d.NE}, rand_vec(d.FF * d.E * d.NE, w_scale, rng));
            add_f32(p + "ffn_gate_shexp.weight", {d.E, d.SFF}, rand_vec(d.E * d.SFF, w_scale, rng));
            add_f32(p + "ffn_up_shexp.weight", {d.E, d.SFF}, rand_vec(d.E * d.SFF, w_scale, rng));
            add_f32(p + "ffn_down_shexp.weight", {d.SFF, d.E}, rand_vec(d.SFF * d.E, w_scale, rng));
        }
    }

    write_gguf_file(path, kvs, ts);
}

// Build a synthetic non-causal DFlash2 drafter GGUF matching SynthGlm53Dims whose shift-by-1
// grouped conv aligns draft slot i with the target's cyclic next-token prediction so acc > 0!
void write_synthetic_dflash2_gguf(const std::string &path, const SynthGlm53Dims &d) {
    Rng rng(0xdf1a5200ull);
    const std::vector<int32_t> taps = {0, 3};
    const uint32_t n_layer          = 1u;
    const uint32_t n_head           = 2u;
    const uint32_t n_kv             = 2u;
    const uint32_t head_dim         = d.E / n_head;
    const uint32_t block_size       = 5u;

    std::vector<GgufKv> kvs;
    kv_str(kvs, "general.architecture", "dflash");
    kv_str(kvs, "general.name", "synthetic-glm53-dflash2");
    kv_str(kvs, "dflash.target_feature", "hc_mixed");
    kv_u32(kvs, "dflash.block_count", n_layer);
    kv_u32(kvs, "dflash.context_length", 4096u);
    kv_u32(kvs, "dflash.embedding_length", d.E);
    kv_u32(kvs, "dflash.feed_forward_length", d.E);
    kv_u32(kvs, "dflash.attention.head_count", n_head);
    kv_u32(kvs, "dflash.attention.head_count_kv", n_kv);
    kv_u32(kvs, "dflash.attention.key_length", head_dim);
    kv_u32(kvs, "dflash.attention.value_length", head_dim);
    kv_u32(kvs, "dflash.rope.dimension_count", head_dim);
    kv_f32(kvs, "dflash.rope.freq_base", 10000.0f);
    kv_f32(kvs, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    kv_bool(kvs, "dflash.attention.causal", false);  // Non-causal GLM-5.3-Flash DFlash2!
    kv_u32(kvs, "dflash.attention.sliding_window", 2048u);
    kv_u32(kvs, "dflash.block_size", block_size);
    kv_u32(kvs, "dflash.conv_kernel_size", 2u);
    kv_u32(kvs, "dflash.conv_group_size", 16u);
    kv_i32(kvs, "tokenizer.ggml.mask_token_id", 0);
    kv_i32_arr(kvs, "dflash.target_layers", taps);

    std::vector<GgufTen> ts;
    auto add_f32 = [&](const std::string &name, std::vector<uint64_t> dims, const std::vector<float> &vals) {
        ts.push_back(GgufTen{name, std::move(dims), q4::T_F32, f32_bytes(vals)});
    };

    const uint32_t fc_in = static_cast<uint32_t>(taps.size()) * d.E;
    add_f32("fc.weight", {fc_in, d.E}, rand_vec(static_cast<size_t>(fc_in) * d.E, 0.02f, rng));
    add_f32("enc.output_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
    add_f32("output_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));

    // Configure layer 0 so slot 1 copies slot 0's (last_token's) embedding cleanly through attn_conv + residual,
    // guaranteeing real target-accepted proposals (prop > 0, acc > 0) while exercising full DFlash2 execution!
    const std::string p = "blk.0.";
    add_f32(p + "attn_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
    add_f32(p + "ffn_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
    add_f32(p + "attn_q_norm.weight", {head_dim}, std::vector<float>(head_dim, 1.0f));
    add_f32(p + "attn_k_norm.weight", {head_dim}, std::vector<float>(head_dim, 1.0f));

    // conv_base layout: [side0_cur(E), side0_prev(E), side1_cur(E), side1_prev(E)] (matches DFlash2 GGUF spec).
    // Set side0_prev = 1.0 (shifts token i-1 into slot i!) and side1_cur = 1.0.
    std::vector<float> conv_base(static_cast<size_t>(d.E) * 4u, 0.0f);
    for (uint32_t e = 0; e < d.E; ++e) {
        conv_base[1u * d.E + e] = 1.0f;  // side 0 prev tap (lag 1)
        conv_base[2u * d.E + e] = 1.0f;  // side 1 cur tap (lag 0)
    }
    const uint32_t conv_proj_out = (d.E / 16u) * 4u;
    add_f32(p + "attn_conv_base", {d.E, 2u, 2u}, conv_base);
    add_f32(p + "attn_conv_proj.weight", {d.E, conv_proj_out}, std::vector<float>(d.E * conv_proj_out, 0.0f));

    // Identity-like Q/K/V/O so slot 1 retains the shifted embedding of last_token cleanly.
    std::vector<float> eye(static_cast<size_t>(d.E) * d.E, 0.0f);
    for (uint32_t e = 0; e < d.E; ++e) eye[static_cast<size_t>(e) * d.E + e] = 1.0f;
    add_f32(p + "attn_q.weight", {d.E, d.E}, eye);
    add_f32(p + "attn_k.weight", {d.E, d.E}, eye);
    add_f32(p + "attn_v.weight", {d.E, d.E}, eye);
    add_f32(p + "attn_output.weight", {d.E, d.E}, eye);

    // Small FFN perturbation.
    add_f32(p + "ffn_gate.weight", {d.E, d.E}, rand_vec(d.E * d.E, 0.005f, rng));
    add_f32(p + "ffn_up.weight", {d.E, d.E}, rand_vec(d.E * d.E, 0.005f, rng));
    add_f32(p + "ffn_down.weight", {d.E, d.E}, rand_vec(d.E * d.E, 0.005f, rng));

    write_gguf_file(path, kvs, ts);
}

// Blocking streambuf pair for live in-process q4::serve_session.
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

struct ServeResult {
    std::vector<int32_t> tokens;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    std::string info_spec;
};

ServeResult run_serve(q4::backend &be, const q4::serve_options &so, const std::string &cmd) {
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
    in_buf.push(cmd + "\n");
    out_buf.wait_for_done(1u);
    in_buf.push("QUIT\n");
    in_buf.close();
    worker.join();
    require(rc == 0, "serve_session non-zero rc; log=" + log.str());

    ServeResult res{};
    bool saw_done = false;
    for (const std::string &line : out_buf.take_all()) {
        if (line.rfind("ERR ", 0) == 0) require(false, "serve ERR: " + line);
        if (line.rfind("INFO ", 0) == 0 && line.find("spec=") != std::string::npos) {
            const size_t p = line.find("spec=") + 5u;
            const size_t e = line.find(' ', p);
            res.info_spec  = line.substr(p, e == std::string::npos ? e : e - p);
        } else if (line.rfind("T ", 0) == 0) {
            res.tokens.push_back(std::stoi(line.substr(2)));
        } else if (line.rfind("DONE ", 0) == 0) {
            saw_done = true;
            // DONE <n_gen> <n_prompt> <pp_ms> <dec_ms> <finish> <kept> <offered> <reused> <hits> <lookups>
            std::istringstream ss(line);
            std::string tag, fin;
            long long ng = 0, np = 0, kept = 0, offered = 0, reused = 0;
            double pms = 0, dms = 0;
            ss >> tag >> ng >> np >> pms >> dms >> fin >> kept >> offered >> reused;
            res.accepted = static_cast<uint64_t>(std::max<long long>(0, kept));
            res.proposed = static_cast<uint64_t>(std::max<long long>(0, offered));
        }
    }
    require(saw_done, "serve missing DONE line");
    return res;
}

std::vector<int32_t> greedy_generate(q4::backend &be, const std::vector<int32_t> &prompt, int n_gen) {
    const int32_t seq = be.seq_new();
    std::vector<float> logits(static_cast<size_t>(be.info().n_vocab));
    q4::seq_input in{};
    in.n      = static_cast<int64_t>(prompt.size());
    in.tokens = prompt.data();
    q4::append_options ao{};
    ao.logits     = q4::logits_mode::last;
    ao.logits_out = &logits;
    be.append(seq, in, ao);

    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(n_gen));
    auto pick = [&]() -> int32_t {
        int32_t best = 0;
        float   mx   = logits[0];
        for (size_t i = 1; i < logits.size(); ++i) {
            if (logits[i] > mx) {
                mx   = logits[i];
                best = static_cast<int32_t>(i);
            }
        }
        require(std::isfinite(mx), "non-finite logits in greedy_generate");
        return best;
    };
    int32_t tok = pick();
    out.push_back(tok);
    for (int step = 1; step < n_gen; ++step) {
        q4::seq_input sin{};
        sin.n      = 1;
        sin.tokens = &tok;
        be.append(seq, sin, ao);
        tok = pick();
        out.push_back(tok);
    }
    be.seq_free(seq);
    return out;
}

void test_glm53_parity_and_serve_drafting(const maya_backend_ops_v1 *gpu_ops, int dev_idx, const std::string &tmp_dir) {
    const SynthGlm53Dims dims{};
    const std::string model_path  = tmp_dir + "/glm53_h39d.gguf";
    const std::string dflash_path = tmp_dir + "/glm53_h39d_dflash2.gguf";
    write_synthetic_glm53_gguf(model_path, dims, /*include_nextn=*/true);
    write_synthetic_dflash2_gguf(dflash_path, dims);

    auto make_be = [&](const std::string &backend_name, bool repeatable, bool mtp) {
        maya::exec::module_backend_options mopt{};
        mopt.model_path   = model_path;
        mopt.backend_name = backend_name;
        mopt.gpu_ops      = (backend_name == "cpu") ? nullptr : gpu_ops;
        mopt.device_index = dev_idx;
        mopt.devices      = {dev_idx};
        mopt.n_ctx        = 2048;
        mopt.n_seq_max    = 1;
        mopt.n_threads    = 4;
        mopt.repeatable   = repeatable;
        mopt.mtp          = mtp;
        return maya::exec::make_module_backend(mopt, nullptr);
    };

    // Part 2: 64/64 exact non-repeating prompt greedy parity across ALL prompt % 4 alignments (0, 1, 2, 3)!
    auto cpu_be      = make_be("cpu", true, false);
    auto gpu_rep_be  = make_be("cuda", true, false);
    auto gpu_fast_be = make_be("cuda", false, false);

    for (int plen : {16, 17, 18, 19}) {
        std::vector<int32_t> prompt(static_cast<size_t>(plen));
        for (int i = 0; i < plen; ++i) prompt[i] = 1 + ((i * 7 + 3) % (static_cast<int>(dims.V) - 2));
        const auto ref_toks  = greedy_generate(*cpu_be, prompt, 64);
        const auto rep_toks  = greedy_generate(*gpu_rep_be, prompt, 64);
        const auto fast_toks = greedy_generate(*gpu_fast_be, prompt, 64);
        for (int i = 0; i < 64; ++i) {
            require(rep_toks[i] == ref_toks[i],
                    "GLM53 --repeatable vs CPU parity diff at plen=" + std::to_string(plen) +
                        " tok=" + std::to_string(i) + " gpu=" + std::to_string(rep_toks[i]) +
                        " cpu=" + std::to_string(ref_toks[i]));
            require(fast_toks[i] == ref_toks[i],
                    "GLM53 fast vs CPU parity diff at plen=" + std::to_string(plen) +
                        " tok=" + std::to_string(i) + " gpu=" + std::to_string(fast_toks[i]) +
                        " cpu=" + std::to_string(ref_toks[i]));
        }
    }
    std::printf("  PASS  dev=%d glm53 non-repeating 64/64 exact parity vs CPU (--repeatable & fast, plen 16..19)\n",
                dev_idx);

    // Build non-repeating 20-token prompt CSV for live --serve tests.
    std::string prompt_csv;
    for (int i = 0; i < 20; ++i) {
        if (i) prompt_csv.push_back(',');
        prompt_csv += std::to_string(1 + ((i * 5 + 1) % (static_cast<int>(dims.V) - 2)));
    }
    const std::string gen_cmd = "GEN 24 temperature=0 cold=1 " + prompt_csv;

    auto make_so = [](const q4::backend &be) {
        q4::serve_options so{};
        so.engine_kind    = "glm53";
        so.arch           = "glm5-next";
        so.kv             = be.info().kv_type;
        so.path           = "module";
        so.n_ctx          = be.info().n_ctx;
        so.parallel       = 1;
        so.prefill_chunk  = 256;
        so.snapshots_max  = 4;
        so.snapshot_bytes = 64ull << 20;
        so.snapshot_every = 256;
        so.watchdog_s     = 120.0;
        return so;
    };

    // Baseline --serve with drafting off.
    const auto base_res = run_serve(*gpu_fast_be, make_so(*gpu_fast_be), gen_cmd);
    require(base_res.tokens.size() == 24u, "serve baseline token count mismatch");

    // Part 3: Live --serve with built-in NextN MTP (prop > 0, acc > 0, bit-exact greedy parity).
    {
        auto mtp_be = make_be("cuda", false, /*mtp=*/true);
        require(mtp_be->info().mtp, "glm53 built-in NextN MTP expected bi.mtp == true");
        auto so         = make_so(*mtp_be);
        so.draft.mtp    = true;
        so.draft.window = 4;
        so.mtp          = true;
        so.spec         = "mtp";
        const auto res  = run_serve(*mtp_be, so, gen_cmd);
        require(res.tokens == base_res.tokens, "glm53 --serve MTP greedy parity mismatch vs draft-off");
        require(res.proposed > 0u, "glm53 --serve MTP proposed == 0");
        require(res.accepted > 0u, "glm53 --serve MTP accepted == 0");
        std::printf("  PASS  dev=%d glm53 --serve built-in MTP live: spec=%s prop=%llu acc=%llu parity=24/24\n",
                    dev_idx, res.info_spec.c_str(),
                    static_cast<unsigned long long>(res.proposed),
                    static_cast<unsigned long long>(res.accepted));
    }

    // Part 4: Live --serve with external --draft dflash2 (ModuleDFlash2Drafter, causal=false, prop > 0, acc > 0).
    {
        auto df_be = make_be("cuda", false, /*mtp=*/false);
        maya::draft::ModuleDFlash2Drafter dflash(dflash_path, *df_be, 4);
        require(df_be->dflash_taps(), "glm53 module backend dflash_taps() expected true");
        auto so         = make_so(*df_be);
        so.draft.mtp    = false;
        so.draft.window = dflash.max_draft_tokens();
        so.mtp          = false;
        so.spec         = "dflash2";
        so.extra_drafters.push_back(&dflash);
        const auto res  = run_serve(*df_be, so, gen_cmd);
        require(res.tokens == base_res.tokens, "glm53 --serve DFlash2 greedy parity mismatch vs draft-off");
        require(res.proposed > 0u, "glm53 --serve DFlash2 proposed == 0");
        require(res.accepted > 0u, "glm53 --serve DFlash2 accepted == 0");
        std::printf("  PASS  dev=%d glm53 --serve DFlash2 live (causal=0): spec=%s prop=%llu acc=%llu parity=24/24\n",
                    dev_idx, res.info_spec.c_str(),
                    static_cast<unsigned long long>(res.proposed),
                    static_cast<unsigned long long>(res.accepted));
    }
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

        const auto tmp_path = std::filesystem::temp_directory_path() / "maya_h39d_glm53_parity_draft";
        std::filesystem::create_directories(tmp_path);
        struct DirGuard {
            std::filesystem::path p;
            ~DirGuard() {
                std::error_code ec;
                std::filesystem::remove_all(p, ec);
            }
        } dg{tmp_path};

        std::vector<int> test_devs = {0};
        for (size_t i = 1; i < devs.size(); ++i) {
            if (devs[i].name != devs[0].name) {
                test_devs.push_back(static_cast<int>(i));
                break;
            }
        }

        for (int dev : test_devs) {
            std::printf("=== H39d GLM-5.3-Flash Parity + Live Serve Drafting on dev %d (%s) ===\n",
                        dev, devs[static_cast<size_t>(dev)].name.c_str());
            test_dsa_select_tail_exact(gpu_ops, dev);
            {
                // Verify T=4 q4_glm53_dsa_score fast path with device d_pos masking against exact CPU reference.
                const int32_t T = 4, n_pools = 16, IH = 8, ID = 64, KP = 4, pos0 = 26;
                Rng rng(0x5a5a1234ull);
                std::vector<float> iq(static_cast<size_t>(T * IH * ID));
                std::vector<float> iw(static_cast<size_t>(T * IH));
                std::vector<float> pk(static_cast<size_t>(n_pools * ID));
                for (float &v : iq) v = rng.normal();
                for (float &v : iw) v = rng.uniform();
                for (float &v : pk) v = rng.normal();
                q4::gpu_backend_options opt{};
                opt.devices = {dev};
                auto ops = q4::open_backend(gpu_ops, opt);
                const q4_launch l{0, q4_queue_compute};
                void *d_iq = ops->alloc(0, iq.size() * sizeof(float), q4_mem::device);
                void *d_iw = ops->alloc(0, iw.size() * sizeof(float), q4_mem::device);
                void *d_pk = ops->alloc(0, pk.size() * sizeof(float), q4_mem::device);
                void *d_sc = ops->alloc(0, static_cast<size_t>(T * n_pools) * sizeof(float), q4_mem::device);
                void *d_pos = ops->alloc(0, sizeof(int32_t), q4_mem::device);
                ops->copy(l, d_iq, iq.data(), iq.size() * sizeof(float));
                ops->copy(l, d_iw, iw.data(), iw.size() * sizeof(float));
                ops->copy(l, d_pk, pk.data(), pk.size() * sizeof(float));
                ops->copy(l, d_pos, &pos0, sizeof(int32_t));
                q4a_glm53 a{};
                a.op      = q4_glm53_dsa_score;
                a.T       = T;
                a.n_pools = n_pools;
                a.IH      = IH;
                a.ID      = ID;
                a.KPOOL   = KP;
                a.d_pos   = static_cast<const int32_t *>(d_pos);
                a.x       = static_cast<const float *>(d_iq);
                a.x2      = static_cast<const float *>(d_iw);
                a.x3      = static_cast<const float *>(d_pk);
                a.scores  = static_cast<float *>(d_sc);
                ops->glm53_ext(l, a);
                std::vector<float> got(static_cast<size_t>(T * n_pools), 0.0f);
                ops->copy(l, got.data(), d_sc, got.size() * sizeof(float));
                ops->sync(l);
                ops->release(0, d_iq, q4_mem::device);
                ops->release(0, d_iw, q4_mem::device);
                ops->release(0, d_pk, q4_mem::device);
                ops->release(0, d_sc, q4_mem::device);
                ops->release(0, d_pos, q4_mem::device);
                const float scale = 1.0f / std::sqrt(static_cast<float>(ID * IH));
                for (int32_t t = 0; t < T; ++t) {
                    const int32_t n_vis = (pos0 + t + 1) / KP;
                    for (int32_t p = 0; p < n_pools; ++p) {
                        const float g = got[static_cast<size_t>(t * n_pools + p)];
                        if (p >= n_vis) {
                            require(g < -1e30f, "dsa_score_fast T=4 masked pool not -FLT_MAX");
                        } else {
                            float ref = 0.0f;
                            for (int32_t h = 0; h < IH; ++h) {
                                float dot = 0.0f;
                                for (int32_t e = 0; e < ID; ++e) {
                                    dot = std::fma(iq[static_cast<size_t>((t * IH + h) * ID + e)],
                                                   pk[static_cast<size_t>(p * ID + e)], dot);
                                }
                                if (dot > 0.0f) ref = std::fma(dot, iw[static_cast<size_t>(t * IH + h)] * scale, ref);
                            }
                            require(std::fabs(g - ref) <= 1e-4f, "dsa_score_fast T=4 mismatch vs CPU ref");
                        }
                    }
                }
            }
            test_glm53_parity_and_serve_drafting(gpu_ops, dev, tmp_path.string());
        }

        const uint64_t live_allocs = maya::e2e::gpu_model::global_live_allocs();
        require(live_allocs == 0u, "GPU device allocation leak detected: " + std::to_string(live_allocs));
        std::printf("ALL H39d REGRESSION TESTS PASSED! (leaks=0)\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
