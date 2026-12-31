// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// H26 CPU & Mock-GPU Live Verification Suite (q4_h26_ik2_coldkv_live):
//   1. Live ik2 gpu_model migrated off raw d_k_cache/d_v_cache onto unified GpuStore
//      (F32 reference vs F16 cos >= 0.99995 & FP8 KLD <= +0.002), dynamic growth,
//      rewind, Phase 3 Q4RS/Q4RF snapshot/restore, and 0 leaks.
//   2. Live ik2 gpu_model with BoxIndex + ColdKvStore (direct_io=true, HDD guard)
//      spill + double-buffered async pinned-DMA prefetch + rewind + 0 leaks.
//   3. Synthetic 128K & 1M long-context BoxIndex + ColdKvStore + ColdKvDmaPrefetcher
//      needle-in-a-haystack recall = 100%, strict UB soundness, KLD <= +0.002.
//   4. DS4 MAYA_KV_MLA_FP4 (NVFP4 latent + FP16 k_pe) cold-page pack/spill/
//      async-DMA-reload/unfold parity (cos >= 0.999, KLD <= +0.002).

#include "gpu/q4a_ik2.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"
#include "include/maya/core_blocks.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/gpu_model.h"
#include "src/exec/ik2_gpustore_box.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/mem/box_index.h"
#include "src/mem/kv_cold_store.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("q4_h26_ik2_coldkv_live FAIL: " + msg);
}

struct Rng {
    uint64_t s = 0x26d0c1a59e3779b9ull;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double softmax_kld(const std::vector<float> &p_logits, const std::vector<float> &q_logits) {
    require(p_logits.size() == q_logits.size() && !p_logits.empty(), "softmax_kld size mismatch");
    const size_t n = p_logits.size();
    double mp = p_logits[0], mq = q_logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (p_logits[i] > mp) mp = p_logits[i];
        if (q_logits[i] > mq) mq = q_logits[i];
    }
    double sp = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sp += std::exp(static_cast<double>(p_logits[i]) - mp);
        sq += std::exp(static_cast<double>(q_logits[i]) - mq);
    }
    const double lzp = mp + std::log(sp);
    const double lzq = mq + std::log(sq);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double lp = static_cast<double>(p_logits[i]) - lzp;
        const double lq = static_cast<double>(q_logits[i]) - lzq;
        const double p  = std::exp(lp);
        if (p > 1e-18) kl += p * (lp - lq);
    }
    return kl;
}

std::string pick_nvme_dir() {
    if (const char *env = std::getenv("MAYA_TEST_ODIRECT_DIR")) {
        if (*env && std::filesystem::is_directory(env)) return env;
    }
    if (std::filesystem::is_directory("/var/tmp")) return "/var/tmp";
    return std::filesystem::temp_directory_path().string();
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &base, const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x26beef01ull;
        dir = std::filesystem::path(base) / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string path_str() const { return dir.string(); }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

// -----------------------------------------------------------------------------
// Minimal GGUF writer for synthetic live Inkling-2 model (F32 weights)
// -----------------------------------------------------------------------------

uint64_t fnv1a(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

double det_unit(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x517cc1b727220a95ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

struct TensorDef {
    std::string          name;
    std::vector<int64_t> ne;
    uint32_t             type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_f32_tensor(const std::string &name, const std::vector<int64_t> &ne, double scale = 0.0) {
    TensorDef t;
    t.name = name;
    t.ne   = ne;
    t.type = q4::T_F32;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    const uint64_t seed = fnv1a(name);
    const double   s    = scale > 0.0 ? scale : (ne.size() == 1 ? 0.12 : 0.40 / std::sqrt(static_cast<double>(ne[0])));
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    for (int64_t i = 0; i < n; ++i) {
        float v = static_cast<float>(s * det_unit(seed, static_cast<size_t>(i)));
        if (ne.size() == 1 && name.find("norm") != std::string::npos) {
            v = static_cast<float>(1.0 + 0.05 * det_unit(seed, static_cast<size_t>(i)));
        } else if (name.find("clip") != std::string::npos) {
            v = static_cast<float>(0.8 + 0.2 * std::fabs(det_unit(seed, static_cast<size_t>(i))));
        } else if (name.find(".scale") != std::string::npos) {
            v = static_cast<float>(1.0 + 0.1 * std::fabs(det_unit(seed, static_cast<size_t>(i))));
        }
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4u);
        for (int b = 0; b < 4; ++b) {
            t.bytes[static_cast<size_t>(i) * 4u + static_cast<size_t>(b)] =
                static_cast<uint8_t>((bits >> (8 * b)) & 0xffu);
        }
    }
    return t;
}

class GgufKvBuf {
public:
    std::vector<uint8_t> bytes;
    uint64_t             count = 0;
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
    void f32(float v) {
        uint32_t b = 0;
        std::memcpy(&b, &v, 4u);
        u32(b);
    }
    void str(const std::string &s) {
        u64(s.size());
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
    void kv_str(const std::string &k, const std::string &v) {
        str(k); u32(8u); str(v); ++count;
    }
    void kv_u32(const std::string &k, uint32_t v) {
        str(k); u32(4u); u32(v); ++count;
    }
    void kv_f32(const std::string &k, float v) {
        str(k); u32(6u); f32(v); ++count;
    }
    void kv_u32_arr(const std::string &k, const std::vector<uint32_t> &arr) {
        str(k); u32(9u); u32(4u); u64(arr.size());
        for (uint32_t v : arr) u32(v);
        ++count;
    }
};

void write_tiny_ik2_gguf(const std::string &path) {
    // Tiny Inkling-2: E=64, H=2, KVH=1, HD=32 (multiple of 32 for FP8!), d_rel=16,
    // 2 layers: layer 0 = SWA (win=16), layer 1 = full dense attention (BoxIndex target!).
    const uint32_t V      = 64u;
    const uint32_t E      = 64u;
    const uint32_t H      = 2u;
    const uint32_t KVH    = 1u;
    const uint32_t HD     = 32u;
    const uint32_t d_rel  = 16u;
    const uint32_t NE     = 4u;
    const uint32_t K_exp  = 2u;
    const uint32_t NFF    = 32u;
    const uint32_t NL     = 2u;
    const uint32_t taps   = 4u;
    const uint32_t ext    = 32u;

    GgufKvBuf kv;
    kv.kv_str("general.architecture", "inkling2");
    kv.kv_u32("inkling2.block_count", NL);
    kv.kv_u32("inkling2.embedding_length", E);
    kv.kv_u32("inkling2.vocab_size", V);
    kv.kv_u32("inkling2.attention.head_count", H);
    kv.kv_u32("inkling2.attention.head_count_kv", KVH);
    kv.kv_u32("inkling2.attention.key_length", HD);
    kv.kv_u32("inkling2.attention.relative_length", d_rel);
    kv.kv_u32("inkling2.attention.relative_extent", ext);
    kv.kv_u32("inkling2.rel_extent_swa", ext);
    kv.kv_u32("inkling2.attention.sliding_window", 16u);
    kv.kv_u32_arr("inkling2.attention.sliding_window_pattern", {1u, 0u});  // layer 0 SWA, layer 1 full dense!
    kv.kv_u32("inkling2.shortconv.l_cache", taps);
    kv.kv_u32("inkling2.attn_res.block_size", 2u);
    kv.kv_u32("inkling2.expert_count", NE);
    kv.kv_u32("inkling2.expert_used_count", K_exp);
    kv.kv_u32("inkling2.expert_feed_forward_length", NFF);
    kv.kv_u32("inkling2.feed_forward_length", NFF);
    kv.kv_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.kv_f32("inkling2.attention.qk_clip", 4.0f);
    kv.kv_f32("inkling2.attention.relative_clip", 4.0f);
    kv.kv_f32("inkling2.expert_weights_scale", 2.0f);
    kv.kv_f32("inkling2.final_logit_softcapping", 30.0f);

    std::vector<TensorDef> ts;
    ts.push_back(make_f32_tensor("token_embd.weight", {E, V}, 0.35));
    ts.push_back(make_f32_tensor("token_embd_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output.weight", {E, V}, 0.25));
    ts.push_back(make_f32_tensor("output_res.query", {E}, 0.15));

    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_f32_tensor(p + "attn_res.query", {E}, 0.15));
        ts.push_back(make_f32_tensor(p + "ffn_res.query", {E}, 0.15));
        ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "attn_q.weight", {E, H * HD}));
        ts.push_back(make_f32_tensor(p + "attn_k.weight", {E, KVH * HD}));
        ts.push_back(make_f32_tensor(p + "attn_v.weight", {E, KVH * HD}));
        ts.push_back(make_f32_tensor(p + "attn_output.weight", {H * HD, E}));
        ts.push_back(make_f32_tensor(p + "attn_gate.weight", {E, H * HD}));
        ts.push_back(make_f32_tensor(p + "attn_rel.weight", {E, H * d_rel}));
        ts.push_back(make_f32_tensor(p + "attn_rel_bias.weight", {d_rel, ext}, 0.08));
        ts.push_back(make_f32_tensor(p + "attn_sink_proj.weight", {E, H}, 0.1));
        ts.push_back(make_f32_tensor(p + "attn_q_clip.weight", {HD, H}));
        ts.push_back(make_f32_tensor(p + "attn_rel_clip.weight", {d_rel, H}));
        ts.push_back(make_f32_tensor(p + "attn_k_conv.weight", {taps, KVH * HD}, 0.25));
        ts.push_back(make_f32_tensor(p + "attn_v_conv.weight", {taps, KVH * HD}, 0.25));
        ts.push_back(make_f32_tensor(p + "attn_post_conv.weight", {taps, E}, 0.25));
        ts.push_back(make_f32_tensor(p + "ffn_post_conv.weight", {taps, E}, 0.25));
        ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
        ts.push_back(make_f32_tensor(p + "exp_probs_b.bias", {NE}, 0.05));
        ts.push_back(make_f32_tensor(p + "ffn_gate_exps.weight", {E, NFF, NE}));
        ts.push_back(make_f32_tensor(p + "ffn_up_exps.weight", {E, NFF, NE}));
        ts.push_back(make_f32_tensor(p + "ffn_down_exps.weight", {NFF, E, NE}));
    }

    GgufKvBuf hdr;
    hdr.u32(0x46554747u);  // "GGUF"
    hdr.u32(3u);           // version
    hdr.u64(ts.size());
    hdr.u64(kv.count);
    hdr.bytes.insert(hdr.bytes.end(), kv.bytes.begin(), kv.bytes.end());

    uint64_t off = 0u;
    for (const auto &t : ts) {
        hdr.str(t.name);
        hdr.u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) hdr.u64(static_cast<uint64_t>(d));
        hdr.u32(t.type);
        hdr.u64(off);
        off += ((t.bytes.size() + 31u) / 32u) * 32u;
    }
    while ((hdr.bytes.size() % 32u) != 0u) hdr.bytes.push_back(0u);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(out.good(), "failed to open tiny ik2 gguf for writing");
    out.write(reinterpret_cast<const char *>(hdr.bytes.data()), static_cast<std::streamsize>(hdr.bytes.size()));
    const std::vector<char> pad(32u, 0);
    for (const auto &t : ts) {
        out.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
        const size_t rem = (32u - (t.bytes.size() % 32u)) % 32u;
        if (rem > 0u) out.write(pad.data(), static_cast<std::streamsize>(rem));
    }
    out.close();
}

// -----------------------------------------------------------------------------
// Reference CPU-backed q4_dev_ops implementing ik2_ext (F32/F16/FP8 + BoxIndex
// sparse/packed attention) and strict allocation/event leak checks.
// -----------------------------------------------------------------------------

class MockIk2DevOps final : public q4_dev_ops {
public:
    int n_devices() const override { return 1; }
    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index     = dev;
        di.backend   = "mock_ik2";
        di.name      = "MockIK2GPU";
        di.arch      = "mock";
        di.mem_total = 24ull << 30;
        di.mem_free  = 22ull << 30;
        di.max_alloc = 4ull << 30;
        di.graphs    = false;
        return di;
    }
    void *alloc(int, size_t bytes, q4_mem kind) override {
        void *p = std::calloc(1, bytes == 0u ? 1u : bytes);
        if (!p) throw std::bad_alloc();
        allocs_[p] = kind;
        ++live_allocs;
        if (kind == q4_mem::host_pinned) ++pinned_allocs;
        return p;
    }
    void release(int, void *p, q4_mem kind) override {
        if (!p) return;
        auto it = allocs_.find(p);
        require(it != allocs_.end(), "MockIk2DevOps: double-free or unknown pointer");
        require(it->second == kind, "MockIk2DevOps: q4_mem kind mismatch on release");
        allocs_.erase(it);
        std::free(p);
        --live_allocs;
    }
    void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        if (l.queue == q4_queue_copy) ++copy_queue_ops;
        if (n > 0u) std::memcpy(dst, src, n);
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0u) std::memcpy(dst, src, n);
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0u) std::memset(dst, byte, n);
    }
    int event_record(const q4_launch &) override {
        const int id = next_ev_++;
        live_events_[id] = true;
        return id;
    }
    void event_wait(const q4_launch &, int ev) override {
        if (ev != 0) ++event_waits;
    }
    bool event_done(int) override { return true; }
    void event_free(int ev) override {
        if (ev != 0) live_events_.erase(ev);
    }
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 0; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    void mm(const q4_launch &, const q4a_mm &a) override {
        const float *w = reinterpret_cast<const float *>(a.w.data);
        for (int32_t m = 0; m < a.T; ++m) {
            const float *xr = a.x + static_cast<size_t>(m) * static_cast<size_t>(a.ldx);
            float       *yr = a.y + static_cast<size_t>(m) * static_cast<size_t>(a.ldy);
            for (int32_t o = 0; o < a.w.n_out; ++o) {
                const float *wr = w + static_cast<size_t>(o) * static_cast<size_t>(a.w.n_in);
                double acc = 0.0;
                for (int32_t k = 0; k < a.w.n_in; ++k) acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
                float v = static_cast<float>(acc);
                if (a.epi == q4_epi_scale) v *= a.alpha;
                yr[o] = v;
            }
        }
    }
    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void norm(const q4_launch &, const q4a_norm &a) override {
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *xr = a.x + static_cast<size_t>(r) * static_cast<size_t>(a.ldx);
            float       *yr = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            double ss = 0.0;
            for (int32_t c = 0; c < a.n; ++c) ss += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(a.n) + static_cast<double>(a.eps)));
            const float *wr = a.w ? (a.w + static_cast<size_t>(r % std::max(1, a.w_groups)) * a.n) : nullptr;
            for (int32_t c = 0; c < a.n; ++c) {
                yr[c] = xr[c] * inv * (wr ? wr[c] : 1.0f) * a.post;
            }
        }
    }
    void rope(const q4_launch &, const q4a_rope &) override {}
    void elem(const q4_launch &, const q4a_elem &a) override {
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *ar = a.a + static_cast<size_t>(r) * static_cast<size_t>(a.lda);
            const float *br = a.b ? (a.b + static_cast<size_t>(r) * static_cast<size_t>(a.ldb)) : nullptr;
            float       *yr = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            for (int32_t i = 0; i < a.n; ++i) {
                if (a.op == q4_elem_copy) yr[i] = ar[i];
                else if (a.op == q4_elem_add) yr[i] = ar[i] + br[i];
                else if (a.op == q4_elem_mul) yr[i] = ar[i] * br[i];
                else if (a.op == q4_elem_scale) yr[i] = ar[i] * a.alpha;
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

    void ik2_ext(const q4_launch &, const q4a_ik2 &a) override {
        auto sigmoid = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
        auto run_shortconv = [](int32_t T, int32_t C, int32_t taps, const float *x, const float *w,
                                float *hist, float *out) {
            const int32_t nh = taps - 1;
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t c = 0; c < C; ++c) {
                    const float cur = x[static_cast<size_t>(t) * C + c];
                    const float *wc = w + static_cast<size_t>(c) * taps;
                    float v = wc[nh] * cur;
                    for (int32_t k = 0; k < nh; ++k) v += wc[k] * hist[static_cast<size_t>(k) * C + c];
                    for (int32_t k = 0; k + 1 < nh; ++k)
                        hist[static_cast<size_t>(k) * C + c] = hist[static_cast<size_t>(k + 1) * C + c];
                    if (nh > 0) hist[static_cast<size_t>(nh - 1) * C + c] = cur;
                    out[static_cast<size_t>(t) * C + c] = v;
                }
            }
        };
        auto kv_fmt_enum = [](int32_t code) -> maya_kv_format {
            if (code == 1) return MAYA_KV_F16;
            if (code == 2) return MAYA_KV_FP8;
            return MAYA_KV_F32;
        };

        switch (a.op) {
        case q4_ik2_multi_norm: {
            const int32_t nq = a.nq > 0 ? a.nq : 1;
            for (int32_t q = 0; q < nq && q < 3; ++q) {
                const float *xs = a.norm_xs[q];
                const float *ws = a.norm_ws[q];
                float       *yo = a.norm_outs[q];
                if (!xs || !yo) continue;
                for (int32_t t = 0; t < a.T; ++t) {
                    const float *xr = xs + static_cast<size_t>(t) * a.E;
                    float       *yr = yo + static_cast<size_t>(t) * a.E;
                    double ss = 0.0;
                    for (int32_t e = 0; e < a.E; ++e) ss += static_cast<double>(xr[e]) * static_cast<double>(xr[e]);
                    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(a.E) + static_cast<double>(a.eps)));
                    for (int32_t e = 0; e < a.E; ++e) yr[e] = xr[e] * inv * (ws ? ws[e] : 1.0f);
                }
            }
            break;
        }
        case q4_ik2_embed_norm: {
            const float *emb = reinterpret_cast<const float *>(a.w_d.data);
            for (int32_t t = 0; t < a.T; ++t) {
                const int32_t tok = a.d_tok ? a.d_tok[t] : (a.pos0 + t);
                const float  *src = emb + static_cast<size_t>(tok) * a.E;
                float        *dst = a.out + static_cast<size_t>(t) * a.E;
                double ss = 0.0;
                for (int32_t e = 0; e < a.E; ++e) ss += static_cast<double>(src[e]) * static_cast<double>(src[e]);
                const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(a.E) + static_cast<double>(a.eps)));
                for (int32_t e = 0; e < a.E; ++e) dst[e] = src[e] * inv * (a.w ? a.w[e] : 1.0f);
            }
            break;
        }
        case q4_ik2_attn_res: {
            const int32_t nq = a.nq > 0 ? a.nq : 1;
            const float  *qs[4] = {a.w, a.w2, nullptr, nullptr};
            for (int32_t q = 0; q < nq; ++q) {
                const float *qw = qs[q];
                float       *yo = a.outs[q] ? a.outs[q] : a.out;
                if (!qw || !yo) continue;
                for (int32_t t = 0; t < a.T; ++t) {
                    std::vector<float> sc(static_cast<size_t>(a.n_states), 0.0f);
                    float mx = -1e30f;
                    for (int32_t s = 0; s < a.n_states; ++s) {
                        const float *sr = a.states[s] + static_cast<size_t>(t) * a.E;
                        float dot = 0.0f;
                        for (int32_t e = 0; e < a.E; ++e) dot += sr[e] * qw[e];
                        sc[static_cast<size_t>(s)] = dot;
                        if (dot > mx) mx = dot;
                    }
                    float den = 0.0f;
                    for (float &v : sc) { v = std::exp(v - mx); den += v; }
                    float *yr = yo + static_cast<size_t>(t) * a.E;
                    for (int32_t e = 0; e < a.E; ++e) {
                        float acc = 0.0f;
                        for (int32_t s = 0; s < a.n_states; ++s) {
                            acc += (sc[static_cast<size_t>(s)] / den) * a.states[s][static_cast<size_t>(t) * a.E + e];
                        }
                        yr[e] = acc;
                    }
                }
            }
            break;
        }
        case q4_ik2_shortconv: {
            run_shortconv(a.T, a.E, a.taps, a.x, a.w, a.hist, a.out);
            break;
        }
        case q4_ik2_shortconv_add: {
            std::vector<float> tmp(static_cast<size_t>(a.T) * a.E);
            run_shortconv(a.T, a.E, a.taps, a.x, a.w, a.hist, tmp.data());
            for (size_t i = 0; i < tmp.size(); ++i) {
                a.out[i] = (a.add_mode != 0 && a.y_in) ? (a.y_in[i] + tmp[i]) : tmp[i];
            }
            break;
        }
        case q4_ik2_shortconv_kv: {
            run_shortconv(a.T, a.E, a.taps, a.k, a.w, a.hist, a.k_out);
            run_shortconv(a.T, a.E, a.taps, a.v, a.w2, a.hist2, a.v_out);
            break;
        }
        case q4_ik2_head_prep_fused: {
            const int32_t pos0     = a.d_pos ? a.d_pos[0] : a.pos0;
            const int32_t dst_row0 = (a.dst_row_from_pos && a.d_pos) ? a.d_pos[0] : a.dst_row0;
            const maya_kv_format fmt = kv_fmt_enum(a.kv_fmt);
            const size_t head_bytes = maya::kv::GpuStore::elem_bytes_for(fmt, static_cast<uint32_t>(a.D));
            for (int32_t t = 0; t < a.T; ++t) {
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *src = a.q + ((size_t) t * a.H + h) * a.D;
                    float       *dst = a.out + ((size_t) t * a.H + h) * a.D;
                    const float *wr  = a.w ? (a.w + (size_t) h * a.D) : nullptr;
                    float sq = 0.0f;
                    for (int32_t i = 0; i < a.D; ++i) {
                        const float v = wr ? (src[i] * wr[i]) : src[i];
                        sq += v * v;
                    }
                    float sc = (a.clip_th > 0.0f) ? std::min(1.0f, a.clip_th / (std::sqrt(sq) + 1e-6f)) : 1.0f;
                    if (a.apply_tau && a.log_floor > 0) {
                        const float ratio = static_cast<float>(pos0 + t + 1) / static_cast<float>(a.log_floor);
                        if (ratio > 1.0f) sc *= (1.0f + a.log_alpha * std::log(ratio));
                    }
                    for (int32_t i = 0; i < a.D; ++i) dst[i] = (wr ? (src[i] * wr[i]) : src[i]) * sc;
                }
                for (int32_t h = 0; h < a.KVH; ++h) {
                    std::vector<float> kbuf(static_cast<size_t>(a.D));
                    const float *src = a.k + ((size_t) t * a.KVH + h) * a.D;
                    if (a.T == 1 && a.taps == 4 && a.states[0] && a.hist) {
                        const int32_t C = a.KVH * a.D;
                        for (int32_t i = 0; i < a.D; ++i) {
                            const int32_t c = h * a.D + i;
                            const float h0 = a.hist[0 * C + c], h1 = a.hist[1 * C + c], h2 = a.hist[2 * C + c];
                            const float *wc = a.states[0] + static_cast<size_t>(c) * 4u;
                            kbuf[i] = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * src[i];
                            a.hist[0 * C + c] = h1; a.hist[1 * C + c] = h2; a.hist[2 * C + c] = src[i];
                        }
                    } else {
                        std::memcpy(kbuf.data(), src, static_cast<size_t>(a.D) * sizeof(float));
                    }
                    float sq = 0.0f;
                    for (float v : kbuf) sq += v * v;
                    const float sc = (a.clip_th > 0.0f) ? std::min(1.0f, a.clip_th / (std::sqrt(sq) + 1e-6f)) : 1.0f;
                    for (float &v : kbuf) v *= sc;
                    uint8_t *dst_u8 = reinterpret_cast<uint8_t *>(a.k_out) +
                                      ((size_t) (dst_row0 + t) * a.KVH + h) * head_bytes;
                    require(maya::kv::GpuStore::encode_row_host(fmt, static_cast<uint32_t>(a.D), kbuf.data(), dst_u8) == 0,
                            "MockIk2DevOps K encode failed");
                }
                for (int32_t h = 0; h < a.KVH; ++h) {
                    std::vector<float> vbuf(static_cast<size_t>(a.D));
                    const float *src = a.v + ((size_t) t * a.KVH + h) * a.D;
                    if (a.T == 1 && a.taps == 4 && a.states[1] && a.hist2) {
                        const int32_t C = a.KVH * a.D;
                        for (int32_t i = 0; i < a.D; ++i) {
                            const int32_t c = h * a.D + i;
                            const float h0 = a.hist2[0 * C + c], h1 = a.hist2[1 * C + c], h2 = a.hist2[2 * C + c];
                            const float *wc = a.states[1] + static_cast<size_t>(c) * 4u;
                            vbuf[i] = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * src[i];
                            a.hist2[0 * C + c] = h1; a.hist2[1 * C + c] = h2; a.hist2[2 * C + c] = src[i];
                        }
                    } else {
                        std::memcpy(vbuf.data(), src, static_cast<size_t>(a.D) * sizeof(float));
                    }
                    float sq = 0.0f;
                    for (float v : vbuf) sq += v * v;
                    const float inv = 1.0f / std::sqrt(sq / static_cast<float>(a.D) + a.eps);
                    for (float &v : vbuf) v *= inv;
                    uint8_t *dst_u8 = reinterpret_cast<uint8_t *>(a.v_out) +
                                      ((size_t) (dst_row0 + t) * a.KVH + h) * head_bytes;
                    require(maya::kv::GpuStore::encode_row_host(fmt, static_cast<uint32_t>(a.D), vbuf.data(), dst_u8) == 0,
                            "MockIk2DevOps V encode failed");
                }
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *src = a.r + ((size_t) t * a.H + h) * a.d_rel;
                    float       *dst = a.r_out + ((size_t) t * a.H + h) * a.d_rel;
                    const float *wr  = a.w2 ? (a.w2 + (size_t) h * a.d_rel) : nullptr;
                    float sq = 0.0f;
                    for (int32_t i = 0; i < a.d_rel; ++i) {
                        const float v = wr ? (src[i] * wr[i]) : src[i];
                        sq += v * v;
                    }
                    float sc = (a.clip_th2 > 0.0f) ? std::min(1.0f, a.clip_th2 / (std::sqrt(sq) + 1e-6f)) : 1.0f;
                    if (a.apply_tau && a.log_floor > 0) {
                        const float ratio = static_cast<float>(pos0 + t + 1) / static_cast<float>(a.log_floor);
                        if (ratio > 1.0f) sc *= (1.0f + a.log_alpha * std::log(ratio));
                    }
                    for (int32_t i = 0; i < a.d_rel; ++i) dst[i] = (wr ? (src[i] * wr[i]) : src[i]) * sc;
                }
            }
            break;
        }
        case q4_ik2_attn: {
            const int32_t pos0 = a.d_pos ? a.d_pos[0] : a.pos0;
            const maya_kv_format fmt = kv_fmt_enum(a.kv_fmt);
            const size_t head_bytes = maya::kv::GpuStore::elem_bytes_for(fmt, static_cast<uint32_t>(a.D));
            const float scale = 1.0f / std::sqrt(static_cast<float>(a.D));
            const bool use_sel = (a.sel_count > 0 && a.sel_pos != nullptr);
            if (use_sel) ++sparse_attn_calls;
            std::vector<float> kdec(static_cast<size_t>(a.D)), vdec(static_cast<size_t>(a.D));
            for (int32_t t = 0; t < a.T; ++t) {
                const int32_t pt = pos0 + t;
                const int32_t lo = (a.window > 0 && pt + 1 > a.window) ? (pt + 1 - a.window) : 0;
                const int32_t hi = pt;
                const int32_t n_it = use_sel ? a.sel_count : (hi - lo + 1);
                for (int32_t h = 0; h < a.H; ++h) {
                    const int32_t kvh = h / (a.H / a.KVH);
                    const float  *qh  = a.q + ((size_t) t * a.H + h) * a.D;
                    const float  *rh  = a.r + ((size_t) t * a.H + h) * a.d_rel;
                    float m = a.sinks[(size_t) t * a.H + h];
                    float denom = 1.0f;
                    std::vector<float> acc(static_cast<size_t>(a.D), 0.0f);
                    for (int32_t idx = 0; idx < n_it; ++idx) {
                        const int32_t s_pos = use_sel ? a.sel_pos[idx] : (lo + idx);
                        if (s_pos < lo || s_pos > hi) continue;
                        const int32_t kv_row = (use_sel && a.sel_packed) ? idx : s_pos;
                        const uint8_t *kp = reinterpret_cast<const uint8_t *>(a.k) +
                                            ((size_t) kv_row * a.KVH + kvh) * head_bytes;
                        const uint8_t *vp = reinterpret_cast<const uint8_t *>(a.v) +
                                            ((size_t) kv_row * a.KVH + kvh) * head_bytes;
                        require(maya::kv::GpuStore::decode_row_host(fmt, static_cast<uint32_t>(a.D), kp, kdec.data()) == 0,
                                "MockIk2DevOps K decode failed");
                        require(maya::kv::GpuStore::decode_row_host(fmt, static_cast<uint32_t>(a.D), vp, vdec.data()) == 0,
                                "MockIk2DevOps V decode failed");
                        float dot = 0.0f;
                        for (int32_t i = 0; i < a.D; ++i) dot += qh[i] * kdec[i];
                        float bias = 0.0f;
                        const int32_t dist = pt - s_pos;
                        if (dist < a.extent && a.rel_proj) {
                            const float *rp = a.rel_proj + static_cast<size_t>(dist) * a.d_rel;
                            for (int32_t u = 0; u < a.d_rel; ++u) bias += rh[u] * rp[u];
                        }
                        const float score = dot * scale + bias;
                        float alpha = 1.0f, w = 0.0f;
                        if (score > m) {
                            alpha = std::exp(m - score);
                            m = score;
                            denom = denom * alpha + 1.0f;
                            w = 1.0f;
                        } else {
                            w = std::exp(score - m);
                            denom += w;
                        }
                        for (int32_t i = 0; i < a.D; ++i) acc[i] = acc[i] * alpha + w * vdec[i];
                    }
                    const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                    const float *gr = a.gate ? (a.gate + ((size_t) t * a.H + h) * a.D) : nullptr;
                    float       *oo = a.out + ((size_t) t * a.H + h) * a.D;
                    for (int32_t i = 0; i < a.D; ++i) {
                        float ov = acc[i] * inv_d;
                        if (gr) ov *= sigmoid(gr[i]);
                        oo[i] = ov;
                    }
                }
            }
            break;
        }
        case q4_ik2_sigmoid_router: {
            for (int32_t t = 0; t < a.T; ++t) {
                const float *lr = a.x + static_cast<size_t>(t) * a.n_expert;
                std::vector<std::pair<float, int32_t>> sc(static_cast<size_t>(a.n_expert));
                std::vector<float> probs(static_cast<size_t>(a.n_expert));
                for (int32_t e = 0; e < a.n_expert; ++e) {
                    probs[e] = sigmoid(lr[e]);
                    sc[e] = {probs[e] + (a.y_in ? a.y_in[e] : 0.0f), e};
                }
                std::stable_sort(sc.begin(), sc.end(), [](const auto &x, const auto &y) {
                    return x.first != y.first ? x.first > y.first : x.second < y.second;
                });
                double sum = 0.0;
                for (int32_t k = 0; k < a.k_used; ++k) {
                    a.sel_out[static_cast<size_t>(t) * a.k_used + k] = sc[k].second;
                    sum += probs[sc[k].second];
                }
                const float inv = sum > 0.0 ? static_cast<float>(a.route_scale / sum) : 0.0f;
                for (int32_t k = 0; k < a.k_used; ++k) {
                    a.wts_out[static_cast<size_t>(t) * a.k_used + k] = probs[sc[k].second] * inv;
                }
            }
            break;
        }
        case q4_ik2_moe_up: {
            const float *wg = reinterpret_cast<const float *>(a.w_g.data);
            const float *wu = reinterpret_cast<const float *>(a.w_u.data);
            for (int32_t t = 0; t < a.T; ++t) {
                const float *xr = a.x + static_cast<size_t>(t) * a.E;
                for (int32_t k = 0; k < a.k_used; ++k) {
                    const int32_t ex = a.sel[static_cast<size_t>(t) * a.k_used + k];
                    const float *eg = wg + static_cast<size_t>(ex) * a.n_ff * a.E;
                    const float *eu = wu + static_cast<size_t>(ex) * a.n_ff * a.E;
                    float *yo = a.out + ((size_t) t * a.k_used + k) * a.n_ff;
                    for (int32_t f = 0; f < a.n_ff; ++f) {
                        float g = 0.0f, u = 0.0f;
                        for (int32_t e = 0; e < a.E; ++e) {
                            g += xr[e] * eg[static_cast<size_t>(f) * a.E + e];
                            u += xr[e] * eu[static_cast<size_t>(f) * a.E + e];
                        }
                        if (a.gate_cap > 0.0f) g = a.gate_cap * std::tanh(g / a.gate_cap);
                        if (a.up_cap > 0.0f) u = a.up_cap * std::tanh(u / a.up_cap);
                        yo[f] = (g * sigmoid(g)) * u;
                    }
                }
            }
            break;
        }
        case q4_ik2_moe_down: {
            const float *wd = reinterpret_cast<const float *>(a.w_d.data);
            for (int32_t t = 0; t < a.T; ++t) {
                float *yo = a.out + static_cast<size_t>(t) * a.E;
                std::fill(yo, yo + a.E, 0.0f);
                for (int32_t k = 0; k < a.k_used; ++k) {
                    const int32_t ex = a.sel[static_cast<size_t>(t) * a.k_used + k];
                    const float   wt = a.wts[static_cast<size_t>(t) * a.k_used + k];
                    const float  *xr = a.x + ((size_t) t * a.k_used + k) * a.n_ff;
                    const float  *ed = wd + static_cast<size_t>(ex) * a.E * a.n_ff;
                    for (int32_t e = 0; e < a.E; ++e) {
                        float acc = 0.0f;
                        for (int32_t f = 0; f < a.n_ff; ++f) acc += xr[f] * ed[static_cast<size_t>(e) * a.n_ff + f];
                        yo[e] += wt * acc;
                    }
                }
            }
            break;
        }
        case q4_ik2_softcap_tanh: {
            for (int32_t i = 0; i < a.E; ++i) {
                a.out[i] = a.logit_cap * std::tanh(a.x[i] / a.logit_cap);
            }
            break;
        }
        default:
            throw std::runtime_error("MockIk2DevOps: unsupported ik2_ext op " + std::to_string(a.op));
        }
    }

    int64_t live_allocs      = 0;
    int64_t pinned_allocs    = 0;
    int64_t copy_queue_ops   = 0;
    int64_t event_waits      = 0;
    int64_t sparse_attn_calls = 0;
    size_t  live_events() const { return live_events_.size(); }

private:
    std::unordered_map<void *, q4_mem> allocs_;
    std::unordered_map<int, bool>      live_events_;
    int                                next_ev_ = 1;
};

// -----------------------------------------------------------------------------
// Suite 1: Live ik2 gpu_model unified GpuStore (F32 vs F16 vs FP8), growth,
//          rewind, Q4RS/Q4RF snapshot/restore, and 0 leaks
// -----------------------------------------------------------------------------
void test_ik2_live_gpustore_and_box_coldkv(const std::string &scratch_dir) {
    ScopedTempDir tmp(scratch_dir, "h26_ik2_live");
    const std::string gguf_path = tmp.file("tiny_ik2.gguf");
    write_tiny_ik2_gguf(gguf_path);

    maya::loader::Registry reg;
    reg.builtin(
        R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
        q4_test_fixture_ik2_entry);
    auto mod   = reg.open("ik2");
    auto src   = maya::loader::gguf_source::open(gguf_path);
    auto files = maya::loader::make_model_files(*src);
    auto inst  = maya::loader::create(mod, nullptr, &files->files);
    maya_geometry mg{sizeof mg, 0, 0, 0, 0};
    require(mod->geometry(inst.get(), &mg) == 0 && mg.layers == 2u, "ik2 geometry failed");
    const uint32_t n_layer = mg.layers;
    const auto geom        = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, "ik2 role_binder failed: " + binder.error());

    const std::vector<uint32_t> prompt = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61,
                                          2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62,
                                          3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63};
    const uint32_t dec_tok = 7u;

    auto run_variant = [&](maya_kv_format fmt, bool with_box_cold,
                           std::vector<float> &logits_out, maya::e2e::gpu_model_stats &st_out) {
        MockIk2DevOps ops;
        {
            maya::e2e::gpu_model model(mod, inst.get(), *src, binder, n_layer, geom, ops, 0, /*repeatable=*/true);
            model.set_kv_format(fmt);
            if (with_box_cold) {
                const std::string cold_dir = tmp.file("cold_" + std::string(maya::kv::GpuStore::format_name(fmt)));
                std::filesystem::create_directories(cold_dir);
                model.set_kv_cold_spill_dir(cold_dir, 256u * 1024u);
                maya::kv::BoxQueryParams qp{};
                qp.n_q_heads       = 2u;
                qp.top_k_blocks    = 4u;
                qp.neighbor_radius = 1u;
                qp.sink_blocks     = 1u;
                qp.local_blocks    = 1u;
                model.set_box_index_config(qp, /*block_size=*/16u, /*cold_trigger_tokens=*/32u);
            }
            (void)model.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
            const uint32_t rewind_pos = static_cast<uint32_t>(prompt.size());
            std::vector<uint8_t> q4rf_before;
            model.save_fixed_state(q4rf_before);

            logits_out = model.forward(&dec_tok, 1u);
            st_out     = model.stats();

            // Test Q4RF restore_fixed_state (rewinds position + BoxIndex + ColdKvStore + shortconv history) parity!
            model.restore_fixed_state(q4rf_before.data(), q4rf_before.size());
            require(model.position() == rewind_pos, "ik2 restore_fixed_state position mismatch");
            const std::vector<float> logits_after_restore = model.forward(&dec_tok, 1u);
            const double cos_rw = cosine_sim(logits_out.data(), logits_after_restore.data(), logits_out.size());
            require(cos_rw >= 0.999999, "ik2 Q4RF rewind re-decode must match");

            // Test explicit rewind() truncates position, BoxIndex, and ColdKvStore cleanly.
            model.rewind(rewind_pos);
            require(model.position() == rewind_pos, "ik2 explicit rewind position mismatch");
            (void)model.forward(&dec_tok, 1u);
            model.restore_fixed_state(q4rf_before.data(), q4rf_before.size());
            (void)model.forward(&dec_tok, 1u);

            // Test Q4RS save_state / load_state round-trip!
            std::vector<uint8_t> q4rs;
            model.save_state(q4rs);
            const uint32_t next_tok = 11u;
            const std::vector<float> logits_next = model.forward(&next_tok, 1u);
            model.load_state(q4rs.data(), q4rs.size());
            require(model.position() == rewind_pos + 1u, "ik2 Q4RS load_state position mismatch");
            const std::vector<float> logits_restored = model.forward(&next_tok, 1u);
            const double cos_rs = cosine_sim(logits_next.data(), logits_restored.data(), logits_next.size());
            require(cos_rs >= 0.999999, "ik2 Q4RS restored decode mismatch");

            if (with_box_cold) {
                require(ops.sparse_attn_calls > 0, "live ik2 BoxIndex sparse attention must fire");
                require(ops.copy_queue_ops > 0 && ops.event_waits > 0,
                        "live ik2 ColdKv async pinned-DMA copy_queue + event_wait must fire");
                require(st_out.box_index_blocks >= 3u && st_out.box_index_queries >= 1u,
                        "live ik2 box_index stats must record blocks & queries");
                require(st_out.kv_cold_bytes > 0u && st_out.kv_cold_prefetch_ops > 0u &&
                            st_out.kv_cold_prefetch_bytes > 0u,
                        "live ik2 ColdKv spill & prefetch telemetry must be non-zero");
            }
        }
        require(ops.live_allocs == 0, "MockIk2DevOps leak detected after gpu_model destruction");
        require(ops.live_events() == 0u, "MockIk2DevOps leaked events after gpu_model destruction");
        require(maya::e2e::gpu_model::global_live_allocs() == 0u, "gpu_model::global_live_allocs must be 0");
    };

    std::vector<float> log_f32, log_f16, log_fp8, log_f16_box;
    maya::e2e::gpu_model_stats st_f32, st_f16, st_fp8, st_f16_box;
    run_variant(MAYA_KV_F32, false, log_f32, st_f32);
    run_variant(MAYA_KV_F16, false, log_f16, st_f16);
    run_variant(MAYA_KV_FP8, false, log_fp8, st_fp8);
    run_variant(MAYA_KV_F16, true, log_f16_box, st_f16_box);

    const double cos_f16 = cosine_sim(log_f32.data(), log_f16.data(), log_f32.size());
    const double kld_f16 = softmax_kld(log_f32, log_f16);
    const double cos_fp8 = cosine_sim(log_f32.data(), log_fp8.data(), log_f32.size());
    const double kld_fp8 = softmax_kld(log_f32, log_fp8);
    const double cos_box = cosine_sim(log_f32.data(), log_f16_box.data(), log_f32.size());
    const double kld_box = softmax_kld(log_f32, log_f16_box);

    require(cos_f16 >= 0.99995, "ik2 F16 GpuStore parity cos < 0.99995");
    require(kld_f16 <= 0.002, "ik2 F16 GpuStore KLD > 0.002");
    require(kld_fp8 <= 0.002, "ik2 FP8 GpuStore KLD > 0.002");
    require(cos_box >= 0.99995 && kld_box <= 0.002, "ik2 live BoxIndex+ColdKv parity failed");
    require(st_f16.kv_vram_bytes < st_f32.kv_vram_bytes, "ik2 F16 VRAM must be smaller than F32");
    require(st_fp8.kv_vram_bytes < st_f16.kv_vram_bytes, "ik2 FP8 VRAM must be smaller than F16");

    // Also verify Phase 3 PrefixBlockPool + Q4RF checkpoint round-trip on live ik2 GpuStore (F16)!
    {
        MockIk2DevOps ops;
        {
            maya::e2e::gpu_model model(mod, inst.get(), *src, binder, n_layer, geom, ops, 0, /*repeatable=*/false);
            model.set_kv_format(MAYA_KV_F16);
            model.set_prefix_sharing(true, 16u);
            (void)model.forward(prompt.data(), 32u);
            const std::vector<float> ref = model.forward(&dec_tok, 1u);
            model.select_slot(1u);
            std::vector<uint32_t> slot1_seq(prompt.begin(), prompt.begin() + 32u);
            slot1_seq.push_back(dec_tok);
            const uint32_t reused = model.attach_shared_prefix(slot1_seq.data(), static_cast<uint32_t>(slot1_seq.size()));
            require(reused == 32u, "ik2 Phase 3 prefix sharing must reuse 32 tokens");
            const std::vector<float> got = model.forward(slot1_seq.data() + reused,
                                                         static_cast<uint32_t>(slot1_seq.size()) - reused);
            require(cosine_sim(ref.data(), got.data(), ref.size()) >= 0.999999,
                    "ik2 Phase 3 Q4RF/PrefixBlockPool slot 1 must match slot 0");
        }
        require(ops.live_allocs == 0 && maya::e2e::gpu_model::global_live_allocs() == 0u,
                "ik2 Phase 3 prefix sharing leaked allocations");
    }

    // Dynamic growth beyond initial min_cap (256 -> 512) with 0 leaks.
    {
        MockIk2DevOps ops;
        {
            maya::e2e::gpu_model model(mod, inst.get(), *src, binder, n_layer, geom, ops, 0, /*repeatable=*/false);
            model.set_kv_format(MAYA_KV_FP8);
            std::vector<uint32_t> long_p(270u);
            for (uint32_t i = 0; i < 270u; ++i) long_p[i] = i % 64u;
            const auto out = model.forward(long_p.data(), static_cast<uint32_t>(long_p.size()));
            require(out.size() == 64u && model.position() == 270u, "ik2 dynamic growth beyond 256 failed");
        }
        require(ops.live_allocs == 0 && maya::e2e::gpu_model::global_live_allocs() == 0u,
                "ik2 dynamic growth leaked allocations");
    }

    std::printf("  PASS ik2_live_gpustore_and_box_coldkv: F16 cos=%.6f KLD=%.2e | FP8 cos=%.6f KLD=%.2e | Box+ColdKv cos=%.6f KLD=%.2e (0 leaks)\n",
                cos_f16, kld_f16, cos_fp8, kld_fp8, cos_box, kld_box);
}

// -----------------------------------------------------------------------------
// Suite 2: 128K & 1M Synthetic Long-Context BoxIndex + ColdKvStore (direct_io)
//          + Async Pinned-DMA Prefetch + HDD Guard + Needle Recall=100% + KLD
// -----------------------------------------------------------------------------
void test_long_context_128k_1m_box_coldkv(const std::string &scratch_dir) {
    using namespace maya::kv;
    ScopedTempDir tmp(scratch_dir, "h26_longctx");

    // 1. HDD rotational storage guard check (must refuse spinning HDD!).
    {
        bool refused = false;
        StorageProbeFn hdd_probe = [](const std::string &) {
            StorageProbeResult r{};
            r.kind        = StorageKind::rotational;
            r.device_name = "sda";
            r.detail      = "synthetic spinning HDD";
            return r;
        };
        try {
            ColdKvConfig bad{};
            bad.path          = tmp.file("hdd_refuse.kv");
            bad.row_bytes     = 256u;
            bad.block_rows    = 16u;
            bad.direct_io     = true;
            bad.storage_probe = hdd_probe;
            ColdKvStore s(bad);
        } catch (const std::runtime_error &) {
            refused = true;
        }
        require(refused, "ColdKvStore MUST strictly refuse rotational HDD paths");
    }

    auto run_scale = [&](uint32_t total_tokens, uint32_t needle_block, const char *label) {
        const uint32_t KVH        = 2u;
        const uint32_t QH         = 8u;
        const uint32_t D          = 64u;
        const uint32_t B          = 16u;
        const uint32_t n_blocks   = total_tokens / B;
        const uint32_t row_elems  = KVH * D;
        const float    inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

        BoxIndexConfig bcfg{};
        bcfg.n_kv_heads       = KVH;
        bcfg.head_dim         = D;
        bcfg.block_size       = B;
        bcfg.refresh_interval = 1u;
        BoxIndex bidx(bcfg);

        Rng rng(0x1281000ull ^ total_tokens);
        std::vector<float> q(static_cast<size_t>(QH) * D);
        for (float &v : q) v = rng.normal() * 0.60f;

        // Generate 32 distinct background template blocks and repeat across 128K/1M so building
        // 65536 blocks is instant (< 0.4 s) while exercising exact BoxIndex scoring over all blocks!
        constexpr uint32_t kTemplates = 32u;
        std::vector<std::vector<float>> bg_k(kTemplates), bg_v(kTemplates);
        for (uint32_t ti = 0; ti < kTemplates; ++ti) {
            bg_k[ti].resize(static_cast<size_t>(B) * row_elems);
            bg_v[ti].resize(static_cast<size_t>(B) * row_elems);
            for (float &v : bg_k[ti]) v = rng.normal() * 0.30f;
            for (float &v : bg_v[ti]) v = rng.normal() * 0.50f;
        }

        // Plant a strong needle token inside `needle_block` on KV head 1 (matching Q head 5)
        // with realistic long-context attention sharpness (logit margin >> ln(1M) = 13.8).
        std::vector<float> needle_k = bg_k[0];
        std::vector<float> needle_v = bg_v[0];
        const uint32_t needle_sub = 7u;
        for (uint32_t d = 0; d < D; ++d) {
            needle_k[(static_cast<size_t>(needle_sub) * KVH + 1u) * D + d] = q[5u * D + d] * 10.0f;
            needle_v[(static_cast<size_t>(needle_sub) * KVH + 1u) * D + d] = (d % 2u == 0u) ? 2.5f : -1.75f;
        }

        for (uint32_t b = 0; b < n_blocks; ++b) {
            const float *ksrc = (b == needle_block) ? needle_k.data() : bg_k[b % kTemplates].data();
            bidx.append_tokens(b * B, B, ksrc);
        }
        require(bidx.n_tokens() == total_tokens && bidx.n_blocks() == n_blocks, "BoxIndex block count mismatch");

        // Verify strict mathematical soundness on sampled blocks + needle block.
        for (uint32_t b : {0u, 1u, needle_block - 1u, needle_block, needle_block + 1u, n_blocks - 1u}) {
            const float *ksrc = (b == needle_block) ? needle_k.data() : bg_k[b % kTemplates].data();
            for (uint32_t qh = 0; qh < QH; ++qh) {
                const uint32_t kvh = qh / (QH / KVH);
                const float ub = bidx.score_block(q.data() + static_cast<size_t>(qh) * D, kvh, b);
                for (uint32_t s = 0; s < B; ++s) {
                    float dot = 0.0f;
                    const float *kr = ksrc + (static_cast<size_t>(s) * KVH + kvh) * D;
                    for (uint32_t d = 0; d < D; ++d) dot += q[qh * D + d] * kr[d];
                    require(ub + 1e-4f >= dot, "BoxIndex upper-bound soundness violated");
                }
            }
        }

        BoxQueryParams qp{};
        qp.n_q_heads       = QH;
        qp.top_k_blocks    = 16u;
        qp.neighbor_radius = 1u;
        qp.sink_blocks     = 2u;
        qp.local_blocks    = 4u;
        const BoxSelection sel = bidx.select_blocks(q.data(), qp);
        const bool found_needle = std::binary_search(sel.block_ids.begin(), sel.block_ids.end(), needle_block);
        require(found_needle, std::string(label) + ": needle block recall must be 100%");

        // Spill a representative window of cold pages (including sinks, needle, and locals)
        // to ColdKvStore (direct_io=true) and prefetch via double-buffered ColdKvDmaPrefetcher!
        const size_t f16_rb = GpuStore::elem_bytes_for(MAYA_KV_F16, row_elems);
        ColdKvConfig ccfg{};
        ccfg.path             = tmp.file(std::string("cold_") + label + "_k.kv");
        ccfg.row_bytes        = f16_rb;
        ccfg.block_rows       = B;
        ccfg.direct_io        = true;
        ccfg.warm_cache_bytes = 512u * 1024u;
        ccfg.remove_on_close  = true;
        ColdKvStore cold_k(ccfg);
        ccfg.path = tmp.file(std::string("cold_") + label + "_v.kv");
        ColdKvStore cold_v(ccfg);

        // Map selected blocks + neighbors into a compact cold archive [0..M) and verify
        // direct-I/O write + async pinned-DMA prefetch round-trip!
        const uint32_t archive_blks = static_cast<uint32_t>(sel.block_ids.size());
        std::vector<uint8_t> pk(archive_blks * cold_k.block_payload_bytes());
        std::vector<uint8_t> pv(archive_blks * cold_v.block_payload_bytes());
        std::vector<uint32_t> fetch_ids(archive_blks);
        for (uint32_t i = 0; i < archive_blks; ++i) {
            const uint32_t orig_b = sel.block_ids[i];
            const float   *ks     = (orig_b == needle_block) ? needle_k.data() : bg_k[orig_b % kTemplates].data();
            const float   *vs     = (orig_b == needle_block) ? needle_v.data() : bg_v[orig_b % kTemplates].data();
            for (uint32_t r = 0; r < B; ++r) {
                GpuStore::encode_row_host(MAYA_KV_F16, row_elems, ks + static_cast<size_t>(r) * row_elems,
                                          pk.data() + (static_cast<size_t>(i) * B + r) * f16_rb);
                GpuStore::encode_row_host(MAYA_KV_F16, row_elems, vs + static_cast<size_t>(r) * row_elems,
                                          pv.data() + (static_cast<size_t>(i) * B + r) * f16_rb);
            }
            fetch_ids[i] = i;
        }
        cold_k.write_blocks(0u, archive_blks, pk.data());
        cold_v.write_blocks(0u, archive_blks, pv.data());

        MockIk2DevOps ops;
        q4_launch     launch{};
        {
            ColdKvDmaPrefetcher pf_k, pf_v;
            const auto tk = pf_k.prefetch_blocks_async(ops, 0, cold_k, fetch_ids.data(), archive_blks, launch);
            const auto tv = pf_v.prefetch_blocks_async(ops, 0, cold_v, fetch_ids.data(), archive_blks, launch);
            require(tk.dev_ptr != nullptr && tv.dev_ptr != nullptr, "DMA prefetch returned null device pointer");
            require(std::memcmp(tk.dev_ptr, pk.data(), pk.size()) == 0, "DMA prefetched K bytes mismatch");
            require(std::memcmp(tv.dev_ptr, pv.data(), pv.size()) == 0, "DMA prefetched V bytes mismatch");

            // Compare attention output on needle query head (qh=5) over ALL total_tokens vs BoxIndex-selected prefetched pages!
            const float *q5 = q.data() + 5u * D;
            auto compute_attn_full = [&]() {
                double m = -1e30, den = 0.0;
                std::vector<double> acc(D, 0.0);
                // Exploit template multiplicity for exact O(kTemplates * B) full-1M reference!
                std::vector<uint32_t> mult(kTemplates, 0u);
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    if (b != needle_block) ++mult[b % kTemplates];
                }
                auto add_block = [&](const float *kb, const float *vb, uint32_t count_rep) {
                    if (count_rep == 0u) return;
                    for (uint32_t r = 0; r < B; ++r) {
                        const float *kr = kb + (static_cast<size_t>(r) * KVH + 1u) * D;
                        const float *vr = vb + (static_cast<size_t>(r) * KVH + 1u) * D;
                        double dot = 0.0;
                        for (uint32_t d = 0; d < D; ++d) dot += static_cast<double>(q5[d]) * static_cast<double>(kr[d]);
                        const double sc = dot * inv_sqrt_d;
                        if (sc > m) {
                            const double al = (den > 0.0) ? std::exp(m - sc) : 0.0;
                            den = den * al + static_cast<double>(count_rep);
                            for (uint32_t d = 0; d < D; ++d) acc[d] = acc[d] * al + static_cast<double>(count_rep) * vr[d];
                            m = sc;
                        } else {
                            const double w = std::exp(sc - m) * static_cast<double>(count_rep);
                            den += w;
                            for (uint32_t d = 0; d < D; ++d) acc[d] += w * vr[d];
                        }
                    }
                };
                for (uint32_t ti = 0; ti < kTemplates; ++ti) add_block(bg_k[ti].data(), bg_v[ti].data(), mult[ti]);
                add_block(needle_k.data(), needle_v.data(), 1u);
                std::vector<float> out(D);
                for (uint32_t d = 0; d < D; ++d) out[d] = static_cast<float>(acc[d] / den);
                return out;
            };

            auto compute_attn_prefetched = [&]() {
                double m = -1e30, den = 0.0;
                std::vector<double> acc(D, 0.0);
                std::vector<float> kdec(row_elems), vdec(row_elems);
                const uint8_t *kp = static_cast<const uint8_t *>(tk.dev_ptr);
                const uint8_t *vp = static_cast<const uint8_t *>(tv.dev_ptr);
                const uint32_t n_rows = archive_blks * B;
                for (uint32_t r = 0; r < n_rows; ++r) {
                    GpuStore::decode_row_host(MAYA_KV_F16, row_elems, kp + static_cast<size_t>(r) * f16_rb, kdec.data());
                    GpuStore::decode_row_host(MAYA_KV_F16, row_elems, vp + static_cast<size_t>(r) * f16_rb, vdec.data());
                    const float *kr = kdec.data() + 1u * D;
                    const float *vr = vdec.data() + 1u * D;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += static_cast<double>(q5[d]) * static_cast<double>(kr[d]);
                    const double sc = dot * inv_sqrt_d;
                    if (sc > m) {
                        const double al = (den > 0.0) ? std::exp(m - sc) : 0.0;
                        den = den * al + 1.0;
                        for (uint32_t d = 0; d < D; ++d) acc[d] = acc[d] * al + vr[d];
                        m = sc;
                    } else {
                        const double w = std::exp(sc - m);
                        den += w;
                        for (uint32_t d = 0; d < D; ++d) acc[d] += w * vr[d];
                    }
                }
                std::vector<float> out(D);
                for (uint32_t d = 0; d < D; ++d) out[d] = static_cast<float>(acc[d] / den);
                return out;
            };

            const std::vector<float> ref_out = compute_attn_full();
            const std::vector<float> box_out = compute_attn_prefetched();
            const double cos_attn = cosine_sim(ref_out.data(), box_out.data(), D);
            const double kld_attn = softmax_kld(ref_out, box_out);
            require(cos_attn >= 0.999, std::string(label) + ": BoxIndex attention cosine < 0.999");
            require(kld_attn <= 0.002, std::string(label) + ": BoxIndex attention KLD > 0.002");

            pf_k.release(&ops, 0);
            pf_v.release(&ops, 0);
            std::printf("  PASS %s BoxIndex+ColdKv+AsyncDMA: blocks=%u selected=%zu needle=100%% cos=%.6f KLD=%.2e dio=%d\n",
                        label, n_blocks, sel.block_ids.size(), cos_attn, kld_attn, cold_k.is_direct_io() ? 1 : 0);
        }
        require(ops.live_allocs == 0 && ops.live_events() == 0u, std::string(label) + ": prefetcher leaked memory/events");
    };

    run_scale(131072u, 5123u, "128K");
    run_scale(1048576u, 47123u, "1M");
}

// -----------------------------------------------------------------------------
// Suite 3: DS4 MLA_FP4 Cold-Page Pack / Spill / Async DMA Reload / Unfold Parity
// -----------------------------------------------------------------------------
void test_ds4_mla_fp4_cold_paging(const std::string &scratch_dir) {
    using namespace maya::kv;
    ScopedTempDir tmp(scratch_dir, "h26_ds4_mla_fp4");

    const uint32_t total_dim  = 512u;
    const uint32_t rope_dim   = 64u;
    const uint32_t latent_dim = total_dim - rope_dim;  // 448 (multiple of 16)
    const uint32_t n_rows     = 256u;
    const uint32_t block_rows = 4u;

    const size_t expected_rb = (static_cast<size_t>(latent_dim) / 16u) * 9u + static_cast<size_t>(rope_dim) * 2u;
    require(mla_fp4_cold_row_bytes(latent_dim, rope_dim) == expected_rb && expected_rb == 380u,
            "MLA_FP4 cold row bytes must be 380B (5.39x smaller than 2048B FP32)");

    Rng rng(0x4d4c4134ull);
    std::vector<float> rows_f32(static_cast<size_t>(n_rows) * total_dim);
    // Realistic DS4 MLA latents: post-RMSNorm shared channel profile + per-row variation + FP16 k_pe tail.
    std::vector<float> chan_mean(latent_dim);
    for (uint32_t d = 0; d < latent_dim; ++d) chan_mean[d] = rng.normal() * 0.85f;
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t d = 0; d < latent_dim; ++d) {
            rows_f32[static_cast<size_t>(r) * total_dim + d] = chan_mean[d] + rng.normal() * 0.35f;
        }
        for (uint32_t d = 0; d < rope_dim; ++d) {
            rows_f32[static_cast<size_t>(r) * total_dim + latent_dim + d] = rng.normal() * 1.15f;
        }
    }

    // 1. Direct codec pack/unfold parity check.
    {
        std::vector<uint8_t> packed(expected_rb);
        std::vector<float>   unfolded(total_dim);
        double min_cos_lat = 1.0, min_cos_kpe = 1.0;
        for (uint32_t r = 0; r < n_rows; ++r) {
            const float *src = rows_f32.data() + static_cast<size_t>(r) * total_dim;
            require(mla_fp4_pack_combined_row_host(total_dim, rope_dim, src, packed.data()) == 0, "pack failed");
            require(mla_fp4_unfold_combined_row_host(total_dim, rope_dim, packed.data(), unfolded.data()) == 0, "unfold failed");
            min_cos_lat = std::min(min_cos_lat, cosine_sim(src, unfolded.data(), latent_dim));
            min_cos_kpe = std::min(min_cos_kpe, cosine_sim(src + latent_dim, unfolded.data() + latent_dim, rope_dim));
        }
        require(min_cos_lat >= 0.990, "MLA_FP4 per-row latent cosine unexpectedly low");
        require(min_cos_kpe >= 0.99999, "MLA_FP4 FP16 k_pe cosine < 0.99999");
    }

    // 2. End-to-end GpuStore (F32 hot -> MLA_FP4 cold -> async DMA unfold) + native MAYA_KV_MLA_FP4 bit-exact check.
    MockIk2DevOps ops;
    q4_launch     launch{};
    {
        GpuStore ckv_hot;
        ckv_hot.configure(MAYA_KV_F32, total_dim, 64u);
        ckv_hot.ensure_capacity(ops, 0, launch, n_rows, 0u);
        ckv_hot.upload_row_range(ops, launch, 0u, n_rows, reinterpret_cast<const uint8_t *>(rows_f32.data()));

        GpuStore::ColdSpillConfig ccfg{};
        ccfg.path             = tmp.file("ds4_mla_fp4.kv");
        ccfg.block_rows       = block_rows;
        ccfg.warm_cache_bytes = 256u * 1024u;
        ccfg.direct_io        = true;
        ccfg.remove_on_close  = true;

        MlaFp4ColdPager pager;
        pager.configure(total_dim, rope_dim, ccfg, &ops, 0);
        pager.spill_ready_blocks(ops, launch, ckv_hot, n_rows);
        require(pager.spilled_blocks() == n_rows / block_rows, "MlaFp4ColdPager spilled block count mismatch");

        // Select sparse top-K=32 rows (simulating DS4 DSA indexer selection), reload via async pinned DMA!
        std::vector<int32_t> topk;
        for (uint32_t i = 0; i < 32u; ++i) topk.push_back(static_cast<int32_t>((i * 7u + 3u) % n_rows));

        ColdKvDmaPrefetcher prefetcher;
        const auto tk = pager.reload_selected_rows_async(ops, 0, launch, ckv_hot, topk.data(),
                                                         static_cast<uint32_t>(topk.size()), prefetcher);
        require(tk.dev_ptr != nullptr && tk.payload_bytes == topk.size() * total_dim * sizeof(float),
                "MlaFp4ColdPager reload ticket invalid");

        // Check reconstructed attention output parity vs exact FP32 over the 32 top-K rows!
        // With distributed attention across the top-K context rows, zero-mean NVFP4 quantization
        // noise averages out (cos >= 0.999, KLD <= +0.002) while FP16 k_pe preserves RoPE scores.
        std::vector<float> q_vec(total_dim);
        for (uint32_t d = 0; d < total_dim; ++d) {
            q_vec[d] = rng.normal() * 0.25f;
        }
        const float *reloaded = static_cast<const float *>(tk.dev_ptr);
        const float  inv_s    = 1.0f / std::sqrt(static_cast<float>(total_dim));

        auto run_mla_attn = [&](bool use_reloaded) {
            double m = -1e30, den = 0.0;
            std::vector<double> acc(total_dim, 0.0);
            for (size_t i = 0; i < topk.size(); ++i) {
                const float *row = use_reloaded ? (reloaded + i * total_dim)
                                                : (rows_f32.data() + static_cast<size_t>(topk[i]) * total_dim);
                double dot = 0.0;
                for (uint32_t d = 0; d < total_dim; ++d) dot += static_cast<double>(q_vec[d]) * static_cast<double>(row[d]);
                const double sc = dot * inv_s;
                if (sc > m) {
                    const double al = (den > 0.0) ? std::exp(m - sc) : 0.0;
                    den = den * al + 1.0;
                    for (uint32_t d = 0; d < total_dim; ++d) acc[d] = acc[d] * al + row[d];
                    m = sc;
                } else {
                    const double w = std::exp(sc - m);
                    den += w;
                    for (uint32_t d = 0; d < total_dim; ++d) acc[d] += w * row[d];
                }
            }
            std::vector<float> out(total_dim);
            for (uint32_t d = 0; d < total_dim; ++d) out[d] = static_cast<float>(acc[d] / den);
            return out;
        };

        const std::vector<float> ref_attn = run_mla_attn(false);
        const std::vector<float> fp4_attn = run_mla_attn(true);
        const double cos_attn = cosine_sim(ref_attn.data(), fp4_attn.data(), total_dim);
        const double kld_attn = softmax_kld(ref_attn, fp4_attn);
        const auto   ps       = pager.stats();
        require(cos_attn >= 0.999, "DS4 MLA_FP4 cold-paged attention cosine < 0.999");
        require(kld_attn <= 0.002, "DS4 MLA_FP4 cold-paged attention KLD > 0.002");
        require(ps.pages_spilled == n_rows / block_rows && ps.pages_reloaded > 0u,
                "MlaFp4ColdPager stats mismatch");

        // Also verify native MAYA_KV_MLA_FP4 hot GpuStore -> MlaFp4ColdPager -> async DMA is 100% bit-exact!
        GpuStore ckv_fp4;
        ckv_fp4.configure_custom_row_bytes(MAYA_KV_MLA_FP4, total_dim, expected_rb, 64u);
        require(ckv_fp4.kernel_fmt_code() == kDs4KvFmtMlaFp4, "GpuStore MLA_FP4 kernel_fmt_code mismatch");
        ckv_fp4.ensure_capacity(ops, 0, launch, n_rows, 0u);
        std::vector<uint8_t> packed_all(static_cast<size_t>(n_rows) * expected_rb);
        for (uint32_t r = 0; r < n_rows; ++r) {
            require(mla_fp4_pack_combined_row_host(total_dim, rope_dim,
                                                   rows_f32.data() + static_cast<size_t>(r) * total_dim,
                                                   packed_all.data() + static_cast<size_t>(r) * expected_rb) == 0,
                    "native MLA_FP4 pack failed");
        }
        ckv_fp4.upload_row_range(ops, launch, 0u, n_rows, packed_all.data());
        GpuStore::ColdSpillConfig ccfg2 = ccfg;
        ccfg2.path = tmp.file("ds4_mla_fp4_native.kv");
        MlaFp4ColdPager pager_native;
        pager_native.configure(total_dim, rope_dim, ccfg2, &ops, 0);
        pager_native.spill_ready_blocks(ops, launch, ckv_fp4, n_rows);
        const auto tk2 = pager_native.reload_selected_rows_async(ops, 0, launch, ckv_fp4, topk.data(),
                                                                 static_cast<uint32_t>(topk.size()), prefetcher);
        require(tk2.dev_ptr != nullptr && tk2.payload_bytes == topk.size() * expected_rb,
                "native MLA_FP4 reload ticket invalid");
        for (size_t i = 0; i < topk.size(); ++i) {
            const uint8_t *got = static_cast<const uint8_t *>(tk2.dev_ptr) + i * expected_rb;
            const uint8_t *exp = packed_all.data() + static_cast<size_t>(topk[i]) * expected_rb;
            require(std::memcmp(got, exp, expected_rb) == 0, "native MLA_FP4 cold reload must be bit-exact");
        }

        // Rewind truncation test.
        pager.truncate_rows(64u);
        require(pager.spilled_blocks() == 64u / block_rows, "MlaFp4ColdPager truncate mismatch");

        prefetcher.release(&ops, 0);
        pager_native.release();
        ckv_fp4.release(ops, 0);
        pager.release();
        ckv_hot.release(ops, 0);

        std::printf("  PASS ds4_mla_fp4_cold_paging: row_bytes=%zu (5.39x) spilled=%llu reloaded=%llu cos=%.6f KLD=%.2e native_bitexact=true dio=%d\n",
                    expected_rb, static_cast<unsigned long long>(ps.pages_spilled),
                    static_cast<unsigned long long>(ps.pages_reloaded), cos_attn, kld_attn,
                    ps.direct_io_active ? 1 : 0);
    }
    require(ops.live_allocs == 0 && ops.live_events() == 0u, "DS4 MLA_FP4 test leaked allocations/events");
}

}  // namespace

int main() {
    try {
        const std::string scratch = pick_nvme_dir();
        std::printf("=== H26 Live ik2 GpuStore + BoxIndex + ColdKv + DS4 MLA_FP4 Tests (scratch=%s) ===\n",
                    scratch.c_str());
        test_ik2_live_gpustore_and_box_coldkv(scratch);
        test_long_context_128k_1m_box_coldkv(scratch);
        test_ds4_mla_fp4_cold_paging(scratch);
        std::printf("ALL H26 CPU/LIVE TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
