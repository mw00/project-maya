// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// H41a live GPU verification suite (CUDA, HIP, and SYCL):
//   1. GPU-resident --ablate projection & additive steering on live GPU via gpu_model::apply_ablate_write_gpu
//      - Zero pageable host copy on non-debug path (verified via AuditingDevOps over live GPU ops)
//      - Explicit MAYA_ABLATE_CAPTURE debug path captures records without altering logits
//   2. Per-slot steering bypass fix & consecutive-steered-slot hazard fix:
//      - Consecutive steered slots (slot 0 steered -> fresh slot 1 steered -> previously-plain slot 2 steered)
//      - Alternating plain and steered slots (slot 0 plain <-> slot 1 steered)
//      - Direct decode_batch & verify_batch_mtp steering transitions (no stale graph replay)
//      - Table swaps (set_steer table1 -> table2 invalidates all slots & bumps steer_generation)
//      - Greedy (forward_argmax), Logits (forward), and MTP verify (verify_batch_mtp) parity vs host cpu_model
//   3. Live GPU StepGraph capture failure recovery (begin/emit/end/instantiate) with zero duplicate tokens & 0 leaks.

#include "include/maya/core_blocks.h"
#include "include/maya/gguf_view.h"
#include "include/maya/model_recipe.h"
#include "q4_ablate_capture.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_steer.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/cpu_model.h"
#include "src/exec/gpu_model.h"
#include "src/exec/step_graph.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("cuda_h41a_ablate_graph_live FAIL: " + msg);
}

void set_env_var(const char *name, const char *val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) {
        ::setenv(name, val, 1);
    } else {
        ::unsetenv(name);
    }
#endif
}

// =============================================================================
// Transparent AuditingDevOps wrapping a live GPU q4_dev_ops (CUDA/HIP/SYCL)
// Tracks every device/pinned/mapped allocation range so any copy touching a
// pageable host address is counted precisely, counts steer() launches, and
// supports live capture fault injection for StepGraph recovery verification.
// =============================================================================
enum class LiveFault { None, FailBegin, FailEmit, FailEnd, FailInstantiate };

class AuditingDevOps final : public q4_dev_ops {
public:
    explicit AuditingDevOps(std::unique_ptr<q4_dev_ops> inner) : inner_(std::move(inner)) {}

    void reset_counters() {
        pageable_copies = 0;
        total_copies    = 0;
        steer_calls     = 0;
        graph_begins    = 0;
        graph_ends      = 0;
        graph_launches  = 0;
    }

    bool is_known_alloc(const void *p) const {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        for (const auto &kv : ranges_) {
            if (addr >= kv.first && addr < kv.first + kv.second) return true;
        }
        return false;
    }

    LiveFault fault           = LiveFault::None;
    bool      in_capture      = false;
    int64_t   pageable_copies = 0;
    int64_t   total_copies    = 0;
    int64_t   steer_calls     = 0;
    int64_t   graph_begins    = 0;
    int64_t   graph_ends      = 0;
    int64_t   graph_launches  = 0;

    const maya_backend_ops_v1 *table() const override { return inner_->table(); }
    std::string fast_entries(int d) const override { return inner_->fast_entries(d); }
    int n_devices() const override { return inner_->n_devices(); }
    q4_dev_info info(int dev) const override { return inner_->info(dev); }

    void *alloc(int dev, size_t bytes, q4_mem kind) override {
        void *p = inner_->alloc(dev, bytes, kind);
        if (p != nullptr) {
            ranges_[reinterpret_cast<uintptr_t>(p)] = bytes == 0 ? 1u : bytes;
        }
        return p;
    }

    void release(int dev, void *p, q4_mem kind) override {
        if (p != nullptr) {
            ranges_.erase(reinterpret_cast<uintptr_t>(p));
        }
        inner_->release(dev, p, kind);
    }

    void *mapped_host_base(void *m) const override { return inner_->mapped_host_base(m); }
    void *device_ptr(void *m) const override { return inner_->device_ptr(m); }

    void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        ++total_copies;
        if (n > 0 && (!is_known_alloc(dst) || !is_known_alloc(src))) {
            ++pageable_copies;
        }
        inner_->copy(l, dst, src, n);
    }

    void copy_peer(int dst_dev, void *dst, int src_dev, const void *src, size_t n) override {
        inner_->copy_peer(dst_dev, dst, src_dev, src, n);
    }
    void fill(const q4_launch &l, void *dst, int byte, size_t n) override { inner_->fill(l, dst, byte, n); }
    int event_record(const q4_launch &l) override { return inner_->event_record(l); }
    void event_wait(const q4_launch &l, int ev) override { inner_->event_wait(l, ev); }
    bool event_done(int ev) override { return inner_->event_done(ev); }
    void event_free(int ev) override { inner_->event_free(ev); }
    void sync(const q4_launch &l) override { inner_->sync(l); }

    void graph_begin(const q4_launch &l) override {
        ++graph_begins;
        if (fault == LiveFault::FailBegin) {
            throw q4::error("q4g_ctx: StreamBeginCapture: injected capture begin failure");
        }
        inner_->graph_begin(l);
        in_capture = true;
    }

    int graph_end(const q4_launch &l) override {
        ++graph_ends;
        in_capture = false;
        if (fault == LiveFault::FailEnd || fault == LiveFault::FailInstantiate) {
            try {
                const int g = inner_->graph_end(l);
                if (g >= 0) inner_->graph_free(g);
            } catch (...) {
            }
            if (fault == LiveFault::FailInstantiate) {
                throw q4::error("q4g_ctx: graph_instantiate: out of memory");
            }
            throw q4::error("q4g_ctx: StreamEndCapture: injected end capture failure");
        }
        return inner_->graph_end(l);
    }

    void graph_launch(const q4_launch &l, int graph) override {
        ++graph_launches;
        inner_->graph_launch(l, graph);
    }
    void graph_free(int graph) override { inner_->graph_free(graph); }

    void fb(const q4_launch &l, const q4a_fb &a) override { inner_->fb(l, a); }
    void norm_rope_ext(const q4_launch &l, const maya_norm_rope_desc &a) override { inner_->norm_rope_ext(l, a); }
    void epilogue_ext(const q4_launch &l, const maya_epilogue_desc &a) override { inner_->epilogue_ext(l, a); }
    void kda_ext(const q4_launch &l, const maya_kda_desc &a) override { inner_->kda_ext(l, a); }
    void mla_ext(const q4_launch &l, const maya_mla_desc &a) override { inner_->mla_ext(l, a); }
    void msa_ext(const q4_launch &l, const maya_msa_desc &a) override { inner_->msa_ext(l, a); }
    void swa_ext(const q4_launch &l, const maya_swa_desc &a) override { inner_->swa_ext(l, a); }
    void hc_stream_ext(const q4_launch &l, const maya_hc_stream_desc &a) override { inner_->hc_stream_ext(l, a); }
    void kv_step_ext(const q4_launch &l, const maya_kv_step_desc &a) override { inner_->kv_step_ext(l, a); }
    void ik2_ext(const q4_launch &l, const q4a_ik2 &a) override { inner_->ik2_ext(l, a); }
    void nc_ext(const q4_launch &l, const q4a_nc &a) override { inner_->nc_ext(l, a); }
    void glm53_ext(const q4_launch &l, const q4a_glm53 &a) override { inner_->glm53_ext(l, a); }
    void ds4_ext(const q4_launch &l, const q4a_ds4 &a) override { inner_->ds4_ext(l, a); }
    void hy4_ext(const q4_launch &l, const q4a_hy4 &a) override { inner_->hy4_ext(l, a); }

    void mm(const q4_launch &l, const q4a_mm &a) override { inner_->mm(l, a); }
    void quant_q8(const q4_launch &l, const q4a_mm &a) override { inner_->quant_q8(l, a); }
    void norm(const q4_launch &l, const q4a_norm &a) override { inner_->norm(l, a); }
    void rope(const q4_launch &l, const q4a_rope &a) override { inner_->rope(l, a); }
    void elem(const q4_launch &l, const q4a_elem &a) override { inner_->elem(l, a); }
    void steer(const q4_launch &l, const q4a_steer &a) override {
        ++steer_calls;
        inner_->steer(l, a);
    }
    void hc_up_mix(const q4_launch &l, const q4a_hc &a) override { inner_->hc_up_mix(l, a); }
    void hc_combine(const q4_launch &l, const q4a_hc &a) override { inner_->hc_combine(l, a); }
    void router(const q4_launch &l, const q4a_router &a) override { inner_->router(l, a); }
    void moe_count(const q4_launch &l, const q4a_moe &a) override { inner_->moe_count(l, a); }
    void moe_scan(const q4_launch &l, const q4a_moe &a) override { inner_->moe_scan(l, a); }
    void moe_fill(const q4_launch &l, const q4a_moe &a) override { inner_->moe_fill(l, a); }
    void moe_up(const q4_launch &l, const q4a_moe &a) override { inner_->moe_up(l, a); }
    void moe_down(const q4_launch &l, const q4a_moe &a) override { inner_->moe_down(l, a); }
    void attn_prep(const q4_launch &l, const q4a_attn_prep &a) override { inner_->attn_prep(l, a); }
    void qsa_pool(const q4_launch &l, const q4a_qsa &a) override { inner_->qsa_pool(l, a); }
    void qsa_score(const q4_launch &l, const q4a_qsa &a) override { inner_->qsa_score(l, a); }
    void qsa_topk(const q4_launch &l, const q4a_qsa &a) override { inner_->qsa_topk(l, a); }
    void attn(const q4_launch &l, const q4a_attn &a) override { inner_->attn(l, a); }
    void attn_merge(const q4_launch &l, const q4a_attn &a) override { inner_->attn_merge(l, a); }
    void gdn_conv(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_conv(l, a); }
    void gdn_prep(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_prep(l, a); }
    void gdn_scan(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_scan(l, a); }
    void gdn_wy(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_wy(l, a); }
    void gdn_out(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_out(l, a); }
    void ple_gate(const q4_launch &l, const q4a_ple &a) override { inner_->ple_gate(l, a); }
    void ple_conv(const q4_launch &l, const q4a_ple &a) override { inner_->ple_conv(l, a); }
    void embed(const q4_launch &l, const q4a_head &a) override { inner_->embed(l, a); }
    void mtp_in(const q4_launch &l, const q4a_head &a) override { inner_->mtp_in(l, a); }
    void draft_pick(const q4_launch &l, const q4a_head &a) override { inner_->draft_pick(l, a); }
    bool argmax_rows(const q4_launch &l, const float *logits, int32_t n_rows, int32_t n_vocab,
                     void *scratch, int32_t *out_dev) override {
        return inner_->argmax_rows(l, logits, n_rows, n_vocab, scratch, out_dev);
    }
    bool top_rows(const q4_launch &l, const float *logits, int32_t n_rows, int32_t n_vocab, int32_t k,
                  void *scratch, void *out_dev) override {
        return inner_->top_rows(l, logits, n_rows, n_vocab, k, scratch, out_dev);
    }
    void decode_rows(const q4_launch &l, const q4a_mm &a) override { inner_->decode_rows(l, a); }
    void selftest(const q4_launch &l, const q4a_selftest &a) override { inner_->selftest(l, a); }

private:
    std::unique_ptr<q4_dev_ops>         inner_;
    std::unordered_map<uintptr_t, size_t> ranges_;
};

// =============================================================================
// Minimal deterministic Hy4-real GGUF fixture builder (4 layers, E=64, V=64)
// =============================================================================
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

struct TensorDef {
    std::string          name;
    std::vector<int64_t> ne;
    uint32_t             type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t type) {
    TensorDef t;
    t.name = name;
    t.ne   = ne;
    t.type = type;
    size_t n = 1;
    for (int64_t d : ne) n *= static_cast<size_t>(d);
    const uint64_t seed = fnv1a(name);
    std::vector<float> vals(n);
    const bool is_norm = name.find("norm") != std::string::npos;
    const bool is_scale = name.find(".scale") != std::string::npos;
    const double sc = (ne.size() >= 2 && ne[0] > 0) ? (0.45 / std::sqrt(static_cast<double>(ne[0]))) : 0.08;
    for (size_t i = 0; i < n; ++i) {
        const double u = unit_of(seed, i);
        if (ne.size() == 1 && is_norm) vals[i] = static_cast<float>(1.0 + 0.04 * u);
        else if (ne.size() == 1 && is_scale) vals[i] = static_cast<float>(0.85 + 0.25 * std::fabs(u));
        else vals[i] = static_cast<float>(sc * u);
    }
    if (type == q4::T_F32) {
        t.bytes.resize(n * sizeof(float));
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    } else if (type == q4::T_BF16) {
        t.bytes.resize(n * sizeof(uint16_t));
        for (size_t i = 0; i < n; ++i) {
            const uint16_t b = q4::fp32_to_bf16(vals[i]);
            std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
        }
    } else if (type == q4::T_Q8_0) {
        const size_t nb = n / 32u;
        t.bytes.resize(nb * 34u);
        for (size_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (size_t k = 0; k < 32u; ++k) amax = std::max(amax, std::fabs(vals[b * 32u + k]));
            const float d = amax / 127.0f;
            const uint16_t dh = q4::fp32_to_fp16(d);
            const float dr = q4::fp16_to_fp32(dh);
            std::memcpy(t.bytes.data() + b * 34u, &dh, 2u);
            for (size_t k = 0; k < 32u; ++k) {
                int q = (dr > 0.0f) ? static_cast<int>(std::lrintf(vals[b * 32u + k] / dr)) : 0;
                q = std::clamp(q, -127, 127);
                t.bytes[b * 34u + 2u + k] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
    return t;
}

class KvWriter {
public:
    std::vector<uint8_t> buf;
    uint64_t count = 0;

    void put_u32(uint32_t v) {
        for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_f32(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        put_u32(u);
    }
    void put_str(const std::string &s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4u); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6u); put_f32(v); ++count; }
    void bool_val(const std::string &k, bool v) { put_str(k); put_u32(7u); buf.push_back(v ? 1u : 0u); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8u); put_str(v); ++count; }
    void u32_array(const std::string &k, const std::vector<uint32_t> &v) {
        put_str(k); put_u32(9u); put_u32(4u); put_u64(v.size());
        for (uint32_t x : v) put_u32(x);
        ++count;
    }
    void i32_array(const std::string &k, const std::vector<int32_t> &v) {
        put_str(k); put_u32(9u); put_u32(5u); put_u64(v.size());
        for (int32_t x : v) put_u32(static_cast<uint32_t>(x));
        ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &v) {
        put_str(k); put_u32(9u); put_u32(6u); put_u64(v.size());
        for (float x : v) put_f32(x);
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &v) {
        put_str(k); put_u32(9u); put_u32(7u); put_u64(v.size());
        for (uint8_t x : v) buf.push_back(x ? 1u : 0u);
        ++count;
    }
    void u64_array(const std::string &k, const std::vector<uint64_t> &v) {
        put_str(k); put_u32(9u); put_u32(10u); put_u64(v.size());
        for (uint64_t x : v) put_u64(x);
        ++count;
    }
};

void write_gguf(const std::string &path, KvWriter kv, const std::vector<TensorDef> &ts) {
    constexpr uint64_t kAlign = 32u;
    kv.u32("general.alignment", static_cast<uint32_t>(kAlign));
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    auto push_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    push_u32(0x46554747u);
    push_u32(3u);
    push_u64(ts.size());
    push_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());

    uint64_t offset = 0;
    for (const auto &t : ts) {
        push_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        push_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(static_cast<uint64_t>(d));
        push_u32(t.type);
        push_u64(offset);
        offset += (t.bytes.size() + kAlign - 1u) / kAlign * kAlign;
    }
    while (out.size() % kAlign) out.push_back(0u);
    for (const auto &t : ts) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % kAlign) out.push_back(0u);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "open for write: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

constexpr uint32_t kNL = 4, kE = 64, kV = 64;

void build_tiny_hy4_gguf(const std::string &path) {
    const uint32_t NFF = 128, NE = 8, NEU = 2, FFE = 64, NLAT = 32, SFF = 64;
    const uint32_t QR = 32, KL = 32, KM = 24, VM = 16, R = 8, NOPE = KM - R, KR = KL + R;
    const uint32_t IH = 4, ID = 16, KP = 2, TOPK = 4, N_SWA = 4, HC = 4;
    const uint32_t EG_NGRAM = 3, EG_HEADS = 2, EG_COLS = 4, EG_DIM = 16, EG_ROWS = 128;
    const std::vector<uint32_t> heads = {4, 4, 8, 8};
    const std::vector<uint8_t> swa = {0, 0, 1, 1};
    const std::vector<uint8_t> ix = {1, 1, 0, 0};

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", kNL);
    kv.u32("hy_v4_flash.context_length", 1024);
    kv.u32("hy_v4_flash.embedding_length", kE);
    kv.u32("hy_v4_flash.vocab_size", kV);
    kv.u32("hy_v4_flash.feed_forward_length", NFF);
    kv.u32("hy_v4_flash.leading_dense_block_count", 1);
    kv.u32("hy_v4_flash.expert_count", NE);
    kv.u32("hy_v4_flash.expert_used_count", NEU);
    kv.u32("hy_v4_flash.expert_feed_forward_length", FFE);
    kv.u32("hy_v4_flash.expert_shared_count", 1);
    kv.u32("hy_v4_flash.expert_latent_length", NLAT);
    kv.f32("hy_v4_flash.expert_weights_scale", 3.998f);
    kv.bool_val("hy_v4_flash.expert_weights_norm", true);
    kv.u32("hy_v4_flash.expert_gating_func", 2);
    kv.f32_array("hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f, 10.0f});
    kv.f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("hy_v4_flash.attention.q_lora_rank", QR);
    kv.u32("hy_v4_flash.attention.kv_lora_rank", KL);
    kv.u32("hy_v4_flash.attention.key_length_mla", KM);
    kv.u32("hy_v4_flash.attention.value_length_mla", VM);
    kv.u32("hy_v4_flash.rope.dimension_count", R);
    kv.f32("hy_v4_flash.rope.freq_base", 10000000.0f);
    kv.f32("hy_v4_flash.rope.freq_base_swa", 10000.0f);
    kv.u32("hy_v4_flash.attention.sliding_window", N_SWA);
    kv.u32_array("hy_v4_flash.attention.head_count", heads);
    kv.u32("hy_v4_flash.attention.head_count_kv", 1);
    kv.bool_array("hy_v4_flash.attention.sliding_window_pattern", swa);
    kv.bool_array("hy_v4_flash.attention.indexer.types", ix);
    kv.u32("hy_v4_flash.attention.indexer.head_count", IH);
    kv.u32("hy_v4_flash.attention.indexer.key_length", ID);
    kv.u32("hy_v4_flash.attention.indexer.top_k", TOPK);
    kv.u32("hy_v4_flash.attention.indexer.kpool", KP);
    kv.bool_val("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 1e-6f);
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);
    kv.i32_array("hy_v4_flash.ple.layers", {1});
    kv.u32("hy_v4_flash.ple.ngram_size", EG_NGRAM);
    kv.u32("hy_v4_flash.ple.heads_per_ngram", EG_HEADS);
    kv.u32("hy_v4_flash.embedding_length_per_layer_input", EG_DIM);
    kv.u64_array("hy_v4_flash.ple.layer_multipliers", {1315423911ull, 2654435761ull, 2246822519ull});
    kv.u64_array("hy_v4_flash.ple.head_vocab_sizes", {29ull, 31ull, 29ull, 31ull});
    kv.u64_array("hy_v4_flash.ple.head_offsets", {0ull, 32ull, 64ull, 96ull});
    std::vector<int32_t> tm(kV);
    for (uint32_t i = 0; i < kV; ++i) tm[i] = (i == 0) ? -1 : static_cast<int32_t>(i);
    kv.i32_array("hy_v4_flash.engram.token_map", tm);
    kv.u32("hy_v4_flash.engram.pad_token_id", 1);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {kE, kV}, q4::T_Q8_0));
    ts.push_back(make_tensor("output.weight", {kE, kV}, q4::T_Q8_0));
    ts.push_back(make_tensor("output_norm.weight", {kE}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_fn.weight", {HC * kE, HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_base.weight", {HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_scale.weight", {1}, q4::T_F32));
    {
        TensorDef pt;
        pt.name = "per_layer_token_embd.weight";
        pt.ne = {EG_DIM, EG_ROWS};
        pt.type = q4::T_F8_E4M3;
        pt.bytes.resize(static_cast<size_t>(EG_DIM) * EG_ROWS);
        for (size_t i = 0; i < pt.bytes.size(); ++i)
            pt.bytes[i] = q4::fp32_to_e4m3(static_cast<float>(0.6 * unit_of(0x485934ull, i)));
        ts.push_back(std::move(pt));
    }
    for (uint32_t il = 0; il < kNL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t Hl = heads[il];
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {HC * kE, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_norm.weight", {kE}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_attention_norm.weight", {kE}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {HC * kE, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {kE}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_ffw_norm.weight", {kE}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_a.weight", {kE, QR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QR}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_b.weight", {QR, Hl * KM}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {kE, KR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KL}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_k_b.weight", {NOPE, KL, Hl}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attn_v_b.weight", {KL, VM, Hl}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_gate.weight", {kE, Hl * VM}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_sinks.weight", {Hl}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_output.weight", {Hl * VM, kE}, q4::T_Q8_0));
        if (ix[il]) {
            ts.push_back(make_tensor(p + "indexer.attn_k.weight", {kE, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.proj.weight", {kE, IH}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_value.weight", {ID, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_gate.weight", {ID, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_ape.weight", {ID, KP}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_norm.weight", {ID}, q4::T_F32));
        }
        if (il == 1) {
            ts.push_back(make_tensor(p + "engram_kv.weight", {EG_COLS * EG_DIM, (HC + 1) * kE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "engram_kv_b.weight", {kE, HC + 1}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_gate.weight", {kE, HC}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_lookup_norm.weight", {EG_DIM, EG_COLS}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_hc_scale.weight", {kE, HC}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_pre_gamma.weight", {kE}, q4::T_F32));
        }
        if (il == 0) {
            ts.push_back(make_tensor(p + "ffn_gate.weight", {kE, NFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up.weight", {kE, NFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down.weight", {NFF, kE}, q4::T_Q8_0));
        } else {
            ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {kE, NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_routed_down.weight", {kE, NLAT}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_routed_up.weight", {NLAT, kE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {NLAT, FFE, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_exps.weight", {NLAT, FFE, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FFE, NLAT, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {kE, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {kE, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {SFF, kE}, q4::T_Q8_0));
        }
    }
    write_gguf(path, std::move(kv), ts);
}

q4::steer_table make_steer_table(uint64_t seed, float scale_val, bool add_mode) {
    q4::steer_table t{};
    t.kind   = add_mode ? q4::steer_kind::control_vector : q4::steer_kind::ablation;
    t.add    = add_mode;
    t.n_embd = static_cast<int32_t>(kE);
    t.scale.assign(kNL, scale_val);
    t.dir.resize(static_cast<size_t>(kNL) * kE);
    for (uint32_t il = 0; il < kNL; ++il) {
        double n2 = 0.0;
        for (uint32_t j = 0; j < kE; ++j) {
            const float v = static_cast<float>(unit_of(seed + il * 97ull, j));
            t.dir[static_cast<size_t>(il) * kE + j] = v;
            n2 += static_cast<double>(v) * static_cast<double>(v);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (uint32_t j = 0; j < kE; ++j) {
            t.dir[static_cast<size_t>(il) * kE + j] *= inv;
        }
    }
    return t;
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "vector size mismatch in max_abs_diff");
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite logit");
        m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
    }
    return m;
}

uint32_t greedy_argmax(const std::vector<float> &v) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

void run_live_step_graph_recovery_test(AuditingDevOps &ops) {
    using namespace maya::exec;
    const q4_launch launch{0, q4_queue_compute};
    const StepGraphKey key{64u, 0u, 0u, 1u};
    const q4_dev_info di = ops.info(0);
    if (!di.graphs) {
        std::cout << "  INFO  device '" << di.name << "' does not advertise graphs; verifying eager StepGraph path\n";
        StepGraph sg;
        sg.init(ops, 0, kV, /*enabled=*/true);
        require(!sg.enabled(), "StepGraph must stay disabled when device lacks graphs");
        return;
    }

    float *d_log = static_cast<float *>(ops.alloc(0, kV * sizeof(float), q4_mem::device));
    std::vector<float> h_log(kV, 0.0f);
    h_log[9] = 7.5f;
    ops.copy(launch, d_log, h_log.data(), kV * sizeof(float));
    ops.sync(launch);

    const LiveFault faults[] = {LiveFault::FailBegin, LiveFault::FailEmit, LiveFault::FailEnd, LiveFault::FailInstantiate};
    const StepGraphFailurePhase phases[] = {
        StepGraphFailurePhase::Begin,
        StepGraphFailurePhase::Emit,
        StepGraphFailurePhase::End,
        StepGraphFailurePhase::Instantiate,
    };
    for (size_t fi = 0; fi < 4; ++fi) {
        ops.fault = faults[fi];
        ops.reset_counters();
        StepGraph sg;
        sg.init(ops, 0, kV, /*enabled=*/true);
        int eager_runs = 0;
        auto emit = [&](const int32_t *, const int32_t *, bool with_argmax) {
            if (ops.in_capture && faults[fi] == LiveFault::FailEmit) {
                throw q4::error("injected capture emit error");
            }
            if (!ops.in_capture) ++eager_runs;
            if (with_argmax) sg.emit_argmax(launch, d_log);
        };
        const uint32_t tok = sg.run_argmax(launch, 1u, 0u, key, /*can_capture=*/true, emit);
        require(tok == 9u, "live StepGraph recovery argmax mismatch");
        require(!ops.in_capture, "live StepGraph left stream in capture");
        require(!sg.enabled(), "live StepGraph must disarm after capture failure");
        require(eager_runs == 1, "live StepGraph must execute eagerly exactly once (0 dup tokens)");
        require(sg.first_failure().has_failure && sg.first_failure().phase == phases[fi],
                "live StepGraph failure phase mismatch");
    }
    ops.fault = LiveFault::None;
    ops.release(0, d_log, q4_mem::device);
    std::cout << "  PASS  live_step_graph_recovery (begin/emit/end/instantiate on " << di.backend << ":" << di.name << ")\n";
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    try {
#if defined(Q4_WITH_SYCL) && !defined(Q4_WITH_CUDA) && !defined(Q4_WITH_HIP)
        const maya_backend_ops_v1 *gpu_ops = maya_sycl_ops_v1();
#else
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
#endif
        if (!gpu_ops) {
            std::cout << "SKIP: no GPU backend ops table linked\n";
            return 77;
        }
        const auto devices = q4::probe_backend(gpu_ops);
        if (devices.empty()) {
            std::cout << "SKIP: no live GPU device visible\n";
            return 77;
        }
        const int dev_idx = 0;
        const auto &di = devices[static_cast<size_t>(dev_idx)];
        std::cout << "=== H41a Live GPU Ablation & Graph Recovery on [" << di.backend << ":" << dev_idx
                  << "] " << di.name << " (" << di.arch << ", graphs=" << (di.graphs ? 1 : 0) << ") ===\n";

        q4::gpu_backend_options bopt{};
        bopt.devices    = {dev_idx};
        bopt.repeatable = true;
        auto inner_ops = q4::open_backend(gpu_ops, bopt);
        AuditingDevOps audit(std::move(inner_ops));

        // 1. Live StepGraph capture failure recovery on real GPU.
        run_live_step_graph_recovery_test(audit);

        // 2. Build tiny Hy4-real GGUF fixture in temp dir.
        const auto salt = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const fs::path dir = fs::temp_directory_path() / ("maya_h41a_live_" + salt);
        fs::create_directories(dir);
        struct DirGuard {
            fs::path p;
            ~DirGuard() {
                std::error_code ec;
                fs::remove_all(p, ec);
            }
        } dg{dir};
        const fs::path model_path = dir / "tiny_hy4_real.gguf";
        build_tiny_hy4_gguf(model_path.string());

        const auto reg = maya::loader::builtin_registry({});
        auto source = maya::loader::gguf_source::open(model_path.string());
        auto files = maya::loader::make_model_files(*source);
        maya_file_view view{};
        view.struct_size  = sizeof view;
        view.format       = "gguf";
        view.architecture = source->architecture().c_str();
        auto mod = reg.select(view);
        auto inst = maya::loader::create(mod, nullptr, &files->files);
        auto geom = maya::loader::read_geometry(*source);
        auto binder = std::make_unique<maya::loader::role_binder>(*source, files->files.n_layer);
        require(binder->bind(mod, inst.get(), geom) == 0, "bind failed: " + binder->error());

        const q4::steer_table table1 = make_steer_table(0x1111ull, 1.5f, /*add_mode=*/false);
        const q4::steer_table table2 = make_steer_table(0x2222ull, 2.0f, /*add_mode=*/false);
        const q4::steer_table table_add = make_steer_table(0x3333ull, 0.75f, /*add_mode=*/true);
        const uint32_t prompt[4] = {1u, 5u, 9u, 13u};
        const uint32_t next_tok  = 17u;

        // Reference CPU runs (plain, table1, table2, table_add).
        auto run_cpu_ref = [&](bool ablate, const q4::steer_table *tbl, std::vector<float> &out_t1,
                               uint32_t &out_arg) {
            maya::e2e::cpu_model cpu(mod, inst.get(), *source, *binder, files->files.n_layer, geom);
            if (tbl) cpu.set_steer(*tbl);
            cpu.set_ablate_active(ablate);
            (void) cpu.forward(prompt, 4u);
            out_t1 = cpu.forward(&next_tok, 1u);
            out_arg = greedy_argmax(out_t1);
        };
        std::vector<float> cpu_plain, cpu_t1, cpu_t2, cpu_add;
        uint32_t arg_plain = 0, arg_t1 = 0, arg_t2 = 0, arg_add = 0;
        run_cpu_ref(false, nullptr, cpu_plain, arg_plain);
        run_cpu_ref(true, &table1, cpu_t1, arg_t1);
        run_cpu_ref(true, &table2, cpu_t2, arg_t2);
        run_cpu_ref(true, &table_add, cpu_add, arg_add);
        require(max_abs_diff(cpu_plain, cpu_t1) > 1e-3, "table1 must noticeably alter logits");
        require(max_abs_diff(cpu_t1, cpu_t2) > 1e-3, "table2 must noticeably differ from table1");
        require(max_abs_diff(cpu_plain, cpu_add) > 1e-3, "table_add must noticeably alter logits");

        const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
        {
            maya::e2e::gpu_model gpu(mod, inst.get(), *source, *binder, files->files.n_layer, geom,
                                     audit, /*device_index=*/0, /*repeatable=*/true);
            gpu.set_graph_capture(true);
            gpu.set_steer(table1);
            require(gpu.steer_generation() == 1u, "steer_generation should be 1 after first set_steer");

            // 2a. Warm up slot 2 as PLAIN first (captures a plain StepGraph when di.graphs == true).
            gpu.select_slot(2u);
            gpu.set_ablate_active(false);
            (void) gpu.forward(prompt, 4u);
            const std::vector<float> s2_plain = gpu.forward(&next_tok, 1u);
            require(max_abs_diff(s2_plain, cpu_plain) < 5e-3, "slot 2 plain parity vs CPU");
            if (di.graphs) {
                require(gpu.active_slot_step_graph_enabled(), "slot 2 plain step_graph should be enabled");
            }

            // 2b. Consecutive steered slots hazard test:
            //     Slot 0 steered -> Fresh Slot 1 steered -> Previously-plain Slot 2 (reset) steered!
            //     Notice model-wide ablate_active_ stays TRUE across all three slots!
            gpu.select_slot(0u);
            gpu.set_ablate_active(true);
            (void) gpu.forward(prompt, 4u);

            audit.reset_counters();
            const std::vector<float> s0_t1 = gpu.forward(&next_tok, 1u);
            require(!gpu.active_slot_step_graph_enabled(), "slot 0 steered must disable step_graph");
            require(audit.steer_calls == static_cast<int64_t>(2u * kNL),
                    "expected 2*n_layer GPU steer launches on slot 0, got " + std::to_string(audit.steer_calls));
            require(audit.pageable_copies == 0,
                    "ZERO pageable host copies allowed on non-debug steered T=1 forward, got " +
                        std::to_string(audit.pageable_copies));
            require(max_abs_diff(s0_t1, cpu_t1) < 5e-3, "slot 0 steered logits parity vs CPU");

            // Fresh slot 1 steered immediately after slot 0 steered (ablate_active_ was ALREADY true!).
            gpu.select_slot(1u);
            gpu.set_ablate_active(true);
            (void) gpu.forward(prompt, 4u);
            audit.reset_counters();
            const std::vector<float> s1_t1 = gpu.forward(&next_tok, 1u);
            require(!gpu.active_slot_step_graph_enabled(),
                    "consecutive fresh steered slot 1 must NOT leave step_graph enabled");
            require(audit.steer_calls == static_cast<int64_t>(2u * kNL), "slot 1 GPU steer launch count");
            require(audit.pageable_copies == 0, "slot 1 zero pageable copy check");
            require(max_abs_diff(s1_t1, cpu_t1) < 5e-3, "slot 1 consecutive steered logits parity vs CPU");

            // Previously-plain slot 2 (which had captured a plain graph!) reset and steered consecutively.
            gpu.select_slot(2u);
            gpu.reset();
            gpu.set_ablate_active(true);
            (void) gpu.forward(prompt, 4u);
            audit.reset_counters();
            const uint32_t s2_arg = gpu.forward_argmax(next_tok);
            require(!gpu.active_slot_step_graph_enabled(),
                    "previously-plain slot 2 steered consecutively must disable step_graph");
            require(audit.steer_calls == static_cast<int64_t>(2u * kNL), "slot 2 greedy GPU steer launch count");
            require(audit.pageable_copies == 0, "slot 2 greedy zero pageable copy check");
            require(s2_arg == arg_t1, "slot 2 steered greedy argmax parity vs CPU");

            // 2c. Alternating plain and steered slots + decode_batch direct-bypass regression check.
            gpu.select_slot(0u);
            gpu.reset();
            gpu.set_ablate_active(false);
            (void) gpu.forward(prompt, 4u);

            gpu.select_slot(1u);
            gpu.reset();
            gpu.set_ablate_active(true);
            (void) gpu.forward(prompt, 4u);

            std::vector<maya::exec::BatchDecodeItem> bitems(2);
            bitems[0] = maya::exec::BatchDecodeItem{0u, next_tok, true, /*ablate=*/false, /*want_logits=*/true};
            bitems[1] = maya::exec::BatchDecodeItem{1u, next_tok, true, /*ablate=*/true,  /*want_logits=*/true};
            audit.reset_counters();
            const auto bres = gpu.decode_batch(bitems);
            require(max_abs_diff(bres.logits[0], cpu_plain) < 5e-3, "decode_batch alternating plain slot 0 parity");
            require(max_abs_diff(bres.logits[1], cpu_t1) < 5e-3, "decode_batch alternating steered slot 1 parity");
            require(audit.steer_calls == static_cast<int64_t>(2u * kNL), "decode_batch GPU steer count");
            require(audit.pageable_copies == 0, "decode_batch zero pageable copy check");

            // 2d. verify_batch_mtp direct-bypass regression check (plain slot 0 vs steered slot 1).
            // First measure baseline pageable_copies on 2 plain slots (T=2 forward_all uses host token/logits buffers).
            gpu.select_slot(0u);
            gpu.reset();
            gpu.set_ablate_active(false);
            (void) gpu.forward(prompt, 3u);

            gpu.select_slot(1u);
            gpu.reset();
            gpu.set_ablate_active(false);
            (void) gpu.forward(prompt, 3u);

            std::vector<maya::exec::BatchMtpVerifyItem> vitems(2);
            vitems[0].slot        = 0u;
            vitems[0].tokens      = {prompt[3], next_tok};
            vitems[0].active      = true;
            vitems[0].ablate      = false;
            vitems[0].want_logits = true;
            vitems[1].slot        = 1u;
            vitems[1].tokens      = {prompt[3], next_tok};
            vitems[1].active      = true;
            vitems[1].ablate      = false;
            vitems[1].want_logits = true;
            audit.reset_counters();
            (void) gpu.verify_batch_mtp(vitems, /*auto_rewind=*/false);
            const int64_t baseline_mtp_pageable = audit.pageable_copies;

            // Now run verify_batch_mtp with plain slot 0 and steered slot 1: ZERO extra pageable copies!
            gpu.select_slot(0u);
            gpu.reset();
            gpu.set_ablate_active(false);
            (void) gpu.forward(prompt, 3u);

            gpu.select_slot(1u);
            gpu.reset();
            gpu.set_ablate_active(true);
            (void) gpu.forward(prompt, 3u);

            vitems[1].ablate = true;
            audit.reset_counters();
            const auto vres = gpu.verify_batch_mtp(vitems, /*auto_rewind=*/false);
            require(vres.slots.size() == 2, "verify_batch_mtp slot count");
            const std::vector<float> v0_last(vres.slots[0].logits.begin() + kV, vres.slots[0].logits.end());
            const std::vector<float> v1_last(vres.slots[1].logits.begin() + kV, vres.slots[1].logits.end());
            require(max_abs_diff(v0_last, cpu_plain) < 5e-3, "verify_batch_mtp plain slot 0 parity");
            require(max_abs_diff(v1_last, cpu_t1) < 5e-3, "verify_batch_mtp steered slot 1 parity");
            require(audit.steer_calls == static_cast<int64_t>(2u * kNL), "verify_batch_mtp GPU steer count");
            require(audit.pageable_copies == baseline_mtp_pageable,
                    "verify_batch_mtp steered slot must add ZERO pageable copies (got " +
                        std::to_string(audit.pageable_copies) + " vs baseline " +
                        std::to_string(baseline_mtp_pageable) + ")");

            // 2e. Table swap (table1 -> table2 -> table_add): bumps steer_generation & updates device buffer.
            gpu.set_steer(table2);
            require(gpu.steer_generation() == 2u, "steer_generation must increment on table swap");
            gpu.select_slot(0u);
            gpu.reset();
            gpu.set_ablate_active(true);
            (void) gpu.forward(prompt, 4u);
            audit.reset_counters();
            const std::vector<float> s0_t2 = gpu.forward(&next_tok, 1u);
            require(audit.pageable_copies == 0, "table2 zero pageable copy check");
            require(max_abs_diff(s0_t2, cpu_t2) < 5e-3, "table2 logits parity vs CPU");
            require(max_abs_diff(s0_t2, s0_t1) > 1e-3, "table2 must produce different logits than table1");

            // Additive control vector mode (GPU-resident elem path, zero pageable copy).
            gpu.set_steer(table_add);
            require(gpu.steer_generation() == 3u, "steer_generation must increment on additive table swap");
            gpu.select_slot(0u);
            gpu.reset();
            gpu.set_ablate_active(true);
            (void) gpu.forward(prompt, 4u);
            audit.reset_counters();
            const std::vector<float> s0_add = gpu.forward(&next_tok, 1u);
            require(audit.pageable_copies == 0, "additive table zero pageable copy check");
            require(max_abs_diff(s0_add, cpu_add) < 5e-3, "additive table logits parity vs CPU");

            // 2f. Explicit debug capture path (MAYA_ABLATE_CAPTURE): keeps host copy only when enabled,
            //     captures 2*n_layer records, and does NOT alter logits.
            const fs::path cap_path = dir / "ablate_cap_live.bin";
            set_env_var("MAYA_ABLATE_CAPTURE", cap_path.string().c_str());
            gpu.select_slot(0u);
            gpu.reset();
            gpu.set_ablate_active(true);
            (void) gpu.forward(prompt, 4u);
            audit.reset_counters();
            const std::vector<float> s0_cap = gpu.forward(&next_tok, 1u);
            set_env_var("MAYA_ABLATE_CAPTURE", nullptr);
            (void) q4::ablate_capture_on();
            require(audit.pageable_copies >= static_cast<int64_t>(2u * kNL),
                    "debug capture must copy last row to host");
            require(max_abs_diff(s0_cap, cpu_plain) < 5e-3, "MAYA_ABLATE_CAPTURE must not alter logits");
            const uint64_t rec_b = 8u + static_cast<uint64_t>(kE) * 4u;
            require(fs::exists(cap_path) && fs::file_size(cap_path) >= 2u * kNL * rec_b,
                    "debug capture file missing expected records");
        }
        require(maya::e2e::gpu_model::global_live_allocs() == live_before, "gpu_model leaked device allocations");

        std::cout << "  PASS  gpu_ablate_and_per_slot_steering (0 pageable copies, consecutive/alternating/swap/MTP parity, 0 leaks)\n";
        std::cout << "ALL H41A LIVE GPU TESTS PASSED\n";
        return 0;
    } catch (const std::exception &ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
