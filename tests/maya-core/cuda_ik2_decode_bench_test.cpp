// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_ik2_decode_bench_test.cpp - Parity + microbenchmark suite for Inkling 2 Mini (ik2)
// decode kernels (Phase A.5):
//   1. q4_ik2_attn_projs: 6-proj fused Q/K/V/Gate/Rel (Q8_0) + Sink (BF16) and O-proj + shortconv
//   2. q4_ik2_moe_up (fast_moe=1 vs 0): NVFP4 and Q8_0 (E=2304, NFF=1152, NEU=8, T=1)
//   3. q4_ik2_moe_down (fast_moe=1 vs 0, fused taps=4 shortconv + add): NVFP4 and Q8_0
//   4. q4_ik2_moe_up_grouped + q4_ik2_moe_down_grouped + q4_ik2_moe_reduce_conv (T=4)
//   5. q4_ik2_attn_res (ns=6, nq=3 fused norm_ws; and ns=12 edge case)
//   6. q4_ik2_shortconv_add (T=1 and T=4, taps=4)

#include "gpu/q4a_ik2.h"
#include "gpu/q4a_mm.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_quant.h"
#include "src/exec/expert_pool.h"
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
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace maya::e2e {
// Direct declarations of real production DSpark confidence-control helpers and live gpu_model
// harness hooks in gpu_model.cpp (P1.7 / P1.8 / R2.1).
struct DSparkConfidenceConfig {
    float p_min_thr      = 0.65f;
    float cum_min_thr    = 0.40f;
    bool  mid_sync_prune = false;
};
DSparkConfidenceConfig dspark_parse_confidence_env() noexcept;
uint32_t dspark_prune_draft_count(const float *h_conf, uint32_t nd, const DSparkConfidenceConfig &cfg) noexcept;
void dspark_update_auto_drafts(uint32_t accepted, const float *h_conf, uint32_t n_eff, uint32_t lo, uint32_t hi,
                               const DSparkConfidenceConfig &cfg, uint32_t &auto_drafts,
                               uint32_t &consecutive_misses, uint32_t &plain_left) noexcept;

struct Ik2LiveHarness;
struct Ik2LiveStats {
    uint64_t live_device_allocs           = 0;
    uint64_t device_bytes_allocated       = 0;
    uint64_t dspark_weight_bytes_gpu      = 0;
    uint64_t dspark_graph_replays         = 0;
    uint64_t dspark_propose_graph_replays = 0;
    uint64_t dspark_verify_graph_replays  = 0;
    uint64_t ik2_moe_grp_bytes            = 0;
    uint64_t ik2_moe_down_tmp_bytes       = 0;
    uint64_t ik2_conv_rec_bytes           = 0;
    bool     expert_pool_finalized        = false;
};
struct Ik2LiveStepResult {
    uint32_t proposed      = 0;
    uint32_t accepted      = 0;
    uint32_t emitted_count = 0;
    uint32_t emitted[32]   = {};
};
Ik2LiveHarness *ik2_live_open(const std::string &model_path, q4_dev_ops &dev_ops, int dev_idx, bool repeatable,
                              const maya::loader::Registry *reg_override = nullptr);
void ik2_live_close(Ik2LiveHarness *h) noexcept;
void ik2_live_reset(Ik2LiveHarness *h);
void ik2_live_set_graph(Ik2LiveHarness *h, bool enable);
std::vector<float> ik2_live_forward(Ik2LiveHarness *h, const uint32_t *tokens, uint32_t count);
void ik2_live_prepare_stage(Ik2LiveHarness *h, const uint32_t *tokens, uint32_t count);
uint32_t ik2_live_forward_argmax(Ik2LiveHarness *h, uint32_t token);
void ik2_live_attach_dspark(Ik2LiveHarness *h, const std::string &dspark_path);
bool ik2_live_has_dspark(const Ik2LiveHarness *h);
uint32_t ik2_live_dspark_block_size(const Ik2LiveHarness *h);
Ik2LiveStepResult ik2_live_dspark_step(Ik2LiveHarness *h, uint32_t anchor, uint32_t max_drafts);
Ik2LiveStepResult ik2_live_dspark_auto(Ik2LiveHarness *h, uint32_t anchor, uint32_t remaining);
void ik2_live_dspark_rollback(Ik2LiveHarness *h, uint32_t prev_emitted, uint32_t keep_emitted);
uint32_t ik2_live_position(const Ik2LiveHarness *h);
void ik2_live_save_state(const Ik2LiveHarness *h, std::vector<uint8_t> &out);
Ik2LiveStats ik2_live_stats(const Ik2LiveHarness *h);
}  // namespace maya::e2e

namespace {

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);

const maya::loader::Registry &ik2_bench_fixture_registry() {
    static const maya::loader::Registry reg = []() {
        maya::loader::Registry r;
        r.builtin(
            R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
            q4_test_fixture_ik2_entry);
        return r;
    }();
    return reg;
}

maya::e2e::Ik2LiveHarness *open_ik2_fixture(const std::string &model_path, q4_dev_ops &dev_ops, int dev_idx,
                                            bool repeatable) {
    return maya::e2e::ik2_live_open(model_path, dev_ops, dev_idx, repeatable, &ik2_bench_fixture_registry());
}

// Forwarding proxy over q4_dev_ops used for P0.3 (prepare_disk_experts tensor-2 copy failure/retry)
// and P1.7 (targeted 4th conv-rec alloc failure & final-wait failure in live attach_dspark).
class FaultInjectIk2Ops final : public q4_dev_ops {
public:
    explicit FaultInjectIk2Ops(q4_dev_ops &inner) : inner_(inner) {}
    size_t fail_alloc_match_bytes = 0;
    int    fail_alloc_on_hit      = 0;  // 1-indexed hit count for matching byte size
    int    alloc_match_hits       = 0;
    int    fail_sync_on_call      = 0;  // 1-indexed sync() call to throw on
    int    sync_calls             = 0;
    int    fail_copy_on_call      = 0;  // 1-indexed copy() call to throw on
    int    copy_calls             = 0;

    void reset_faults() {
        fail_alloc_match_bytes = 0;
        fail_alloc_on_hit      = 0;
        alloc_match_hits       = 0;
        fail_sync_on_call      = 0;
        sync_calls             = 0;
        fail_copy_on_call      = 0;
        copy_calls             = 0;
    }

    const maya_backend_ops_v1 *table() const override { return inner_.table(); }
    void reserve_fast(int d, uint64_t n) override { inner_.reserve_fast(d, n); }
    void reserve_fitq(int d, uint64_t n) override { inner_.reserve_fitq(d, n); }
    void reserve_tc(int d, const q4_tc_budget &b) override { inner_.reserve_tc(d, b); }
    void mm_multi(const q4_launch &l, const q4a_mm *a, int n) override { inner_.mm_multi(l, a, n); }
    void kv_step_ext(const q4_launch &l, const maya_kv_step_desc &a) override { inner_.kv_step_ext(l, a); }
    void ik2_ext(const q4_launch &l, const q4a_ik2 &a) override { inner_.ik2_ext(l, a); }
    bool argmax_rows(const q4_launch &l, const float *logits, int32_t n_rows, int32_t n_vocab,
                     void *scratch, int32_t *out_idx) override {
        return inner_.argmax_rows(l, logits, n_rows, n_vocab, scratch, out_idx);
    }

    int         n_devices() const override { return inner_.n_devices(); }
    q4_dev_info info(int dev) const override { return inner_.info(dev); }
    void       *alloc(int dev, size_t bytes, q4_mem kind) override {
        if (fail_alloc_on_hit > 0 && kind == q4_mem::device &&
            (fail_alloc_match_bytes == 0 || bytes == fail_alloc_match_bytes)) {
            ++alloc_match_hits;
            if (alloc_match_hits == fail_alloc_on_hit) {
                throw std::runtime_error("FaultInjectIk2Ops: injected targeted device alloc failure");
            }
        }
        return inner_.alloc(dev, bytes, kind);
    }
    void        release(int dev, void *p, q4_mem kind) override { inner_.release(dev, p, kind); }
    void       *mapped_host_base(void *m) const override { return inner_.mapped_host_base(m); }
    void       *device_ptr(void *m) const override { return inner_.device_ptr(m); }
    void        copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        ++copy_calls;
        if (fail_copy_on_call > 0 && copy_calls == fail_copy_on_call) {
            throw std::runtime_error("FaultInjectIk2Ops: injected copy failure");
        }
        inner_.copy(l, dst, src, n);
    }
    void        copy_peer(int dd, void *dst, int sd, const void *src, size_t n) override { inner_.copy_peer(dd, dst, sd, src, n); }
    void        fill(const q4_launch &l, void *dst, int byte, size_t n) override { inner_.fill(l, dst, byte, n); }
    int         event_record(const q4_launch &l) override { return inner_.event_record(l); }
    void        event_wait(const q4_launch &l, int ev) override { inner_.event_wait(l, ev); }
    bool        event_done(int ev) override { return inner_.event_done(ev); }
    void        event_free(int ev) override { inner_.event_free(ev); }
    void        sync(const q4_launch &l) override {
        ++sync_calls;
        if (fail_sync_on_call > 0 && sync_calls == fail_sync_on_call) {
            throw std::runtime_error("FaultInjectIk2Ops: injected final sync failure");
        }
        inner_.sync(l);
    }
    void graph_begin(const q4_launch &l) override { inner_.graph_begin(l); }
    int  graph_end(const q4_launch &l) override { return inner_.graph_end(l); }
    void graph_launch(const q4_launch &l, int g) override { inner_.graph_launch(l, g); }
    void graph_free(int g) override { inner_.graph_free(g); }
    void mm(const q4_launch &l, const q4a_mm &a) override { inner_.mm(l, a); }
    void quant_q8(const q4_launch &l, const q4a_mm &a) override { inner_.quant_q8(l, a); }
    void norm(const q4_launch &l, const q4a_norm &a) override { inner_.norm(l, a); }
    void rope(const q4_launch &l, const q4a_rope &a) override { inner_.rope(l, a); }
    void elem(const q4_launch &l, const q4a_elem &a) override { inner_.elem(l, a); }
    void steer(const q4_launch &l, const q4a_steer &a) override { inner_.steer(l, a); }
    void hc_up_mix(const q4_launch &l, const q4a_hc &a) override { inner_.hc_up_mix(l, a); }
    void hc_combine(const q4_launch &l, const q4a_hc &a) override { inner_.hc_combine(l, a); }
    void router(const q4_launch &l, const q4a_router &a) override { inner_.router(l, a); }
    void moe_count(const q4_launch &l, const q4a_moe &a) override { inner_.moe_count(l, a); }
    void moe_scan(const q4_launch &l, const q4a_moe &a) override { inner_.moe_scan(l, a); }
    void moe_fill(const q4_launch &l, const q4a_moe &a) override { inner_.moe_fill(l, a); }
    void moe_up(const q4_launch &l, const q4a_moe &a) override { inner_.moe_up(l, a); }
    void moe_down(const q4_launch &l, const q4a_moe &a) override { inner_.moe_down(l, a); }
    void attn_prep(const q4_launch &l, const q4a_attn_prep &a) override { inner_.attn_prep(l, a); }
    void qsa_pool(const q4_launch &l, const q4a_qsa &a) override { inner_.qsa_pool(l, a); }
    void qsa_score(const q4_launch &l, const q4a_qsa &a) override { inner_.qsa_score(l, a); }
    void qsa_topk(const q4_launch &l, const q4a_qsa &a) override { inner_.qsa_topk(l, a); }
    void attn(const q4_launch &l, const q4a_attn &a) override { inner_.attn(l, a); }
    void attn_merge(const q4_launch &l, const q4a_attn &a) override { inner_.attn_merge(l, a); }
    void gdn_conv(const q4_launch &l, const q4a_gdn &a) override { inner_.gdn_conv(l, a); }
    void gdn_prep(const q4_launch &l, const q4a_gdn &a) override { inner_.gdn_prep(l, a); }
    void gdn_scan(const q4_launch &l, const q4a_gdn &a) override { inner_.gdn_scan(l, a); }
    void gdn_wy(const q4_launch &l, const q4a_gdn &a) override { inner_.gdn_wy(l, a); }
    void gdn_out(const q4_launch &l, const q4a_gdn &a) override { inner_.gdn_out(l, a); }
    void ple_gate(const q4_launch &l, const q4a_ple &a) override { inner_.ple_gate(l, a); }
    void ple_conv(const q4_launch &l, const q4a_ple &a) override { inner_.ple_conv(l, a); }
    void embed(const q4_launch &l, const q4a_head &a) override { inner_.embed(l, a); }
    void mtp_in(const q4_launch &l, const q4a_head &a) override { inner_.mtp_in(l, a); }
    void draft_pick(const q4_launch &l, const q4a_head &a) override { inner_.draft_pick(l, a); }
    void decode_rows(const q4_launch &l, const q4a_mm &a) override { inner_.decode_rows(l, a); }
    void selftest(const q4_launch &l, const q4a_selftest &a) override { inner_.selftest(l, a); }

private:
    q4_dev_ops &inner_;
};

static uint32_t g_rng = 0x9e3779b9u;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float)(g_rng & 0xffffu) / 32768.0f - 1.0f) * 0.25f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static void fill_q8_0(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = (size_t)cols / 32u;
    const size_t rb = nb * 34u;
    buf.resize((size_t)rows * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + (size_t)r * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 34u;
            uint16_t d = f32_to_f16(0.01f + 0.005f * (float)((r + (int)bi) & 7));
            std::memcpy(b, &d, 2);
            for (int k = 0; k < 32; ++k) {
                g_rng = g_rng * 1664525u + 1013904223u;
                int8_t q = (int8_t)((int)(g_rng >> 24) / 4 - 32);
                b[2 + k] = (uint8_t)q;
            }
        }
    }
}

static void fill_bf16(std::vector<uint8_t> &buf, int rows, int cols) {
    buf.resize((size_t)rows * (size_t)cols * 2u);
    uint16_t *p = reinterpret_cast<uint16_t *>(buf.data());
    for (size_t i = 0; i < (size_t)rows * (size_t)cols; ++i) {
        p[i] = f32_to_bf16(frand());
    }
}

static void fill_nvfp4(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = (size_t)cols / 64u;
    const size_t rb = nb * 36u;
    buf.resize((size_t)rows * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + (size_t)r * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 36u;
            for (int s = 0; s < 4; ++s) {
                b[s] = (uint8_t)(0x24u + (((r + (int)bi + s) * 7) & 0x1fu));
            }
            for (int k = 0; k < 32; ++k) {
                g_rng = g_rng * 1664525u + 1013904223u;
                b[4 + k] = (uint8_t)(g_rng >> 24);
            }
        }
    }
}

static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b, double &max_rel_out) {
    if (a.size() != b.size() || a.empty()) {
        max_rel_out = std::numeric_limits<double>::infinity();
        return std::numeric_limits<double>::infinity();
    }
    double ma = 0.0, mr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            max_rel_out = std::numeric_limits<double>::infinity();
            return std::numeric_limits<double>::infinity();
        }
        double d = std::fabs((double)a[i] - (double)b[i]);
        ma = std::max(ma, d);
        mr = std::max(mr, d / (std::fabs((double)b[i]) + 1e-4));
    }
    max_rel_out = mr;
    return ma;
}

template <class Fn>
static double bench_us(q4_dev_ops &ops, const q4_launch &l, int warmup, int iters, Fn &&fn) {
    for (int i = 0; i < warmup; ++i) fn();
    ops.sync(l);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    ops.sync(l);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)iters;
}

struct DevMem {
    q4_dev_ops *ops = nullptr;
    q4_launch l{};
    void *ptr = nullptr;
    size_t bytes = 0;
    DevMem() = default;
    DevMem(q4_dev_ops &o, const q4_launch &launch, size_t n) : ops(&o), l(launch), bytes(n) {
        if (n > 0) ptr = ops->alloc(l.dev, n, q4_mem::device);
    }
    ~DevMem() {
        if (ptr && ops) ops->release(l.dev, ptr, q4_mem::device);
    }
    DevMem(const DevMem &) = delete;
    DevMem &operator=(const DevMem &) = delete;
    void upload(const void *src, size_t n) { ops->copy(l, ptr, src, n); }
    void download(void *dst, size_t n) { ops->copy(l, dst, ptr, n); }
};

static int g_fail = 0;

static void check_parity(const char *name, const std::vector<float> &got, const std::vector<float> &ref,
                         double tol_abs, double tol_rel, double us, double gb = 0.0) {
    double mr = std::numeric_limits<double>::infinity();
    double ma = max_abs_diff(got, ref, mr);
    const bool finite = std::isfinite(ma) && std::isfinite(mr);
    const bool ok = finite && (ma <= tol_abs || mr <= tol_rel);
    if (!ok) ++g_fail;
    if (gb > 0.0) {
        double gbs = gb / (us * 1e-6);
        std::printf("  %-36s  %7.2f us  %6.1f GB/s  max_abs=%.2e max_rel=%.2e  [%s]\n",
                    name, us, gbs, ma, mr, ok ? "PASS" : (finite ? "FAIL" : "FAIL:NaN/Inf"));
    } else {
        std::printf("  %-36s  %7.2f us               max_abs=%.2e max_rel=%.2e  [%s]\n",
                    name, us, ma, mr, ok ? "PASS" : (finite ? "FAIL" : "FAIL:NaN/Inf"));
    }
}

static void check_cond(const char *name, bool ok) {
    if (!ok) ++g_fail;
    std::printf("  %-36s                                                [%s]\n", name, ok ? "PASS" : "FAIL");
}

static bool verify_moe_group_meta(const std::vector<int32_t> &meta, const std::vector<int32_t> &hsel,
                                  int n_slots, int n_expert) {
    if (meta.empty() || (int)hsel.size() != n_slots || n_slots <= 0) return false;
    const int g_max = (n_slots <= 64) ? 64 : n_slots;
    if ((int)meta.size() < 1 + 6 * g_max) return false;
    const int n_grp = meta[0];
    if (n_grp <= 0 || n_grp > g_max) return false;
    std::vector<int> seen((size_t)n_slots, 0);
    int total_seen = 0;
    for (int u = 0; u < n_grp; ++u) {
        const int ex = meta[1 + u];
        const int cnt = meta[1 + g_max + u];
        if (ex < 0 || ex >= n_expert || cnt < 1 || cnt > 4) return false;
        int prev_sl = -1;
        for (int j = 0; j < cnt; ++j) {
            const int sl = meta[1 + 2 * g_max + u * 4 + j];
            if (sl < 0 || sl >= n_slots || sl <= prev_sl) return false;
            if (hsel[(size_t)sl] != ex) return false;
            if (seen[(size_t)sl] != 0) return false;
            seen[(size_t)sl] = 1;
            prev_sl = sl;
            ++total_seen;
        }
    }
    return total_seen == n_slots;
}

// Synthetic tiny GGUF builders for live gpu_model P1.7 / P1.8 / R2.1 gates.
struct BenchTensorDef {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> raw;
};

struct BenchKvWriter {
    std::vector<uint8_t> buf;
    uint64_t count = 0;
    void put_u32(uint32_t v) { size_t n = buf.size(); buf.resize(n + 4); std::memcpy(buf.data() + n, &v, 4); }
    void put_u64(uint64_t v) { size_t n = buf.size(); buf.resize(n + 8); std::memcpy(buf.data() + n, &v, 8); }
    void put_f32(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); put_u32(u); }
    void put_str(const std::string &s) { put_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void u32_array(const std::string &k, const std::vector<uint32_t> &v) {
        put_str(k); put_u32(9); put_u32(4); put_u64(v.size());
        for (uint32_t x : v) put_u32(x);
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &v) {
        put_str(k); put_u32(9); put_u32(7); put_u64(v.size());
        for (uint8_t x : v) buf.push_back(x ? 1 : 0);
        ++count;
    }
};

static uint64_t bench_fnv1a(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

static double bench_unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x1234567ull);
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

static BenchTensorDef make_bench_tensor(const std::string &name, const std::vector<uint64_t> &dims, uint32_t type,
                                        int bias_row = -1, float bias_val = 0.0f) {
    BenchTensorDef td;
    td.name = name; td.dims = dims; td.type = type;
    uint64_t total = 1;
    for (uint64_t d : dims) total *= d;
    const uint64_t seed = bench_fnv1a(name);
    const bool is_norm = name.find("norm") != std::string::npos || name.find(".scale") != std::string::npos;
    std::vector<float> vals(static_cast<size_t>(total));
    const int64_t ne0 = static_cast<int64_t>(dims[0]);
    const uint64_t rows = total / static_cast<uint64_t>(ne0);
    for (uint64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < ne0; ++c) {
            const size_t i = static_cast<size_t>(r) * static_cast<size_t>(ne0) + static_cast<size_t>(c);
            if (bias_row >= 0 && static_cast<int>(r) == bias_row) {
                vals[i] = bias_val;
            } else {
                vals[i] = is_norm ? static_cast<float>(0.9 + 0.1 * bench_unit_of(seed, i))
                                  : static_cast<float>(0.08 * bench_unit_of(seed, i));
            }
        }
    }
    const size_t rb = static_cast<size_t>(q4::row_bytes(type, ne0));
    td.raw.resize(static_cast<size_t>(rows) * rb, 0);
    if (type == q4::T_F32) {
        std::memcpy(td.raw.data(), vals.data(), td.raw.size());
    } else if (type == q4::T_BF16) {
        for (size_t i = 0; i < vals.size(); ++i) {
            const uint16_t b = f32_to_bf16(vals[i]);
            std::memcpy(td.raw.data() + i * 2, &b, 2);
        }
    } else if (type == q4::T_Q8_0) {
        for (uint64_t r = 0; r < rows; ++r) {
            q4::quantize_row(type, vals.data() + static_cast<size_t>(r) * static_cast<size_t>(ne0),
                             td.raw.data() + static_cast<size_t>(r) * rb, ne0);
        }
    } else if (type == q4::T_Q4_K) {
        const uint16_t d16 = f32_to_f16(0.01f), dm16 = f32_to_f16(0.005f);
        for (size_t b = 0; b + 144u <= td.raw.size(); b += 144u) {
            uint8_t *p = td.raw.data() + b;
            std::memcpy(p, &d16, 2);
            std::memcpy(p + 2, &dm16, 2);
            for (int i = 4; i < 16; ++i) p[i] = static_cast<uint8_t>(0x21u + ((b + i) & 0x1fu));
            for (int i = 16; i < 144; ++i) p[i] = static_cast<uint8_t>((bench_fnv1a(name) + b + i * 13u) & 0xffu);
        }
    } else if (type == q4::T_NVFP4) {
        // Per q4k_decode.h:363-372, each 36-byte NVFP4 block stores 4 UE4M3 scales at bytes 0..3
        // followed by 4x8 nibble bytes at bytes 4..35.
        for (size_t b = 0; b + 36u <= td.raw.size(); b += 36u) {
            td.raw[b + 0] = 0x38u;
            td.raw[b + 1] = 0x38u;
            td.raw[b + 2] = 0x38u;
            td.raw[b + 3] = 0x38u;
            const uint64_t h = bench_fnv1a(name + std::to_string(b / 36u));
            for (size_t j = 4u; j < 36u; ++j) {
                td.raw[b + j] = static_cast<uint8_t>((h + j * 31u) & 0xFFu);
            }
        }
    }
    return td;
}

static std::vector<uint8_t> build_bench_gguf(const BenchKvWriter &kv, const std::vector<BenchTensorDef> &ts) {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { size_t n = out.size(); out.resize(n + 4); std::memcpy(out.data() + n, &v, 4); };
    auto push_u64 = [&](uint64_t v) { size_t n = out.size(); out.resize(n + 8); std::memcpy(out.data() + n, &v, 8); };
    auto push_str = [&](const std::string &s) { push_u64(s.size()); out.insert(out.end(), s.begin(), s.end()); };
    const uint32_t align = 32;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3); push_u64(ts.size()); push_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());
    uint64_t offset = 0;
    for (const auto &t : ts) {
        push_str(t.name); push_u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) push_u64(d);
        push_u32(t.type); push_u64(offset);
        offset = ((offset + t.raw.size() + align - 1) / align) * align;
    }
    while (out.size() % align != 0) out.push_back(0);
    for (const auto &t : ts) {
        out.insert(out.end(), t.raw.begin(), t.raw.end());
        while (out.size() % align != 0) out.push_back(0);
    }
    return out;
}

static void write_bench_file(const std::filesystem::path &p, const std::vector<uint8_t> &b) {
    std::ofstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("failed to write " + p.string());
    f.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
}

struct Ik2LiveGuard {
    maya::e2e::Ik2LiveHarness *h = nullptr;
    explicit Ik2LiveGuard(maya::e2e::Ik2LiveHarness *p) : h(p) {}
    ~Ik2LiveGuard() { if (h) maya::e2e::ik2_live_close(h); }
    Ik2LiveGuard(const Ik2LiveGuard &) = delete;
    Ik2LiveGuard &operator=(const Ik2LiveGuard &) = delete;
};

static std::string build_synth_ik2_gguf(const std::filesystem::path &out_path, uint32_t exp_type,
                                        uint32_t E, uint32_t FF, int accept_target = -1,
                                        uint32_t NEU = 2u, uint32_t ctx_len = 1024u) {
    const uint32_t n_logical = 4, n_phys = 4;
    const uint32_t H = 4, KVH = 2, HD = 32, Q = H * HD, KV = KVH * HD, NE = 8, V = 64;
    const uint32_t win = 6, rel_len = 4, rel_ext = 6, taps = 4;

    BenchKvWriter kv;
    kv.str("general.architecture", "inkling2");
    kv.u32("inkling2.block_count", n_logical);
    kv.u32("inkling2.context_length", ctx_len);
    kv.u32("inkling2.embedding_length", E);
    kv.u32_array("inkling2.attention.head_count", std::vector<uint32_t>(n_logical, H));
    kv.u32_array("inkling2.attention.head_count_kv", std::vector<uint32_t>(n_logical, KVH));
    kv.u32("inkling2.attention.key_length", HD);
    kv.u32("inkling2.attention.value_length", HD);
    kv.u32("inkling2.attention.sliding_window", win);
    kv.bool_array("inkling2.attention.sliding_window_pattern", {1, 1, 1, 0});
    kv.f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.f32("inkling2.attention.qk_clip", 22.6274166f);
    kv.f32("inkling2.attention.relative_clip", 8.0f);
    kv.u32("inkling2.attention.relative_extent", rel_ext);
    kv.u32("inkling2.attention.relative_length", rel_len);
    kv.u32("inkling2.attn_res.block_size", 4);
    kv.u32("inkling2.shortconv.l_cache", taps);
    kv.u32("inkling2.expert_count", NE);
    kv.u32("inkling2.expert_used_count", NEU);
    kv.u32("inkling2.feed_forward_length", FF);
    kv.u32("inkling2.expert_feed_forward_length", FF);
    kv.f32("inkling2.expert_weights_scale", 8.0f);
    kv.f32("inkling2.activation.situ_beta", 4.0f);
    kv.f32("inkling2.activation.situ_linear_beta", 25.0f);
    kv.f32("inkling2.final_logit_softcapping", 30.0f);
    kv.u32("inkling2.num_loops", 1);
    kv.u32("inkling2.vocab_size", V);
    kv.str("inkling2.kv_format", "fp8");

    std::vector<BenchTensorDef> ts;
    if (accept_target >= 0) {
        // Orthogonal channel encoding: token t activates channel (16 + t) in token_embd,
        // while DSpark folded Markov head reads channels 0..15 in output.weight.
        // This hits EXACT natural acceptance counts accept_target in {0, 1, 2, 3, 4} inside
        // forward_dspark_auto() while keeping all attention/MoE/shortconv layers active!
        BenchTensorDef emb = make_bench_tensor("token_embd.weight", {E, V}, q4::T_F32);
        std::vector<float> fe((size_t)V * (size_t)E, 0.0f);
        for (uint32_t v = 0; v < V; ++v) {
            if (v < 16u && 16u + v < E) fe[(size_t)v * E + (16u + v)] = 4.0f;
            else fe[(size_t)v * E + 32u + (v % 16u)] = 4.0f;
        }
        std::memcpy(emb.raw.data(), fe.data(), fe.size() * sizeof(float));
        ts.push_back(std::move(emb));

        BenchTensorDef tn = make_bench_tensor("token_embd_norm.weight", {E}, q4::T_F32);
        BenchTensorDef on = make_bench_tensor("output_norm.weight", {E}, q4::T_F32);
        std::vector<float> ones(E, 1.0f);
        std::memcpy(tn.raw.data(), ones.data(), E * sizeof(float));
        std::memcpy(on.raw.data(), ones.data(), E * sizeof(float));
        ts.push_back(std::move(tn));
        ts.push_back(std::move(on));

        BenchTensorDef ow = make_bench_tensor("output.weight", {E, V}, q4::T_F32);
        std::vector<float> fw((size_t)V * (size_t)E, 0.0f);
        // Channels 0..15: DSpark folded Markov head maps latent r -> token (r + 1) for r = 0..4.
        for (uint32_t v = 1u; v <= 5u && v < E; ++v) fw[(size_t)v * E + v] = 5.0f;
        // Channels 16..31: target maps anchor=0 -> 1 -> 2 -> 3 -> 4 -> 5 up to accept_target,
        // then diverges to token 9 (causing exact rejection at position accept_target!).
        const uint32_t seq_toks[5] = {0u, 1u, 2u, 3u, 4u};
        for (int s = 0; s < 5; ++s) {
            const uint32_t src = seq_toks[s];
            const uint32_t dst = (s < accept_target) ? (src + 1u) : ((s == 4 && accept_target == 4) ? 5u : 9u);
            fw[(size_t)dst * E + (16u + src)] = 10.0f;
        }
        // Subsequent steps after token 5 or 9 transition deterministically too.
        fw[(size_t)0u * E + (16u + 5u)] = 10.0f;
        fw[(size_t)0u * E + (16u + 9u)] = 10.0f;
        // Prompt last token (19 -> channel 35) transitions to anchor token 0!
        fw[(size_t)0u * E + 35u] = 10.0f;
        std::memcpy(ow.raw.data(), fw.data(), fw.size() * sizeof(float));
        ts.push_back(std::move(ow));
    } else {
        ts.push_back(make_bench_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
        ts.push_back(make_bench_tensor("token_embd_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_bench_tensor("output_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_bench_tensor("output.weight", {E, V}, q4::T_Q8_0));
    }
    ts.push_back(make_bench_tensor("output_res_query.weight", {E}, q4::T_F32));
    for (uint32_t b = 0; b < n_phys; ++b) {
        const std::string bp = "blk." + std::to_string(b) + ".";
        const bool is_full = (b == 3);
        if (!is_full) {
            ts.push_back(make_bench_tensor(bp + "attn_norm.weight", {E}, q4::T_F32));
            if (b > 0) ts.push_back(make_bench_tensor(bp + "attn_res_query.weight", {E}, q4::T_F32));
        } else {
            ts.push_back(make_bench_tensor(bp + "attn_q_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_bench_tensor(bp + "attn_k_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_bench_tensor(bp + "attn_v_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_bench_tensor(bp + "attn_k_conv_proj.weight", {E, KVH * taps}, q4::T_BF16));
            ts.push_back(make_bench_tensor(bp + "attn_v_conv_proj.weight", {E, KVH * taps}, q4::T_BF16));
            ts.push_back(make_bench_tensor(bp + "attn_res_query.weight", {E, 3}, q4::T_F32));
        }
        ts.push_back(make_bench_tensor(bp + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_bench_tensor(bp + "attn_q.weight", {E, Q}, q4::T_Q8_0));
        ts.push_back(make_bench_tensor(bp + "attn_k.weight", {E, KV}, q4::T_Q8_0));
        ts.push_back(make_bench_tensor(bp + "attn_v.weight", {E, KV}, q4::T_Q8_0));
        ts.push_back(make_bench_tensor(bp + "attn_output.weight", {Q, E}, q4::T_Q8_0));
        ts.push_back(make_bench_tensor(bp + "attn_gate.weight", {E, Q}, q4::T_Q8_0));
        ts.push_back(make_bench_tensor(bp + "attn_k_conv.weight", {taps, KV}, q4::T_F32));
        ts.push_back(make_bench_tensor(bp + "attn_v_conv.weight", {taps, KV}, q4::T_F32));
        // Scale residual layer outputs gently when accept_target >= 0 so shortconv history stays
        // non-zero while the orthogonal token_embd channel clearly determines greedy argmax.
        if (accept_target >= 0) {
            auto scale_f32_tensor = [](BenchTensorDef &t, float sc) {
                if (t.type != q4::T_F32) return;
                float *p = reinterpret_cast<float *>(t.raw.data());
                for (size_t i = 0; i < t.raw.size() / sizeof(float); ++i) p[i] *= sc;
            };
            BenchTensorDef apc = make_bench_tensor(bp + "attn_post_conv.weight", {taps, E}, q4::T_F32);
            BenchTensorDef fpc = make_bench_tensor(bp + "ffn_post_conv.weight", {taps, E}, q4::T_F32);
            scale_f32_tensor(apc, 0.05f);
            scale_f32_tensor(fpc, 0.05f);
            ts.push_back(std::move(apc));
            ts.push_back(std::move(fpc));
        } else {
            ts.push_back(make_bench_tensor(bp + "attn_post_conv.weight", {taps, E}, q4::T_F32));
            ts.push_back(make_bench_tensor(bp + "ffn_post_conv.weight", {taps, E}, q4::T_F32));
        }
        ts.push_back(make_bench_tensor(bp + "attn_q_clip.weight", {HD, H}, q4::T_F32));
        ts.push_back(make_bench_tensor(bp + "attn_rel.weight", {E, H * rel_len}, q4::T_Q8_0));
        ts.push_back(make_bench_tensor(bp + "attn_rel_bias.weight", {rel_len, rel_ext}, q4::T_F32));
        ts.push_back(make_bench_tensor(bp + "attn_rel_clip.weight", {rel_len, H}, q4::T_F32));
        ts.push_back(make_bench_tensor(bp + "attn_sink_proj.weight", {E, H}, q4::T_BF16));
        ts.push_back(make_bench_tensor(bp + "ffn_res_query.weight", {E}, q4::T_F32));
        ts.push_back(make_bench_tensor(bp + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
        ts.push_back(make_bench_tensor(bp + "exp_probs_b.bias", {NE}, q4::T_F32));
        ts.push_back(make_bench_tensor(bp + "ffn_gate_up_exps.weight", {E, 2 * FF, NE}, exp_type));
        ts.push_back(make_bench_tensor(bp + "ffn_down_exps.weight", {FF, E, NE}, exp_type));
        if (exp_type == q4::T_NVFP4) {
            ts.push_back(make_bench_tensor(bp + "ffn_gate_up_exps.scale", {NE}, q4::T_F32));
            ts.push_back(make_bench_tensor(bp + "ffn_down_exps.scale", {NE}, q4::T_F32));
        }
    }
    write_bench_file(out_path, build_bench_gguf(kv, ts));
    return out_path.string();
}

static std::string build_synth_dspark_gguf(const std::filesystem::path &out_path, uint32_t E,
                                           uint32_t block_size, bool corrupt_mid_attach = false,
                                           bool deterministic_seq = false) {
    const uint32_t H = 4, KVH = 2, HD = 32, Q = H * HD, KV = KVH * HD, V = 64, win = 6;
    const uint32_t ds_layers = 2, ds_rank = 16, ds_ff = 128;
    BenchKvWriter dkv;
    dkv.str("general.architecture", "dflash");
    dkv.u32("dflash.block_count", ds_layers);
    dkv.u32("dflash.block_size", block_size);
    dkv.u32("dflash.dspark.markov_rank", ds_rank);
    dkv.u32("dflash.embedding_length", E);
    dkv.u32("dflash.feed_forward_length", ds_ff);
    dkv.u32("dflash.attention.head_count", H);
    dkv.u32("dflash.attention.head_count_kv", KVH);
    dkv.u32("dflash.attention.key_length", HD);
    dkv.u32("dflash.attention.sliding_window", win);
    dkv.u32("dflash.vocab_size", V);
    dkv.u32("dflash.vocab_size_unpadded", V);
    dkv.f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    dkv.f32("dflash.rope.freq_base", 1e6f);
    dkv.f32("dflash.final_logit_softcapping", 30.0f);
    dkv.u32_array("dflash.target_layers", {1, 2, 4});
    dkv.bool_array("dflash.attention.sliding_window_pattern", {1, 0});

    std::vector<BenchTensorDef> dts;
    dts.push_back(make_bench_tensor("dspark_fuse.weight", {3, ds_layers + 1}, q4::T_F32));
    dts.push_back(make_bench_tensor("dspark_norm.weight", {E}, q4::T_F32));
    if (corrupt_mid_attach) {
        BenchTensorDef bad_ho = make_bench_tensor("dspark_hidden_out.weight", {ds_rank, E}, q4::T_BF16);
        bad_ho.type = 999u;  // triggers decode_tensor_f32 throw AFTER provisional layer uploads!
        dts.push_back(std::move(bad_ho));
        dts.push_back(make_bench_tensor("dspark_hidden_out.bias", {E}, q4::T_F32));
        dts.push_back(make_bench_tensor("joint_proj.weight", {2 * ds_rank + 2 * E, 3 * ds_rank}, q4::T_BF16));
        dts.push_back(make_bench_tensor("joint_proj.bias", {3 * ds_rank}, q4::T_F32));
        dts.push_back(make_bench_tensor("markov_w1.weight", {ds_rank, V}, q4::T_BF16));
    } else if (deterministic_seq) {
        // Deterministic Markov chain: from anchor 0, always proposes [1, 2, 3, 4] with high confidence!
        // markov_w1[t] = e_t; joint_proj maps prev_tok_emb -> orw = 5*e_t => latent = tanh(5)*e_t;
        // ho_w maps r=t -> channel (t+1), which folds with target out_w[t+1, t+1]=5 to score +25!
        BenchTensorDef ho_w = make_bench_tensor("dspark_hidden_out.weight", {ds_rank, E}, q4::T_F32);
        std::vector<float> fhow((size_t)E * ds_rank, 0.0f);
        for (uint32_t r = 0u; r < 5u; ++r) fhow[(size_t)(r + 1u) * ds_rank + r] = 15.0f;
        std::memcpy(ho_w.raw.data(), fhow.data(), fhow.size() * sizeof(float));
        dts.push_back(std::move(ho_w));

        BenchTensorDef ho_b = make_bench_tensor("dspark_hidden_out.bias", {E}, q4::T_F32);
        std::fill(ho_b.raw.begin(), ho_b.raw.end(), 0);
        dts.push_back(std::move(ho_b));

        const uint32_t jp_in = 2u * ds_rank + 2u * E;
        BenchTensorDef jpw = make_bench_tensor("joint_proj.weight", {jp_in, 3 * ds_rank}, q4::T_F32);
        std::vector<float> fjpw((size_t)(3u * ds_rank) * jp_in, 0.0f);
        for (uint32_t r = 0u; r < ds_rank; ++r) {
            // Candidate cr = 5 * prev_tok_emb[r] and output gate orw = 5 * prev_tok_emb[r]
            // while forget gate gr = -5 -> state = tanh(cr) = e_{prev_tok}, latent = tanh(orw) * state = e_{prev_tok}!
            fjpw[(size_t)(ds_rank + r) * jp_in + (ds_rank + r)]      = 5.0f;
            fjpw[(size_t)(2u * ds_rank + r) * jp_in + (ds_rank + r)] = 5.0f;
        }
        std::memcpy(jpw.raw.data(), fjpw.data(), fjpw.size() * sizeof(float));
        dts.push_back(std::move(jpw));

        BenchTensorDef jpb = make_bench_tensor("joint_proj.bias", {3 * ds_rank}, q4::T_F32);
        std::vector<float> fjpb(3u * ds_rank, 0.0f);
        for (uint32_t r = 0u; r < ds_rank; ++r) fjpb[r] = -5.0f;
        std::memcpy(jpb.raw.data(), fjpb.data(), fjpb.size() * sizeof(float));
        dts.push_back(std::move(jpb));

        BenchTensorDef mw1 = make_bench_tensor("markov_w1.weight", {ds_rank, V}, q4::T_F32);
        std::vector<float> fmw1((size_t)V * ds_rank, 0.0f);
        for (uint32_t v = 0u; v < 5u; ++v) fmw1[(size_t)v * ds_rank + v] = 1.0f;
        std::memcpy(mw1.raw.data(), fmw1.data(), fmw1.size() * sizeof(float));
        dts.push_back(std::move(mw1));
    } else {
        dts.push_back(make_bench_tensor("dspark_hidden_out.weight", {ds_rank, E}, q4::T_BF16));
        dts.push_back(make_bench_tensor("dspark_hidden_out.bias", {E}, q4::T_F32));
        dts.push_back(make_bench_tensor("joint_proj.weight", {2 * ds_rank + 2 * E, 3 * ds_rank}, q4::T_BF16));
        dts.push_back(make_bench_tensor("joint_proj.bias", {3 * ds_rank}, q4::T_F32));
        dts.push_back(make_bench_tensor("markov_w1.weight", {ds_rank, V}, q4::T_BF16));
    }
    dts.push_back(make_bench_tensor("mask_embd.weight", {E}, q4::T_F32));
    dts.push_back(make_bench_tensor("output_norm.weight", {E}, q4::T_F32));
    for (uint32_t dl = 0; dl < ds_layers; ++dl) {
        const std::string dp = "blk." + std::to_string(dl) + ".";
        dts.push_back(make_bench_tensor(dp + "attn_norm.weight", {E}, q4::T_F32));
        dts.push_back(make_bench_tensor(dp + "attn_q.weight", {E, Q}, q4::T_Q8_0));
        dts.push_back(make_bench_tensor(dp + "attn_k.weight", {E, KV}, q4::T_Q8_0));
        dts.push_back(make_bench_tensor(dp + "attn_v.weight", {E, KV}, q4::T_Q8_0));
        dts.push_back(make_bench_tensor(dp + "attn_k_ctx.weight", {E, KV}, q4::T_Q8_0));
        dts.push_back(make_bench_tensor(dp + "attn_v_ctx.weight", {E, KV}, q4::T_Q8_0));
        dts.push_back(make_bench_tensor(dp + "attn_q_norm.weight", {HD}, q4::T_F32));
        dts.push_back(make_bench_tensor(dp + "attn_k_norm.weight", {HD}, q4::T_F32));
        dts.push_back(make_bench_tensor(dp + "attn_k_ctx_norm.weight", {HD}, q4::T_F32));
        dts.push_back(make_bench_tensor(dp + "attn_output.weight", {Q, E}, q4::T_Q8_0));
        dts.push_back(make_bench_tensor(dp + "dflare_norm.weight", {E}, q4::T_F32));
        dts.push_back(make_bench_tensor(dp + "ffn_norm.weight", {E}, q4::T_F32));
        dts.push_back(make_bench_tensor(dp + "ffn_gate.weight", {E, ds_ff}, q4::T_Q8_0));
        dts.push_back(make_bench_tensor(dp + "ffn_up.weight", {E, ds_ff}, q4::T_Q8_0));
        dts.push_back(make_bench_tensor(dp + "ffn_down.weight", {ds_ff, E}, q4::T_Q8_0));
    }
    write_bench_file(out_path, build_bench_gguf(dkv, dts));
    return out_path.string();
}

}  // namespace

int main(int argc, char **argv) {
    int dev_idx = 0;
    int iters = 100;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) dev_idx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
    }
    q4::gpu_backend_options opt{};
    opt.devices = {dev_idx};
    std::unique_ptr<q4_dev_ops> ops;
    try {
        ops = q4::make_gpu_dev_ops(opt);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "SKIP: GPU ops unavailable on dev %d: %s\n", dev_idx, e.what());
        return 77;
    }
    const int local_dev = 0;
    q4_dev_info info = ops->info(local_dev);
    q4_launch launch{};
    launch.dev = local_dev;
    launch.queue = q4_queue_compute;
    std::printf("=== ik2 Phase A.5 Decode Bench & Parity on dev %d: %s (%s) ===\n",
                dev_idx, info.name.c_str(), info.arch.c_str());

    const int E = 2304;
    const int NFF = 1152;
    const int NE = 16;
    const int NEU = 8;

    // -------------------------------------------------------------------------
    // 1. q4_ik2_attn_projs: 6 fused Q/K/V/Gate/Rel (Q8_0) + Sink (BF16)
    // -------------------------------------------------------------------------
    {
        const int outs[6] = {2048, 512, 512, 2048, 256, 16};
        const bool is_bf[6] = {false, false, false, false, false, true};
        std::vector<std::vector<uint8_t>> hw(6);
        std::vector<std::unique_ptr<DevMem>> dw(6), dy(6), dy_ref(6);
        std::vector<float> hx_q(E), hx_k(E), hx_v(E);
        for (int i = 0; i < E; ++i) { hx_q[i] = frand(); hx_k[i] = frand(); hx_v[i] = frand(); }
        DevMem dx_q(*ops, launch, (size_t)E * 4), dx_k(*ops, launch, (size_t)E * 4), dx_v(*ops, launch, (size_t)E * 4);
        dx_q.upload(hx_q.data(), (size_t)E * 4);
        dx_k.upload(hx_k.data(), (size_t)E * 4);
        dx_v.upload(hx_v.data(), (size_t)E * 4);

        size_t total_wbytes = 0;
        for (int p = 0; p < 6; ++p) {
            if (is_bf[p]) fill_bf16(hw[p], outs[p], E);
            else fill_q8_0(hw[p], outs[p], E);
            total_wbytes += hw[p].size();
            dw[p] = std::make_unique<DevMem>(*ops, launch, hw[p].size());
            dw[p]->upload(hw[p].data(), hw[p].size());
            dy[p] = std::make_unique<DevMem>(*ops, launch, (size_t)outs[p] * 4);
            dy_ref[p] = std::make_unique<DevMem>(*ops, launch, (size_t)outs[p] * 4);
        }

        const float *dxs[6] = {(float *)dx_q.ptr, (float *)dx_k.ptr, (float *)dx_v.ptr,
                               (float *)dx_q.ptr, (float *)dx_q.ptr, (float *)dx_q.ptr};
        q4a_ik2 ap{};
        ap.op = q4_ik2_attn_projs;
        ap.T = 1; ap.E = E; ap.nq = 6;
        ap.H = outs[0]; ap.KVH = outs[1]; ap.D = outs[2];
        ap.d_rel = outs[3]; ap.n_ff = outs[4]; ap.n_expert = outs[5];
        for (int p = 0; p < 6; ++p) {
            ap.states[p] = (const float *)dw[p]->ptr;
            ap.states[6 + p] = dxs[p];
        }
        ap.outs[0] = (float *)dy[0]->ptr;
        ap.outs[1] = (float *)dy[1]->ptr;
        ap.outs[2] = (float *)dy[2]->ptr;
        ap.outs[3] = (float *)dy[3]->ptr;
        ap.norm_outs[0] = (float *)dy[4]->ptr;
        ap.norm_outs[1] = (float *)dy[5]->ptr;
        ap.add_mode = (1 << 5);

        for (int p = 0; p < 6; ++p) {
            q4a_mm m{};
            m.w.data = (const uint8_t *)dw[p]->ptr;
            m.w.type = is_bf[p] ? q4::T_BF16 : q4::T_Q8_0;
            m.w.n_in = E; m.w.n_out = outs[p];
            m.w.row_bytes = is_bf[p] ? (uint64_t)E * 2u : (uint64_t)(E / 32) * 34u;
            m.x = dxs[p]; m.ldx = E; m.y = (float *)dy_ref[p]->ptr; m.ldy = outs[p];
            m.T = 1; m.epi = q4_epi_none; m.alpha = 1.0f;
            ops->mm(launch, m);
        }
        ops->ik2_ext(launch, ap);
        ops->sync(launch);

        std::vector<float> got_all, ref_all;
        for (int p = 0; p < 6; ++p) {
            std::vector<float> g(outs[p]), r(outs[p]);
            dy[p]->download(g.data(), (size_t)outs[p] * 4);
            dy_ref[p]->download(r.data(), (size_t)outs[p] * 4);
            got_all.insert(got_all.end(), g.begin(), g.end());
            ref_all.insert(ref_all.end(), r.begin(), r.end());
        }
        double us = bench_us(*ops, launch, 20, iters, [&]() { ops->ik2_ext(launch, ap); });
        check_parity("attn_projs 6-way (Q8_0+BF16)", got_all, ref_all, 1e-4, 1e-4, us, (double)total_wbytes * 1e-9);

        // O-proj BF16 [2304, 2048] + fused shortconv
        std::vector<uint8_t> hbf;
        fill_bf16(hbf, E, 2048);
        DevMem dbf(*ops, launch, hbf.size());
        dbf.upload(hbf.data(), hbf.size());
        std::vector<float> hconv(E * 4), hhist(3 * E), hyin(E);
        for (auto &v : hconv) v = frand();
        for (auto &v : hhist) v = frand();
        for (auto &v : hyin) v = frand();
        DevMem dconv(*ops, launch, hconv.size() * 4), dhist(*ops, launch, hhist.size() * 4),
               dyin(*ops, launch, hyin.size() * 4), dout(*ops, launch, (size_t)E * 4),
               dref_o(*ops, launch, (size_t)E * 4);
        dconv.upload(hconv.data(), hconv.size() * 4);
        dhist.upload(hhist.data(), hhist.size() * 4);
        dyin.upload(hyin.data(), hyin.size() * 4);

        q4a_ik2 ao{};
        ao.op = q4_ik2_attn_projs;
        ao.T = 1; ao.E = 2048; ao.nq = 1; ao.H = E;
        ao.taps = 4; ao.add_mode = 1; ao.mode = 1;
        ao.states[0] = (const float *)dbf.ptr;
        ao.states[6] = (const float *)dx_q.ptr;
        ao.outs[0] = (float *)dout.ptr;
        ao.w = (const float *)dconv.ptr;
        ao.hist = (float *)dhist.ptr;
        ao.y_in = (const float *)dyin.ptr;
        ops->ik2_ext(launch, ao);

        q4a_mm mo{};
        mo.w.data = (const uint8_t *)dbf.ptr; mo.w.type = q4::T_BF16; mo.w.n_in = 2048; mo.w.n_out = E;
        mo.w.row_bytes = 2048 * 2u;
        mo.x = (const float *)dx_q.ptr; mo.ldx = 2048; mo.y = (float *)dref_o.ptr; mo.ldy = E;
        mo.T = 1; mo.epi = q4_epi_none; mo.alpha = 1.0f;
        ops->mm(launch, mo);
        ops->sync(launch);

        std::vector<float> go(E), ro_raw(E), ro(E);
        dout.download(go.data(), (size_t)E * 4);
        dref_o.download(ro_raw.data(), (size_t)E * 4);
        for (int c = 0; c < E; ++c) {
            float cv = hconv[c * 4 + 0] * hhist[0 * E + c] + hconv[c * 4 + 1] * hhist[1 * E + c] +
                       hconv[c * 4 + 2] * hhist[2 * E + c] + hconv[c * 4 + 3] * ro_raw[c];
            ro[c] = hyin[c] + cv;
        }
        double uso = bench_us(*ops, launch, 20, iters, [&]() { ops->ik2_ext(launch, ao); });
        check_parity("attn_projs O-proj BF16+conv", go, ro, 1e-4, 1e-4, uso, (double)hbf.size() * 1e-9);
    }

    // -------------------------------------------------------------------------
    // 2 & 3 & 4. MoE up/down fast (T=1) & grouped (T=4) for NVFP4 and Q8_0
    // -------------------------------------------------------------------------
    for (int t_idx = 0; t_idx < 2; ++t_idx) {
        const uint32_t wtype = (t_idx == 0) ? q4::T_NVFP4 : q4::T_Q8_0;
        const char *tname = (t_idx == 0) ? "NVFP4" : "Q8_0";
        const uint64_t gu_rb = (wtype == q4::T_NVFP4) ? (uint64_t)(E / 64) * 36u : (uint64_t)(E / 32) * 34u;
        const uint64_t d_rb  = (wtype == q4::T_NVFP4) ? (uint64_t)(NFF / 64) * 36u : (uint64_t)(NFF / 32) * 34u;
        const uint64_t gu_eb = (uint64_t)(2 * NFF) * gu_rb;
        const uint64_t d_eb  = (uint64_t)E * d_rb;

        std::vector<uint8_t> hgu, hd;
        if (wtype == q4::T_NVFP4) {
            fill_nvfp4(hgu, NE * 2 * NFF, E);
            fill_nvfp4(hd, NE * E, NFF);
        } else {
            fill_q8_0(hgu, NE * 2 * NFF, E);
            fill_q8_0(hd, NE * E, NFF);
        }
        DevMem dgu(*ops, launch, hgu.size()), dd(*ops, launch, hd.size());
        dgu.upload(hgu.data(), hgu.size());
        dd.upload(hd.data(), hd.size());

        std::vector<float> hsc_gu(NE), hsc_d(NE);
        for (int e = 0; e < NE; ++e) { hsc_gu[e] = 0.7f + 0.05f * e; hsc_d[e] = 0.8f + 0.03f * e; }
        DevMem dsc_gu(*ops, launch, NE * 4), dsc_d(*ops, launch, NE * 4);
        dsc_gu.upload(hsc_gu.data(), NE * 4);
        dsc_d.upload(hsc_d.data(), NE * 4);

        const int Tmax = 8;
        std::vector<float> hx(Tmax * E), hwts(Tmax * NEU), hconv(E * 4), hhist(3 * E), hyin(Tmax * E);
        std::vector<int32_t> hsel(Tmax * NEU);
        for (auto &v : hx) v = frand();
        for (auto &v : hconv) v = frand();
        for (auto &v : hhist) v = frand();
        for (auto &v : hyin) v = frand();
        for (int t = 0; t < Tmax; ++t) {
            for (int k = 0; k < NEU; ++k) {
                hsel[t * NEU + k] = (k * 2 + (t & 1)) % NE;
                hwts[t * NEU + k] = 0.125f + 0.01f * k;
            }
        }
        DevMem dx(*ops, launch, hx.size() * 4), dsel(*ops, launch, hsel.size() * 4), dwts(*ops, launch, hwts.size() * 4);
        DevMem dact_f(*ops, launch, (size_t)Tmax * NEU * NFF * 4), dact_r(*ops, launch, (size_t)Tmax * NEU * NFF * 4);
        DevMem dout_f(*ops, launch, (size_t)Tmax * E * 4), dout_r(*ops, launch, (size_t)Tmax * E * 4);
        DevMem dconv(*ops, launch, hconv.size() * 4), dhist_f(*ops, launch, hhist.size() * 4),
               dyin(*ops, launch, hyin.size() * 4), dgrp(*ops, launch, 641 * 4),
               ddtmp(*ops, launch, (size_t)Tmax * NEU * E * 4);
        dx.upload(hx.data(), hx.size() * 4);
        dsel.upload(hsel.data(), hsel.size() * 4);
        dwts.upload(hwts.data(), hwts.size() * 4);
        dconv.upload(hconv.data(), hconv.size() * 4);
        dyin.upload(hyin.data(), hyin.size() * 4);

        q4_wdesc wgu{};
        wgu.data = (const uint8_t *)dgu.ptr; wgu.type = wtype; wgu.n_in = E; wgu.n_out = 2 * NFF;
        wgu.row_bytes = gu_rb; wgu.expert_stride = gu_eb;
        q4_wdesc wd{};
        wd.data = (const uint8_t *)dd.ptr; wd.type = wtype; wd.n_in = NFF; wd.n_out = E;
        wd.row_bytes = d_rb; wd.expert_stride = d_eb;

        // T=1 moe_up fast vs ref
        q4a_ik2 mu{};
        mu.op = q4_ik2_moe_up; mu.T = 1; mu.E = E; mu.n_ff = NFF; mu.n_expert = NE; mu.k_used = NEU;
        mu.gate_cap = 15.0f; mu.up_cap = 15.0f;
        mu.x = (const float *)dx.ptr; mu.sel = (const int32_t *)dsel.ptr;
        mu.w_gu = wgu; mu.scale_g = (const float *)dsc_gu.ptr; mu.scale_u = (const float *)dsc_gu.ptr;
        mu.fast_moe = 0; mu.out = (float *)dact_r.ptr;
        ops->ik2_ext(launch, mu);
        mu.fast_moe = 1; mu.out = (float *)dact_f.ptr;
        ops->ik2_ext(launch, mu);
        ops->sync(launch);

        std::vector<float> ga(NEU * NFF), ra(NEU * NFF);
        dact_f.download(ga.data(), ga.size() * 4);
        dact_r.download(ra.data(), ra.size() * 4);
        double us_up = bench_us(*ops, launch, 20, iters, [&]() { ops->ik2_ext(launch, mu); });
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "moe_up_fast T=1 (%s)", tname);
        check_parity(lbl, ga, ra, 5e-3, 1e-3, us_up, (double)NEU * (double)gu_eb * 1e-9);

        // T=1 moe_down fast (with fused shortconv + add) vs ref
        dhist_f.upload(hhist.data(), hhist.size() * 4);
        q4a_ik2 md_r{};
        md_r.op = q4_ik2_moe_down; md_r.T = 1; md_r.E = E; md_r.n_ff = NFF; md_r.n_expert = NE; md_r.k_used = NEU;
        md_r.fast_moe = 0; md_r.x = (const float *)dact_r.ptr;
        md_r.sel = (const int32_t *)dsel.ptr; md_r.wts = (const float *)dwts.ptr;
        md_r.w_d = wd; md_r.scale_d = (const float *)dsc_d.ptr; md_r.out = (float *)dout_r.ptr;
        ops->ik2_ext(launch, md_r);

        q4a_ik2 md_f = md_r;
        md_f.fast_moe = 1; md_f.x = (const float *)dact_r.ptr; md_f.out = (float *)dout_f.ptr;
        md_f.taps = 4; md_f.add_mode = 1;
        md_f.w = (const float *)dconv.ptr; md_f.hist = (float *)dhist_f.ptr; md_f.y_in = (const float *)dyin.ptr;
        ops->ik2_ext(launch, md_f);
        ops->sync(launch);

        std::vector<float> gd(E), rd_raw(E), rd(E);
        dout_f.download(gd.data(), E * 4);
        dout_r.download(rd_raw.data(), E * 4);
        for (int c = 0; c < E; ++c) {
            float cv = hconv[c * 4 + 0] * hhist[0 * E + c] + hconv[c * 4 + 1] * hhist[1 * E + c] +
                       hconv[c * 4 + 2] * hhist[2 * E + c] + hconv[c * 4 + 3] * rd_raw[c];
            rd[c] = hyin[c] + cv;
        }
        double us_dn = bench_us(*ops, launch, 20, iters, [&]() { ops->ik2_ext(launch, md_f); });
        std::snprintf(lbl, sizeof(lbl), "moe_down_fast T=1+conv (%s)", tname);
        check_parity(lbl, gd, rd, 1e-3, 1e-3, us_dn, (double)NEU * (double)d_eb * 1e-9);

        // T=4 grouped MoE up + down + reduce_conv vs ref
        const int Tg = 4;
        q4a_ik2 mg{};
        mg.op = q4_ik2_moe_group; mg.T = Tg; mg.n_expert = NE; mg.k_used = NEU;
        mg.sel = (const int32_t *)dsel.ptr; mg.aux_out = dgrp.ptr;
        ops->ik2_ext(launch, mg);

        q4a_ik2 mug = mu;
        mug.op = q4_ik2_moe_up_grouped; mug.T = Tg; mug.aux_ptr = dgrp.ptr; mug.out = (float *)dact_f.ptr;
        q4a_ik2 mur = mu;
        mur.op = q4_ik2_moe_up; mur.T = Tg; mur.fast_moe = 0; mur.out = (float *)dact_r.ptr;
        ops->ik2_ext(launch, mur);
        ops->ik2_ext(launch, mug);

        q4a_ik2 mdg = md_r;
        mdg.op = q4_ik2_moe_down_grouped; mdg.T = Tg; mdg.x = (const float *)dact_r.ptr;
        mdg.aux_ptr = dgrp.ptr; mdg.out = (float *)ddtmp.ptr;
        ops->ik2_ext(launch, mdg);

        dhist_f.upload(hhist.data(), hhist.size() * 4);
        q4a_ik2 rc{};
        rc.op = q4_ik2_moe_reduce_conv; rc.T = Tg; rc.E = E; rc.k_used = NEU;
        rc.add_mode = 1; rc.x = (const float *)ddtmp.ptr; rc.y_in = (const float *)dyin.ptr;
        rc.out = (float *)dout_f.ptr; rc.taps = 4;
        rc.w = (const float *)dconv.ptr; rc.hist = (float *)dhist_f.ptr;
        ops->ik2_ext(launch, rc);

        q4a_ik2 mdr4 = md_r;
        mdr4.T = Tg; mdr4.out = (float *)dout_r.ptr;
        ops->ik2_ext(launch, mdr4);
        ops->sync(launch);

        std::vector<float> ga4(Tg * NEU * NFF), ra4(Tg * NEU * NFF);
        dact_f.download(ga4.data(), ga4.size() * 4);
        dact_r.download(ra4.data(), ra4.size() * 4);
        double us_ug = bench_us(*ops, launch, 15, iters, [&]() { ops->ik2_ext(launch, mug); });
        std::snprintf(lbl, sizeof(lbl), "moe_up_grouped T=4 (%s)", tname);
        check_parity(lbl, ga4, ra4, 5e-3, 1e-3, us_ug);

        std::vector<float> gd4(Tg * E), rd4_raw(Tg * E), rd4(Tg * E), hcur = hhist;
        dout_f.download(gd4.data(), gd4.size() * 4);
        dout_r.download(rd4_raw.data(), rd4_raw.size() * 4);
        for (int t = 0; t < Tg; ++t) {
            for (int c = 0; c < E; ++c) {
                float cur = rd4_raw[t * E + c];
                float cv = hconv[c * 4 + 0] * hcur[0 * E + c] + hconv[c * 4 + 1] * hcur[1 * E + c] +
                           hconv[c * 4 + 2] * hcur[2 * E + c] + hconv[c * 4 + 3] * cur;
                rd4[t * E + c] = hyin[t * E + c] + cv;
                hcur[0 * E + c] = hcur[1 * E + c];
                hcur[1 * E + c] = hcur[2 * E + c];
                hcur[2 * E + c] = cur;
            }
        }
        double us_dg = bench_us(*ops, launch, 15, iters, [&]() { ops->ik2_ext(launch, mdg); ops->ik2_ext(launch, rc); });
        std::snprintf(lbl, sizeof(lbl), "moe_down_grp+red T=4 (%s)", tname);
        check_parity(lbl, gd4, rd4, 5e-3, 1e-3, us_dg);

        // T > 8 (T=16, 32, 64; n_slots = 128..512) generalized grouped MoE parity & speedup vs ungrouped ref
        for (int Tb : {16, 32, 64}) {
            std::vector<float> hx_b((size_t)Tb * E), hwts_b((size_t)Tb * NEU), hyin_b((size_t)Tb * E);
            std::vector<int32_t> hsel_b((size_t)Tb * NEU);
            for (auto &v : hx_b) v = frand();
            for (auto &v : hyin_b) v = frand();
            for (int t = 0; t < Tb; ++t) {
                for (int k = 0; k < NEU; ++k) {
                    hsel_b[t * NEU + k] = (t * 3 + k * 2) % NE;
                    hwts_b[t * NEU + k] = 1.0f / (float)NEU;
                }
            }
            const size_t grp_ints = 1u + 6u * (size_t)Tb * (size_t)NEU;
            DevMem dxb(*ops, launch, hx_b.size() * 4), dselb(*ops, launch, hsel_b.size() * 4),
                   dwtsb(*ops, launch, hwts_b.size() * 4), dyinb(*ops, launch, hyin_b.size() * 4),
                   dgrpb(*ops, launch, grp_ints * 4), ddtmpb(*ops, launch, (size_t)Tb * NEU * E * 4),
                   dact_fb(*ops, launch, (size_t)Tb * NEU * NFF * 4), dact_rb(*ops, launch, (size_t)Tb * NEU * NFF * 4),
                   dout_fb(*ops, launch, (size_t)Tb * E * 4), dout_rb(*ops, launch, (size_t)Tb * E * 4);
            dxb.upload(hx_b.data(), hx_b.size() * 4);
            dselb.upload(hsel_b.data(), hsel_b.size() * 4);
            dwtsb.upload(hwts_b.data(), hwts_b.size() * 4);
            dyinb.upload(hyin_b.data(), hyin_b.size() * 4);

            q4a_ik2 mgb{};
            mgb.op = q4_ik2_moe_group; mgb.T = Tb; mgb.n_expert = NE; mgb.k_used = NEU;
            mgb.sel = (const int32_t *)dselb.ptr; mgb.aux_out = dgrpb.ptr;
            ops->ik2_ext(launch, mgb);

            q4a_ik2 mugb = mu;
            mugb.op = q4_ik2_moe_up_grouped; mugb.T = Tb; mugb.x = (const float *)dxb.ptr;
            mugb.aux_ptr = dgrpb.ptr; mugb.out = (float *)dact_fb.ptr;
            q4a_ik2 murb = mu;
            murb.op = q4_ik2_moe_up; murb.T = Tb; murb.fast_moe = 0; murb.x = (const float *)dxb.ptr;
            murb.sel = (const int32_t *)dselb.ptr; murb.out = (float *)dact_rb.ptr;
            ops->ik2_ext(launch, murb);
            ops->ik2_ext(launch, mugb);

            q4a_ik2 mdgb = md_r;
            mdgb.op = q4_ik2_moe_down_grouped; mdgb.T = Tb; mdgb.x = (const float *)dact_rb.ptr;
            mdgb.aux_ptr = dgrpb.ptr; mdgb.wts = (const float *)dwtsb.ptr; mdgb.out = (float *)ddtmpb.ptr;
            ops->ik2_ext(launch, mdgb);

            dhist_f.upload(hhist.data(), hhist.size() * 4);
            q4a_ik2 rcb{};
            rcb.op = q4_ik2_moe_reduce_conv; rcb.T = Tb; rcb.E = E; rcb.k_used = NEU;
            rcb.add_mode = 1; rcb.x = (const float *)ddtmpb.ptr; rcb.y_in = (const float *)dyinb.ptr;
            rcb.out = (float *)dout_fb.ptr; rcb.taps = 4;
            rcb.w = (const float *)dconv.ptr; rcb.hist = (float *)dhist_f.ptr;
            ops->ik2_ext(launch, rcb);

            q4a_ik2 mdrb = md_r;
            mdrb.T = Tb; mdrb.x = (const float *)dact_rb.ptr;
            mdrb.sel = (const int32_t *)dselb.ptr; mdrb.wts = (const float *)dwtsb.ptr;
            mdrb.out = (float *)dout_rb.ptr;
            ops->ik2_ext(launch, mdrb);
            ops->sync(launch);

            std::vector<float> gab((size_t)Tb * NEU * NFF), rab((size_t)Tb * NEU * NFF);
            dact_fb.download(gab.data(), gab.size() * 4);
            dact_rb.download(rab.data(), rab.size() * 4);
            const int biters = std::max(5, iters / 5);
            double us_ub = bench_us(*ops, launch, 5, biters, [&]() { ops->ik2_ext(launch, mgb); ops->ik2_ext(launch, mugb); });
            std::snprintf(lbl, sizeof(lbl), "moe_up_grouped T=%d (%s)", Tb, tname);
            check_parity(lbl, gab, rab, 5e-3, 1e-3, us_ub);

            std::vector<float> gdb((size_t)Tb * E), rdb_raw((size_t)Tb * E), rdb((size_t)Tb * E), hcb = hhist;
            dout_fb.download(gdb.data(), gdb.size() * 4);
            dout_rb.download(rdb_raw.data(), rdb_raw.size() * 4);
            for (int t = 0; t < Tb; ++t) {
                for (int c = 0; c < E; ++c) {
                    float cur = rdb_raw[t * E + c];
                    float cv = hconv[c * 4 + 0] * hcb[0 * E + c] + hconv[c * 4 + 1] * hcb[1 * E + c] +
                               hconv[c * 4 + 2] * hcb[2 * E + c] + hconv[c * 4 + 3] * cur;
                    rdb[t * E + c] = hyin_b[t * E + c] + cv;
                    hcb[0 * E + c] = hcb[1 * E + c];
                    hcb[1 * E + c] = hcb[2 * E + c];
                    hcb[2 * E + c] = cur;
                }
            }
            double us_db = bench_us(*ops, launch, 5, biters, [&]() { ops->ik2_ext(launch, mdgb); ops->ik2_ext(launch, rcb); });
            std::snprintf(lbl, sizeof(lbl), "moe_down_grp+red T=%d (%s)", Tb, tname);
            check_parity(lbl, gdb, rdb, 5e-3, 1e-3, us_db);
        }

        // P1.10: Partial-group chained tests (group sizes 1, 2, 3, 4; odd T=3, 5, 9, 17),
        // feeding moe_up_grouped output directly into moe_down_grouped -> moe_reduce_conv.
        for (int Tc : {3, 5, 9, 17}) {
            std::vector<float> hx_c((size_t)Tc * E), hwts_c((size_t)Tc * NEU), hyin_c((size_t)Tc * E);
            std::vector<int32_t> hsel_c((size_t)Tc * NEU);
            for (auto &v : hx_c) v = frand();
            for (auto &v : hyin_c) v = frand();
            // Irregular routing pattern exercising group counts cnt = 1, 2, 3, 4 and multi-group (>4) splits.
            for (int t = 0; t < Tc; ++t) {
                for (int k = 0; k < NEU; ++k) {
                    const int slot = t * NEU + k;
                    int ex = 0;
                    if (slot == 0) ex = 0;                         // count 1
                    else if (slot <= 2) ex = 1;                    // count 2
                    else if (slot <= 5) ex = 2;                    // count 3
                    else if (slot <= 9) ex = 3;                    // count 4
                    else if (slot <= 14) ex = 4;                   // count 5 -> groups (4, 1)
                    else if (slot <= 21) ex = 5;                   // count 7 -> groups (4, 3)
                    else ex = 6 + ((slot * 5 + t) % (NE - 6));
                    hsel_c[(size_t)slot] = ex;
                    hwts_c[(size_t)slot] = 0.08f + 0.015f * (float)k;
                }
            }
            const size_t n_slots_c = (size_t)Tc * (size_t)NEU;
            const size_t g_max_c = std::max<size_t>(64u, n_slots_c);
            const size_t grp_ints_c = std::max<size_t>(641u, 1u + 6u * g_max_c);
            DevMem dxc(*ops, launch, hx_c.size() * 4), dselc(*ops, launch, hsel_c.size() * 4),
                   dwtsc(*ops, launch, hwts_c.size() * 4), dyinc(*ops, launch, hyin_c.size() * 4),
                   dgrpc(*ops, launch, grp_ints_c * 4), ddtmpc(*ops, launch, n_slots_c * E * 4),
                   dact_fc(*ops, launch, n_slots_c * NFF * 4), dact_rc(*ops, launch, n_slots_c * NFF * 4),
                   dout_fc(*ops, launch, (size_t)Tc * E * 4), dout_rc(*ops, launch, (size_t)Tc * E * 4);
            dxc.upload(hx_c.data(), hx_c.size() * 4);
            dselc.upload(hsel_c.data(), hsel_c.size() * 4);
            dwtsc.upload(hwts_c.data(), hwts_c.size() * 4);
            dyinc.upload(hyin_c.data(), hyin_c.size() * 4);

            q4a_ik2 mgc{};
            mgc.op = q4_ik2_moe_group; mgc.T = Tc; mgc.n_expert = NE; mgc.k_used = NEU;
            mgc.sel = (const int32_t *)dselc.ptr; mgc.aux_out = dgrpc.ptr;
            ops->ik2_ext(launch, mgc);

            q4a_ik2 mugc = mu;
            mugc.op = q4_ik2_moe_up_grouped; mugc.T = Tc; mugc.x = (const float *)dxc.ptr;
            mugc.aux_ptr = dgrpc.ptr; mugc.out = (float *)dact_fc.ptr;
            ops->ik2_ext(launch, mugc);

            // Chained: feed dact_fc (grouped up output) directly into moe_down_grouped!
            q4a_ik2 mdgc = md_r;
            mdgc.op = q4_ik2_moe_down_grouped; mdgc.T = Tc; mdgc.x = (const float *)dact_fc.ptr;
            mdgc.aux_ptr = dgrpc.ptr; mdgc.wts = (const float *)dwtsc.ptr; mdgc.out = (float *)ddtmpc.ptr;
            ops->ik2_ext(launch, mdgc);

            dhist_f.upload(hhist.data(), hhist.size() * 4);
            q4a_ik2 rcc{};
            rcc.op = q4_ik2_moe_reduce_conv; rcc.T = Tc; rcc.E = E; rcc.k_used = NEU;
            rcc.add_mode = 1; rcc.x = (const float *)ddtmpc.ptr; rcc.y_in = (const float *)dyinc.ptr;
            rcc.out = (float *)dout_fc.ptr; rcc.taps = 4;
            rcc.w = (const float *)dconv.ptr; rcc.hist = (float *)dhist_f.ptr;
            ops->ik2_ext(launch, rcc);

            // Ungrouped reference chain
            q4a_ik2 murc = mu;
            murc.op = q4_ik2_moe_up; murc.T = Tc; murc.fast_moe = 0; murc.x = (const float *)dxc.ptr;
            murc.sel = (const int32_t *)dselc.ptr; murc.out = (float *)dact_rc.ptr;
            ops->ik2_ext(launch, murc);
            q4a_ik2 mdrc = md_r;
            mdrc.T = Tc; mdrc.x = (const float *)dact_rc.ptr;
            mdrc.sel = (const int32_t *)dselc.ptr; mdrc.wts = (const float *)dwtsc.ptr;
            mdrc.out = (float *)dout_rc.ptr;
            ops->ik2_ext(launch, mdrc);
            ops->sync(launch);

            std::vector<float> gdc((size_t)Tc * E), rdc_raw((size_t)Tc * E), rdc((size_t)Tc * E), hcc = hhist;
            dout_fc.download(gdc.data(), gdc.size() * 4);
            dout_rc.download(rdc_raw.data(), rdc_raw.size() * 4);
            for (int t = 0; t < Tc; ++t) {
                for (int c = 0; c < E; ++c) {
                    float cur = rdc_raw[t * E + c];
                    float cv = hconv[c * 4 + 0] * hcc[0 * E + c] + hconv[c * 4 + 1] * hcc[1 * E + c] +
                               hconv[c * 4 + 2] * hcc[2 * E + c] + hconv[c * 4 + 3] * cur;
                    rdc[t * E + c] = hyin_c[t * E + c] + cv;
                    hcc[0 * E + c] = hcc[1 * E + c];
                    hcc[1 * E + c] = hcc[2 * E + c];
                    hcc[2 * E + c] = cur;
                }
            }
            std::snprintf(lbl, sizeof(lbl), "moe_chained_partial T=%d (%s)", Tc, tname);
            check_parity(lbl, gdc, rdc, 5e-3, 1e-3, 0.0);
        }

        // P1.10: Valid split gate/up pair with INDEPENDENT scales + metadata slot coverage across a
        // 256-slot tile boundary (T=40 * k=8 = 320 slots) + rec_out history before & after rollback.
        {
            const uint64_t sp_eb = (uint64_t)NFF * gu_rb;
            std::vector<uint8_t> hg_sp, hu_sp;
            if (wtype == q4::T_NVFP4) {
                fill_nvfp4(hg_sp, NE * NFF, E);
                fill_nvfp4(hu_sp, NE * NFF, E);
            } else {
                fill_q8_0(hg_sp, NE * NFF, E);
                fill_q8_0(hu_sp, NE * NFF, E);
            }
            DevMem dg_sp(*ops, launch, hg_sp.size()), du_sp(*ops, launch, hu_sp.size());
            dg_sp.upload(hg_sp.data(), hg_sp.size());
            du_sp.upload(hu_sp.data(), hu_sp.size());

            // Independent gate vs up scales (hsc_g[e] != hsc_u[e])
            std::vector<float> hsc_g(NE), hsc_u(NE);
            for (int e = 0; e < NE; ++e) {
                hsc_g[e] = 0.65f + 0.04f * (float)e;
                hsc_u[e] = 1.15f - 0.03f * (float)e;
            }
            DevMem dsc_g(*ops, launch, NE * 4), dsc_u(*ops, launch, NE * 4);
            dsc_g.upload(hsc_g.data(), NE * 4);
            dsc_u.upload(hsc_u.data(), NE * 4);

            q4_wdesc wg_sp{};
            wg_sp.data = (const uint8_t *)dg_sp.ptr; wg_sp.type = wtype; wg_sp.n_in = E; wg_sp.n_out = NFF;
            wg_sp.row_bytes = gu_rb; wg_sp.expert_stride = sp_eb;
            q4_wdesc wu_sp = wg_sp;
            wu_sp.data = (const uint8_t *)du_sp.ptr;

            // T_tile = 40 -> n_slots = 320 (crosses 256-slot tile boundary in q4k_ik2_moe_group!)
            // P1.10: reserve expert (NE-1) exclusively for slots {253, 255, 256} to force a
            // cross-tile remainder group (cnt=3 < 4) straddling slot 255 -> 256!
            const int Tt = 40;
            const int n_slots_t = Tt * NEU;
            const size_t grp_ints_t = 1u + 6u * (size_t)n_slots_t;
            std::vector<float> hx_t((size_t)Tt * E), hwts_t((size_t)n_slots_t), hyin_t((size_t)Tt * E);
            std::vector<int32_t> hsel_t((size_t)n_slots_t);
            for (auto &v : hx_t) v = frand();
            for (auto &v : hyin_t) v = frand();
            for (int t = 0; t < Tt; ++t) {
                for (int k = 0; k < NEU; ++k) {
                    const int sl = t * NEU + k;
                    hsel_t[(size_t)sl] = (t * 7 + k * 3) % (NE - 1);
                    hwts_t[(size_t)sl] = 0.09f + 0.01f * (float)k;
                }
            }
            hsel_t[253] = NE - 1;
            hsel_t[255] = NE - 1;
            hsel_t[256] = NE - 1;
            DevMem dxt(*ops, launch, hx_t.size() * 4), dselt(*ops, launch, hsel_t.size() * 4),
                   dwtst(*ops, launch, hwts_t.size() * 4), dyint(*ops, launch, hyin_t.size() * 4),
                   dgrpt(*ops, launch, grp_ints_t * 4), ddtmpt(*ops, launch, (size_t)n_slots_t * E * 4),
                   dact_ft(*ops, launch, (size_t)n_slots_t * NFF * 4), dact_rt(*ops, launch, (size_t)n_slots_t * NFF * 4),
                   dout_ft(*ops, launch, (size_t)Tt * E * 4), dout_rt(*ops, launch, (size_t)Tt * E * 4),
                   drect(*ops, launch, (size_t)(3 + Tt) * E * 4),
                   drectab(*ops, launch, sizeof(q4_ik2_conv_rec_entry));
            dxt.upload(hx_t.data(), hx_t.size() * 4);
            dselt.upload(hsel_t.data(), hsel_t.size() * 4);
            dwtst.upload(hwts_t.data(), hwts_t.size() * 4);
            dyint.upload(hyin_t.data(), hyin_t.size() * 4);

            q4a_ik2 mgt{};
            mgt.op = q4_ik2_moe_group; mgt.T = Tt; mgt.n_expert = NE; mgt.k_used = NEU;
            mgt.sel = (const int32_t *)dselt.ptr; mgt.aux_out = dgrpt.ptr;
            ops->ik2_ext(launch, mgt);

            std::vector<int32_t> hmeta_t(grp_ints_t);
            dgrpt.download(hmeta_t.data(), grp_ints_t * 4);
            ops->sync(launch);
            bool saw_cross_tile_rem_255 = false;
            {
                const int g_max_t = (n_slots_t <= 64) ? 64 : n_slots_t;
                for (int u = 0; u < hmeta_t[0] && u < g_max_t; ++u) {
                    if (hmeta_t[1 + u] == NE - 1 && hmeta_t[1 + g_max_t + u] == 3) {
                        const int s0 = hmeta_t[1 + 2 * g_max_t + u * 4 + 0];
                        const int s1 = hmeta_t[1 + 2 * g_max_t + u * 4 + 1];
                        const int s2 = hmeta_t[1 + 2 * g_max_t + u * 4 + 2];
                        if (s0 == 253 && s1 == 255 && s2 == 256) saw_cross_tile_rem_255 = true;
                    }
                }
            }
            std::snprintf(lbl, sizeof(lbl), "moe_group_256tile_cov (%s)", tname);
            check_cond(lbl, verify_moe_group_meta(hmeta_t, hsel_t, n_slots_t, NE) && saw_cross_tile_rem_255);

            q4a_ik2 mug_sp{};
            mug_sp.op = q4_ik2_moe_up_grouped; mug_sp.T = Tt; mug_sp.E = E; mug_sp.n_ff = NFF;
            mug_sp.n_expert = NE; mug_sp.k_used = NEU; mug_sp.gate_cap = 15.0f; mug_sp.up_cap = 15.0f;
            mug_sp.x = (const float *)dxt.ptr; mug_sp.aux_ptr = dgrpt.ptr; mug_sp.out = (float *)dact_ft.ptr;
            mug_sp.w_g = wg_sp; mug_sp.w_u = wu_sp;
            mug_sp.scale_g = (const float *)dsc_g.ptr; mug_sp.scale_u = (const float *)dsc_u.ptr;
            ops->ik2_ext(launch, mug_sp);

            q4a_ik2 mdg_sp = md_r;
            mdg_sp.op = q4_ik2_moe_down_grouped; mdg_sp.T = Tt; mdg_sp.n_expert = NE;
            mdg_sp.x = (const float *)dact_ft.ptr; mdg_sp.aux_ptr = dgrpt.ptr;
            mdg_sp.wts = (const float *)dwtst.ptr; mdg_sp.out = (float *)ddtmpt.ptr;
            ops->ik2_ext(launch, mdg_sp);

            // Supply rec_out to verify history before & after rollback!
            dhist_f.upload(hhist.data(), hhist.size() * 4);
            q4a_ik2 rct{};
            rct.op = q4_ik2_moe_reduce_conv; rct.T = Tt; rct.E = E; rct.k_used = NEU;
            rct.add_mode = 1; rct.x = (const float *)ddtmpt.ptr; rct.y_in = (const float *)dyint.ptr;
            rct.out = (float *)dout_ft.ptr; rct.taps = 4;
            rct.w = (const float *)dconv.ptr; rct.hist = (float *)dhist_f.ptr;
            rct.rec_out = (float *)drect.ptr;
            ops->ik2_ext(launch, rct);

            // Ungrouped split reference
            q4a_ik2 mur_sp = mug_sp;
            mur_sp.op = q4_ik2_moe_up; mur_sp.fast_moe = 0; mur_sp.sel = (const int32_t *)dselt.ptr;
            mur_sp.aux_ptr = nullptr; mur_sp.out = (float *)dact_rt.ptr;
            ops->ik2_ext(launch, mur_sp);
            q4a_ik2 mdr_sp = md_r;
            mdr_sp.T = Tt; mdr_sp.x = (const float *)dact_rt.ptr; mdr_sp.sel = (const int32_t *)dselt.ptr;
            mdr_sp.wts = (const float *)dwtst.ptr; mdr_sp.out = (float *)dout_rt.ptr;
            ops->ik2_ext(launch, mdr_sp);
            ops->sync(launch);

            std::vector<float> gdt((size_t)Tt * E), rdt_raw((size_t)Tt * E), rdt((size_t)Tt * E);
            std::vector<float> hpost_got(3 * E), hrec_got((size_t)(3 + Tt) * E), hct = hhist;
            dout_ft.download(gdt.data(), gdt.size() * 4);
            dout_rt.download(rdt_raw.data(), rdt_raw.size() * 4);
            dhist_f.download(hpost_got.data(), hpost_got.size() * 4);
            drect.download(hrec_got.data(), hrec_got.size() * 4);
            ops->sync(launch);
            for (int t = 0; t < Tt; ++t) {
                for (int c = 0; c < E; ++c) {
                    float cur = rdt_raw[(size_t)t * E + c];
                    float cv = hconv[c * 4 + 0] * hct[0 * E + c] + hconv[c * 4 + 1] * hct[1 * E + c] +
                               hconv[c * 4 + 2] * hct[2 * E + c] + hconv[c * 4 + 3] * cur;
                    rdt[(size_t)t * E + c] = hyin_t[(size_t)t * E + c] + cv;
                    hct[0 * E + c] = hct[1 * E + c];
                    hct[1 * E + c] = hct[2 * E + c];
                    hct[2 * E + c] = cur;
                }
            }
            std::snprintf(lbl, sizeof(lbl), "moe_split_indep_sc T=%d (%s)", Tt, tname);
            check_parity(lbl, gdt, rdt, 5e-3, 1e-3, 0.0);

            // P1.10: Build the expected rollback record INDEPENDENTLY from initial hhist + ungrouped raw rows
            // (never just comparing against the same device record that rollback copies from!).
            std::vector<float> hrec_expected((size_t)(3 + Tt) * E);
            std::memcpy(hrec_expected.data(), hhist.data(), 3u * (size_t)E * sizeof(float));
            std::memcpy(hrec_expected.data() + 3u * (size_t)E, rdt_raw.data(), (size_t)Tt * (size_t)E * sizeof(float));
            const double rec_abs_tol = (wtype == q4::T_NVFP4) ? 1.5e-2 : 5e-3;
            const double rec_rel_tol = (wtype == q4::T_NVFP4) ? 2.5e-3 : 1e-3;
            std::snprintf(lbl, sizeof(lbl), "moe_red_conv_rec_indep (%s)", tname);
            check_parity(lbl, hrec_got, hrec_expected, rec_abs_tol, rec_rel_tol, 0.0);

            // Verify post-step history and rec_out before rollback, then rollback to keep=1, 7, 39!
            std::snprintf(lbl, sizeof(lbl), "moe_red_conv_hist_post (%s)", tname);
            check_parity(lbl, hpost_got, hct, rec_abs_tol, rec_rel_tol, 0.0);
            const q4_ik2_conv_rec_entry rec_ent{(float *)dhist_f.ptr, (const float *)drect.ptr, E, 0};
            drectab.upload(&rec_ent, sizeof(rec_ent));
            bool rb_hist_ok = true;
            for (int keep : {1, 7, Tt - 1}) {
                q4a_ik2 rb{};
                rb.op = q4_ik2_conv_rollback; rb.n_states = 1; rb.taps = 4;
                rb.pos0 = keep; rb.aux_ptr = drectab.ptr;
                ops->ik2_ext(launch, rb);
                std::vector<float> hrb(3 * E);
                dhist_f.download(hrb.data(), hrb.size() * 4);
                ops->sync(launch);
                std::vector<float> exp_slice(hrec_expected.begin() + (ptrdiff_t)((size_t)keep * E),
                                             hrec_expected.begin() + (ptrdiff_t)((size_t)(keep + 3) * E));
                double mr_rb = std::numeric_limits<double>::infinity();
                const double ma_rb = max_abs_diff(hrb, exp_slice, mr_rb);
                if (!std::isfinite(ma_rb) || !(ma_rb <= rec_abs_tol || mr_rb <= rec_rel_tol) ||
                    std::memcmp(hrb.data(), hrec_got.data() + (size_t)keep * E, 3u * (size_t)E * sizeof(float)) != 0) {
                    rb_hist_ok = false;
                }
            }
            std::snprintf(lbl, sizeof(lbl), "moe_red_conv_rec_rollback (%s)", tname);
            check_cond(lbl, rb_hist_ok);

            // P0.3: Starting from the VALID split pair above, change ONE field at a time and
            // assert EVERY single invalid descriptor is rejected with its EXACT expected reason!
            auto expect_reject = [&](const q4a_ik2 &cand, const char *expected_reason) -> bool {
                try {
                    ops->ik2_ext(launch, cand);
                    ops->sync(launch);
                    std::printf("    [diag P0.3] expected throw '%s' but call succeeded\n", expected_reason);
                    return false;
                } catch (const std::exception &ex) {
                    const bool matched = (std::string(ex.what()).find(expected_reason) != std::string::npos);
                    if (!matched) {
                        std::printf("    [diag P0.3] expected '%s', got '%s'\n", expected_reason, ex.what());
                    }
                    return matched;
                }
            };
            bool p03_ok = true;
            // 1. n_in mismatch (gate and up)
            { q4a_ik2 m = mug_sp; m.w_u.n_in = E - 64; p03_ok = p03_ok && expect_reject(m, "dimension mismatch"); }
            { q4a_ik2 m = mug_sp; m.w_g.n_in = E - 64; p03_ok = p03_ok && expect_reject(m, "dimension mismatch"); }
            // 2. n_out mismatch (exact 256-row gate + 255-row up bug!)
            { q4a_ik2 m = mug_sp; m.w_u.n_out = NFF - 1; p03_ok = p03_ok && expect_reject(m, "dimension mismatch"); }
            { q4a_ik2 m = mug_sp; m.w_g.n_out = NFF - 1; p03_ok = p03_ok && expect_reject(m, "dimension mismatch"); }
            // 3. row_bytes mismatch (up only, and both wrong vs format)
            { q4a_ik2 m = mug_sp; m.w_u.row_bytes = gu_rb + 36u; p03_ok = p03_ok && expect_reject(m, "row_bytes mismatch"); }
            { q4a_ik2 m = mug_sp; m.w_g.row_bytes = gu_rb - 34u; m.w_u.row_bytes = gu_rb - 34u; p03_ok = p03_ok && expect_reject(m, "row_bytes mismatch"); }
            // 4. type mismatch (up differs from gate, and unsupported grouped type)
            { q4a_ik2 m = mug_sp; m.w_u.type = (wtype == q4::T_NVFP4) ? q4::T_Q8_0 : q4::T_NVFP4;
              m.w_u.row_bytes = (m.w_u.type == q4::T_NVFP4) ? ((uint64_t)(E / 64) * 36u) : ((uint64_t)(E / 32) * 34u);
              m.w_u.expert_stride = (uint64_t)NFF * m.w_u.row_bytes;
              p03_ok = p03_ok && expect_reject(m, "split gate/up type mismatch"); }
            { q4a_ik2 m = mug_sp; m.w_g.type = q4::T_Q4_K; m.w_u.type = q4::T_Q4_K; p03_ok = p03_ok && expect_reject(m, "unsupported grouped type"); }
            // 5. experts / data & ALIGNED contiguous expert span overflow
            { q4a_ik2 m = mug_sp; m.w_u.data = nullptr; p03_ok = p03_ok && expect_reject(m, "null storage"); }
            { q4a_ik2 m = mug_sp; m.w_u.experts = (const uint8_t *const *)du_sp.ptr; p03_ok = p03_ok && expect_reject(m, "ambiguous data+experts"); }
            { q4a_ik2 m = mug_sp; m.w_u.data = nullptr; m.w_u.experts = (const uint8_t *const *)((const uint8_t *)du_sp.ptr + 1);
              p03_ok = p03_ok && expect_reject(m, "misaligned experts pointer table"); }
            { q4a_ik2 m = mug_sp; m.w_u.expert_stride = sp_eb - 36u; p03_ok = p03_ok && expect_reject(m, "smaller than slice"); }
            { q4a_ik2 m = mug_sp; m.w_u.expert_stride = 0u; p03_ok = p03_ok && expect_reject(m, "smaller than slice"); }
            { q4a_ik2 m = mug_sp; m.w_u.expert_stride = (std::numeric_limits<uint64_t>::max() / 2u) & ~uint64_t{7u};
              p03_ok = p03_ok && expect_reject(m, "contiguous expert span overflow"); }
            // 6. alignment (pointer alignment & block alignment)
            { q4a_ik2 m = mug_sp; m.w_u.data = (const uint8_t *)du_sp.ptr + 1; p03_ok = p03_ok && expect_reject(m, "misaligned contiguous storage"); }
            if (wtype == q4::T_NVFP4) {
                q4a_ik2 m = mug_sp;
                m.E = E - 32; m.w_g.n_in = m.E; m.w_u.n_in = m.E;
                p03_ok = p03_ok && expect_reject(m, "NVFP4 block alignment mismatch");
            } else {
                q4a_ik2 m = mug_sp;
                m.E = E - 16; m.w_g.n_in = m.E; m.w_u.n_in = m.E;
                p03_ok = p03_ok && expect_reject(m, "Q8_0 block alignment mismatch");
            }
            // 7. n_expert bounds on grouped & ungrouped + ungrouped moe_down descriptor validation
            { q4a_ik2 m = mug_sp; m.n_expert = 0; p03_ok = p03_ok && expect_reject(m, "invalid shape"); }
            { q4a_ik2 m = mug_sp; m.n_expert = 257; p03_ok = p03_ok && expect_reject(m, "invalid shape"); }
            { q4a_ik2 m = mdg_sp; m.n_expert = 0; p03_ok = p03_ok && expect_reject(m, "invalid shape"); }
            { q4a_ik2 m = mur_sp; m.n_expert = -1; p03_ok = p03_ok && expect_reject(m, "invalid shape"); }
            { q4a_ik2 m = mdr_sp; m.n_expert = -1; p03_ok = p03_ok && expect_reject(m, "invalid shape"); }
            { q4a_ik2 m = mur_sp; m.w_u.n_out = NFF - 1; p03_ok = p03_ok && expect_reject(m, "dimension mismatch"); }
            { q4a_ik2 m = mdr_sp; m.w_d.n_out = E - 1; p03_ok = p03_ok && expect_reject(m, "dimension mismatch"); }
            std::snprintf(lbl, sizeof(lbl), "P0.3 split_wdesc_exact_reasons (%s)", tname);
            check_cond(lbl, p03_ok);

            // P0.3: Real w.experts device pointer table with a SELECTED expert entry set to nullptr,
            // PLUS invalid/omitted selections (-1 and NE) with pre-poisoned non-zero scratch!
            {
                std::vector<const uint8_t *> hg_ptrs(NE), hu_ptrs(NE), hd_ptrs(NE);
                for (int e = 0; e < NE; ++e) {
                    hg_ptrs[e] = (const uint8_t *)dg_sp.ptr + (uint64_t)e * sp_eb;
                    hu_ptrs[e] = (const uint8_t *)du_sp.ptr + (uint64_t)e * sp_eb;
                    hd_ptrs[e] = (const uint8_t *)dd.ptr + (uint64_t)e * d_eb;
                }
                const int null_ex = 2;
                hu_ptrs[null_ex] = nullptr;  // missing up expert entry
                hd_ptrs[null_ex] = nullptr;  // missing down expert entry
                DevMem dg_pt(*ops, launch, NE * sizeof(const uint8_t *)),
                       du_pt(*ops, launch, NE * sizeof(const uint8_t *)),
                       dd_pt(*ops, launch, NE * sizeof(const uint8_t *));
                dg_pt.upload(hg_ptrs.data(), NE * sizeof(const uint8_t *));
                du_pt.upload(hu_ptrs.data(), NE * sizeof(const uint8_t *));
                dd_pt.upload(hd_ptrs.data(), NE * sizeof(const uint8_t *));

                // Selection with valid, null_ex, and invalid (-1, NE) slots!
                const int T_inv = 4;
                const int ns_inv = T_inv * NEU;
                std::vector<int32_t> hsel_inv((size_t)ns_inv);
                for (int s = 0; s < ns_inv; ++s) hsel_inv[(size_t)s] = (s % 5 == 0) ? null_ex : (s % 7 == 0 ? -1 : (s % 11 == 0 ? NE : ((s % (NE - 1)) == null_ex ? 0 : (s % (NE - 1)))));
                hsel_inv[0] = null_ex;
                hsel_inv[1] = -1;
                hsel_inv[2] = NE;
                DevMem dsel_inv(*ops, launch, hsel_inv.size() * 4);
                dsel_inv.upload(hsel_inv.data(), hsel_inv.size() * 4);

                // Pre-poison act & down scratch with 12345.0f to verify omitted/null slots are ZEROED!
                std::vector<float> poison_act((size_t)ns_inv * NFF, 12345.0f);
                std::vector<float> poison_dn((size_t)ns_inv * E, 12345.0f);
                dact_ft.upload(poison_act.data(), poison_act.size() * 4);
                ddtmpt.upload(poison_dn.data(), poison_dn.size() * 4);

                q4a_ik2 mgi = mgt; mgi.T = T_inv; mgi.sel = (const int32_t *)dsel_inv.ptr;
                ops->ik2_ext(launch, mgi);

                q4a_ik2 mui = mug_sp; mui.T = T_inv;
                mui.w_g.data = nullptr; mui.w_g.experts = (const uint8_t *const *)dg_pt.ptr; mui.w_g.expert_stride = 0;
                mui.w_u.data = nullptr; mui.w_u.experts = (const uint8_t *const *)du_pt.ptr; mui.w_u.expert_stride = 0;
                ops->ik2_ext(launch, mui);

                q4a_ik2 mdi = mdg_sp; mdi.T = T_inv;
                mdi.w_d.data = nullptr; mdi.w_d.experts = (const uint8_t *const *)dd_pt.ptr; mdi.w_d.expert_stride = 0;
                ops->ik2_ext(launch, mdi);

                q4a_ik2 rci{}; rci.op = q4_ik2_moe_reduce_conv; rci.T = T_inv; rci.E = E; rci.k_used = NEU;
                rci.x = (const float *)ddtmpt.ptr; rci.out = (float *)dout_ft.ptr;
                ops->ik2_ext(launch, rci);

                // Also run ungrouped fallback with the same null_ex & invalid selections!
                dact_rt.upload(poison_act.data(), poison_act.size() * 4);
                q4a_ik2 muri = mui; muri.op = q4_ik2_moe_up; muri.fast_moe = 0;
                muri.sel = (const int32_t *)dsel_inv.ptr; muri.aux_ptr = nullptr; muri.out = (float *)dact_rt.ptr;
                ops->ik2_ext(launch, muri);
                q4a_ik2 mdri = mdi; mdri.op = q4_ik2_moe_down; mdri.fast_moe = 0;
                mdri.x = (const float *)dact_rt.ptr; mdri.sel = (const int32_t *)dsel_inv.ptr;
                mdri.aux_ptr = nullptr; mdri.out = (float *)dout_rt.ptr;
                ops->ik2_ext(launch, mdri);
                ops->sync(launch);

                std::vector<float> act_chk((size_t)ns_inv * NFF), dn_chk((size_t)ns_inv * E);
                std::vector<float> out_g((size_t)T_inv * E), out_r((size_t)T_inv * E);
                dact_ft.download(act_chk.data(), act_chk.size() * 4);
                ddtmpt.download(dn_chk.data(), dn_chk.size() * 4);
                dout_ft.download(out_g.data(), out_g.size() * 4);
                dout_rt.download(out_r.data(), out_r.size() * 4);
                ops->sync(launch);

                bool guard_ok = true;
                for (int s = 0; s < ns_inv; ++s) {
                    const int ex = hsel_inv[(size_t)s];
                    if (ex == null_ex || ex < 0 || ex >= NE) {
                        for (int r = 0; r < NFF; ++r) {
                            if (act_chk[(size_t)s * NFF + r] != 0.0f) guard_ok = false;
                        }
                        for (int c = 0; c < E; ++c) {
                            if (dn_chk[(size_t)s * E + c] != 0.0f) guard_ok = false;
                        }
                    }
                }
                double mr_g = std::numeric_limits<double>::infinity();
                const double ma_g = max_abs_diff(out_g, out_r, mr_g);
                guard_ok = guard_ok && std::isfinite(ma_g) && (ma_g <= 5e-3 || mr_g <= 1e-3);
                std::snprintf(lbl, sizeof(lbl), "P0.3 null_entry_and_invalid_sel (%s)", tname);
                check_cond(lbl, guard_ok);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4b. Negative & boundary gates (P0.1, P0.3, P1.4, P1.7, P1.8, P1.10, R2.1, R3.1, R3.2)
    // -------------------------------------------------------------------------
    {
        // R3.1: NVFP4 grouped occupancy invariance (C=1 vs C=2 vs C=3 vs C=4, T=9 vs 8+1 vs 4+3+2)!
        {
            const int E_o = 256, NFF_o = 128, NE_o = 8, K_o = 2, T9 = 9;
            const uint64_t rb_o = (uint64_t)(E_o / 64) * 36u;
            const uint64_t rb_d = (uint64_t)(NFF_o / 64) * 36u;
            const uint64_t gu_eb_o = (uint64_t)(2 * NFF_o) * rb_o;
            const uint64_t d_eb_o = (uint64_t)E_o * rb_d;
            std::vector<uint8_t> hgu_o, hd_o;
            fill_nvfp4(hgu_o, NE_o * 2 * NFF_o, E_o);
            fill_nvfp4(hd_o, NE_o * E_o, NFF_o);
            std::vector<float> hx_o((size_t)T9 * E_o), hwts_o((size_t)T9 * K_o, 0.5f);
            for (auto &v : hx_o) v = frand();
            // Every token routes to experts {3, 5} -> T=9 creates groups (4,4,1) per expert,
            // T=8 creates (4,4), T=1 creates (1), T=4 creates (4), T=3 creates (3), T=2 creates (2)!
            std::vector<int32_t> hsel_o((size_t)T9 * K_o);
            for (int t = 0; t < T9; ++t) { hsel_o[(size_t)t * 2 + 0] = 3; hsel_o[(size_t)t * 2 + 1] = 5; }

            DevMem dgu_o(*ops, launch, hgu_o.size()), dd_o(*ops, launch, hd_o.size()),
                   dx_o(*ops, launch, hx_o.size() * 4), dsel_o(*ops, launch, hsel_o.size() * 4),
                   dwts_o(*ops, launch, hwts_o.size() * 4), dgrp_o(*ops, launch, 641u * 4),
                   dact_o(*ops, launch, (size_t)T9 * K_o * NFF_o * 4),
                   ddtmp_o(*ops, launch, (size_t)T9 * K_o * E_o * 4),
                   dout_o(*ops, launch, (size_t)T9 * E_o * 4);
            dgu_o.upload(hgu_o.data(), hgu_o.size());
            dd_o.upload(hd_o.data(), hd_o.size());
            dx_o.upload(hx_o.data(), hx_o.size() * 4);
            dsel_o.upload(hsel_o.data(), hsel_o.size() * 4);
            dwts_o.upload(hwts_o.data(), hwts_o.size() * 4);

            q4_wdesc wgu_o{}; wgu_o.data = (const uint8_t *)dgu_o.ptr; wgu_o.type = q4::T_NVFP4;
            wgu_o.n_in = E_o; wgu_o.n_out = 2 * NFF_o; wgu_o.row_bytes = rb_o; wgu_o.expert_stride = gu_eb_o;
            q4_wdesc wd_o{}; wd_o.data = (const uint8_t *)dd_o.ptr; wd_o.type = q4::T_NVFP4;
            wd_o.n_in = NFF_o; wd_o.n_out = E_o; wd_o.row_bytes = rb_d; wd_o.expert_stride = d_eb_o;

            auto run_nvfp4_chunk = [&](int t0, int tc, std::vector<float> &act_out, std::vector<float> &red_out) {
                q4a_ik2 mg{}; mg.op = q4_ik2_moe_group; mg.T = tc; mg.n_expert = NE_o; mg.k_used = K_o;
                mg.sel = (const int32_t *)dsel_o.ptr + (size_t)t0 * K_o; mg.aux_out = dgrp_o.ptr;
                ops->ik2_ext(launch, mg);
                q4a_ik2 mu{}; mu.op = q4_ik2_moe_up_grouped; mu.T = tc; mu.E = E_o; mu.n_ff = NFF_o;
                mu.n_expert = NE_o; mu.k_used = K_o; mu.gate_cap = 15.0f; mu.up_cap = 15.0f;
                mu.x = (const float *)dx_o.ptr + (size_t)t0 * E_o; mu.aux_ptr = dgrp_o.ptr;
                mu.out = (float *)dact_o.ptr; mu.w_gu = wgu_o;
                ops->ik2_ext(launch, mu);
                q4a_ik2 md{}; md.op = q4_ik2_moe_down_grouped; md.T = tc; md.E = E_o; md.n_ff = NFF_o;
                md.n_expert = NE_o; md.k_used = K_o; md.x = (const float *)dact_o.ptr;
                md.aux_ptr = dgrp_o.ptr; md.wts = (const float *)dwts_o.ptr + (size_t)t0 * K_o;
                md.w_d = wd_o; md.out = (float *)ddtmp_o.ptr;
                ops->ik2_ext(launch, md);
                q4a_ik2 rc{}; rc.op = q4_ik2_moe_reduce_conv; rc.T = tc; rc.E = E_o; rc.k_used = K_o;
                rc.x = (const float *)ddtmp_o.ptr; rc.out = (float *)dout_o.ptr;
                ops->ik2_ext(launch, rc);
                std::vector<float> a_loc((size_t)tc * K_o * NFF_o), r_loc((size_t)tc * E_o);
                dact_o.download(a_loc.data(), a_loc.size() * 4);
                dout_o.download(r_loc.data(), r_loc.size() * 4);
                ops->sync(launch);
                std::memcpy(act_out.data() + (size_t)t0 * K_o * NFF_o, a_loc.data(), a_loc.size() * 4);
                std::memcpy(red_out.data() + (size_t)t0 * E_o, r_loc.data(), r_loc.size() * 4);
            };
            std::vector<float> act_9((size_t)T9 * K_o * NFF_o), red_9((size_t)T9 * E_o);
            std::vector<float> act_81(act_9.size()), red_81(red_9.size());
            std::vector<float> act_432(act_9.size()), red_432(red_9.size());
            run_nvfp4_chunk(0, 9, act_9, red_9);
            run_nvfp4_chunk(0, 8, act_81, red_81);
            run_nvfp4_chunk(8, 1, act_81, red_81);
            run_nvfp4_chunk(0, 4, act_432, red_432);
            run_nvfp4_chunk(4, 3, act_432, red_432);
            run_nvfp4_chunk(7, 2, act_432, red_432);
            const bool r31_ok =
                (std::memcmp(act_9.data(), act_81.data(), act_9.size() * 4) == 0) &&
                (std::memcmp(red_9.data(), red_81.data(), red_9.size() * 4) == 0) &&
                (std::memcmp(act_9.data(), act_432.data(), act_9.size() * 4) == 0) &&
                (std::memcmp(red_9.data(), red_432.data(), red_9.size() * 4) == 0);
            check_cond("R3.1_nvfp4_grp_occupancy_bitexact", r31_ok);
        }

        // P0.3: ExpertPool::prepare_disk_experts transactional rollback on tensor-2 copy failure + clean retry!
        {
            const int E_p = 64, NFF_p = 64, NE_p = 4;
            std::vector<uint8_t> hg_p, hu_p, hd_p;
            fill_q8_0(hg_p, NE_p * NFF_p, E_p);
            fill_q8_0(hu_p, NE_p * NFF_p, E_p);
            fill_q8_0(hd_p, NE_p * E_p, NFF_p);
            auto mk_t = [](const char *nm, uint64_t n0, uint64_t n1, uint64_t n2, const std::vector<uint8_t> &b) {
                q4::gguf_tensor t{}; t.name = nm; t.type = q4::T_Q8_0; t.n_dims = 3;
                t.ne[0] = n0; t.ne[1] = n1; t.ne[2] = n2; t.data = b.data(); t.nbytes = b.size();
                return t;
            };
            auto tg_p = mk_t("g", E_p, NFF_p, NE_p, hg_p);
            auto tu_p = mk_t("u", E_p, NFF_p, NE_p, hu_p);
            auto td_p = mk_t("d", NFF_p, E_p, NE_p, hd_p);
            FaultInjectIk2Ops fops_disk(*ops);
            maya::exec::ExpertPool disk_pool;
            const uint32_t dgid = disk_pool.register_group(0, NE_p, {&tg_p, &tu_p, &td_p});
            // Tiny VRAM & RAM budgets (1 byte each) force all experts to Disk tier!
            disk_pool.finalize(fops_disk, local_dev, launch, 0, {}, 1u, 1u);
            const int32_t sel_d[1] = {1};
            bool stage_threw = false;
            bool retry_ok = false;
            if (!disk_pool.all_gpu_accessible(dgid)) {
                fops_disk.reset_faults();
                fops_disk.fail_copy_on_call = 2;  // fail tensor 2 copy AFTER tensor 1 copies!
                try {
                    disk_pool.prepare_disk_experts(fops_disk, launch, dgid, sel_d, 1);
                } catch (const std::exception &) {
                    stage_threw = true;
                }
                // Verify device pointer table for tensor 0 and tensor 1 remain nullptr after failed staging!
                const auto wd0 = disk_pool.wdesc(dgid, 0);
                const auto wd1 = disk_pool.wdesc(dgid, 1);
                const auto wd2 = disk_pool.wdesc(dgid, 2);
                std::vector<const uint8_t *> p0(NE_p), p1(NE_p), p2(NE_p);
                ops->copy(launch, p0.data(), wd0.experts, NE_p * sizeof(const uint8_t *));
                ops->copy(launch, p1.data(), wd1.experts, NE_p * sizeof(const uint8_t *));
                ops->copy(launch, p2.data(), wd2.experts, NE_p * sizeof(const uint8_t *));
                ops->sync(launch);
                const bool reverted = (p0[1] == nullptr && p1[1] == nullptr && p2[1] == nullptr);

                // Retry without fault: MUST re-stage ALL 3 tensors and publish non-null device pointers!
                fops_disk.reset_faults();
                disk_pool.prepare_disk_experts(fops_disk, launch, dgid, sel_d, 1);
                ops->copy(launch, p0.data(), wd0.experts, NE_p * sizeof(const uint8_t *));
                ops->copy(launch, p1.data(), wd1.experts, NE_p * sizeof(const uint8_t *));
                ops->copy(launch, p2.data(), wd2.experts, NE_p * sizeof(const uint8_t *));
                ops->sync(launch);
                retry_ok = stage_threw && reverted && (p0[1] != nullptr && p1[1] != nullptr && p2[1] != nullptr);
            } else {
                retry_ok = true;
            }
            disk_pool.release();
            check_cond("P0.3_disk_stage_fail_revert_retry", retry_ok);
        }

        // R3.2: Launch grid dimension checked in int64_t against device maxGridSize!
        {
            DevMem dlim(*ops, launch, 128u * 36u * 2u);
            q4a_ik2 m_lim{};
            m_lim.op = q4_ik2_moe_up;
            m_lim.T = 70000;  // exceeds maxGridSize[1] = 65535 on CUDA!
            m_lim.k_used = 1;
            m_lim.E = 64;
            m_lim.n_ff = 64;
            m_lim.n_expert = 2;
            m_lim.x = (const float *)dlim.ptr;
            m_lim.sel = (const int32_t *)dlim.ptr;
            m_lim.out = (float *)dlim.ptr;
            m_lim.w_gu.data = (const uint8_t *)dlim.ptr;
            m_lim.w_gu.type = q4::T_NVFP4;
            m_lim.w_gu.n_in = 64;
            m_lim.w_gu.n_out = 128;
            m_lim.w_gu.row_bytes = 36u;
            m_lim.w_gu.expert_stride = 128u * 36u;
            bool r32_ok = false;
            try {
                ops->ik2_ext(launch, m_lim);
            } catch (const std::exception &ex) {
                r32_ok = (std::string(ex.what()).find("exceeds device limit") != std::string::npos);
            }
            check_cond("R3.2_grid_dim_limit_check", r32_ok);
        }
        // NaN/Inf self-test: max_abs_diff must return non-finite for both ma and mr.
        std::vector<float> v_ok = {1.0f, 2.0f, 3.0f};
        std::vector<float> v_nan = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
        std::vector<float> v_inf = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
        double mr_nan = 0.0, mr_inf = 0.0;
        const double ma_nan = max_abs_diff(v_nan, v_ok, mr_nan);
        const double ma_inf = max_abs_diff(v_inf, v_ok, mr_inf);
        check_cond("nan_inf_rejection_selftest",
                   !std::isfinite(ma_nan) && !std::isfinite(mr_nan) &&
                       !std::isfinite(ma_inf) && !std::isfinite(mr_inf));

        // P1.4: Exact 8,192 slot acceptance (full grouped pipeline + reducer parity), 8,193 rejection,
        // and signed 32-bit overflow rejection across ALL 4 ops (incl. moe_reduce_conv!).
        {
            const int E_s = 64, NFF_s = 64, NE_s = 16, K_s = 8, T_max = 1024;  // 1024 * 8 == 8192 exact!
            const int n_slots_8k = T_max * K_s;
            const uint64_t rb_s = (uint64_t)(E_s / 64) * 36u;
            const uint64_t gu_eb_s = (uint64_t)(2 * NFF_s) * rb_s;
            const uint64_t d_eb_s  = (uint64_t)E_s * rb_s;
            std::vector<uint8_t> hgu_s, hd_s;
            fill_nvfp4(hgu_s, NE_s * 2 * NFF_s, E_s);
            fill_nvfp4(hd_s, NE_s * E_s, NFF_s);
            std::vector<float> hx_s((size_t)T_max * E_s), hwts_s((size_t)n_slots_8k, 1.0f / K_s);
            std::vector<int32_t> hsel_s((size_t)n_slots_8k);
            for (auto &v : hx_s) v = frand();
            for (int t = 0; t < T_max; ++t) {
                for (int k = 0; k < K_s; ++k) hsel_s[(size_t)(t * K_s + k)] = (t * 5 + k * 2) % NE_s;
            }
            const size_t grp_ints_8k = 1u + 6u * (size_t)n_slots_8k;
            DevMem dgu_s(*ops, launch, hgu_s.size()), dd_s(*ops, launch, hd_s.size()),
                   dx_s(*ops, launch, hx_s.size() * 4), dsel_s(*ops, launch, hsel_s.size() * 4),
                   dwts_s(*ops, launch, hwts_s.size() * 4), dgrp_s(*ops, launch, grp_ints_8k * 4),
                   dact_fs(*ops, launch, (size_t)n_slots_8k * NFF_s * 4),
                   dact_rs(*ops, launch, (size_t)n_slots_8k * NFF_s * 4),
                   ddtmp_s(*ops, launch, (size_t)n_slots_8k * E_s * 4),
                   dout_fs(*ops, launch, (size_t)T_max * E_s * 4),
                   dout_rs(*ops, launch, (size_t)T_max * E_s * 4);
            dgu_s.upload(hgu_s.data(), hgu_s.size());
            dd_s.upload(hd_s.data(), hd_s.size());
            dx_s.upload(hx_s.data(), hx_s.size() * 4);
            dsel_s.upload(hsel_s.data(), hsel_s.size() * 4);
            dwts_s.upload(hwts_s.data(), hwts_s.size() * 4);

            q4_wdesc wgu_s{};
            wgu_s.data = (const uint8_t *)dgu_s.ptr; wgu_s.type = q4::T_NVFP4;
            wgu_s.n_in = E_s; wgu_s.n_out = 2 * NFF_s; wgu_s.row_bytes = rb_s; wgu_s.expert_stride = gu_eb_s;
            q4_wdesc wd_s{};
            wd_s.data = (const uint8_t *)dd_s.ptr; wd_s.type = q4::T_NVFP4;
            wd_s.n_in = NFF_s; wd_s.n_out = E_s; wd_s.row_bytes = rb_s; wd_s.expert_stride = d_eb_s;

            q4a_ik2 mg8{}; mg8.op = q4_ik2_moe_group; mg8.T = T_max; mg8.n_expert = NE_s; mg8.k_used = K_s;
            mg8.sel = (const int32_t *)dsel_s.ptr; mg8.aux_out = dgrp_s.ptr;
            ops->ik2_ext(launch, mg8);
            std::vector<int32_t> hmeta_8k(grp_ints_8k);
            dgrp_s.download(hmeta_8k.data(), grp_ints_8k * 4);
            ops->sync(launch);
            const bool cov_8k = verify_moe_group_meta(hmeta_8k, hsel_s, n_slots_8k, NE_s);

            q4a_ik2 mug8{}; mug8.op = q4_ik2_moe_up_grouped; mug8.T = T_max; mug8.E = E_s; mug8.n_ff = NFF_s;
            mug8.n_expert = NE_s; mug8.k_used = K_s; mug8.gate_cap = 15.0f; mug8.up_cap = 15.0f;
            mug8.x = (const float *)dx_s.ptr; mug8.aux_ptr = dgrp_s.ptr; mug8.out = (float *)dact_fs.ptr;
            mug8.w_gu = wgu_s;
            ops->ik2_ext(launch, mug8);

            q4a_ik2 mdg8{}; mdg8.op = q4_ik2_moe_down_grouped; mdg8.T = T_max; mdg8.E = E_s; mdg8.n_ff = NFF_s;
            mdg8.n_expert = NE_s; mdg8.k_used = K_s; mdg8.x = (const float *)dact_fs.ptr;
            mdg8.aux_ptr = dgrp_s.ptr; mdg8.wts = (const float *)dwts_s.ptr; mdg8.w_d = wd_s;
            mdg8.out = (float *)ddtmp_s.ptr;
            ops->ik2_ext(launch, mdg8);

            q4a_ik2 rc8{}; rc8.op = q4_ik2_moe_reduce_conv; rc8.T = T_max; rc8.E = E_s; rc8.k_used = K_s;
            rc8.x = (const float *)ddtmp_s.ptr; rc8.out = (float *)dout_fs.ptr;
            ops->ik2_ext(launch, rc8);

            // Ungrouped reference for 8,192 slots
            q4a_ik2 mur8 = mug8; mur8.op = q4_ik2_moe_up; mur8.fast_moe = 0; mur8.aux_ptr = nullptr;
            mur8.sel = (const int32_t *)dsel_s.ptr; mur8.out = (float *)dact_rs.ptr;
            ops->ik2_ext(launch, mur8);
            q4a_ik2 mdr8 = mdg8; mdr8.op = q4_ik2_moe_down; mdr8.fast_moe = 0; mdr8.aux_ptr = nullptr;
            mdr8.x = (const float *)dact_rs.ptr; mdr8.sel = (const int32_t *)dsel_s.ptr; mdr8.out = (float *)dout_rs.ptr;
            ops->ik2_ext(launch, mdr8);
            ops->sync(launch);

            std::vector<float> got8((size_t)T_max * E_s), ref8((size_t)T_max * E_s);
            dout_fs.download(got8.data(), got8.size() * 4);
            dout_rs.download(ref8.data(), ref8.size() * 4);
            ops->sync(launch);
            double mr8 = std::numeric_limits<double>::infinity();
            const double ma8 = max_abs_diff(got8, ref8, mr8);
            check_cond("P1.4_8192_slots_exact_accept_parity", cov_8k && std::isfinite(ma8) && (ma8 <= 5e-3 || mr8 <= 1e-3));

            // 8,193 slots (2731 * 3 == 8193) and int32 overflow (65536 * 65536) rejected on ALL 4 ops!
            auto throws_on = [&](q4a_ik2 a) -> bool {
                try { ops->ik2_ext(launch, a); return false; } catch (const std::exception &) { return true; }
            };
            bool rej_8193 = true, rej_ovf = true;
            for (q4a_ik2 base : {mg8, mug8, mdg8, rc8}) {
                q4a_ik2 a8193 = base; a8193.T = 2731; a8193.k_used = 3;
                rej_8193 = rej_8193 && throws_on(a8193);
                q4a_ik2 aovf = base; aovf.T = 65536; aovf.k_used = 65536;
                rej_ovf = rej_ovf && throws_on(aovf);
            }
            check_cond("P1.4_reject_8193_and_int32_ovf_all4", rej_8193 && rej_ovf);
        }

        // P0.1: Non-multiple-of-8 n_out Q4_K boundary + canary guard test
        bool odd_nout_ok = true;
        for (int odd_n : {259, 263}) {
            const int Kq = 512;
            const size_t rb = (size_t)(Kq / 256) * 144u;
            std::vector<uint8_t> hw((size_t)odd_n * rb, 0x33u);
            const uint16_t d16 = f32_to_f16(0.01f);
            for (size_t b = 0; b < hw.size() / 144u; ++b) {
                std::memcpy(hw.data() + b * 144u, &d16, 2);
                std::memcpy(hw.data() + b * 144u + 2, &d16, 2);
            }
            std::vector<float> hx(8u * (size_t)Kq);
            for (auto &v : hx) v = frand();
            const size_t canary_n = 16u;
            const float canary_v = -2048.5f;
            DevMem dw(*ops, launch, hw.size()), dx(*ops, launch, hx.size() * 4),
                   dy(*ops, launch, (8u * (size_t)odd_n + canary_n) * 4);
            dw.upload(hw.data(), hw.size());
            dx.upload(hx.data(), hx.size() * 4);
            q4_launch lm = launch;
            lm.mode.fast = true; lm.mode.any_fast = true; lm.mode.fast_cls = q4fast_experts;
            for (int T : {1, 4, 5, 7, 8}) {
                std::vector<float> init((size_t)T * (size_t)odd_n + canary_n, canary_v);
                dy.upload(init.data(), init.size() * 4);
                q4a_mm mm{};
                mm.w.data = (const uint8_t *)dw.ptr; mm.w.type = q4::T_Q4_K;
                mm.w.n_in = Kq; mm.w.n_out = odd_n; mm.w.row_bytes = rb;
                mm.x = (const float *)dx.ptr; mm.ldx = Kq;
                mm.y = (float *)dy.ptr; mm.ldy = odd_n; mm.T = T;
                ops->mm(lm, mm);
                std::vector<float> got(init.size(), 0.0f);
                dy.download(got.data(), got.size() * 4);
                ops->sync(lm);
                for (size_t i = 0; i < (size_t)T * (size_t)odd_n; ++i) {
                    if (!std::isfinite(got[i])) odd_nout_ok = false;
                }
                for (size_t c = 0; c < canary_n; ++c) {
                    if (got[(size_t)T * (size_t)odd_n + c] != canary_v) odd_nout_ok = false;
                }
            }
        }
        check_cond("q4k_non_mult8_nout_canary", odd_nout_ok);

        // P1.8: Test the REAL production DSpark confidence policy in gpu_model.cpp (zero duplicated copy!)
#if defined(__linux__) || defined(__APPLE__)
        {
            auto set_or_unset = [](const char *k, const char *v) {
                if (v) setenv(k, v, 1);
                else unsetenv(k);
            };
            const char *old_mid = std::getenv("MAYA_DSPARK_MID_SYNC");
            const char *old_min = std::getenv("MAYA_DSPARK_MIN_P");
            const char *old_cum = std::getenv("MAYA_DSPARK_CUM_P");
            const std::string s_mid = old_mid ? old_mid : "";
            const std::string s_min = old_min ? old_min : "";
            const std::string s_cum = old_cum ? old_cum : "";
            const bool h_mid = (old_mid != nullptr), h_min = (old_min != nullptr), h_cum = (old_cum != nullptr);

            bool pol_ok = true;
            // 1. Default MID_SYNC=0: CUM_P ignored mid-step, MIN_P governs accepted==1 hysteresis.
            set_or_unset("MAYA_DSPARK_MID_SYNC", "0");
            set_or_unset("MAYA_DSPARK_MIN_P", "0.70");
            set_or_unset("MAYA_DSPARK_CUM_P", "0.99");
            const auto c1 = maya::e2e::dspark_parse_confidence_env();
            const float cf1[4] = {0.50f, 0.50f, 0.50f, 0.50f};
            uint32_t ad = 4, cm = 0, pl = 0;
            const uint32_t ne1 = maya::e2e::dspark_prune_draft_count(cf1, 4u, c1);
            maya::e2e::dspark_update_auto_drafts(1u, cf1, ne1, 2u, 4u, c1, ad, cm, pl);
            pol_ok = pol_ok && (!c1.mid_sync_prune) && std::fabs(c1.p_min_thr - 0.70f) < 1e-6f &&
                     (ne1 == 4u) && (ad == 2u);

            // 2. MID_SYNC=1: both MIN_P and CUM_P prune mid-step (0.80 ok, 0.80*0.60=0.48 < 0.50 -> 1).
            set_or_unset("MAYA_DSPARK_MID_SYNC", "1");
            set_or_unset("MAYA_DSPARK_MIN_P", "0.60");
            set_or_unset("MAYA_DSPARK_CUM_P", "0.50");
            const auto c2 = maya::e2e::dspark_parse_confidence_env();
            const float cf2[4] = {0.80f, 0.60f, 0.90f, 0.90f};
            const uint32_t ne2 = maya::e2e::dspark_prune_draft_count(cf2, 4u, c2);
            maya::e2e::dspark_update_auto_drafts(1u, cf2, ne2, 2u, 4u, c2, ad, cm, pl);
            pol_ok = pol_ok && c2.mid_sync_prune && (ne2 == 1u) && (ad == 4u);

            // 3. Reject trailing junk ("0.1junk", "0.2junk", "1junk"), NaN, out-of-range -> defaults!
            set_or_unset("MAYA_DSPARK_MID_SYNC", "1junk");
            set_or_unset("MAYA_DSPARK_MIN_P", "0.1junk");
            set_or_unset("MAYA_DSPARK_CUM_P", "0.2junk");
            const auto c_junk = maya::e2e::dspark_parse_confidence_env();
            pol_ok = pol_ok && (!c_junk.mid_sync_prune) &&
                     std::fabs(c_junk.p_min_thr - 0.65f) < 1e-6f &&
                     std::fabs(c_junk.cum_min_thr - 0.40f) < 1e-6f;

            set_or_unset("MAYA_DSPARK_MID_SYNC", "1");
            set_or_unset("MAYA_DSPARK_MIN_P", "nan");
            set_or_unset("MAYA_DSPARK_CUM_P", "2.5");
            const auto c3 = maya::e2e::dspark_parse_confidence_env();
            const float cf3[4] = {0.70f, 0.65f, 0.80f, 0.80f};
            const uint32_t ne3 = maya::e2e::dspark_prune_draft_count(cf3, 4u, c3);
            pol_ok = pol_ok && std::fabs(c3.p_min_thr - 0.65f) < 1e-6f &&
                     std::fabs(c3.cum_min_thr - 0.40f) < 1e-6f && (ne3 == 2u);

            // 4. Consecutive 0-accept misses trigger plain_left=3; full acceptance restores hi.
            cm = 0; pl = 0; ad = 4;
            for (int r = 0; r < 3; ++r) maya::e2e::dspark_update_auto_drafts(0u, cf3, 4u, 2u, 4u, c3, ad, cm, pl);
            pol_ok = pol_ok && (ad == 2u) && (pl == 3u) && (cm == 0u);
            maya::e2e::dspark_update_auto_drafts(4u, cf3, 4u, 2u, 4u, c3, ad, cm, pl);
            pol_ok = pol_ok && (ad == 4u) && (cm == 0u);

            set_or_unset("MAYA_DSPARK_MID_SYNC", h_mid ? s_mid.c_str() : nullptr);
            set_or_unset("MAYA_DSPARK_MIN_P", h_min ? s_min.c_str() : nullptr);
            set_or_unset("MAYA_DSPARK_CUM_P", h_cum ? s_cum.c_str() : nullptr);
            check_cond("P1.8_prod_dspark_policy_endptr", pol_ok);
        }
#endif

        // Live gpu_model gates for P1.7 (failed attach cleanup + retry), P1.8 (eager vs replayed
        // across MID_SYNC=0/1, short budgets, invalid env, full acceptance, every rejection/rollback
        // position comparing IDs, position, and state history), and R2.1 (Q4_K skips grouped scratch).
        {
            const auto tmp_dir = std::filesystem::temp_directory_path() /
                                 ("maya_ik2_r3_gate_" + std::to_string(dev_idx) + "_" +
                                  std::to_string(static_cast<unsigned long long>(
                                      std::chrono::steady_clock::now().time_since_epoch().count())));
            std::filesystem::create_directories(tmp_dir);

            // (a) P1.7 & P1.8 on synthetic ik2 + DSpark (block_size=5 -> up to 4 drafts)
            const std::string ik2_p   = build_synth_ik2_gguf(tmp_dir / "ik2.gguf", q4::T_NVFP4, 64u, 64u);
            const std::string ds_good = build_synth_dspark_gguf(tmp_dir / "ds_good.gguf", 64u, 5u, false);
            const std::string ds_seq  = build_synth_dspark_gguf(tmp_dir / "ds_seq.gguf", 64u, 5u, false, true);
            const std::string ik2_p17 = build_synth_ik2_gguf(tmp_dir / "ik2_p17.gguf", q4::T_NVFP4, 64u, 64u, 2);
            const uint32_t prompt[4]  = {1u, 5u, 11u, 19u};

            // Independent greedy (target-only, no drafter) reference helper for P1.7/P1.8/P1.9!
            auto run_greedy_ref = [&](const std::string &m_path, uint32_t n_decode_after_pf,
                                      std::vector<uint32_t> &ids_out, uint32_t &pos_out,
                                      std::vector<uint8_t> &state_out) {
                Ik2LiveGuard gm(open_ik2_fixture(m_path, *ops, local_dev, false));
                maya::e2e::ik2_live_set_graph(gm.h, false);
                auto pf = maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                uint32_t cur = (uint32_t)(std::max_element(pf.begin(), pf.end()) - pf.begin());
                ids_out.clear();
                ids_out.push_back(cur);
                for (uint32_t i = 0; i < n_decode_after_pf; ++i) {
                    cur = maya::e2e::ik2_live_forward_argmax(gm.h, cur);
                    ids_out.push_back(cur);
                }
                pos_out = maya::e2e::ik2_live_position(gm.h);
                maya::e2e::ik2_live_save_state(gm.h, state_out);
            };

            // P1.7: Start at position 0 with a VALID DSpark file; fail (1) the targeted 4th conv-rec
            // allocation (d_ik2_fp_rec) and (2) the final wait (sync) separately; verify baseline cleanup
            // (including conv-rec records & unfinalized expert pool), then same-size retry with rejection
            // and independent baseline history comparison!
            {
                // Independent clean baseline for ik2_p17 + ds_seq (acc_target=2 -> rejection + rollback!)
                std::vector<uint32_t> base_ids;
                uint32_t base_pos = 0;
                std::vector<uint8_t> base_state;
                {
                    Ik2LiveGuard gm(open_ik2_fixture(ik2_p17, *ops, local_dev, false));
                    maya::e2e::ik2_live_attach_dspark(gm.h, ds_seq);
                    auto pf = maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                    uint32_t cur = (uint32_t)(std::max_element(pf.begin(), pf.end()) - pf.begin());
                    auto sr = maya::e2e::ik2_live_dspark_step(gm.h, cur, 4u);
                    for (uint32_t j = 0; j < sr.emitted_count; ++j) base_ids.push_back(sr.emitted[j]);
                    base_ids.push_back(maya::e2e::ik2_live_forward_argmax(gm.h, sr.emitted[sr.emitted_count - 1u]));
                    base_pos = maya::e2e::ik2_live_position(gm.h);
                    maya::e2e::ik2_live_save_state(gm.h, base_state);
                }

                // (1) Targeted 4th conv-rec allocation failure at position 0 (baseline preloaded via forward+reset)
                bool alloc4_ok = false;
                {
                    FaultInjectIk2Ops fops(*ops);
                    Ik2LiveGuard gm(open_ik2_fixture(ik2_p17, fops, local_dev, false));
                    (void)maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                    maya::e2e::ik2_live_reset(gm.h);  // position == 0!
                    const size_t rec_bytes = (3u + 5u) * 64u * sizeof(float);  // (taps-1 + B) * E * 4 = 2048B
                    auto trigger_alloc4 = [&]() -> std::pair<bool, maya::e2e::Ik2LiveStats> {
                        fops.reset_faults();
                        fops.fail_alloc_match_bytes = rec_bytes;
                        fops.fail_alloc_on_hit      = 4;  // 4th conv-rec alloc (d_ik2_fp_rec)!
                        bool threw = false;
                        try { maya::e2e::ik2_live_attach_dspark(gm.h, ds_seq); } catch (const std::exception &ex) {
                            threw = (std::string(ex.what()).find("injected targeted device alloc failure") != std::string::npos);
                        }
                        return {threw, maya::e2e::ik2_live_stats(gm.h)};
                    };
                    const auto [threw1, st_fail1] = trigger_alloc4();
                    const int hits1 = fops.alloc_match_hits;
                    const auto [threw2, st_fail2] = trigger_alloc4();
                    const int hits2 = fops.alloc_match_hits;
                    // Verify zero conv-rec records remain attached, expert pool unfinalized,
                    // and repeating the exact 4th-alloc failure leaks 0 device allocations!
                    const bool clean_ok = threw1 && threw2 && (hits1 == 4) && (hits2 == 4) &&
                                          !maya::e2e::ik2_live_has_dspark(gm.h) &&
                                          (st_fail1.dspark_weight_bytes_gpu == 0u) &&
                                          (st_fail1.ik2_conv_rec_bytes == 0u) &&
                                          !st_fail1.expert_pool_finalized &&
                                          (st_fail2.ik2_conv_rec_bytes == 0u) &&
                                          !st_fail2.expert_pool_finalized &&
                                          (st_fail2.live_device_allocs == st_fail1.live_device_allocs);
                    fops.reset_faults();
                    maya::e2e::ik2_live_attach_dspark(gm.h, ds_seq);  // same-size retry!
                    auto pf = maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                    uint32_t cur = (uint32_t)(std::max_element(pf.begin(), pf.end()) - pf.begin());
                    auto sr = maya::e2e::ik2_live_dspark_step(gm.h, cur, 4u);
                    std::vector<uint32_t> got_ids;
                    for (uint32_t j = 0; j < sr.emitted_count; ++j) got_ids.push_back(sr.emitted[j]);
                    got_ids.push_back(maya::e2e::ik2_live_forward_argmax(gm.h, sr.emitted[sr.emitted_count - 1u]));
                    std::vector<uint8_t> got_state;
                    maya::e2e::ik2_live_save_state(gm.h, got_state);
                    alloc4_ok = clean_ok && maya::e2e::ik2_live_has_dspark(gm.h) &&
                                (sr.proposed == 4u && sr.accepted == 2u) &&
                                (got_ids == base_ids) &&
                                (maya::e2e::ik2_live_position(gm.h) == base_pos) &&
                                (got_state == base_state);
                }

                // (2) Final-wait (sync) failure at position 0 on a FRESH model (unpreloaded):
                // verify !has_dspark, dspark_weight_bytes_gpu==0, ik2_conv_rec_bytes==0,
                // !expert_pool_finalized, zero leaks on repeat, then same-size retry!
                bool final_sync_ok = false;
                {
                    int attach_sync_count = 0;
                    {
                        FaultInjectIk2Ops probe_ops(*ops);
                        Ik2LiveGuard probe_gm(open_ik2_fixture(ik2_p17, probe_ops, local_dev, false));
                        probe_ops.reset_faults();
                        maya::e2e::ik2_live_attach_dspark(probe_gm.h, ds_seq);
                        attach_sync_count = probe_ops.sync_calls;
                    }
                    FaultInjectIk2Ops fops(*ops);
                    Ik2LiveGuard gm(open_ik2_fixture(ik2_p17, fops, local_dev, false));
                    auto trigger_sync_fail = [&]() -> std::pair<bool, maya::e2e::Ik2LiveStats> {
                        fops.reset_faults();
                        fops.fail_sync_on_call = attach_sync_count;  // fail the FINAL dev_ops_->sync(launch_)!
                        bool threw = false;
                        try { maya::e2e::ik2_live_attach_dspark(gm.h, ds_seq); } catch (const std::exception &ex) {
                            threw = (std::string(ex.what()).find("injected final sync failure") != std::string::npos);
                        }
                        return {threw, maya::e2e::ik2_live_stats(gm.h)};
                    };
                    const auto [threw1, st_fail1] = trigger_sync_fail();
                    const auto [threw2, st_fail2] = trigger_sync_fail();
                    const bool clean_ok = (attach_sync_count >= 1) && threw1 && threw2 &&
                                          !maya::e2e::ik2_live_has_dspark(gm.h) &&
                                          (st_fail1.dspark_weight_bytes_gpu == 0u) &&
                                          (st_fail1.ik2_conv_rec_bytes == 0u) &&
                                          !st_fail1.expert_pool_finalized &&
                                          (st_fail2.ik2_conv_rec_bytes == 0u) &&
                                          !st_fail2.expert_pool_finalized &&
                                          (st_fail2.live_device_allocs == st_fail1.live_device_allocs);
                    fops.reset_faults();
                    maya::e2e::ik2_live_attach_dspark(gm.h, ds_seq);  // same-size retry!
                    auto pf = maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                    uint32_t cur = (uint32_t)(std::max_element(pf.begin(), pf.end()) - pf.begin());
                    auto sr = maya::e2e::ik2_live_dspark_step(gm.h, cur, 4u);
                    std::vector<uint32_t> got_ids;
                    for (uint32_t j = 0; j < sr.emitted_count; ++j) got_ids.push_back(sr.emitted[j]);
                    got_ids.push_back(maya::e2e::ik2_live_forward_argmax(gm.h, sr.emitted[sr.emitted_count - 1u]));
                    std::vector<uint8_t> got_state;
                    maya::e2e::ik2_live_save_state(gm.h, got_state);
                    final_sync_ok = clean_ok && maya::e2e::ik2_live_has_dspark(gm.h) &&
                                    (sr.proposed == 4u && sr.accepted == 2u) &&
                                    (got_ids == base_ids) &&
                                    (maya::e2e::ik2_live_position(gm.h) == base_pos) &&
                                    (got_state == base_state);
                }
                check_cond("P1.7_targeted_alloc4_and_final_sync_retry", alloc4_ok && final_sync_ok);
            }

            // P1.8 & P1.9: Live eager vs replayed vs FULL GREEDY REFERENCE across MID_SYNC=0/1,
            // invalid env, short budgets, full acceptance, every rejection/rollback position,
            // asserting SEPARATE propose & verify graph replay counts (incl. rollback loop)!
            {
                auto run_dspark_trace = [&](const std::string &m_path, const std::string &d_path,
                                            bool graph_on, const char *mid_s, const char *min_s,
                                            const char *cum_s, uint32_t budget,
                                            std::vector<uint32_t> &ids_out, uint32_t &pos_out,
                                            std::vector<uint8_t> &state_out,
                                            uint64_t &prop_replays_out, uint64_t &ver_replays_out,
                                            bool &saw_full_acc) {
#if defined(__linux__) || defined(__APPLE__)
                    if (mid_s) setenv("MAYA_DSPARK_MID_SYNC", mid_s, 1); else unsetenv("MAYA_DSPARK_MID_SYNC");
                    if (min_s) setenv("MAYA_DSPARK_MIN_P", min_s, 1); else unsetenv("MAYA_DSPARK_MIN_P");
                    if (cum_s) setenv("MAYA_DSPARK_CUM_P", cum_s, 1); else unsetenv("MAYA_DSPARK_CUM_P");
#endif
                    Ik2LiveGuard gm(open_ik2_fixture(m_path, *ops, local_dev, false));
                    maya::e2e::ik2_live_attach_dspark(gm.h, d_path);
                    maya::e2e::ik2_live_set_graph(gm.h, graph_on);
                    if (graph_on) {
                        maya::e2e::ik2_live_reset(gm.h);
                        auto wp = maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                        uint32_t wt = (uint32_t)(std::max_element(wp.begin(), wp.end()) - wp.begin());
                        uint32_t wrem = std::max<uint32_t>(budget, 6u);
                        while (wrem > 0u) {
                            auto ws = maya::e2e::ik2_live_dspark_auto(gm.h, wt, wrem);
                            wt = ws.emitted[ws.emitted_count - 1u];
                            wrem = (wrem > ws.emitted_count) ? (wrem - ws.emitted_count) : 0u;
                        }
                    }
                    maya::e2e::ik2_live_reset(gm.h);
                    const auto st0 = maya::e2e::ik2_live_stats(gm.h);
                    auto pf = maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                    uint32_t cur = (uint32_t)(std::max_element(pf.begin(), pf.end()) - pf.begin());
                    ids_out.clear();
                    ids_out.push_back(cur);
                    uint32_t rem = budget;
                    saw_full_acc = false;
                    while (rem > 0u) {
                        auto sr = maya::e2e::ik2_live_dspark_auto(gm.h, cur, rem);
                        if (sr.proposed > 0u && sr.accepted == sr.proposed) saw_full_acc = true;
                        for (uint32_t j = 0; j < sr.emitted_count && rem > 0u; ++j) {
                            ids_out.push_back(sr.emitted[j]);
                            --rem;
                        }
                        cur = sr.emitted[sr.emitted_count - 1u];
                    }
                    ids_out.push_back(maya::e2e::ik2_live_forward_argmax(gm.h, cur));
                    pos_out = maya::e2e::ik2_live_position(gm.h);
                    maya::e2e::ik2_live_save_state(gm.h, state_out);
                    const auto st1 = maya::e2e::ik2_live_stats(gm.h);
                    prop_replays_out = st1.dspark_propose_graph_replays - st0.dspark_propose_graph_replays;
                    ver_replays_out  = st1.dspark_verify_graph_replays - st0.dspark_verify_graph_replays;
                };

                bool live_p18_ok = true;
                struct LiveCase { const char *mid; const char *minp; const char *cump; uint32_t budget; bool expect_vrep; };
                const LiveCase lcases[] = {
                    {"0", nullptr, nullptr, 1u, false},
                    {"0", nullptr, nullptr, 2u, false},
                    {"0", nullptr, nullptr, 8u, true},
                    {"1", "0.005", "0.0001", 8u, true},
                    {"1", "0.50", "0.25", 8u, false},
                    {"1junk", "0.1junk", "0.2junk", 6u, true},
                };
                for (const auto &lc : lcases) {
                    std::vector<uint32_t> id_e, id_g, id_ref;
                    std::vector<uint8_t> st_e, st_g, st_ref;
                    uint32_t pos_e = 0, pos_g = 0, pos_ref = 0;
                    uint64_t prep_e = 0, vrep_e = 0, prep_g = 0, vrep_g = 0;
                    bool fa_e = false, fa_g = false;
                    run_dspark_trace(ik2_p, ds_good, false, lc.mid, lc.minp, lc.cump, lc.budget,
                                     id_e, pos_e, st_e, prep_e, vrep_e, fa_e);
                    run_dspark_trace(ik2_p, ds_good, true, lc.mid, lc.minp, lc.cump, lc.budget,
                                     id_g, pos_g, st_g, prep_g, vrep_g, fa_g);
                    // Full greedy target-only reference (no drafter attached)!
                    run_greedy_ref(ik2_p, static_cast<uint32_t>(id_e.size() - 1u), id_ref, pos_ref, st_ref);
                    if (id_e != id_g || pos_e != pos_g || st_e != st_g ||
                        id_e != id_ref || pos_e != pos_ref) {
                        live_p18_ok = false;
                    }
                    if (lc.expect_vrep && (prep_g == 0u || vrep_g == 0u)) {
                        live_p18_ok = false;
                    }
                    if (lc.budget >= 6u && !lc.expect_vrep && prep_g == 0u) {
                        live_p18_ok = false;
                    }
                }

                // Natural acceptance & EVERY rejection position (accepted = 0, 1, 2, 3, and full 4/4)
                // inside forward_dspark_auto() comparing eager vs replayed vs FULL GREEDY REFERENCE!
                for (int acc_target = 0; acc_target <= 4; ++acc_target) {
                    const std::string ik2_acc =
                        build_synth_ik2_gguf(tmp_dir / ("ik2_acc_" + std::to_string(acc_target) + ".gguf"),
                                             q4::T_NVFP4, 64u, 64u, acc_target);
                    std::vector<uint32_t> rids[2];
                    uint32_t rpos[2] = {0, 0};
                    std::vector<uint8_t> rstate[2];
                    uint64_t rprop_rep[2] = {0, 0}, rver_rep[2] = {0, 0};
                    uint32_t got_acc[2] = {99u, 99u};
                    uint32_t got_prop[2] = {0u, 0u};
                    for (int g = 0; g < 2; ++g) {
                        Ik2LiveGuard gm(open_ik2_fixture(ik2_acc, *ops, local_dev, false));
                        maya::e2e::ik2_live_attach_dspark(gm.h, ds_seq);
                        maya::e2e::ik2_live_set_graph(gm.h, g == 1);
                        if (g == 1) {
                            maya::e2e::ik2_live_reset(gm.h);
                            auto wp = maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                            uint32_t wt = (uint32_t)(std::max_element(wp.begin(), wp.end()) - wp.begin());
                            (void)maya::e2e::ik2_live_dspark_auto(gm.h, wt, 8u);
                        }
                        maya::e2e::ik2_live_reset(gm.h);
                        const auto st0 = maya::e2e::ik2_live_stats(gm.h);
                        auto pf = maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                        uint32_t cur = (uint32_t)(std::max_element(pf.begin(), pf.end()) - pf.begin());
                        rids[g].push_back(cur);
                        auto sr = maya::e2e::ik2_live_dspark_auto(gm.h, cur, 8u);
                        got_acc[g] = sr.accepted;
                        got_prop[g] = sr.proposed;
                        for (uint32_t j = 0; j < sr.emitted_count; ++j) rids[g].push_back(sr.emitted[j]);
                        // Follow-up plain decode proves post-rollback shortconv/KV history matches!
                        rids[g].push_back(maya::e2e::ik2_live_forward_argmax(gm.h, sr.emitted[sr.emitted_count - 1u]));
                        rpos[g] = maya::e2e::ik2_live_position(gm.h);
                        maya::e2e::ik2_live_save_state(gm.h, rstate[g]);
                        const auto st1 = maya::e2e::ik2_live_stats(gm.h);
                        rprop_rep[g] = st1.dspark_propose_graph_replays - st0.dspark_propose_graph_replays;
                        rver_rep[g]  = st1.dspark_verify_graph_replays - st0.dspark_verify_graph_replays;
                    }
                    std::vector<uint32_t> gref_ids;
                    uint32_t gref_pos = 0;
                    std::vector<uint8_t> gref_state;
                    run_greedy_ref(ik2_acc, static_cast<uint32_t>(rids[0].size() - 1u), gref_ids, gref_pos, gref_state);
                    if (got_prop[0] != 4u || got_acc[0] != static_cast<uint32_t>(acc_target) ||
                        got_acc[1] != static_cast<uint32_t>(acc_target) ||
                        rprop_rep[1] == 0u || rver_rep[1] == 0u ||
                        rids[0] != rids[1] || rpos[0] != rpos[1] || rstate[0] != rstate[1] ||
                        rids[0] != gref_ids || rpos[0] != gref_pos) {
                        std::printf("    [diag P1.8 acc_target=%d] prop=%u acc=(%u,%u) prep=%llu vrep=%llu ids_eq=%d greedy_eq=%d pos=(%u,%u,%u) st_eq=%d\n",
                                    acc_target, got_prop[0], got_acc[0], got_acc[1],
                                    (unsigned long long)rprop_rep[1], (unsigned long long)rver_rep[1],
                                    rids[0] == rids[1] ? 1 : 0, rids[0] == gref_ids ? 1 : 0,
                                    rpos[0], rpos[1], gref_pos, rstate[0] == rstate[1] ? 1 : 0);
                        live_p18_ok = false;
                    }
                    // Also test explicit rollback_dspark_last_step for every keep=1..4 on full-acceptance step,
                    // asserting BOTH propose & verify graph replays AND full greedy reference match!
                    if (acc_target == 4) {
                        for (uint32_t keep = 1u; keep <= 4u; ++keep) {
                            std::vector<uint32_t> kids[2];
                            uint32_t kpos[2] = {0, 0};
                            std::vector<uint8_t> kstate[2];
                            uint64_t kprop_rep[2] = {0, 0}, kver_rep[2] = {0, 0};
                            for (int g = 0; g < 2; ++g) {
                                Ik2LiveGuard gm(open_ik2_fixture(ik2_acc, *ops, local_dev, false));
                                maya::e2e::ik2_live_attach_dspark(gm.h, ds_seq);
                                maya::e2e::ik2_live_set_graph(gm.h, g == 1);
                                if (g == 1) {
                                    maya::e2e::ik2_live_reset(gm.h);
                                    auto wp = maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                                    uint32_t wt = (uint32_t)(std::max_element(wp.begin(), wp.end()) - wp.begin());
                                    (void)maya::e2e::ik2_live_dspark_step(gm.h, wt, 4u);
                                }
                                maya::e2e::ik2_live_reset(gm.h);
                                const auto st0 = maya::e2e::ik2_live_stats(gm.h);
                                auto pf = maya::e2e::ik2_live_forward(gm.h, prompt, 4u);
                                uint32_t cur = (uint32_t)(std::max_element(pf.begin(), pf.end()) - pf.begin());
                                kids[g].push_back(cur);
                                auto sr = maya::e2e::ik2_live_dspark_step(gm.h, cur, 4u);
                                const auto st1 = maya::e2e::ik2_live_stats(gm.h);
                                kprop_rep[g] = st1.dspark_propose_graph_replays - st0.dspark_propose_graph_replays;
                                kver_rep[g]  = st1.dspark_verify_graph_replays - st0.dspark_verify_graph_replays;
                                if (sr.emitted_count != 5u) {
                                    live_p18_ok = false;
                                } else {
                                    maya::e2e::ik2_live_dspark_rollback(gm.h, sr.emitted_count, keep);
                                    for (uint32_t j = 0; j < keep; ++j) kids[g].push_back(sr.emitted[j]);
                                    kids[g].push_back(maya::e2e::ik2_live_forward_argmax(gm.h, sr.emitted[keep - 1u]));
                                    kpos[g] = maya::e2e::ik2_live_position(gm.h);
                                    maya::e2e::ik2_live_save_state(gm.h, kstate[g]);
                                }
                            }
                            std::vector<uint32_t> kref_ids;
                            uint32_t kref_pos = 0;
                            std::vector<uint8_t> kref_state;
                            run_greedy_ref(ik2_acc, keep + 1u, kref_ids, kref_pos, kref_state);
                            if (kids[0] != kids[1] || kpos[0] != kpos[1] || kstate[0] != kstate[1] ||
                                kids[0] != kref_ids || kpos[0] != kref_pos ||
                                kprop_rep[1] == 0u || kver_rep[1] == 0u) {
                                std::printf("    [diag P1.8 keep=%u] eg=%d gref=%d pos=(%u,%u,%u) st=%d prep=%llu vrep=%llu\n",
                                            keep, kids[0] == kids[1] ? 1 : 0, kids[0] == kref_ids ? 1 : 0,
                                            kpos[0], kpos[1], kref_pos, kstate[0] == kstate[1] ? 1 : 0,
                                            (unsigned long long)kprop_rep[1], (unsigned long long)kver_rep[1]);
                                live_p18_ok = false;
                            }
                        }
                    }
                }
#if defined(__linux__) || defined(__APPLE__)
                unsetenv("MAYA_DSPARK_MID_SYNC");
                unsetenv("MAYA_DSPARK_MIN_P");
                unsetenv("MAYA_DSPARK_CUM_P");
#endif
                check_cond("P1.8_P1.9_live_eager_replay_greedy_all_pos", live_p18_ok);
            }

                // (b) R2.1: Directly observe d_ik2_moe_grp_ & d_ik2_moe_down_tmp_ byte capacities:
            //   1. Q4_K model allocates 0 bytes for both grouped temporaries.
            //   2. NVFP4 T=32 (64 slots) allocates exact align256(64 * E * 4) down_tmp bytes.
            //   3. NVFP4 preloader with T=1088, NEU=8 (8,704 > 8,192 slots) CAPS reservation
            //      strictly at 8,192 slots (and forward_ik2 never grows past the cap)!
            {
                auto align256 = [](uint64_t n) -> uint64_t { return ((n + 255ull) / 256ull) * 256ull; };
                const uint32_t E_r2 = 256u, FF_r2 = 256u, T_r2 = 32u;
                const uint32_t E_big = 64u, FF_big = 64u, T_big = 1088u, NEU_big = 8u;
                const std::string q4k_p = build_synth_ik2_gguf(tmp_dir / "ik2_q4k.gguf", q4::T_Q4_K, E_r2, FF_r2);
                const std::string fp4_p = build_synth_ik2_gguf(tmp_dir / "ik2_fp4.gguf", q4::T_NVFP4, E_r2, FF_r2);
                const std::string fp4_big_p = build_synth_ik2_gguf(tmp_dir / "ik2_fp4_big.gguf", q4::T_NVFP4, E_big, FF_big, -1, NEU_big, 2048u);
                std::vector<uint32_t> p_big(T_big);
                for (uint32_t i = 0; i < T_big; ++i) p_big[i] = (i * 3u + 1u) % 64u;

                Ik2LiveGuard gm_q4k(open_ik2_fixture(q4k_p, *ops, local_dev, false));
                Ik2LiveGuard gm_fp4(open_ik2_fixture(fp4_p, *ops, local_dev, false));
                Ik2LiveGuard gm_big(open_ik2_fixture(fp4_big_p, *ops, local_dev, false));

                (void)maya::e2e::ik2_live_forward(gm_q4k.h, p_big.data(), T_r2);
                const auto st_q4k = maya::e2e::ik2_live_stats(gm_q4k.h);

                (void)maya::e2e::ik2_live_forward(gm_fp4.h, p_big.data(), T_r2);
                const auto st_fp4 = maya::e2e::ik2_live_stats(gm_fp4.h);

                // Exercise preloader directly with T_big=1088, NEU_big=8 (8,704 slots > 8,192 cap)!
                maya::e2e::ik2_live_prepare_stage(gm_big.h, p_big.data(), T_big);
                const auto st_big_pre = maya::e2e::ik2_live_stats(gm_big.h);
                (void)maya::e2e::ik2_live_forward(gm_big.h, p_big.data(), T_big);
                const auto st_big_post = maya::e2e::ik2_live_stats(gm_big.h);

                const uint64_t exp_32_gr  = align256(641ull * sizeof(int32_t));
                const uint64_t exp_32_dn  = align256(static_cast<uint64_t>(T_r2) * 2u * E_r2 * sizeof(float));
                const uint64_t exp_cap_gr = align256((1ull + 6ull * 8192ull) * sizeof(int32_t));
                const uint64_t exp_cap_dn = align256(8192ull * E_big * sizeof(float));
                const bool r21_ok =
                    (st_q4k.ik2_moe_grp_bytes == 0u) && (st_q4k.ik2_moe_down_tmp_bytes == 0u) &&
                    (st_fp4.ik2_moe_grp_bytes == exp_32_gr) && (st_fp4.ik2_moe_down_tmp_bytes == exp_32_dn) &&
                    (st_big_pre.ik2_moe_grp_bytes == exp_cap_gr) && (st_big_pre.ik2_moe_down_tmp_bytes == exp_cap_dn) &&
                    (st_big_post.ik2_moe_grp_bytes == exp_cap_gr) && (st_big_post.ik2_moe_down_tmp_bytes == exp_cap_dn);
                check_cond("R2.1_direct_grp_tmp_bytes_and_8192_cap", r21_ok);
            }

            std::error_code ec;
            std::filesystem::remove_all(tmp_dir, ec);
        }
    }

    // -------------------------------------------------------------------------
    // 5. q4_ik2_attn_res: ns=6 nq=3 fused norm_ws, and ns=12 edge case
    // -------------------------------------------------------------------------
    for (int ns : {6, 12}) {
        const int nq = 3;
        std::vector<std::vector<float>> hst(ns - 1, std::vector<float>(E));
        std::vector<std::unique_ptr<DevMem>> dst(ns - 1);
        for (int k = 0; k < ns - 1; ++k) {
            for (int i = 0; i < E; ++i) hst[k][i] = frand();
            dst[k] = std::make_unique<DevMem>(*ops, launch, E * 4);
            dst[k]->upload(hst[k].data(), E * 4);
        }
        std::vector<float> hx(E), hq(nq * E), hnw(nq * E);
        for (auto &v : hx) v = frand();
        for (auto &v : hq) v = frand();
        for (auto &v : hnw) v = 0.8f + frand();
        DevMem dx(*ops, launch, E * 4), dq(*ops, launch, nq * E * 4), dnw(*ops, launch, nq * E * 4);
        dx.upload(hx.data(), E * 4);
        dq.upload(hq.data(), nq * E * 4);
        dnw.upload(hnw.data(), nq * E * 4);
        std::vector<std::unique_ptr<DevMem>> do_v(nq);
        for (int q = 0; q < nq; ++q) do_v[q] = std::make_unique<DevMem>(*ops, launch, E * 4);

        q4a_ik2 ar{};
        ar.op = q4_ik2_attn_res; ar.T = 1; ar.E = E; ar.n_states = ns; ar.nq = nq;
        ar.eps = 1e-6f; ar.fast_moe = 1;
        ar.x = (const float *)dx.ptr; ar.w = (const float *)dq.ptr;
        for (int k = 0; k < ns - 1; ++k) ar.states[k] = (const float *)dst[k]->ptr;
        for (int q = 0; q < nq; ++q) {
            ar.outs[q] = (float *)do_v[q]->ptr;
            ar.norm_ws[q] = (const float *)dnw.ptr + q * E;
        }
        ops->ik2_ext(launch, ar);
        ops->sync(launch);

        double sqx = 0.0;
        for (int i = 0; i < E; ++i) sqx += (double)hx[i] * hx[i];
        double inv_rms = 1.0 / std::sqrt(sqx / E + 1e-6);
        double inv_sqe = 1.0 / std::sqrt((double)E);
        std::vector<float> got_all, ref_all;
        for (int q = 0; q < nq; ++q) {
            std::vector<double> sc(ns, 0.0);
            for (int k = 0; k < ns - 1; ++k) {
                double d = 0.0;
                for (int i = 0; i < E; ++i) d += (double)hq[q * E + i] * hst[k][i];
                sc[k] = d * inv_sqe;
            }
            {
                double d = 0.0;
                for (int i = 0; i < E; ++i) d += (double)hq[q * E + i] * hx[i];
                sc[ns - 1] = (d * inv_rms) * inv_sqe;
            }
            double mx = *std::max_element(sc.begin(), sc.end());
            double den = 0.0;
            for (int k = 0; k < ns; ++k) { sc[k] = std::exp(sc[k] - mx); den += sc[k]; }
            for (int k = 0; k < ns; ++k) sc[k] /= den;
            sc[ns - 1] *= inv_rms;
            std::vector<float> r(E);
            double sqo = 0.0;
            for (int i = 0; i < E; ++i) {
                double a = sc[ns - 1] * hx[i];
                for (int k = 0; k < ns - 1; ++k) a += sc[k] * hst[k][i];
                r[i] = (float)a;
                sqo += a * a;
            }
            double invo = 1.0 / std::sqrt(sqo / E + 1e-6);
            for (int i = 0; i < E; ++i) r[i] = (float)(r[i] * invo * hnw[q * E + i]);
            std::vector<float> g(E);
            do_v[q]->download(g.data(), E * 4);
            got_all.insert(got_all.end(), g.begin(), g.end());
            ref_all.insert(ref_all.end(), r.begin(), r.end());
        }
        double us = bench_us(*ops, launch, 20, iters, [&]() { ops->ik2_ext(launch, ar); });
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "attn_res ns=%d nq=3+norm", ns);
        check_parity(lbl, got_all, ref_all, 1e-4, 1e-4, us);
    }

    // -------------------------------------------------------------------------
    // 6. q4_ik2_shortconv_add (T=1 and T=4, taps=4)
    // -------------------------------------------------------------------------
    {
        std::vector<float> hx(4 * E), hw(E * 4), hhist(3 * E), hyin(4 * E);
        for (auto &v : hx) v = frand();
        for (auto &v : hw) v = frand();
        for (auto &v : hhist) v = frand();
        for (auto &v : hyin) v = frand();
        DevMem dx(*ops, launch, hx.size() * 4), dw(*ops, launch, hw.size() * 4),
               dhist(*ops, launch, hhist.size() * 4), dyin(*ops, launch, hyin.size() * 4),
               dout(*ops, launch, hx.size() * 4);
        dx.upload(hx.data(), hx.size() * 4);
        dw.upload(hw.data(), hw.size() * 4);
        dyin.upload(hyin.data(), hyin.size() * 4);

        for (int T : {1, 4}) {
            dhist.upload(hhist.data(), hhist.size() * 4);
            q4a_ik2 sc{};
            sc.op = q4_ik2_shortconv_add; sc.T = T; sc.E = E; sc.taps = 4; sc.add_mode = 1;
            sc.x = (const float *)dx.ptr; sc.y_in = (const float *)dyin.ptr;
            sc.w = (const float *)dw.ptr; sc.hist = (float *)dhist.ptr; sc.out = (float *)dout.ptr;
            ops->ik2_ext(launch, sc);
            ops->sync(launch);

            std::vector<float> got(T * E), ref(T * E), hc = hhist;
            dout.download(got.data(), got.size() * 4);
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < E; ++c) {
                    float cur = hx[t * E + c];
                    float cv = hw[c * 4 + 0] * hc[0 * E + c] + hw[c * 4 + 1] * hc[1 * E + c] +
                               hw[c * 4 + 2] * hc[2 * E + c] + hw[c * 4 + 3] * cur;
                    ref[t * E + c] = hyin[t * E + c] + cv;
                    hc[0 * E + c] = hc[1 * E + c]; hc[1 * E + c] = hc[2 * E + c]; hc[2 * E + c] = cur;
                }
            }
            double us = bench_us(*ops, launch, 20, iters, [&]() { ops->ik2_ext(launch, sc); });
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "shortconv_add T=%d taps=4", T);
            check_parity(lbl, got, ref, 1e-5, 1e-5, us);
        }
    }

    std::printf("=== Summary: %s (fail=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
