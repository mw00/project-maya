// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Task H21 Live Multi-GPU TP=2/3/4/8 Wiring Test Suite (CPU / Host-Backed Multi-Device):
//   1. Strict 6-model scope guard (qwen4moe, ik2, nemochonk, glm53 Flash, ds4, hy4 ONLY;
//      rejects mm3, ling, qwen38, glm-dsa 744B, ik2_small) across TP=2, 3, 4, 8.
//   2. MultiGpuAllReduce wired to TpA2aCommunicator ABI (p2p-bf16-direct, p2p-bf16-copy,
//      host-bf16 fallback when P2P probe fails or MAYA_Q4_GPU_PEER=0, host-fp64 repeatable),
//      proving fixed rank-order bit-identical summation across TP=2, 3, 4, 8.
//   3. Column/Row-parallel projections, sharded routed MoE experts (1/N VRAM), and replicated
//      shared experts / norms / routers (zero peer copies) parity vs TP=1 across TP=2, 3, 4, 8.
//   4. Homogeneous head_tp sharding + mandatory DFly2.1 guard (012242b5): disabled with
//      head_tp=off(dfly2.1-guard) when shared-head DFly2.1 drafter is active (e.g. hy4),
//      enabled when drafting is off or drafter owns its own lm_head.
//   5. TpGraphCoordinator per-rank TP graph capture, replay, and KV-grow / generation invalidation.
//   6. End-to-end live gpu_model + make_module_backend across all 6 in-scope models at TP=2/3/4/8,
//      proving parity vs TP=1, sharded head_tp parity, DFly2.1 guard, and accurate split_summary_.

#include "gpu/q4a_attn.h"
#include "gpu/q4a_gdn.h"
#include "gpu/q4a_hc.h"
#include "gpu/q4a_head.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_nc.h"
#include "gpu/q4a_norm.h"
#include "gpu/q4a_ple.h"
#include "gpu/q4a_selftest.h"
#include "q4_dev_forward.h"
#include "q4_dev_hcfast.h"
#include "q4_dev_mm_multi.h"
#include "include/maya/core_blocks.h"
#include "include/maya/model_recipe.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_modes.h"
#include "q4_quant.h"
#include "src/backend/client.h"
#include "src/backend/provider.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

extern "C" {
const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);
const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);
const maya_module_v1 *q4_test_fixture_ds4_entry(uint32_t);
const maya_module_v1 *q4_test_fixture_hy4_entry(uint32_t);
const maya_module_v1 *q4_test_fixture_nemochonk_entry(uint32_t);
}
#include "test_prod_gguf_helper.h"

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
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void set_env_var(const char *k, const char *v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

struct ScopedEnvVar {
    std::string key;
    std::string prev;
    bool        had_prev = false;
    ScopedEnvVar(const char *k, const char *v) : key(k ? k : "") {
        if (const char *old = std::getenv(key.c_str())) {
            had_prev = true;
            prev     = old;
        }
        set_env_var(key.c_str(), v);
    }
    ~ScopedEnvVar() {
        set_env_var(key.c_str(), had_prev ? prev.c_str() : nullptr);
    }
    ScopedEnvVar(const ScopedEnvVar &) = delete;
    ScopedEnvVar &operator=(const ScopedEnvVar &) = delete;
};

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_h21_tp_live_wiring FAIL: " + msg);
}

static uint32_t g_h21_rng = 0x9e3779b9u;
float h21_frand() {
    g_h21_rng ^= g_h21_rng << 13;
    g_h21_rng ^= g_h21_rng >> 17;
    g_h21_rng ^= g_h21_rng << 5;
    return (static_cast<float>(g_h21_rng & 0xffffu) / 32768.0f - 1.0f) * 0.25f;
}

uint16_t h21_f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e      = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

void fill_q8_0_mat(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = static_cast<size_t>(cols) / 32u;
    const size_t rb = nb * 34u;
    buf.resize(static_cast<size_t>(rows) * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + static_cast<size_t>(r) * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 34u;
            const uint16_t d = h21_f32_to_f16(0.01f + 0.003f * static_cast<float>((r + static_cast<int>(bi)) & 7));
            std::memcpy(b, &d, 2);
            for (int k = 0; k < 32; ++k) {
                g_h21_rng = g_h21_rng * 1664525u + 1013904223u;
                const int8_t q = static_cast<int8_t>(static_cast<int>(g_h21_rng >> 24) / 4 - 32);
                b[2 + k] = static_cast<uint8_t>(q);
            }
        }
    }
}

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b, size_t expected_len = 0u) {
    if (a.empty() || b.empty() || a.size() != b.size()) return -1.0;
    if (expected_len > 0u && a.size() != expected_len) return -1.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -1.0;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return -1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b, size_t expected_len = 0u) {
    if (a.empty() || b.empty() || a.size() != b.size()) return 1e9;
    if (expected_len > 0u && a.size() != expected_len) return 1e9;
    double ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        ma = std::max(ma, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return ma;
}

bool has_nonzero_signal(const std::vector<float> &v, size_t expected_len = 0u) {
    if (v.empty()) return false;
    if (expected_len > 0u && v.size() != expected_len) return false;
    float lo = v[0], hi = v[0], ma = 0.0f;
    for (float x : v) {
        if (!std::isfinite(x)) return false;
        lo = std::min(lo, x);
        hi = std::max(hi, x);
        ma = std::max(ma, std::fabs(x));
    }
    return ma > 1e-6f && (hi - lo) > 1e-6f;
}

void require_logits_parity(const std::vector<float> &got, const std::vector<float> &ref, size_t expected_len,
                           double tol, const std::string &msg) {
    require(has_nonzero_signal(ref, expected_len), msg + " (reference logits zero/constant)");
    require(has_nonzero_signal(got, expected_len), msg + " (actual logits zero/constant)");
    require(max_abs_diff(got, ref, expected_len) < tol, msg + " (logit diff exceeded tol)");
    const int32_t got_pick = q4::greedy_pick(got.data(), static_cast<int64_t>(got.size()));
    const int32_t ref_pick = q4::greedy_pick(ref.data(), static_cast<int64_t>(ref.size()));
    require(got_pick == ref_pick, msg + " (greedy selection mismatch)");
}

// =============================================================================
// Host-backed Multi-Device q4_dev_ops test double (supports TP=1..8, real FP32/
// Q8_0 compute, all 8 structural *_ext ops, simulated TpA2aCommunicator modes,
// and graph capture/replay/free tracking).
// =============================================================================

struct MockMultiGpuConfig {
    bool     homogeneous       = true;
    bool     full_p2p          = true;
    bool     graphs            = true;
    bool     expose_tp_comm    = true;
    uint64_t vram_per_gpu      = 16ull << 30;
    int      fail_mm_dev       = -1;
    bool     timeout_graph_end = false;
    bool     fail_comm_destroy = false;
    int      fast_dev_idx      = 0;
};

static MockMultiGpuConfig g_mock_cfg{};
static std::atomic<uint64_t> g_mock_mm_dev_mask{0};
static std::atomic<int> g_mock_mm_calls{0};
static std::atomic<int> g_mock_cancel_after_mm{0};
static std::atomic<bool> *g_mock_cancel_flag = nullptr;
static std::atomic<bool> g_mock_fail_comm_destroy_live{false};
static std::atomic<int> g_mock_fail_copy_dev{-1};
static std::atomic<bool> g_mock_fail_copy_armed{false};
// P1-13(a): exact phase tracker for second-stage post-reset load_state failure:
//   0 = off, 1 = waiting for cancel, 2 = waiting for stage-0 & stage-1 reset fills,
//   3 = waiting for stage-0 reload copy, 4 = armed to throw on stage-1 reload copy.
static std::atomic<int> g_mock_reload_phase{0};
static std::atomic<int> g_mock_stage0_reset_fills{0};
static std::atomic<int> g_mock_stage1_reset_fills{0};
static std::atomic<int> g_mock_stage0_reload_copies{0};
static std::atomic<int> g_mock_stage1_reload_throws{0};
static std::atomic<bool> g_mock_expose_rank_sync{false};

class HostMultiGpuDev final : public q4_dev_ops {
public:
    explicit HostMultiGpuDev(std::vector<int> devs, bool /*repeatable*/ = false)
        : devs_(devs.empty() ? std::vector<int>{0} : std::move(devs)), cfg_(g_mock_cfg) {
        infos_.resize(devs_.size());
        const size_t fast_i = (cfg_.fast_dev_idx >= 0 && static_cast<size_t>(cfg_.fast_dev_idx) < devs_.size())
                                  ? static_cast<size_t>(cfg_.fast_dev_idx)
                                  : 0u;
        for (size_t i = 0; i < devs_.size(); ++i) {
            const bool is_fast = (!cfg_.homogeneous && i == fast_i);
            q4_dev_info di{};
            di.index      = devs_[i];
            di.backend    = "cuda";
            di.arch       = is_fast ? "sm_86" : "sm_120";
            di.name       = is_fast ? "SimGPU-Fast (sm_86)" : "SimGPU-Worker (sm_120)";
            di.warp       = 32;
            di.n_cu       = is_fast ? 82 : 36;
            di.mem_total  = is_fast ? (24ull << 30) : cfg_.vram_per_gpu;
            di.mem_free   = di.mem_total - (1ull << 30);
            di.max_alloc  = di.mem_free;
            di.graphs     = cfg_.graphs;
            di.measured_bw_gbps = is_fast ? 936.0 : 448.0;
            di.clock_khz  = is_fast ? 1700000u : 2570000u;
            infos_[i]     = di;
        }
    }

    int n_devices() const override { return static_cast<int>(devs_.size()); }
    q4_dev_info info(int dev) const override {
        if (dev < 0 || static_cast<size_t>(dev) >= infos_.size()) throw q4::error("bad device index");
        return infos_[static_cast<size_t>(dev)];
    }

    void *alloc(int, size_t n, q4_mem) override {
        void *p = std::calloc(1, n ? n : 1u);
        if (!p) throw std::bad_alloc();
        return p;
    }
    void release(int, void *p, q4_mem) override { std::free(p); }
    void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        const int rph = g_mock_reload_phase.load(std::memory_order_acquire);
        if (rph == 3 && l.dev == 0) {
            g_mock_stage0_reload_copies.fetch_add(1, std::memory_order_relaxed);
            g_mock_reload_phase.store(4, std::memory_order_release);
        } else if (rph == 4 && l.dev == 1) {
            g_mock_stage1_reload_throws.fetch_add(1, std::memory_order_relaxed);
            g_mock_reload_phase.store(0, std::memory_order_release);
            throw std::runtime_error("mock post-reset stage-1 load_state failure");
        }
        if (g_mock_fail_copy_armed.load(std::memory_order_relaxed) &&
            g_mock_fail_copy_dev.load(std::memory_order_relaxed) == l.dev) {
            g_mock_fail_copy_armed.store(false, std::memory_order_relaxed);
            throw std::runtime_error("mock stage-" + std::to_string(l.dev) + " copy failure");
        }
        if (n) std::memmove(dst, src, n);
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n) std::memmove(dst, src, n);
    }
    void fill(const q4_launch &l, void *dst, int b, size_t n) override {
        if (g_mock_reload_phase.load(std::memory_order_acquire) == 2 && b == 0) {
            if (l.dev == 0) g_mock_stage0_reset_fills.fetch_add(1, std::memory_order_relaxed);
            if (l.dev == 1) g_mock_stage1_reset_fills.fetch_add(1, std::memory_order_relaxed);
            if (g_mock_stage0_reset_fills.load(std::memory_order_relaxed) > 0 &&
                g_mock_stage1_reset_fills.load(std::memory_order_relaxed) > 0) {
                g_mock_reload_phase.store(3, std::memory_order_release);
            }
        }
        if (n) std::memset(dst, b, n);
    }
    int event_record(const q4_launch &) override { return ++next_ev_; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}

    void graph_begin(const q4_launch &) override {}
    int graph_end(const q4_launch &) override {
        if (cfg_.timeout_graph_end) {
            throw std::runtime_error("mock graph_wait timeout");
        }
        std::lock_guard<std::mutex> lk(mu_);
        return ++next_graph_;
    }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    size_t live_provider_comms() {
        std::lock_guard<std::mutex> lk(mu_);
        size_t cnt = 0u;
        for (const auto &c : comms_) {
            if (c.live) ++cnt;
        }
        return cnt;
    }

    size_t live_provider_graphs() {
        std::lock_guard<std::mutex> lk(mu_);
        size_t cnt = 0u;
        for (const auto &c : comms_) {
            for (const auto &g : c.graphs) {
                if (g.live) ++cnt;
            }
        }
        return cnt;
    }

    // Live TpA2aCommunicator ABI simulation (honors full_p2p, MAYA_Q4_GPU_PEER=0, mode selection,
    // fixed rank-order BF16 summation, and graph capture/replay).
    bool tp_comm_create(const int32_t *devs, size_t n_devs, size_t max_floats, uint8_t mode, bool /*high_prio*/,
                        int32_t *comm_id_out, uint8_t *effective_mode_out, bool *full_p2p_out) override {
        if (!cfg_.expose_tp_comm) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const char *peer_env = std::getenv("MAYA_Q4_GPU_PEER");
        const bool peer_off  = (peer_env != nullptr && (std::strcmp(peer_env, "0") == 0 || std::strcmp(peer_env, "off") == 0));
        const bool fp2p      = cfg_.full_p2p && !peer_off;

        uint8_t eff = 3u;  // HostSummerBf16
        if (mode == 0u || mode == 1u) {
            eff = (n_devs == 1u || fp2p) ? 1u : 3u;
        } else if (mode == 2u) {
            eff = peer_off ? 3u : 2u;
        } else {
            eff = 3u;
        }
        CommSlot slot{};
        slot.devs.assign(devs, devs + n_devs);
        slot.max_floats     = max_floats;
        slot.effective_mode = eff;
        slot.full_p2p       = fp2p;
        slot.live           = true;
        const int32_t id    = static_cast<int32_t>(comms_.size());
        comms_.push_back(std::move(slot));
        if (comm_id_out) *comm_id_out = id;
        if (effective_mode_out) *effective_mode_out = eff;
        if (full_p2p_out) *full_p2p_out = fp2p;
        return true;
    }

    void tp_comm_destroy(int32_t comm_id) override {
        if (cfg_.fail_comm_destroy || g_mock_fail_comm_destroy_live.load(std::memory_order_relaxed)) {
            throw std::runtime_error("mock tp_comm_destroy failure");
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (comm_id >= 0 && static_cast<size_t>(comm_id) < comms_.size()) {
            comms_[static_cast<size_t>(comm_id)].live = false;
        }
    }

    void tp_comm_all_reduce(int32_t comm_id, const float *const *rank_in, float *const *rank_out, size_t n_floats,
                            const float *const *rank_residual, bool /*sync_after*/) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto &slot = comms_.at(static_cast<size_t>(comm_id));
        const size_t nr = slot.devs.size();
        std::vector<std::vector<uint16_t>> packed(nr, std::vector<uint16_t>(n_floats));
        for (size_t r = 0; r < nr; ++r) {
            for (size_t i = 0; i < n_floats; ++i) packed[r][i] = q4::fp32_to_bf16(rank_in[r][i]);
        }
        std::vector<float> reduced(n_floats, 0.0f);
        for (size_t i = 0; i < n_floats; ++i) {
            float acc = 0.0f;
            for (size_t r = 0; r < nr; ++r) acc = acc + q4::bf16_to_fp32(packed[r][i]);
            if (slot.effective_mode == 3u) {
                acc = q4::bf16_to_fp32(q4::fp32_to_bf16(acc));
            }
            reduced[i] = acc;
        }
        for (size_t r = 0; r < nr; ++r) {
            for (size_t i = 0; i < n_floats; ++i) {
                const float res = (rank_residual && rank_residual[r]) ? rank_residual[r][i] : 0.0f;
                rank_out[r][i]  = reduced[i] + res;
            }
        }
    }

    int32_t tp_comm_capture(int32_t comm_id, const float *const *rank_in, float *const *rank_out, size_t n_floats,
                            const float *const *rank_residual) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto &slot = comms_.at(static_cast<size_t>(comm_id));
        if (slot.effective_mode == 3u || (slot.devs.size() > 1u && !slot.full_p2p) || n_floats == 0u) {
            return -1;
        }
        CapturedAr g{};
        g.in.assign(rank_in, rank_in + slot.devs.size());
        g.out.assign(rank_out, rank_out + slot.devs.size());
        if (rank_residual) g.res.assign(rank_residual, rank_residual + slot.devs.size());
        g.n    = n_floats;
        g.live = true;
        const int32_t gid = static_cast<int32_t>(slot.graphs.size());
        slot.graphs.push_back(std::move(g));
        return gid;
    }

    void tp_comm_replay(int32_t comm_id, int32_t graph_id) override {
        CapturedAr g{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto &slot = comms_.at(static_cast<size_t>(comm_id));
            g = slot.graphs.at(static_cast<size_t>(graph_id));
            if (!g.live) throw q4::error("tp_comm_replay: freed graph");
        }
        tp_comm_all_reduce(comm_id, g.in.data(), g.out.data(), g.n, g.res.empty() ? nullptr : g.res.data(), false);
    }

    void tp_comm_free_graph(int32_t comm_id, int32_t graph_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (comm_id >= 0 && static_cast<size_t>(comm_id) < comms_.size()) {
            auto &slot = comms_[static_cast<size_t>(comm_id)];
            if (graph_id >= 0 && static_cast<size_t>(graph_id) < slot.graphs.size()) {
                slot.graphs[static_cast<size_t>(graph_id)].live = false;
            }
        }
    }

    void tp_comm_sync(int32_t) override {}
    bool tp_comm_supports_rank_sync(int32_t, size_t) const override {
        return g_mock_expose_rank_sync.load(std::memory_order_relaxed);
    }
    bool tp_comm_all_reduce_rank(int32_t, const q4_launch &, int32_t, const float *, float *, size_t,
                                 const float *) override {
        return g_mock_expose_rank_sync.load(std::memory_order_relaxed);
    }
    bool tp_comm_all_reduce_rank_hc(int32_t, const q4_launch &, int32_t, const float *, float *, size_t,
                                    float *, const float *, const float *, uint32_t, int32_t, float) override {
        return g_mock_expose_rank_sync.load(std::memory_order_relaxed);
    }

    // Real FP32 / Q8_0 GEMV/GEMM for live numerical verification on CPU build.
    void mm(const q4_launch &l, const q4a_mm &a) override {
        if (l.dev >= 0 && l.dev < 64) {
            g_mock_mm_dev_mask.fetch_or(1ull << static_cast<unsigned>(l.dev), std::memory_order_relaxed);
        }
        const int call_n = g_mock_mm_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        const int cancel_at = g_mock_cancel_after_mm.load(std::memory_order_relaxed);
        if (cancel_at > 0 && call_n == cancel_at && g_mock_cancel_flag != nullptr) {
            g_mock_cancel_flag->store(true, std::memory_order_relaxed);
            if (g_mock_reload_phase.load(std::memory_order_acquire) == 1) {
                g_mock_reload_phase.store(2, std::memory_order_release);
            }
        }
        if (cfg_.fail_mm_dev >= 0 && l.dev == cfg_.fail_mm_dev) {
            throw std::runtime_error("mock mm injected failure on dev " + std::to_string(l.dev));
        }
        std::vector<float> row(static_cast<size_t>(a.w.n_in));
        for (int32_t r = 0; r < a.w.n_out; ++r) {
            const uint8_t *wrow = a.w.data + static_cast<uint64_t>(r) * a.w.row_bytes;
            if (a.w.type == q4::T_F32) {
                std::memcpy(row.data(), wrow, static_cast<size_t>(a.w.n_in) * sizeof(float));
            } else {
                q4::dequantize_row(a.w.type, wrow, row.data(), a.w.n_in);
            }
            for (int32_t t = 0; t < a.T; ++t) {
                const float *xt = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.ldx);
                double acc = 0.0;
                for (int32_t c = 0; c < a.w.n_in; ++c) {
                    acc += static_cast<double>(row[static_cast<size_t>(c)]) * static_cast<double>(xt[c]);
                }
                float yv = static_cast<float>(acc * static_cast<double>(a.w.scale));
                if (a.epi == q4_epi_scale) yv *= a.alpha;
                a.y[static_cast<size_t>(t) * static_cast<size_t>(a.ldy) + r] = yv;
            }
        }
    }

    void norm(const q4_launch &, const q4a_norm &a) override {
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *xr = a.x + static_cast<size_t>(r) * static_cast<size_t>(a.ldx);
            float *yr       = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            double sq = 0.0;
            for (int32_t i = 0; i < a.n; ++i) sq += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
            const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(a.n) + static_cast<double>(a.eps)));
            for (int32_t i = 0; i < a.n; ++i) {
                const float w = a.w ? a.w[i] : 1.0f;
                yr[i] = xr[i] * inv * w;
            }
        }
    }

    void elem(const q4_launch &, const q4a_elem &a) override {
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *ar = a.a ? a.a + static_cast<size_t>(r) * static_cast<size_t>(a.lda) : nullptr;
            const float *br = a.b ? a.b + static_cast<size_t>(r) * static_cast<size_t>(a.ldb) : nullptr;
            float *yr       = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            for (int32_t i = 0; i < a.n; ++i) {
                switch (a.op) {
                    case q4_elem_copy:   yr[i] = ar[i]; break;
                    case q4_elem_add:    yr[i] = ar[i] + br[i]; break;
                    case q4_elem_mul:    yr[i] = ar[i] * br[i]; break;
                    case q4_elem_scale:  yr[i] = ar[i] * a.alpha; break;
                    case q4_elem_swiglu: {
                        const float g = ar[i];
                        const float s = g / (1.0f + std::exp(-g));
                        yr[i] = s * br[i];
                        break;
                    }
                    default: yr[i] = ar ? ar[i] : 0.0f; break;
                }
            }
        }
    }

    // Structural ext ops delegated to canonical reference implementations (required by gpu_backend_has_all_ext_ops).
    void norm_rope_ext(const q4_launch &, const maya_norm_rope_desc &a) override {
        if (maya_core_ref_norm_rope(&a) != 0) throw q4::error("norm_rope_ext failed");
    }
    void epilogue_ext(const q4_launch &, const maya_epilogue_desc &a) override {
        if (maya_core_ref_epilogue(&a) != 0) throw q4::error("epilogue_ext failed");
    }
    void kda_ext(const q4_launch &, const maya_kda_desc &a) override {
        if (maya_core_ref_kda(&a) != 0) throw q4::error("kda_ext failed");
    }
    void mla_ext(const q4_launch &, const maya_mla_desc &a) override {
        if (maya_core_ref_mla(&a) != 0) throw q4::error("mla_ext failed");
    }
    void msa_ext(const q4_launch &, const maya_msa_desc &a) override {
        if (maya_core_ref_msa(&a) != 0) throw q4::error("msa_ext failed");
    }
    void swa_ext(const q4_launch &, const maya_swa_desc &a) override {
        if (maya_core_ref_swa(&a) != 0) throw q4::error("swa_ext failed");
    }
    void hc_stream_ext(const q4_launch &, const maya_hc_stream_desc &a) override {
        if (maya_core_ref_hc_stream(&a) != 0) throw q4::error("hc_stream_ext failed");
    }
    void kv_step_ext(const q4_launch &, const maya_kv_step_desc &a) override {
        if (maya_core_ref_kv_step(&a) != 0) throw q4::error("kv_step_ext failed");
    }

    // Real host-CPU reference for production HY4 custom ops so public make_module_backend::append()
    // executes end-to-end across TP=1/2/3/4/8 on production hy4 without a hardware GPU.
    void hy4_ext(const q4_launch &, const q4a_hy4 &a) override {
        auto sigf = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
        auto rms_row = [](const float *src, const float *w, int32_t n, float eps, float *dst) {
            double ss = 0.0;
            for (int32_t i = 0; i < n; ++i) ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
            const float r = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
            for (int32_t i = 0; i < n; ++i) dst[i] = src[i] * r * (w ? w[i] : 1.0f);
        };
        auto rope_pair = [](float &x0, float &x1, float pos, int32_t pair_idx, int32_t n_rot, float log_base) {
            const float freq = std::exp((-2.0f * static_cast<float>(pair_idx) / static_cast<float>(n_rot)) * log_base);
            const float th = pos * freq;
            const float cs = std::cos(th), sn = std::sin(th);
            const float a0 = x0, a1 = x1;
            x0 = a0 * cs - a1 * sn;
            x1 = a0 * sn + a1 * cs;
        };
        const int32_t pos0 = a.d_pos ? a.d_pos[0] : a.pos0;
        switch (a.op) {
        case q4_hy4_hc_init: {
            for (int32_t t = 0; t < a.T; ++t) {
                const float *src = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.E);
                for (int32_t s = 0; s < a.HC; ++s) {
                    std::memcpy(a.out + (static_cast<size_t>(t) * a.HC + s) * a.E, src,
                                static_cast<size_t>(a.E) * sizeof(float));
                }
            }
            return;
        }
        case q4_hy4_hc_pre: {
            const int32_t HE = a.HC * a.E;
            std::vector<float> tmp(static_cast<size_t>(a.E));
            std::vector<float> pre(static_cast<size_t>(a.HC));
            for (int32_t t = 0; t < a.T; ++t) {
                const float *xt = a.x + static_cast<size_t>(t) * HE;
                double ss = 0.0;
                for (int32_t i = 0; i < HE; ++i) ss += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
                const float r_he = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(HE)) + a.eps);
                for (int32_t s = 0; s < a.HC; ++s) {
                    double d0 = 0.0, d1 = 0.0;
                    const float *fn0 = a.x2 + static_cast<size_t>(s) * HE;
                    const float *fn1 = a.x2 + static_cast<size_t>(a.HC + s) * HE;
                    for (int32_t i = 0; i < HE; ++i) {
                        d0 += static_cast<double>(fn0[i]) * static_cast<double>(xt[i]);
                        d1 += static_cast<double>(fn1[i]) * static_cast<double>(xt[i]);
                    }
                    const float m0 = static_cast<float>(d0) * r_he;
                    const float m1 = static_cast<float>(d1) * r_he;
                    pre[static_cast<size_t>(s)] = sigf(m0 * a.x4[0] + a.x3[s]) + a.hc_eps;
                    a.out2[static_cast<size_t>(t) * a.HC + s] =
                        sigf(m1 * a.x4[1] + a.x3[a.HC + s]) * a.hc_mag + a.hc_eps;
                }
                std::fill(tmp.begin(), tmp.end(), 0.0f);
                for (int32_t s = 0; s < a.HC; ++s) {
                    const float ps = pre[static_cast<size_t>(s)];
                    const float *xs = xt + static_cast<size_t>(s) * a.E;
                    for (int32_t d = 0; d < a.E; ++d) tmp[static_cast<size_t>(d)] += ps * xs[d];
                }
                rms_row(tmp.data(), a.w, a.E, a.eps, a.out + static_cast<size_t>(t) * a.E);
            }
            return;
        }
        case q4_hy4_hc_post_norm: {
            const int32_t HE = a.HC * a.E;
            std::vector<float> yn(static_cast<size_t>(a.E));
            for (int32_t t = 0; t < a.T; ++t) {
                rms_row(a.x + static_cast<size_t>(t) * a.E, a.w, a.E, a.eps, yn.data());
                float *xt = a.out + static_cast<size_t>(t) * HE;
                for (int32_t s = 0; s < a.HC; ++s) {
                    const float ps = a.x2[static_cast<size_t>(t) * a.HC + s];
                    float *xs = xt + static_cast<size_t>(s) * a.E;
                    for (int32_t d = 0; d < a.E; ++d) xs[d] += ps * yn[static_cast<size_t>(d)];
                }
            }
            return;
        }
        case q4_hy4_hc_head: {
            const int32_t HE = a.HC * a.E;
            std::vector<float> tmp(static_cast<size_t>(a.E));
            for (int32_t t = 0; t < a.T; ++t) {
                const float *xt = a.x + static_cast<size_t>(t) * HE;
                double ss = 0.0;
                for (int32_t i = 0; i < HE; ++i) ss += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
                const float r_he = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(HE)) + a.eps);
                std::fill(tmp.begin(), tmp.end(), 0.0f);
                for (int32_t s = 0; s < a.HC; ++s) {
                    double d0 = 0.0;
                    const float *fn0 = a.x2 + static_cast<size_t>(s) * HE;
                    for (int32_t i = 0; i < HE; ++i) d0 += static_cast<double>(fn0[i]) * static_cast<double>(xt[i]);
                    const float w_s = sigf(static_cast<float>(d0) * r_he * a.x4[0] + a.x3[s]) + a.hc_eps;
                    const float *xs = xt + static_cast<size_t>(s) * a.E;
                    for (int32_t d = 0; d < a.E; ++d) tmp[static_cast<size_t>(d)] += w_s * xs[d];
                }
                rms_row(tmp.data(), a.w, a.E, a.eps, a.out + static_cast<size_t>(t) * a.E);
            }
            return;
        }
        case q4_hy4_rms_norm: {
            for (int32_t t = 0; t < a.T; ++t) {
                rms_row(a.x + static_cast<size_t>(t) * a.E, a.w, a.E, a.eps,
                        a.out + static_cast<size_t>(t) * a.E);
            }
            return;
        }
        case q4_hy4_kv_store: {
            const int32_t KR = a.KL + a.ROT;
            std::vector<float> row(static_cast<size_t>(KR));
            for (int32_t t = 0; t < a.T; ++t) {
                const float *src = a.x + static_cast<size_t>(t) * KR;
                rms_row(src, a.w, a.KL, a.eps, row.data());
                for (int32_t p = 0; p < a.ROT / 2; ++p) {
                    float v0 = src[a.KL + 2 * p], v1 = src[a.KL + 2 * p + 1];
                    rope_pair(v0, v1, static_cast<float>(pos0 + t), p, a.ROT, a.rope_log_base);
                    row[static_cast<size_t>(a.KL + 2 * p)]     = v0;
                    row[static_cast<size_t>(a.KL + 2 * p + 1)] = v1;
                }
                const uint32_t pos = static_cast<uint32_t>(pos0 + t);
                if (a.kv_fmt == 0) {
                    std::memcpy(a.state + static_cast<size_t>(pos) * KR, row.data(),
                                static_cast<size_t>(KR) * sizeof(float));
                } else {
                    const maya_kv_format fmt = (a.kv_fmt == 1) ? MAYA_KV_F16 : MAYA_KV_FP8;
                    const size_t rb = maya::kv::GpuStore::elem_bytes_for(fmt, static_cast<uint32_t>(KR));
                    uint8_t *dst = reinterpret_cast<uint8_t *>(a.state) + static_cast<size_t>(pos) * rb;
                    maya::kv::GpuStore::encode_row_host(fmt, static_cast<uint32_t>(KR), row.data(), dst);
                }
            }
            return;
        }
        case q4_hy4_head_mm: {
            std::vector<float> wrow(static_cast<size_t>(a.w_g.n_in));
            for (int32_t t = 0; t < a.T; ++t) {
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *xh = a.x + (static_cast<size_t>(t) * a.H + h) * a.ldx_h;
                    float *yh       = a.out + (static_cast<size_t>(t) * a.H + h) * a.ldy_h;
                    const uint8_t *wh = a.w_g.data + static_cast<size_t>(h) * a.w_g.expert_stride;
                    for (int32_t o = 0; o < a.w_g.n_out; ++o) {
                        const uint8_t *rp = wh + static_cast<size_t>(o) * a.w_g.row_bytes;
                        const float *wf = nullptr;
                        if (a.w_g.type == q4::T_F32) wf = reinterpret_cast<const float *>(rp);
                        else {
                            q4::dequantize_row(a.w_g.type, rp, wrow.data(), static_cast<int64_t>(a.w_g.n_in));
                            wf = wrow.data();
                        }
                        double acc = 0.0;
                        for (int32_t i = 0; i < a.w_g.n_in; ++i) {
                            acc += static_cast<double>(wf[i]) * static_cast<double>(xh[i]);
                        }
                        yh[o] = static_cast<float>(acc);
                    }
                }
            }
            return;
        }
        case q4_hy4_rope_split_q: {
            const int32_t KR   = a.KL + a.ROT;
            const int32_t NOPE = a.KM - a.ROT;
            for (int32_t t = 0; t < a.T; ++t) {
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *qh = a.x + (static_cast<size_t>(t) * a.H + h) * a.KM;
                    float *qch      = a.out + (static_cast<size_t>(t) * a.H + h) * KR;
                    for (int32_t p = 0; p < a.ROT / 2; ++p) {
                        float v0 = qh[NOPE + 2 * p], v1 = qh[NOPE + 2 * p + 1];
                        rope_pair(v0, v1, static_cast<float>(pos0 + t), p, a.ROT, a.rope_log_base);
                        qch[a.KL + 2 * p]     = v0;
                        qch[a.KL + 2 * p + 1] = v1;
                    }
                }
            }
            return;
        }
        case q4_hy4_mla_attn: {
            const int32_t KR = a.KL + a.ROT;
            std::vector<float> kdec(static_cast<size_t>(KR));
            const maya_kv_format fmt = (a.kv_fmt == 0) ? MAYA_KV_F32 : ((a.kv_fmt == 1) ? MAYA_KV_F16 : MAYA_KV_FP8);
            const size_t rb = maya::kv::GpuStore::elem_bytes_for(fmt, static_cast<uint32_t>(KR));
            for (int32_t t = 0; t < a.T; ++t) {
                const int32_t pos    = pos0 + t;
                const int32_t swa_lo = (a.N_SWA > 0 && pos + 1 > a.N_SWA) ? (pos + 1 - a.N_SWA) : 0;
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *qh = a.x + (static_cast<size_t>(t) * a.H + h) * KR;
                    float *oh       = a.out + (static_cast<size_t>(t) * a.H + h) * a.KL;
                    bool has_m      = (a.w != nullptr);
                    float m         = has_m ? a.w[h] : -std::numeric_limits<float>::infinity();
                    float denom     = has_m ? 1.0f : 0.0f;
                    std::fill(oh, oh + a.KL, 0.0f);
                    for (int32_t j = swa_lo; j <= pos; ++j) {
                        const float *kr = nullptr;
                        if (a.kv_fmt == 0) {
                            kr = a.state + static_cast<size_t>(j) * KR;
                        } else {
                            const uint8_t *src = reinterpret_cast<const uint8_t *>(a.state) + static_cast<size_t>(j) * rb;
                            maya::kv::GpuStore::decode_row_host(fmt, static_cast<uint32_t>(KR), src, kdec.data());
                            kr = kdec.data();
                        }
                        double dot = 0.0;
                        for (int32_t i = 0; i < KR; ++i) dot += static_cast<double>(qh[i]) * static_cast<double>(kr[i]);
                        const float score = static_cast<float>(dot) * a.attn_scale;
                        float alpha = 1.0f, wj = 0.0f;
                        if (!has_m) {
                            m = score; denom = 1.0f; alpha = 0.0f; wj = 1.0f; has_m = true;
                        } else if (score > m) {
                            alpha = std::exp(m - score);
                            denom = denom * alpha + 1.0f;
                            m = score;
                            wj = 1.0f;
                        } else {
                            wj = std::exp(score - m);
                            denom += wj;
                        }
                        for (int32_t i = 0; i < a.KL; ++i) oh[i] = oh[i] * alpha + wj * kr[i];
                    }
                    const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                    for (int32_t i = 0; i < a.KL; ++i) oh[i] *= inv_d;
                }
            }
            return;
        }
        case q4_hy4_sigmoid_mul: {
            const size_t n = static_cast<size_t>(a.T) * static_cast<size_t>(a.E);
            for (size_t i = 0; i < n; ++i) a.out[i] *= sigf(a.x[i]);
            return;
        }
        case q4_hy4_swiglu_clamp: {
            const size_t n = static_cast<size_t>(a.T) * static_cast<size_t>(a.E);
            for (size_t i = 0; i < n; ++i) {
                float gv = a.x[i], uv = a.x2[i];
                if (a.clamp_limit > 0.0f) {
                    gv = std::min(gv, a.clamp_limit);
                    uv = std::max(-a.clamp_limit, std::min(a.clamp_limit, uv));
                }
                a.out[i] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
            return;
        }
        default:
            throw q4::error("HostMultiGpuDev: unsupported hy4_ext op " + std::to_string(a.op));
        }
    }

    void ik2_ext(const q4_launch &, const q4a_ik2 &a) override {
        if (a.op == q4_ik2_embed_norm) {
            const int32_t tok = a.d_tok ? a.d_tok[0] : 0;
            const uint8_t *rp = a.w_d.data + static_cast<size_t>(tok) * a.w_d.row_bytes;
            if (a.w_d.type == q4::T_F32) {
                std::memcpy(a.out, rp, static_cast<size_t>(a.E) * sizeof(float));
            } else {
                q4::dequantize_row(a.w_d.type, rp, a.out, static_cast<int64_t>(a.E));
            }
            if (a.w) {
                double ss = 0.0;
                for (int32_t e = 0; e < a.E; ++e) ss += static_cast<double>(a.out[e]) * a.out[e];
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / a.E) + a.eps);
                for (int32_t e = 0; e < a.E; ++e) a.out[e] *= inv * a.w[e];
            }
            return;
        }
        throw q4::error("HostMultiGpuDev::ik2_ext unsupported op " + std::to_string(a.op));
    }

    bool argmax_rows(const q4_launch &, const float *logits, int32_t n_rows, int32_t n_vocab,
                     void *, int32_t *out_dev) override {
        for (int32_t r = 0; r < n_rows; ++r) {
            const float *row = logits + static_cast<size_t>(r) * static_cast<size_t>(n_vocab);
            int32_t best = 0;
            float mx = row[0];
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (!std::isfinite(row[v])) { best = -1; break; }
                if (row[v] > mx) { mx = row[v]; best = v; }
            }
            out_dev[r] = best;
        }
        return true;
    }

    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void rope(const q4_launch &, const q4a_rope &) override {}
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
    void draft_pick(const q4_launch &, const q4a_head &a) override {
        if (!a.logits || a.n_vocab <= 0 || !a.tokens || !a.p_top || !a.stop) return;
        if (*a.stop != 0) return;
        const int32_t k = std::clamp(a.k, 1, std::min<int32_t>(a.n_vocab, Q4A_DRAFT_K));
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(static_cast<size_t>(a.n_vocab));
        for (int32_t j = 0; j < a.n_vocab; ++j) {
            cand.push_back({a.logits[j], j});
        }
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                          [](const auto &p, const auto &q) {
                              if (p.first != q.first) return p.first > q.first;
                              return p.second < q.second;
                          });
        const float mx = cand[0].first;
        double sum = 0.0;
        for (int32_t j = 0; j < k; ++j) sum += std::exp(static_cast<double>(cand[static_cast<size_t>(j)].first - mx));
        const float p0 = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
        a.tokens[a.i] = cand[0].second;
        a.p_top[a.i]  = p0;
        if (p0 < a.p_min) *a.stop = a.i + 1;
    }
    void decode_rows(const q4_launch &, const q4a_mm &) override {}
    void selftest(const q4_launch &, const q4a_selftest &) override {}
    void nc_ext(const q4_launch &, const q4a_nc &a) override {
        auto sig = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
        switch (a.op) {
            case q4_nc_wide_init: {
                for (int32_t t = 0; t < a.T; ++t) {
                    for (int32_t s = 0; s < a.WR; ++s) {
                        for (int32_t e = 0; e < a.E; ++e) {
                            a.state[(static_cast<size_t>(t) * a.WR + s) * a.E + e] =
                                a.x[static_cast<size_t>(t) * a.E + e];
                        }
                    }
                }
                break;
            }
            case q4_nc_wide_read: {
                for (int32_t t = 0; t < a.T; ++t) {
                    for (int32_t e = 0; e < a.E; ++e) {
                        float acc = 0.0f;
                        for (int32_t s = 0; s < a.WR; ++s) {
                            acc += sig(a.w[s]) * a.state[(static_cast<size_t>(t) * a.WR + s) * a.E + e];
                        }
                        a.out[static_cast<size_t>(t) * a.E + e] = acc;
                    }
                }
                break;
            }
            case q4_nc_wide_write: {
                for (int32_t t = 0; t < a.T; ++t) {
                    for (int32_t e = 0; e < a.E; ++e) {
                        const float delta = a.x2[static_cast<size_t>(t) * a.E + e];
                        for (int32_t s = 0; s < a.WR; ++s) {
                            const float r   = 1.0f - a.max_forget * sig(-a.w[s]);
                            const float w   = 2.0f * sig(a.w2[s]);
                            const size_t off = (static_cast<size_t>(t) * a.WR + s) * a.E + e;
                            a.state[off] = w * delta + r * a.state[off];
                        }
                    }
                }
                break;
            }
            case q4_nc_sq_relu_clamp: {
                const size_t total = static_cast<size_t>(a.T) * static_cast<size_t>(a.E);
                for (size_t i = 0; i < total; ++i) {
                    const float v = a.x[i];
                    float y       = 0.0f;
                    if (v > 0.0f) {
                        if (a.clamp_scale > 0.0f) {
                            const float z  = v / a.clamp_scale;
                            const float e2 = std::exp(-2.0f * z);
                            const float u  = a.clamp_scale * ((1.0f - e2) / (1.0f + e2));
                            y              = u * u;
                        } else {
                            y = v * v;
                        }
                    }
                    a.out[i] = y;
                }
                break;
            }
            case q4_nc_dsa_kv_append: {
                const size_t kv_stride = static_cast<size_t>(a.KVH) * static_cast<size_t>(a.D);
                for (int32_t t = 0; t < a.T; ++t) {
                    const size_t dst_off = static_cast<size_t>(a.pos0 + t) * kv_stride;
                    const size_t src_off = static_cast<size_t>(t) * kv_stride;
                    std::memcpy(a.state + dst_off, a.x2 + src_off, kv_stride * sizeof(float));
                    std::memcpy(a.state2 + dst_off, a.x3 + src_off, kv_stride * sizeof(float));
                    if (a.ID > 0 && a.x6 && a.state3) {
                        std::memcpy(a.state3 + static_cast<size_t>(a.pos0 + t) * a.ID,
                                    a.x6 + static_cast<size_t>(t) * a.ID,
                                    static_cast<size_t>(a.ID) * sizeof(float));
                    }
                }
                break;
            }
            case q4_nc_dsa_attn: {
                const float scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / std::sqrt(static_cast<float>(a.D)));
                const size_t kv_stride = static_cast<size_t>(a.KVH) * static_cast<size_t>(a.D);
                const int32_t q_per_kv = std::max(1, a.H / std::max(1, a.KVH));
                for (int32_t t = 0; t < a.T; ++t) {
                    const int32_t n_keys = a.pos0 + t + 1;
                    for (int32_t h = 0; h < a.H; ++h) {
                        const int32_t kvh = h / q_per_kv;
                        const float *q = a.x + (static_cast<size_t>(t) * a.H + h) * a.D;
                        std::vector<float> sc(static_cast<size_t>(n_keys), 0.0f);
                        float mx = -1e30f;
                        for (int32_t k = 0; k < n_keys; ++k) {
                            const float *kv = a.state + static_cast<size_t>(k) * kv_stride + static_cast<size_t>(kvh) * a.D;
                            float dot = 0.0f;
                            for (int32_t d = 0; d < a.D; ++d) dot += q[d] * kv[d];
                            sc[static_cast<size_t>(k)] = dot * scale;
                            if (sc[static_cast<size_t>(k)] > mx) mx = sc[static_cast<size_t>(k)];
                        }
                        float sum = 0.0f;
                        for (float &v : sc) { v = std::exp(v - mx); sum += v; }
                        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        float *o = a.out + (static_cast<size_t>(t) * a.H + h) * a.D;
                        std::fill(o, o + a.D, 0.0f);
                        for (int32_t k = 0; k < n_keys; ++k) {
                            const float p = sc[static_cast<size_t>(k)] * inv;
                            const float *vv = a.state2 + static_cast<size_t>(k) * kv_stride + static_cast<size_t>(kvh) * a.D;
                            for (int32_t d = 0; d < a.D; ++d) o[d] += p * vv[d];
                        }
                    }
                }
                break;
            }
            case q4_nc_moe_route: {
                for (int32_t t = 0; t < a.T; ++t) {
                    const float *r = a.x + static_cast<size_t>(t) * a.n_expert;
                    std::vector<std::pair<float, int32_t>> cand;
                    cand.reserve(static_cast<size_t>(a.n_expert));
                    for (int32_t e = 0; e < a.n_expert; ++e) {
                        const float b = a.x2 ? a.x2[e] : 0.0f;
                        const float s = (a.mode == 1) ? sig(r[e] + b) : (sig(r[e]) + b);
                        cand.push_back({s, e});
                    }
                    std::stable_sort(cand.begin(), cand.end(), [](const auto &p, const auto &q) {
                        return p.first > q.first;
                    });
                    float wsum = 0.0f;
                    for (int32_t k = 0; k < a.top_k; ++k) {
                        const int32_t e = cand[static_cast<size_t>(k)].second;
                        a.sel_idx[static_cast<size_t>(t) * a.top_k + k] = e;
                        const float w = sig(r[e]);
                        a.scores[static_cast<size_t>(t) * a.top_k + k] = w;
                        wsum += w;
                    }
                    const float inv = (wsum > 1e-12f) ? (a.routed_scale / wsum) : 0.0f;
                    for (int32_t k = 0; k < a.top_k; ++k) {
                        a.scores[static_cast<size_t>(t) * a.top_k + k] *= inv;
                    }
                }
                break;
            }
            case q4_nc_moe_w1_sqrelu: {
                const int32_t n_in  = a.w_d.n_in;
                const int32_t n_out = a.w_d.n_out;
                const uint8_t *base = static_cast<const uint8_t *>(a.w_d.data);
                for (int32_t t = 0; t < a.T; ++t) {
                    const float *xt = a.x + static_cast<size_t>(t) * n_in;
                    for (int32_t k = 0; k < a.top_k; ++k) {
                        const int32_t eid = a.sel_idx[static_cast<size_t>(t) * a.top_k + k];
                        const uint8_t *ep = a.w_d.experts ? a.w_d.experts[eid]
                                                          : (base + static_cast<size_t>(eid) * a.w_d.expert_stride);
                        const float *w = reinterpret_cast<const float *>(ep);
                        float *o = a.out + (static_cast<size_t>(t) * a.top_k + k) * n_out;
                        for (int32_t r = 0; r < n_out; ++r) {
                            double acc = 0.0;
                            const float *wr = w + static_cast<size_t>(r) * n_in;
                            for (int32_t c = 0; c < n_in; ++c) acc += static_cast<double>(wr[c]) * xt[c];
                            float v = static_cast<float>(acc);
                            float y = 0.0f;
                            if (v > 0.0f) {
                                if (a.clamp_scale > 0.0f) {
                                    const float z  = v / a.clamp_scale;
                                    const float e2 = std::exp(-2.0f * z);
                                    const float u  = a.clamp_scale * ((1.0f - e2) / (1.0f + e2));
                                    y = u * u;
                                } else {
                                    y = v * v;
                                }
                            }
                            o[r] = y;
                        }
                    }
                }
                break;
            }
            case q4_nc_moe_w2_accum: {
                const int32_t n_in  = a.w_d.n_in;
                const int32_t n_out = a.w_d.n_out;
                const uint8_t *base = static_cast<const uint8_t *>(a.w_d.data);
                for (int32_t t = 0; t < a.T; ++t) {
                    float *ot = a.out + static_cast<size_t>(t) * n_out;
                    std::fill(ot, ot + n_out, 0.0f);
                    for (int32_t k = 0; k < a.top_k; ++k) {
                        const int32_t eid = a.sel_idx[static_cast<size_t>(t) * a.top_k + k];
                        const float wt    = a.scores[static_cast<size_t>(t) * a.top_k + k];
                        const float *ht   = a.x + (static_cast<size_t>(t) * a.top_k + k) * n_in;
                        const uint8_t *ep = a.w_d.experts ? a.w_d.experts[eid]
                                                          : (base + static_cast<size_t>(eid) * a.w_d.expert_stride);
                        const float *w = reinterpret_cast<const float *>(ep);
                        for (int32_t r = 0; r < n_out; ++r) {
                            double acc = 0.0;
                            const float *wr = w + static_cast<size_t>(r) * n_in;
                            for (int32_t c = 0; c < n_in; ++c) acc += static_cast<double>(wr[c]) * ht[c];
                            ot[r] += wt * static_cast<float>(acc);
                        }
                    }
                }
                break;
            }
            case q4_nc_moe_accum_add: {
                for (int32_t t = 0; t < a.T; ++t) {
                    const float sc = (a.mode == 1 && a.scores) ? a.scores[static_cast<size_t>(t) * a.top_k + a.slot]
                                                               : a.routed_scale;
                    for (int32_t e = 0; e < a.E; ++e) {
                        a.out[static_cast<size_t>(t) * a.E + e] += sc * a.x[static_cast<size_t>(t) * a.E + e];
                    }
                }
                break;
            }
            default:
                throw q4::error("HostMultiGpuDev::nc_ext unsupported op " + std::to_string(a.op));
        }
    }

private:
    struct CapturedAr {
        std::vector<const float *> in;
        std::vector<float *>       out;
        std::vector<const float *> res;
        size_t                     n    = 0;
        bool                       live = false;
    };
    struct CommSlot {
        std::vector<int32_t>    devs;
        size_t                  max_floats     = 0;
        uint8_t                 effective_mode = 3u;
        bool                    full_p2p       = false;
        bool                    live           = false;
        std::vector<CapturedAr> graphs;
    };

    std::vector<int>         devs_;
    MockMultiGpuConfig       cfg_;
    std::vector<q4_dev_info> infos_;
    std::atomic<int>         next_ev_{0};
    int                      next_graph_ = 0;
    std::mutex               mu_;
    std::vector<CommSlot>    comms_;
};

std::vector<q4_dev_info> probe_host_multigpu() {
    HostMultiGpuDev tmp({0, 1, 2, 3, 4, 5, 6, 7, 8}, false);
    std::vector<q4_dev_info> out;
    for (int i = 0; i < tmp.n_devices(); ++i) out.push_back(tmp.info(i));
    return out;
}

HostMultiGpuDev *create_host_multigpu(const std::vector<int> &devs, bool repeatable) {
    return new HostMultiGpuDev(devs, repeatable);
}

const maya_backend_ops_v1 *host_multigpu_table() {
    static const maya_backend_ops_v1 t =
        maya::backend::describe<HostMultiGpuDev, probe_host_multigpu, create_host_multigpu>();
    return &t;
}

// =============================================================================
// Tiny GGUF Fixture Builder (8 layers -> cleanly spans TP=2, 3, 4, 8)
// =============================================================================

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x51a72101ull;
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

struct MiniKv {
    struct Entry {
        std::string key;
        uint32_t    type = 0;
        std::vector<uint8_t> val;
    };
    std::vector<Entry> items;
    static void push_u32(std::vector<uint8_t> &b, uint32_t v) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
        b.insert(b.end(), p, p + 4);
    }
    static void push_u64(std::vector<uint8_t> &b, uint64_t v) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
        b.insert(b.end(), p, p + 8);
    }
    static void push_str(std::vector<uint8_t> &b, const std::string &s) {
        push_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void u32(const std::string &k, uint32_t v) {
        Entry e{k, 4u, {}};
        push_u32(e.val, v);
        items.push_back(std::move(e));
    }
    void str(const std::string &k, const std::string &v) {
        Entry e{k, 8u, {}};
        push_str(e.val, v);
        items.push_back(std::move(e));
    }
    void bool_arr(const std::string &k, const std::vector<uint8_t> &v) {
        Entry e{k, 9u, {}};
        push_u32(e.val, 7u);
        push_u64(e.val, v.size());
        e.val.insert(e.val.end(), v.begin(), v.end());
        items.push_back(std::move(e));
    }
};

struct MiniTensor {
    std::string          name;
    std::vector<int64_t> dims;
    std::vector<float>   data;
};

MiniTensor make_f32_tensor(const std::string &name, const std::vector<int64_t> &dims) {
    MiniTensor t{name, dims, {}};
    size_t n = 1;
    for (int64_t d : dims) n *= static_cast<size_t>(d);
    t.data.resize(n);
    uint64_t h = 0xcbf29ce484222325ull;
    for (char c : name) {
        h ^= static_cast<uint8_t>(c);
        h *= 0x100000001b3ull;
    }
    const bool is_norm = name.find("norm") != std::string::npos;
    for (size_t i = 0; i < n; ++i) {
        h ^= h >> 12;
        h ^= h << 25;
        h ^= h >> 27;
        const float u = static_cast<float>((h * 0x2545F4914F6CDD1Dull) >> 40) / static_cast<float>(1ull << 24);
        t.data[i] = is_norm ? (0.85f + 0.3f * u) : ((u - 0.5f) * 0.16f);
    }
    return t;
}

void write_mini_gguf(const std::string &path, MiniKv kv, const std::vector<MiniTensor> &tensors) {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { MiniKv::push_u32(out, v); };
    auto push_u64 = [&](uint64_t v) { MiniKv::push_u64(out, v); };
    auto push_str = [&](const std::string &s) { MiniKv::push_str(out, s); };
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3u);
    push_u64(tensors.size());
    push_u64(kv.items.size());
    for (const auto &e : kv.items) {
        push_str(e.key);
        push_u32(e.type);
        out.insert(out.end(), e.val.begin(), e.val.end());
    }
    uint64_t offset = 0;
    for (const auto &t : tensors) {
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.dims.size()));
        for (int64_t d : t.dims) push_u64(static_cast<uint64_t>(d));
        push_u32(0u);  // F32
        push_u64(offset);
        const uint64_t nb = t.data.size() * sizeof(float);
        offset = ((offset + nb + 31ull) / 32ull) * 32ull;
    }
    while ((out.size() % 32u) != 0u) out.push_back(0u);
    for (const auto &t : tensors) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(t.data.data());
        out.insert(out.end(), p, p + t.data.size() * sizeof(float));
        while ((out.size() % 32u) != 0u) out.push_back(0u);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "write_mini_gguf open");
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

constexpr uint32_t kNL = 4, kE = 256, kH = 8, kKVH = 2, kHD = 32, kROT = 8, kWin = 8, kNE = 8, kNEU = 2,
                   kNFF = 32, kNS = 16, kVocab = 64;

struct TinyModelSpec {
    const char *id;
    const char *arch;
    const char *prefix;
    uint32_t    caps;
    maya::recipe::layer_recipe layers[kNL];
};

const TinyModelSpec kPluginModels[] = {
    {"ik2", "inkling2", "ik2",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)}}},
    {"nemochonk", "nemochonk", "nemochonk",
     maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
    {"glm53", "glm53", "glm53",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
    {"ds4", "deepseek4", "ds4",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)}}},
    {"hy4", "hy4_flash", "hy4",
     maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
};

void write_tiny_nlayer_fixture(const std::string &path, const TinyModelSpec &spec, uint32_t nl) {
    uint32_t hc = 0;
    std::vector<maya::recipe::layer_recipe> lrs(nl);
    for (uint32_t i = 0; i < nl; ++i) {
        lrs[i] = spec.layers[i % kNL];
        if ((lrs[i].flags & maya::recipe::flag_hc) != 0) hc = 4;
    }
    maya::recipe::model_config_view v{};
    v.n_layer = nl; v.n_embd = kE; v.n_head = kH; v.n_kv_head = kKVH; v.head_dim = kHD;
    v.n_expert = kNE; v.n_expert_used = kNEU; v.n_ff = kNFF; v.n_shared = kNS;
    v.hc_mult = hc; v.n_rot = kROT; v.n_vocab = kVocab; v.window = kWin;
    v.capabilities = spec.caps; v.layers = lrs.data();

    const std::string p = std::string(spec.prefix) + ".";
    MiniKv kv;
    kv.str("general.architecture", spec.arch);
    kv.str("general.name", std::string("tiny-h21-") + spec.id);
    kv.str("maya.meta_prefix", spec.prefix);
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "{{ prompt }}");
    kv.u32(p + "vocab_size", kVocab);
    kv.u32(p + "block_count", nl);
    kv.u32(p + "context_length", 256u);
    kv.u32(p + "embedding_length", kE);
    kv.u32(p + "attention.head_count", kH);
    kv.u32(p + "attention.head_count_kv", kKVH);
    kv.u32(p + "attention.key_length", kHD);
    kv.u32(p + "expert_count", kNE);
    kv.u32(p + "expert_used_count", kNEU);
    kv.u32(p + "feed_forward_length", kNFF);
    kv.u32(p + "expert_shared_feed_forward_length", kNS);
    kv.u32(p + "hyper_connection.count", hc);
    kv.u32(p + "rope.dimension_count", kROT);
    kv.u32(p + "attention.sliding_window", kWin);
    kv.str(p + "kv_format", maya::recipe::kv_format_name(lrs[0].kv_format));
    std::vector<uint8_t> recr(nl, 0), side(nl, 0);
    for (uint32_t i = 0; i < nl; ++i) {
        recr[i] = (lrs[i].mixer == maya::recipe::mixer_kda) ? 1u : 0u;
        side[i] = ((lrs[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0) ? 1u : 0u;
    }
    kv.bool_arr("maya.layer_is_recurrent", recr);
    kv.bool_arr("maya.layer_is_side", side);

    std::vector<MiniTensor> tensors;
    for (uint32_t il = 0; il < nl; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(v, il, list, 48);
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<int64_t> dims;
            for (uint32_t d = 0; d < list[i].rank; ++d) dims.push_back(list[i].dims[d]);
            tensors.push_back(make_f32_tensor(list[i].name, dims));
        }
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(v, globals, 3);
    for (uint32_t i = 0; i < g; ++i) {
        std::vector<int64_t> dims;
        for (uint32_t d = 0; d < globals[i].rank; ++d) dims.push_back(globals[i].dims[d]);
        tensors.push_back(make_f32_tensor(globals[i].name, dims));
    }
    write_mini_gguf(path, std::move(kv), tensors);
}

void write_tiny_8layer_fixture(const std::string &path, const TinyModelSpec &spec) {
    write_tiny_nlayer_fixture(path, spec, kNL);
}

void write_real_ik2_gguf(const std::string &path, uint32_t nl, bool with_attn_res,
                         bool with_exl3_output_only = false, uint32_t num_loops = 1u,
                         uint32_t loop_start = 0u, uint32_t loop_end = 0u) {
    constexpr uint32_t E = 64, H = 8, KVH = 2, HD = 16, Q = H * HD, KV = KVH * HD;
    constexpr uint32_t NE = 8, NEU = 2, FF = 64, V = 64, TAPS = 4, REL_EXT = 4, REL_LEN = 4;
    MiniKv kv;
    auto add_f32_kv = [&](const std::string &k, float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        MiniKv::Entry e{k, 6u, {}};
        MiniKv::push_u32(e.val, bits);
        kv.items.push_back(std::move(e));
    };
    auto add_u32_arr = [&](const std::string &k, const std::vector<uint32_t> &a) {
        MiniKv::Entry e{k, 9u, {}};
        MiniKv::push_u32(e.val, 4u);
        MiniKv::push_u64(e.val, a.size());
        for (uint32_t x : a) MiniKv::push_u32(e.val, x);
        kv.items.push_back(std::move(e));
    };
    const uint32_t n_vis =
        (num_loops > 1u && loop_end > loop_start) ? (nl + (num_loops - 1u) * (loop_end - loop_start)) : nl;
    kv.str("general.architecture", "inkling2");
    kv.u32("inkling2.block_count", n_vis);
    kv.u32("inkling2.context_length", 256);
    kv.u32("inkling2.embedding_length", E);
    add_u32_arr("inkling2.attention.head_count", std::vector<uint32_t>(n_vis, H));
    add_u32_arr("inkling2.attention.head_count_kv", std::vector<uint32_t>(n_vis, KVH));
    kv.u32("inkling2.attention.key_length", HD);
    kv.u32("inkling2.attention.value_length", HD);
    kv.u32("inkling2.attention.sliding_window", 32);
    std::vector<uint8_t> swa_pat(n_vis, 1u);
    swa_pat[n_vis - 1u] = 0u;
    kv.bool_arr("inkling2.attention.sliding_window_pattern", swa_pat);
    add_f32_kv("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
    add_f32_kv("inkling2.attention.qk_clip", 22.6274166f);
    add_f32_kv("inkling2.attention.relative_clip", 8.0f);
    kv.u32("inkling2.attention.relative_extent", REL_EXT);
    kv.u32("inkling2.attention.relative_length", REL_LEN);
    kv.u32("inkling2.attn_res.block_size", n_vis);
    kv.u32("inkling2.shortconv.l_cache", TAPS);
    kv.u32("inkling2.expert_count", NE);
    kv.u32("inkling2.expert_used_count", NEU);
    kv.u32("inkling2.feed_forward_length", FF);
    kv.u32("inkling2.expert_feed_forward_length", FF);
    add_f32_kv("inkling2.expert_weights_scale", 8.0f);
    add_f32_kv("inkling2.activation.situ_beta", 4.0f);
    add_f32_kv("inkling2.activation.situ_linear_beta", 25.0f);
    add_f32_kv("inkling2.final_logit_softcapping", 30.0f);
    kv.u32("inkling2.num_loops", num_loops);
    if (num_loops > 1u) {
        kv.u32("inkling2.loop.core_start", loop_start);
        kv.u32("inkling2.loop.core_end", loop_end);
    }
    kv.u32("inkling2.vocab_size", V);
    kv.u32("inkling2.vocab_size_unpadded", V);
    kv.str("inkling2.kv_format", "fp8");
    kv.bool_arr("maya.layer_is_recurrent", std::vector<uint8_t>(n_vis, 0u));
    kv.bool_arr("maya.layer_is_side", std::vector<uint8_t>(n_vis, 0u));

    std::vector<MiniTensor> ts;
    auto add = [&](const std::string &nm, std::vector<int64_t> dm) {
        ts.push_back(make_f32_tensor(nm, dm));
    };
    add("token_embd.weight", {E, V});
    add("token_embd_norm.weight", {E});
    add("output_norm.weight", {E});
    if (with_exl3_output_only) {
        // P0-06: separate EXL3 output matrix (4.0 bpw trellis, [V, E] = [64, 64] -> 16 tiles * 128 B = 2048 B)
        // with NO plain output.weight tensor.
        kv.u32("inkling2.exl3.bits_x2", 8u);
        kv.str("inkling2.exl3.codebook", "mul1");
        const int64_t trellis_f32s = static_cast<int64_t>(((V / 16u) * (E / 16u) * 128u) / sizeof(float));
        add("output.trellis", {trellis_f32s});
    } else {
        add("output.weight", {E, V});
    }
    if (with_attn_res) add("output_res_query.weight", {E});
    for (uint32_t il = 0; il < nl; ++il) {
        const std::string bp = "blk." + std::to_string(il) + ".";
        add(bp + "attn_norm.weight", {E});
        add(bp + "ffn_norm.weight", {E});
        add(bp + "attn_q.weight", {E, Q});
        add(bp + "attn_k.weight", {E, KV});
        add(bp + "attn_v.weight", {E, KV});
        add(bp + "attn_output.weight", {Q, E});
        add(bp + "attn_gate.weight", {E, Q});
        add(bp + "attn_k_conv.weight", {TAPS, KV});
        add(bp + "attn_v_conv.weight", {TAPS, KV});
        add(bp + "attn_post_conv.weight", {TAPS, E});
        add(bp + "ffn_post_conv.weight", {TAPS, E});
        add(bp + "attn_q_clip.weight", {HD, H});
        add(bp + "attn_rel.weight", {E, H * REL_LEN});
        add(bp + "attn_rel_bias.weight", {REL_LEN, REL_EXT});
        add(bp + "attn_rel_clip.weight", {REL_LEN, H});
        add(bp + "attn_sink_proj.weight", {E, H});
        if (with_attn_res) {
            if (il > 0) add(bp + "attn_res_query.weight", swa_pat[il] == 0 ? std::vector<int64_t>{E, 3} : std::vector<int64_t>{E});
            add(bp + "ffn_res_query.weight", {E});
        }
        if (swa_pat[il] == 0) {
            add(bp + "attn_k_conv_proj.weight", {E, KVH * TAPS});
            add(bp + "attn_v_conv_proj.weight", {E, KVH * TAPS});
            add(bp + "attn_q_inp_norm.weight", {E});
            add(bp + "attn_k_inp_norm.weight", {E});
            add(bp + "attn_v_inp_norm.weight", {E});
        }
        add(bp + "ffn_gate_inp.weight", {E, NE});
        add(bp + "exp_probs_b.bias", {NE});
        add(bp + "ffn_gate_exps.weight", {E, FF, NE});
        add(bp + "ffn_up_exps.weight", {E, FF, NE});
        add(bp + "ffn_down_exps.weight", {FF, E, NE});
    }
    write_mini_gguf(path, std::move(kv), ts);
}

// =============================================================================
// Suite 1: 6-Model Scope Guard + TP=2/3/4/8 Planner + DFly2.1 Head-TP Guard
// =============================================================================

void test_scope_and_planner() {
    using namespace maya::exec;

    // Strictly 6 in-scope models ONLY.
    const char *in_scope[] = {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"};
    for (const char *m : in_scope) {
        require(is_tp_in_scope_model(m, ""), std::string("expected in-scope: ") + m);
    }
    require(is_tp_in_scope_model("glm53", "glm5-next"), "glm53 Flash must be in scope");
    require(!is_tp_in_scope_model("glm53", "glm-dsa"), "GLM-5.3-744B (glm-dsa) must be excluded");
    require(!is_tp_in_scope_model("ik2", "ik2_small"), "Inkling-2-Small must be excluded");
    require(!is_tp_in_scope_model("mm3", ""), "mm3 must be excluded");
    require(!is_tp_in_scope_model("ling", ""), "ling must be excluded");
    require(!is_tp_in_scope_model("qwen38", ""), "qwen38 must be excluded");

    for (uint32_t tp : {2u, 3u, 4u, 8u}) {
        std::vector<DeviceBudget> homog(tp);
        std::vector<int> dev_ids(tp);
        for (uint32_t r = 0; r < tp; ++r) {
            homog[r]   = DeviceBudget{static_cast<int>(r + 1u), 14ull << 30, 448.0 * 10.0, 448.0, false};
            dev_ids[r] = static_cast<int>(r + 1u);
        }
        for (const char *m : in_scope) {
            TopologyInput tin{};
            tin.module_id              = m;
            tin.architecture           = (std::strcmp(m, "glm53") == 0) ? "glm5-next" : m;
            tin.layer_in.n_layer       = 32u;
            tin.layer_in.layer_bytes.assign(32u, 512ull << 20);
            tin.n_head                 = 32u;
            tin.n_kv_head              = 8u;
            tin.n_expert               = 64u;
            tin.n_vocab                = 131072u;
            tin.n_ff                   = (std::strcmp(m, "glm53") == 0) ? 2048u : 1024u;
            tin.expert_bytes_per_layer = 384ull << 20;
            tin.dense_bytes_total      = 4ull << 30;
            tin.has_shared_experts     = true;
            tin.allow_head_tp          = true;

            // P1-01/P1-02: ik2 has no live intra-layer TP executor, so standalone multi_gpu_plan
            // refuses IK2 TP cleanly (falling back to Pipeline with tp_vetoed=true).
            const MultiGpuPlan p = plan_multi_gpu_topology(homog, tin);
            if (std::strcmp(m, "ik2") == 0) {
                require(p.topology == MultiGpuTopology::Pipeline && p.tp_vetoed,
                        "P1-01/P1-02: standalone ik2 refuses TP=" + std::to_string(tp));
                continue;
            }
            require(p.topology == MultiGpuTopology::TensorParallel, std::string(m) + " TP=" + std::to_string(tp));
            require(p.is_homogeneous && p.replicate_shared_experts, "shared experts replicated");
            require(p.head_tp_enabled && !p.head_tp_guarded_by_dfly2, "head_tp enabled without DFly2.1");
            require(p.vocab_head_tp.check().empty() && p.vocab_head_tp.total == tin.n_vocab, "vocab_head_tp valid");

            const std::string sum = format_tp_split_summary(p, dev_ids, "p2p-bf16-direct");
            require(sum.find("TP=" + std::to_string(tp)) != std::string::npos, "summary has TP degree");
            require(sum.find("allreduce=p2p-bf16-direct") != std::string::npos, "summary has transport");
            require(sum.find("shared_experts=replicated") != std::string::npos, "summary has shared_experts");
            require(sum.find("head_tp=on(") != std::string::npos, "summary has head_tp=on");

            // Mandatory DFly2.1 guard (012242b5): shared-head DFly2.1 disables head_tp!
            TopologyInput tin_df = tin;
            tin_df.dfly2_active      = true;
            tin_df.dfly2_own_lm_head = false;
            const MultiGpuPlan p_df = plan_multi_gpu_topology(homog, tin_df);
            require(p_df.topology == MultiGpuTopology::TensorParallel, "DFly2.1 keeps TP");
            require(!p_df.head_tp_enabled && p_df.head_tp_guarded_by_dfly2, "DFly2.1 guard disables head_tp");
            const std::string sum_df = format_tp_split_summary(p_df, dev_ids, "p2p-bf16-direct");
            require(sum_df.find("head_tp=off(dfly2.1-guard)") != std::string::npos, "summary reports dfly2.1-guard");

            // Own-head DFly2.1 allows head_tp to stay enabled.
            TopologyInput tin_own = tin_df;
            tin_own.dfly2_own_lm_head = true;
            const MultiGpuPlan p_own = plan_multi_gpu_topology(homog, tin_own);
            require(p_own.head_tp_enabled && !p_own.head_tp_guarded_by_dfly2, "own lm_head allows head_tp");
        }

        // Out-of-scope models fall back to Pipeline (not TP) and refuse explicit mode="tp".
        for (const char *oos : {"mm3", "ling", "qwen38"}) {
            TopologyInput tin{};
            tin.module_id        = oos;
            tin.layer_in.n_layer = 16u;
            tin.layer_in.layer_bytes.assign(16u, 256ull << 20);
            tin.n_head   = 16u;
            tin.n_expert = 16u;
            tin.n_vocab  = 32000u;
            const MultiGpuPlan p = plan_multi_gpu_topology(homog, tin);
            require(p.topology == MultiGpuTopology::Pipeline, std::string("out-of-scope ") + oos + " stays pipeline");
            bool refused = false;
            tin.preferred_mode = "tp";
            try {
                (void)plan_multi_gpu_topology(homog, tin);
            } catch (const std::invalid_argument &) {
                refused = true;
            }
            require(refused, std::string("explicit TP refused for out-of-scope ") + oos);
        }
    }
    std::cout << "  PASS  Suite 1: 6-model scope guard, TP=2/3/4/8 planner, DFly2.1 head_tp guard & split_summary\n";
}

// =============================================================================
// Suite 2: MultiGpuAllReduce (TpA2aCommunicator ABI + P2P Direct/Copy/Host Fallback)
// =============================================================================

void test_allreduce_transports_and_fallback() {
    using namespace maya::exec;
    constexpr size_t kN = 1024u;

    for (uint32_t tp : {2u, 3u, 4u, 8u}) {
        std::vector<int> devs(tp);
        for (uint32_t r = 0; r < tp; ++r) devs[r] = static_cast<int>(r);

        // Case A: Full P2P mesh -> p2p-bf16-direct + bit-identical fixed-order output + residual fusion.
        g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
        HostMultiGpuDev ops_p2p(devs);
        MultiGpuAllReduce ar_direct(ops_p2p, devs, 0, /*repeatable=*/false, kN, TpAllReduceTransport::Auto);
        require(ar_direct.using_tp_a2a(), "TpA2aCommunicator ABI active");
        require(ar_direct.effective_transport() == TpAllReduceTransport::P2pBf16Direct, "Auto selects p2p-bf16-direct");
        require(std::string(tp_allreduce_transport_name(ar_direct.effective_transport())) == "p2p-bf16-direct",
                "transport name p2p-bf16-direct");

        std::vector<std::vector<float>> h_in(tp, std::vector<float>(kN));
        std::vector<float> h_res(kN);
        std::vector<void *> d_in(tp), d_out(tp), d_res(tp);
        std::vector<const float *> p_in(tp), p_res(tp);
        std::vector<float *> p_out(tp);
        for (size_t i = 0; i < kN; ++i) h_res[i] = h21_frand();
        for (uint32_t r = 0; r < tp; ++r) {
            for (size_t i = 0; i < kN; ++i) h_in[r][i] = h21_frand();
            d_in[r]  = ops_p2p.alloc(devs[r], kN * sizeof(float), q4_mem::device);
            d_out[r] = ops_p2p.alloc(devs[r], kN * sizeof(float), q4_mem::device);
            d_res[r] = ops_p2p.alloc(devs[r], kN * sizeof(float), q4_mem::device);
            ops_p2p.copy(q4_launch{devs[r], q4_queue_compute}, d_in[r], h_in[r].data(), kN * sizeof(float));
            ops_p2p.copy(q4_launch{devs[r], q4_queue_compute}, d_res[r], h_res.data(), kN * sizeof(float));
            p_in[r]  = static_cast<const float *>(d_in[r]);
            p_out[r] = static_cast<float *>(d_out[r]);
            p_res[r] = static_cast<const float *>(d_res[r]);
        }

        // Exact BF16 fixed rank-order reference.
        std::vector<float> ref(kN, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            float acc = 0.0f;
            for (uint32_t r = 0; r < tp; ++r) acc = acc + q4::bf16_to_fp32(q4::fp32_to_bf16(h_in[r][i]));
            ref[i] = acc + h_res[i];
        }

        ar_direct.all_reduce_bf16(p_in, p_out, kN, p_res, /*sync_after=*/true);
        for (uint32_t r = 0; r < tp; ++r) {
            std::vector<float> got(kN);
            ops_p2p.copy(q4_launch{devs[r], q4_queue_compute}, got.data(), d_out[r], kN * sizeof(float));
            require(std::memcmp(got.data(), ref.data(), kN * sizeof(float)) == 0,
                    "p2p-bf16-direct bit-identical fixed-order sum");
        }

        // Case B: P2pBf16Copy transport.
        MultiGpuAllReduce ar_copy(ops_p2p, devs, 0, false, kN, TpAllReduceTransport::P2pBf16Copy);
        require(ar_copy.effective_transport() == TpAllReduceTransport::P2pBf16Copy, "selects p2p-bf16-copy");
        ar_copy.all_reduce_bf16(p_in, p_out, kN, p_res, true);
        for (uint32_t r = 0; r < tp; ++r) {
            std::vector<float> got(kN);
            ops_p2p.copy(q4_launch{devs[r], q4_queue_compute}, got.data(), d_out[r], kN * sizeof(float));
            require(std::memcmp(got.data(), ref.data(), kN * sizeof(float)) == 0,
                    "p2p-bf16-copy bit-identical fixed-order sum");
        }

        for (uint32_t r = 0; r < tp; ++r) {
            ops_p2p.release(devs[r], d_in[r], q4_mem::device);
            ops_p2p.release(devs[r], d_out[r], q4_mem::device);
            ops_p2p.release(devs[r], d_res[r], q4_mem::device);
        }

        // Case C: Non-P2P probe failure -> automatic fallback to host-bf16.
        g_mock_cfg = MockMultiGpuConfig{true, /*full_p2p=*/false, true, true, 16ull << 30};
        HostMultiGpuDev ops_nop2p(devs);
        MultiGpuAllReduce ar_fb(ops_nop2p, devs, 0, false, kN, TpAllReduceTransport::Auto);
        require(ar_fb.effective_transport() == TpAllReduceTransport::HostBf16,
                "failed P2P probe falls back to host-bf16");
        require(!ar_fb.full_p2p_mesh(), "full_p2p_mesh false");

        // Case D: Backend without tp_comm_* (CPU/SYCL fallback) -> host-bf16 bit-identical fallback.
        g_mock_cfg = MockMultiGpuConfig{true, true, true, /*expose_tp_comm=*/false, 16ull << 30};
        HostMultiGpuDev ops_notp(devs);
        MultiGpuAllReduce ar_cpu(ops_notp, devs, 0, false, kN, TpAllReduceTransport::Auto);
        require(!ar_cpu.using_tp_a2a() && ar_cpu.effective_transport() == TpAllReduceTransport::HostBf16,
                "no tp_comm falls back to CPU host-bf16");
        std::vector<void *> c_in(tp), c_out(tp);
        std::vector<const float *> cp_in(tp);
        std::vector<float *> cp_out(tp);
        for (uint32_t r = 0; r < tp; ++r) {
            c_in[r]  = ops_notp.alloc(devs[r], kN * sizeof(float), q4_mem::device);
            c_out[r] = ops_notp.alloc(devs[r], kN * sizeof(float), q4_mem::device);
            ops_notp.copy(q4_launch{devs[r], q4_queue_compute}, c_in[r], h_in[r].data(), kN * sizeof(float));
            cp_in[r]  = static_cast<const float *>(c_in[r]);
            cp_out[r] = static_cast<float *>(c_out[r]);
        }
        ar_cpu.all_reduce_bf16(cp_in, cp_out, kN);
        std::vector<float> ref_host(kN);
        for (size_t i = 0; i < kN; ++i) {
            float acc = 0.0f;
            for (uint32_t r = 0; r < tp; ++r) acc = acc + q4::bf16_to_fp32(q4::fp32_to_bf16(h_in[r][i]));
            ref_host[i] = q4::bf16_to_fp32(q4::fp32_to_bf16(acc));
        }
        for (uint32_t r = 0; r < tp; ++r) {
            std::vector<float> got(kN);
            ops_notp.copy(q4_launch{devs[r], q4_queue_compute}, got.data(), c_out[r], kN * sizeof(float));
            require(std::memcmp(got.data(), ref_host.data(), kN * sizeof(float)) == 0,
                    "CPU host-bf16 fallback bit-identical across all ranks");
            ops_notp.release(devs[r], c_in[r], q4_mem::device);
            ops_notp.release(devs[r], c_out[r], q4_mem::device);
        }
    }
    std::cout << "  PASS  Suite 2: MultiGpuAllReduce TpA2aCommunicator (direct/copy/host-bf16) across TP=2/3/4/8\n";
}

// =============================================================================
// Suite 3: Sharded Attn/FFN, Sharded Routed Experts, Replicated Shared Experts,
//          Homogeneous head_tp (+ DFly2.1 Guard), & TpGraphCoordinator
// =============================================================================

void test_tp_primitives_and_graphs() {
    using namespace maya::exec;

    g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};

    constexpr int32_t E = 256, NFF = 128, NSFF = 64, V = 192, NE = 16, NEU = 4;
    const uint64_t rb_e   = static_cast<uint64_t>(E / 32) * 34u;
    const uint64_t rb_nff = static_cast<uint64_t>(NFF / 32) * 34u;
    const uint64_t rb_sff = static_cast<uint64_t>(NSFF / 32) * 34u;

    std::vector<uint8_t> w_col, w_row, w_gate, w_up, w_dn, w_sg, w_su, w_sd, w_head;
    fill_q8_0_mat(w_col, NFF, E);
    fill_q8_0_mat(w_row, E, E);
    fill_q8_0_mat(w_gate, NE * NFF, E);
    fill_q8_0_mat(w_up, NE * NFF, E);
    fill_q8_0_mat(w_dn, NE * E, NFF);
    fill_q8_0_mat(w_sg, NSFF, E);
    fill_q8_0_mat(w_su, NSFF, E);
    fill_q8_0_mat(w_sd, E, NSFF);
    fill_q8_0_mat(w_head, V, E);

    std::vector<float> hx(E);
    for (float &v : hx) v = h21_frand();
    const int32_t sel[NEU] = {0, 5, 10, 15};
    const float   wts[NEU] = {0.32f, 0.27f, 0.23f, 0.18f};

    // TP=1 references.
    HostMultiGpuDev ops1({0});
    void *dx1 = ops1.alloc(0, static_cast<size_t>(E) * sizeof(float), q4_mem::device);
    ops1.copy(q4_launch{0, q4_queue_compute}, dx1, hx.data(), static_cast<size_t>(E) * sizeof(float));

    std::vector<float> ref_col, ref_row(E), ref_moe(E), ref_sh(E), ref_logits;
    uint32_t ref_argmax = 0;
    {
        TpColumnParallelLinear c1(ops1, {0}, q4::T_Q8_0, E, NFF, true);
        c1.upload_column_parallel(w_col.data(), rb_e);
        c1.forward_gather({static_cast<const float *>(dx1)}, 1, ref_col);

        TpRowParallelLinear r1(ops1, {0}, q4::T_Q8_0, E, E, true);
        r1.upload_row_parallel(w_row.data(), rb_e, 32u);
        void *dy1 = ops1.alloc(0, static_cast<size_t>(E) * sizeof(float), q4_mem::device);
        r1.forward({static_cast<const float *>(dx1)}, {static_cast<float *>(dy1)}, 1, false);
        ops1.copy(q4_launch{0, q4_queue_compute}, ref_row.data(), dy1, static_cast<size_t>(E) * sizeof(float));

        std::vector<uint64_t> eb(NE, 1ull);
        auto ep1 = maya::multigpu::plan_expert_parallel(1u, eb.data(), NE, nullptr);
        TpMoELayer m1(ops1, {0}, ep1, 0, q4::T_Q8_0, E, NFF, true);
        m1.upload_experts(w_gate.data(), w_up.data(), w_dn.data(), rb_e, rb_nff);
        m1.forward(static_cast<const float *>(dx1), 1, NEU, sel, wts, static_cast<float *>(dy1));
        ops1.copy(q4_launch{0, q4_queue_compute}, ref_moe.data(), dy1, static_cast<size_t>(E) * sizeof(float));

        TpReplicatedSharedExpert s1(ops1, {0}, q4::T_Q8_0, E, NSFF, true);
        s1.upload(w_sg.data(), w_su.data(), w_sd.data(), rb_e, rb_sff);
        s1.forward({static_cast<const float *>(dx1)}, {static_cast<float *>(dy1)}, 1, false);
        ops1.copy(q4_launch{0, q4_queue_compute}, ref_sh.data(), dy1, static_cast<size_t>(E) * sizeof(float));

        const HeadTpDecision hd1 = evaluate_head_tp_policy(true, 1u, V, true, false, false);
        TpHeadShard h1(ops1, {0}, q4::T_Q8_0, E, V, hd1, true);
        h1.upload(w_head.data(), rb_e);
        h1.forward_logits({static_cast<const float *>(dx1)}, 1, ref_logits);
        ref_argmax = h1.forward_argmax({static_cast<const float *>(dx1)});
        ops1.release(0, dy1, q4_mem::device);
    }
    ops1.release(0, dx1, q4_mem::device);

    for (uint32_t tp : {2u, 3u, 4u, 8u}) {
        std::vector<int> devs(tp);
        for (uint32_t r = 0; r < tp; ++r) devs[r] = static_cast<int>(r);
        HostMultiGpuDev ops(devs);

        std::vector<void *> dxs(tp), dys(tp);
        std::vector<const float *> rxs(tp);
        std::vector<float *> rys(tp);
        for (uint32_t r = 0; r < tp; ++r) {
            dxs[r] = ops.alloc(devs[r], static_cast<size_t>(E) * sizeof(float), q4_mem::device);
            dys[r] = ops.alloc(devs[r], static_cast<size_t>(E) * sizeof(float), q4_mem::device);
            ops.copy(q4_launch{devs[r], q4_queue_compute}, dxs[r], hx.data(), static_cast<size_t>(E) * sizeof(float));
            rxs[r] = static_cast<const float *>(dxs[r]);
            rys[r] = static_cast<float *>(dys[r]);
        }

        // 1. Column-parallel linear (sharded output, exact parity vs TP=1).
        {
            TpColumnParallelLinear col(ops, devs, q4::T_Q8_0, E, NFF, false);
            col.upload_column_parallel(w_col.data(), rb_e);
            require(col.total_vram_bytes() == static_cast<uint64_t>(NFF) * rb_e, "col VRAM conserved");
            std::vector<float> got_col;
            col.forward_gather(rxs, 1, got_col);
            require(max_abs_diff(got_col, ref_col) < 1e-5, "col-parallel exact parity vs TP=1");
        }

        // 2. Row-parallel linear (wired to TpA2aCommunicator BF16 AllReduce).
        {
            TpRowParallelLinear row(ops, devs, q4::T_Q8_0, E, E, false);
            row.upload_row_parallel(w_row.data(), rb_e, 32u);
            require(row.effective_transport() == TpAllReduceTransport::P2pBf16Direct, "row uses p2p-bf16-direct");
            const auto &sp = row.shard_plan();
            std::vector<void *> rx_sh(tp);
            std::vector<const float *> px_sh(tp);
            for (uint32_t r = 0; r < tp; ++r) {
                const size_t lc = static_cast<size_t>(sp.shards[r].count());
                rx_sh[r] = ops.alloc(devs[r], lc * sizeof(float), q4_mem::device);
                ops.copy(q4_launch{devs[r], q4_queue_compute}, rx_sh[r], hx.data() + sp.shards[r].begin,
                         lc * sizeof(float));
                px_sh[r] = static_cast<const float *>(rx_sh[r]);
            }
            row.forward(px_sh, rys, 1, true);
            std::vector<float> g0(E), glast(E);
            ops.copy(q4_launch{devs[0], q4_queue_compute}, g0.data(), dys[0], static_cast<size_t>(E) * sizeof(float));
            ops.copy(q4_launch{devs[tp - 1u], q4_queue_compute}, glast.data(), dys[tp - 1u],
                     static_cast<size_t>(E) * sizeof(float));
            require(std::memcmp(g0.data(), glast.data(), static_cast<size_t>(E) * sizeof(float)) == 0,
                    "row-parallel bit-identical across ranks");
            require(cosine_sim(g0, ref_row) >= 0.9999, "row-parallel BF16 parity vs TP=1");
            for (uint32_t r = 0; r < tp; ++r) ops.release(devs[r], rx_sh[r], q4_mem::device);
        }

        // 3. Sharded Routed MoE Experts (1/N VRAM, TpA2aCommunicator BF16 AllReduce).
        {
            std::vector<uint64_t> eb(NE, 1ull);
            auto ep = maya::multigpu::plan_expert_parallel(tp, eb.data(), NE, nullptr);
            TpMoELayer moe(ops, devs, ep, 0, q4::T_Q8_0, E, NFF, false);
            moe.upload_experts(w_gate.data(), w_up.data(), w_dn.data(), rb_e, rb_nff);
            require(moe.effective_transport() == TpAllReduceTransport::P2pBf16Direct, "MoE uses p2p-bf16-direct");
            const uint64_t full_moe_bytes = static_cast<uint64_t>(NE) * (2ull * NFF * rb_e + static_cast<uint64_t>(E) * rb_nff);
            require(moe.total_vram_bytes() == full_moe_bytes, "MoE VRAM conserved across TP ranks");
            for (uint32_t r = 0; r < tp; ++r) {
                require(moe.rank_vram_bytes(r) < full_moe_bytes, "each rank holds strict subset of routed experts");
            }
            moe.forward(rxs[0], 1, NEU, sel, wts, rys[0]);
            std::vector<float> got_moe(E);
            ops.copy(q4_launch{devs[0], q4_queue_compute}, got_moe.data(), dys[0], static_cast<size_t>(E) * sizeof(float));
            require(cosine_sim(got_moe, ref_moe) >= 0.9999, "TP MoE parity vs TP=1");
        }

        // 4. Replicated Shared Experts (identical weights on every rank, ZERO peer copies!).
        {
            TpReplicatedSharedExpert shexp(ops, devs, q4::T_Q8_0, E, NSFF, false);
            shexp.upload(w_sg.data(), w_su.data(), w_sd.data(), rb_e, rb_sff);
            require(shexp.is_replicated_across_ranks(), "shared expert replicated identically across all ranks");
            shexp.forward(rxs, rys, 1, false);
            require(shexp.stats().peer_copies == 0u && shexp.stats().all_reduce_calls == 0u,
                    "replicated shared expert incurs ZERO peer traffic");
            for (uint32_t r = 0; r < tp; ++r) {
                std::vector<float> gs(E);
                ops.copy(q4_launch{devs[r], q4_queue_compute}, gs.data(), dys[r], static_cast<size_t>(E) * sizeof(float));
                require(max_abs_diff(gs, ref_sh) < 1e-5, "replicated shared expert exact parity on every rank");
            }
        }

        // 5. Homogeneous head_tp (enabled vs DFly2.1-guarded).
        {
            const HeadTpDecision hd_on = evaluate_head_tp_policy(true, tp, V, true, /*dfly2=*/false, false);
            require(hd_on.enabled && !hd_on.guarded_by_dfly2, "head_tp enabled on homogeneous TP");
            TpHeadShard head_on(ops, devs, q4::T_Q8_0, E, V, hd_on, false);
            head_on.upload(w_head.data(), rb_e);
            uint64_t sum_vram = 0;
            for (uint32_t r = 0; r < tp; ++r) {
                require(head_on.rank_vram_bytes(r) > 0u, "every rank holds a head_tp vocab shard");
                sum_vram += head_on.rank_vram_bytes(r);
            }
            require(sum_vram == static_cast<uint64_t>(V) * rb_e, "head_tp VRAM sharded 1/N across ranks");
            std::vector<float> got_l;
            head_on.forward_logits(rxs, 1, got_l);
            const uint32_t got_a = head_on.forward_argmax(rxs);
            require(max_abs_diff(got_l, ref_logits) < 1e-5 && got_a == ref_argmax,
                    "sharded head_tp exact logits & argmax parity vs TP=1");

            // With shared-head DFly2.1 active -> head_tp MUST be disabled & replicated on rank 0!
            const HeadTpDecision hd_df = evaluate_head_tp_policy(true, tp, V, true, /*dfly2=*/true, /*own_head=*/false);
            require(!hd_df.enabled && hd_df.guarded_by_dfly2, "DFly2.1 guard disables head_tp");
            TpHeadShard head_df(ops, devs, q4::T_Q8_0, E, V, hd_df, false);
            head_df.upload(w_head.data(), rb_e);
            require(head_df.rank_vram_bytes(0) == static_cast<uint64_t>(V) * rb_e && head_df.rank_vram_bytes(1) == 0u,
                    "DFly2.1 guard keeps full head on rank 0");
            std::vector<float> got_l_df;
            head_df.forward_logits(rxs, 1, got_l_df);
            const uint32_t got_a_df = head_df.forward_argmax(rxs);
            require(max_abs_diff(got_l_df, ref_logits) < 1e-5 && got_a_df == ref_argmax,
                    "DFly2.1-guarded head exact parity vs TP=1");
        }

        // 6. TpGraphCoordinator capture, replay, KV-grow invalidation & generation bump.
        {
            MultiGpuAllReduce ar(ops, devs, 0, false, E, TpAllReduceTransport::Auto);
            TpGraphCoordinator gc(ops, devs, &ar, /*enabled=*/true);
            require(gc.enabled(), "TpGraphCoordinator enabled");
            StepGraphKey key{64u, 0u, 0u, 0u};
            auto emit = [&](size_t r, const q4_launch &l) {
                ops.copy(l, dys[r], dxs[r], static_cast<size_t>(E) * sizeof(float));
            };
            for (int step = 0; step < 5; ++step) {
                gc.run_step(key, true, emit, rxs, rys, E);
            }
            require(gc.has_captured_graphs() && gc.has_captured_allreduce(), "captured rank + TpA2a graphs");
            require(gc.stats().graph_captures == 1u && gc.stats().graph_replays == 5u, "1 capture, 5 replays");

            // Simulate KV grow -> automatic invalidation + re-capture!
            key.kv_cap = 128u;
            gc.run_step(key, true, emit, rxs, rys, E);
            require(gc.stats().graph_invalidations == 1u && gc.stats().graph_captures == 2u,
                    "KV grow invalidated and recaptured TP graphs");

            // Explicit generation bump -> clean invalidation!
            gc.bump_generation();
            require(!gc.has_captured_graphs() && !gc.has_captured_allreduce() && gc.generation() == 1u,
                    "bump_generation invalidated TP graphs");
        }

        for (uint32_t r = 0; r < tp; ++r) {
            ops.release(devs[r], dxs[r], q4_mem::device);
            ops.release(devs[r], dys[r], q4_mem::device);
        }
    }
    std::cout << "  PASS  Suite 3: Col/Row sharding, MoE, Replicated Shared Experts, head_tp+DFly2.1 guard, TP Graphs\n";
}

// =============================================================================
// Suite 4: End-to-End Live gpu_model + make_module_backend Across All In-Scope
//          Models at TP=2, 3, 4, 8 (Parity vs TP=1, DFly2.1 Guard, split_summary_)
// =============================================================================

void test_live_gpu_model_and_module_backend() {
    using namespace maya::exec;

    ScopedTempDir tmp("maya_h21_tp");
    const maya_backend_ops_v1 *ops_tbl = host_multigpu_table();
    g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};

    const uint32_t prompt_u32[4] = {1u, 7u, 13u, 21u};

    auto make_fixture_registry = []() {
        maya::loader::Registry r;
        r.builtin(
            R"({"schema":1,"id":"ik2","display_name":"Inkling 2","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
            q4_test_fixture_ik2_entry);
        r.builtin(
            R"({"schema":1,"id":"nemochonk","display_name":"NemoChonk","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["nemochonk"]})",
            q4_test_fixture_nemochonk_entry);
        r.builtin(
            R"({"schema":1,"id":"glm53","display_name":"GLM-5.3-Flash","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next"]})",
            q4_test_fixture_glm53_entry);
        r.builtin(
            R"({"schema":1,"id":"ds4","display_name":"DeepSeek-V4.1","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["deepseek4","deepseek41"]})",
            q4_test_fixture_ds4_entry);
        r.builtin(
            R"({"schema":1,"id":"hy4","display_name":"Hy4-Flash","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["hy4_flash","hy_v4_flash"]})",
            q4_test_fixture_hy4_entry);
        return r;
    };
    const auto fixture_reg = make_fixture_registry();

    for (const auto &spec : kPluginModels) {
        const std::string prod_path = tmp.file(std::string("prod_") + spec.id + ".gguf");
        const auto pdims = maya_test_prod::write_compact_prod_model_gguf(
            prod_path, spec.id, kVocab, /*with_tokenizer=*/true, /*tp_divisible=*/true);
        (void)pdims;

        // 1. Verify production make_module_backend CPU public backend::append() across ALL 5 models,
        //    plus production make_module_backend TP=2, 3, 4, 8 wiring, split_summary_, head_tp,
        //    DFly2.1 guard, and live GPU public q4::backend::append() TP=1 vs TP=2/3/4/8 parity on hy4! (P2-02(e))
        const int32_t prompt_i32[4] = {1, 7, 13, 21};
        std::vector<float> prod_cpu_logits;
        int32_t prod_cpu_tok = -1;
        {
            module_backend_options opt_cpu{};
            opt_cpu.model_path   = prod_path;
            opt_cpu.backend_name = "cpu";
            opt_cpu.repeatable   = false;
            auto be_cpu = make_module_backend(opt_cpu);
            const int32_t s = be_cpu->seq_new();
            q4::append_options aopt{};
            aopt.logits     = q4::logits_mode::last;
            aopt.logits_out = &prod_cpu_logits;
            q4::seq_input sin{};
            sin.n      = 4;
            sin.tokens = prompt_i32;
            be_cpu->append(s, sin, aopt);
            const uint32_t cpu_vocab = be_cpu->info().n_vocab;
            be_cpu->seq_free(s);
            // P2-02: Verify logit vector size and finiteness BEFORE calling greedy_pick!
            require(!prod_cpu_logits.empty() && prod_cpu_logits.size() == static_cast<size_t>(cpu_vocab),
                    std::string(spec.id) + " CPU public backend::append produced exact n_vocab logits");
            for (size_t vi = 0; vi < prod_cpu_logits.size(); ++vi) {
                require(std::isfinite(prod_cpu_logits[vi]),
                        std::string(spec.id) + " CPU public backend::append logit[" + std::to_string(vi) + "] finite");
            }
            prod_cpu_tok = q4::greedy_pick(prod_cpu_logits.data(), cpu_vocab);
            require(prod_cpu_tok >= 0 && static_cast<uint32_t>(prod_cpu_tok) < cpu_vocab,
                    std::string(spec.id) + " CPU public backend::append produced valid greedy token");
        }
        const bool run_gpu_prod_append = (std::strcmp(spec.id, "hy4") == 0);
        std::vector<float> prod_ref_logits;
        int32_t prod_ref_tok = -1;
        if (run_gpu_prod_append) {
            module_backend_options opt1{};
            opt1.model_path   = prod_path;
            opt1.backend_name = "cuda";
            opt1.gpu_ops      = ops_tbl;
            opt1.devices      = {0};
            opt1.kv_type      = "f32";
            opt1.repeatable   = false;
            auto be1 = make_module_backend(opt1);
            const int32_t s = be1->seq_new();
            q4::append_options aopt{};
            aopt.logits     = q4::logits_mode::last;
            aopt.logits_out = &prod_ref_logits;
            q4::seq_input sin{};
            sin.n      = 4;
            sin.tokens = prompt_i32;
            be1->append(s, sin, aopt);
            const uint32_t ref_vocab = be1->info().n_vocab;
            be1->seq_free(s);
            // P2-02: Verify logit vector size and finiteness BEFORE calling greedy_pick!
            require(!prod_ref_logits.empty() && prod_ref_logits.size() == static_cast<size_t>(ref_vocab),
                    std::string(spec.id) + " TP=1 GPU public backend::append produced exact n_vocab logits");
            for (size_t vi = 0; vi < prod_ref_logits.size(); ++vi) {
                require(std::isfinite(prod_ref_logits[vi]),
                        std::string(spec.id) + " TP=1 GPU public backend::append logit[" + std::to_string(vi) + "] finite");
            }
            prod_ref_tok = q4::greedy_pick(prod_ref_logits.data(), ref_vocab);
            require(prod_ref_tok >= 0 && static_cast<uint32_t>(prod_ref_tok) < ref_vocab,
                    std::string(spec.id) + " TP=1 GPU public backend::append produced valid greedy token");
        }
        for (uint32_t tp : {2u, 3u, 4u, 8u}) {
            std::vector<int> devs(tp);
            for (uint32_t r = 0; r < tp; ++r) devs[r] = static_cast<int>(r);

            module_backend_options opt{};
            opt.model_path     = prod_path;
            opt.backend_name   = "cuda";
            opt.gpu_ops        = ops_tbl;
            opt.devices        = devs;
            opt.kv_type        = run_gpu_prod_append ? "f32" : "";
            opt.repeatable     = false;
            opt.multi_gpu_mode = "tp";
            opt.head_tp        = true;
            // Test DFly2.1 guard directly on hy4!
            const bool test_dfly2_guard = (std::strcmp(spec.id, "hy4") == 0);
            opt.dfly2_active            = test_dfly2_guard;
            opt.dfly2_own_lm_head       = false;

            const uint64_t comms_before = MultiGpuAllReduce::total_comms_created();
            loaded_module_info info{};
            auto be = make_module_backend(opt, &info);
            const uint64_t comms_after = MultiGpuAllReduce::total_comms_created();
            // Compact production fixtures with a live intra-layer TP executor (e.g. ds4/hy4 with
            // tp_divisible=true) activate live TP; fixtures that veto TP (e.g. ik2 or non-TP-eligible
            // compact dims) must veto cleanly BEFORE allocating any communicator.
            if (info.tp_vetoed) {
                require(info.tp_degree == 1u, std::string(spec.id) + " honest pipeline tp_degree == 1");
                require(!info.tp_live_allreduce, std::string(spec.id) + " vetoed tp_live_allreduce == false");
                require(info.tp_transport == "none", std::string(spec.id) + " vetoed tp_transport == none");
                require(comms_after == comms_before,
                        std::string(spec.id) + " R1 veto-clean fallback must allocate ZERO orphan communicators");
                require(info.split_summary.find("tp_veto=") != std::string::npos,
                        std::string(spec.id) + " split_summary reports tp_veto");
                const bool expect_staged_window =
                    (std::strcmp(spec.id, "nemochonk") == 0 || std::strcmp(spec.id, "glm53") == 0 ||
                     std::strcmp(spec.id, "hy4") == 0);
                if (expect_staged_window) {
                    require(be->info().verify_window > 0,
                            std::string(spec.id) + " P1-15: real staged pipeline advertises verify_window > 0");
                } else {
                    require(be->info().verify_window == 0,
                            std::string(spec.id) + " P1-15: staged ik2/ds4 pipeline advertises verify_window == 0");
                }
            } else {
                require(info.tp_degree == tp, std::string(spec.id) + " live TP tp_degree mismatch");
                require(info.tp_live_allreduce, std::string(spec.id) + " live TP tp_live_allreduce == true");
                require(info.tp_transport == "p2p-bf16-direct", std::string(spec.id) + " live TP transport mismatch");
                require(info.shared_experts_replicated, std::string(spec.id) + " shared_experts_replicated");
                if (test_dfly2_guard) {
                    require(!info.head_tp && info.head_tp_dfly2_guard, "hy4 DFly2.1 guard disables head_tp");
                    require(info.split_summary.find("head_tp=off(dfly2.1-guard)") != std::string::npos,
                            "hy4 split_summary reports head_tp=off(dfly2.1-guard)");
                } else if (info.execution_mode == "nc-tp") {
                    require(info.head_tp && !info.head_tp_dfly2_guard, std::string(spec.id) + " head_tp enabled");
                    require(info.split_summary.find("head_tp=on(") != std::string::npos,
                            std::string(spec.id) + " split_summary reports head_tp=on");
                } else {
                    require(!info.head_tp && !info.head_tp_dfly2_guard,
                            std::string(spec.id) + " non-nc live TP keeps head_tp disabled");
                    require(info.split_summary.find("head_tp=off(") != std::string::npos,
                            std::string(spec.id) + " split_summary reports head_tp=off");
                }
                require(info.split_summary.find("TP=" + std::to_string(tp)) != std::string::npos,
                        "split_summary has TP degree");
                require(info.split_summary.find("allreduce=p2p-bf16-direct") != std::string::npos,
                        "split_summary has allreduce transport");
                require(info.split_summary.find("shared_experts=replicated") != std::string::npos,
                        "split_summary has shared_experts=replicated");
                if (std::strcmp(spec.id, "ds4") == 0) {
                    require(be->info().verify_window == 0,
                            "P0-07: DS4 live TP advertises verify_window == 0");
                } else {
                    require(be->info().verify_window > 0,
                            std::string(spec.id) + " P1-15: live TP advertises verify_window > 0");
                }
            }
            require(be->info().description.find(info.split_summary) != std::string::npos,
                    "backend description embeds split_summary_");
            const int max_stages =
                info.tp_live_allreduce ? static_cast<int>(tp) : static_cast<int>(std::min<uint32_t>(tp, info.n_layer));
            const bool ik2_fused_loop = (std::strcmp(spec.id, "ik2") == 0);
            const bool gpus_ok = info.tp_live_allreduce
                                     ? (be->info().gpus == static_cast<int>(tp))
                                     : (be->info().gpus >= 1 && be->info().gpus <= max_stages &&
                                        (info.n_layer < 8u || ik2_fused_loop || be->info().gpus == static_cast<int>(tp)));
            require(gpus_ok,
                    std::string(spec.id) + " tp=" + std::to_string(tp) + " exec=" + info.execution_mode +
                        " gpus=" + std::to_string(be->info().gpus) + " expected<=" + std::to_string(max_stages));

            // P2-02(e): Public q4::backend::append() logits & greedy token comparison against TP=1!
            if (run_gpu_prod_append) {
                const int32_t s = be->seq_new();
                std::vector<float> got_logits;
                q4::append_options aopt{};
                aopt.logits     = q4::logits_mode::last;
                aopt.logits_out = &got_logits;
                q4::seq_input sin{};
                sin.n      = 4;
                sin.tokens = prompt_i32;
                be->append(s, sin, aopt);
                const uint32_t tp_vocab = be->info().n_vocab;
                // P2-02: Verify logit vector size and finiteness BEFORE calling greedy_pick!
                require(got_logits.size() == prod_ref_logits.size() &&
                            got_logits.size() == static_cast<size_t>(tp_vocab),
                        std::string(spec.id) + " public backend::append TP=" + std::to_string(tp) + " logit size match");
                for (size_t vi = 0; vi < got_logits.size(); ++vi) {
                    require(std::isfinite(got_logits[vi]),
                            std::string(spec.id) + " public backend::append TP=" + std::to_string(tp) +
                                " logit[" + std::to_string(vi) + "] finite");
                }
                const int32_t got_tok = q4::greedy_pick(got_logits.data(), tp_vocab);
                const double diff = max_abs_diff(got_logits, prod_ref_logits);
                const double cos  = cosine_sim(got_logits, prod_ref_logits);
                // p2p-bf16-direct uses BF16 rank summation (1 BF16 ULP ~0.008 at unit scale).
                require(diff < 2e-2 && cos > 0.999 && got_tok == prod_ref_tok,
                        std::string(spec.id) + " public backend::append TP=" + std::to_string(tp) +
                            " parity vs TP=1 (max_diff=" + std::to_string(diff) +
                            " cos=" + std::to_string(cos) + ")");
                be->seq_free(s);
            }
        }

        // 2. Live HostMultiGpuDev forward parity (TP=2/3/4/8 vs TP=1) + sharded head_tp + DFly2.1 guard
        //    via the unit-test synthetic-recipe fixture registry (uses HostMultiGpuDev's 8 generic ext ops)!
        const std::string gguf_path = tmp.file(std::string("tiny_") + spec.id + ".gguf");
        write_tiny_8layer_fixture(gguf_path, spec);
        {
            auto src   = maya::loader::gguf_source::open(gguf_path);
            maya_file_view view{};
            view.struct_size  = sizeof view;
            view.format       = "gguf";
            view.architecture = src->architecture().c_str();
            auto mod          = fixture_reg.select(view);
            auto files        = maya::loader::make_model_files(*src);
            auto inst         = maya::loader::create(mod, nullptr, &files->files);
            auto geom         = maya::loader::read_geometry(*src);
            maya::loader::role_binder binder(*src, files->files.n_layer);
            require(binder.bind(mod, inst.get(), geom) == 0, "bind");

            // TP=1 baseline forward on HostMultiGpuDev
            HostMultiGpuDev ops1({0});
            maya::e2e::gpu_model gm_ref(mod, inst.get(), *src, binder, files->files.n_layer, geom, ops1, 0, false);
            const std::vector<float> ref_logits = gm_ref.forward(prompt_u32, 4u);
            const int32_t ref_tok = q4::greedy_pick(ref_logits.data(), static_cast<int32_t>(ref_logits.size()));

            // Multi-stage pipeline TP=2, 3, 4, 8 forward parity vs TP=1
            for (uint32_t tp : {2u, 3u, 4u, 8u}) {
                std::vector<int> devs(tp);
                for (uint32_t r = 0; r < tp; ++r) devs[r] = static_cast<int>(r);
                HostMultiGpuDev ops_tp(devs);
                const uint32_t n_stages = std::min<uint32_t>(tp, files->files.n_layer);
                const uint32_t base_l = files->files.n_layer / n_stages;
                const uint32_t rem_l  = files->files.n_layer % n_stages;
                std::vector<std::unique_ptr<maya::e2e::gpu_model>> stages;
                uint32_t lcur = 0u;
                for (uint32_t r = 0; r < n_stages; ++r) {
                    const uint32_t lcnt = base_l + (r < rem_l ? 1u : 0u);
                    auto gm = std::make_unique<maya::e2e::gpu_model>(
                        mod, inst.get(), *src, binder, files->files.n_layer, geom, ops_tp, static_cast<int>(r), false);
                    gm->set_stage_roles(lcur, lcur + lcnt, r == 0u, r + 1u == n_stages, r + 1u == n_stages);
                    maya::e2e::gpu_model::tp_rank_config rcfg{};
                    rcfg.tp_degree                = tp;
                    rcfg.tp_rank                  = r;
                    rcfg.tp_devices               = devs;
                    rcfg.homogeneous              = true;
                    rcfg.replicate_shared_experts = true;
                    rcfg.head_tp                  = (std::strcmp(spec.id, "hy4") != 0);
                    rcfg.transport                = "p2p-bf16-direct";
                    gm->configure_tp(rcfg);
                    stages.push_back(std::move(gm));
                    lcur += lcnt;
                }
                std::vector<float> got_logits;
                for (uint32_t r = 0; r < n_stages; ++r) {
                    stages[r]->prepare_stage_step(prompt_u32, 4u);
                }
                for (uint32_t r = 0; r < n_stages; ++r) {
                    if (r > 0u) {
                        const size_t nbytes = 4u * stages[r - 1u]->stage_stream_row_bytes();
                        ops_tp.copy_peer(static_cast<int>(r), stages[r]->stage_stream_ptr(),
                                         static_cast<int>(r - 1u), stages[r - 1u]->stage_stream_ptr(), nbytes);
                    }
                    stages[r]->run_stage_prefill(prompt_u32, 4u, (r + 1u == n_stages) ? &got_logits : nullptr);
                }
                const int32_t got_tok = q4::greedy_pick(got_logits.data(), static_cast<int32_t>(got_logits.size()));
                require(max_abs_diff(got_logits, ref_logits) < 1e-4 && got_tok == ref_tok,
                        std::string(spec.id) + " TP=" + std::to_string(tp) + " parity vs TP=1");
            }

            HostMultiGpuDev ops4({0, 1, 2, 3});
            const uint32_t cur_E = static_cast<uint32_t>(geom.n_embd);
            std::vector<float> h_vec(cur_E);
            for (float &x : h_vec) x = h21_frand();
            void *dh = ops4.alloc(0, cur_E * sizeof(float), q4_mem::device);
            ops4.copy(q4_launch{0, q4_queue_compute}, dh, h_vec.data(), cur_E * sizeof(float));

            // Full head on TP=1
            maya::e2e::gpu_model gm1(mod, inst.get(), *src, binder, files->files.n_layer, geom, ops4, 0, false);
            require(gm1.supports_tp(), std::string(spec.id) + " supports_tp()");
            const std::vector<float> full_log = gm1.compute_tp_head_logits(static_cast<const float *>(dh), 1u);
            float full_max = 0.0f;
            uint32_t full_best = 0u;
            gm1.compute_tp_head_argmax(static_cast<const float *>(dh), full_max, full_best);

            // Sharded head_tp across 4 ranks
            std::vector<float> gathered;
            float best_val = -std::numeric_limits<float>::infinity();
            uint32_t best_id = 0u;
            for (uint32_t r = 0; r < 4u; ++r) {
                maya::e2e::gpu_model gmr(mod, inst.get(), *src, binder, files->files.n_layer, geom, ops4,
                                         static_cast<int>(r), false);
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree                = 4u;
                rcfg.tp_rank                  = r;
                rcfg.tp_devices               = {0, 1, 2, 3};
                rcfg.homogeneous              = true;
                rcfg.replicate_shared_experts = true;
                rcfg.head_tp                  = true;
                rcfg.transport                = "p2p-bf16-direct";
                gmr.configure_tp(rcfg);
                const auto st = gmr.stats();
                require(st.tp_degree == 4u && st.tp_rank == r && st.tp_head_sharded && st.tp_shared_experts_replicated,
                        "gpu_model::stats() reports live TP fields");
                const std::vector<float> sl = gmr.compute_tp_head_logits(static_cast<const float *>(dh), 1u);
                gathered.insert(gathered.end(), sl.begin(), sl.end());
                float lv = 0.0f;
                uint32_t lid = 0u;
                gmr.compute_tp_head_argmax(static_cast<const float *>(dh), lv, lid);
                if (lv > best_val) {
                    best_val = lv;
                    best_id  = lid;
                }
            }
            require(max_abs_diff(gathered, full_log) < 1e-5 && best_id == full_best,
                    std::string(spec.id) + " gpu_model live sharded head_tp parity vs TP=1");

            // Verify DFly2.1 guard dynamically disables head_tp on gpu_model too!
            if (std::strcmp(spec.id, "hy4") == 0) {
                maya::e2e::gpu_model gm_hy4(mod, inst.get(), *src, binder, files->files.n_layer, geom, ops4, 0, false);
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree   = 4u;
                rcfg.tp_rank     = 0u;
                rcfg.homogeneous = true;
                rcfg.head_tp     = true;
                gm_hy4.configure_tp(rcfg);
                require(gm_hy4.tp_config().head_tp, "head_tp starts true before DFly2.1");
                gm_hy4.set_dfly2_active(true, /*own_lm_head=*/false);
                require(!gm_hy4.tp_config().head_tp && gm_hy4.tp_config().head_tp_dfly2_guard,
                        "gpu_model::set_dfly2_active enforces DFly2.1 guard");
                const auto st_g = gm_hy4.stats();
                require(!st_g.tp_head_sharded && st_g.tp_head_dfly2_guard, "stats reflect DFly2.1 guard");
            }
            ops4.release(0, dh, q4_mem::device);
        }
    }

    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "zero leaked device allocations");
    require(MultiGpuAllReduce::live_comm_count() == 0u, "zero leaked TP communicators");
    std::cout << "  PASS  Suite 4: Live gpu_model + module_backend across all in-scope models (R1 veto-clean, 0 leaks)\n";
}

// =============================================================================
// Suite 5: Track N3 Planner & Execution Matrix (R1 Veto, ik2 R4, nc-tp MTP,
//          glm53 TP=8/EP=8 n_ff=1536, Generalized TP+Helper 6 Models, 2:1 BW TP/EP)
// =============================================================================

void test_track_n3_matrix() {
    using namespace maya::exec;

    // Suite 5 uses synthetic compact unit-test GGUF fixtures; bind via isolated fixture registry
    // while Suite 4 above exercises strict production builtin_registry validation.
    maya::loader::Registry suite5_reg;
    suite5_reg.builtin(
        R"({"schema":1,"id":"ik2","display_name":"Inkling 2","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
        q4_test_fixture_ik2_entry);
    suite5_reg.builtin(
        R"({"schema":1,"id":"nemochonk","display_name":"NemoChonk","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["nemochonk"]})",
        q4_test_fixture_nemochonk_entry);
    suite5_reg.builtin(
        R"({"schema":1,"id":"glm53","display_name":"GLM-5.3-Flash","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next"]})",
        q4_test_fixture_glm53_entry);
    suite5_reg.builtin(
        R"({"schema":1,"id":"ds4","display_name":"DeepSeek-V4.1","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["deepseek4","deepseek41"]})",
        q4_test_fixture_ds4_entry);
    suite5_reg.builtin(
        R"({"schema":1,"id":"hy4","display_name":"Hy4-Flash","module_version":"1.0","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["hy4_flash","hy_v4_flash"]})",
        q4_test_fixture_hy4_entry);
    auto make_module_backend = [&](module_backend_options o, loaded_module_info *info_out = nullptr) {
        if (!o.test_registry) o.test_registry = &suite5_reg;
        return maya::exec::make_module_backend(o, info_out);
    };

    // 5.1 Task 1 (R1): Pre-allocation TP eligibility veto-clean fallback (planner level)
    {
        std::vector<DeviceBudget> homog4(4);
        for (int i = 0; i < 4; ++i) {
            homog4[i] = DeviceBudget{i, 16ull << 30, 448.0 * 10.0, 448.0, false, 36, "arch_a", "DevA"};
        }
        TopologyInput tin{};
        tin.module_id              = "glm53";
        tin.architecture           = "glm5-next";
        tin.layer_in.n_layer       = 32u;
        tin.layer_in.layer_bytes.assign(32u, 256ull << 20);
        tin.n_head                 = 32u;
        tin.n_kv_head              = 8u;
        tin.n_expert               = 64u;
        tin.n_ff                   = 1536u;
        tin.n_vocab                = 65536u;
        tin.expert_bytes_per_layer = 200ull << 20;
        tin.dense_bytes_total      = 2ull << 30;
        tin.preferred_mode         = "tp";
        tin.tp_can_shard           = [](uint32_t) { return false; };

        const MultiGpuPlan p = plan_multi_gpu_topology(homog4, tin);
        require(p.topology == MultiGpuTopology::Pipeline, "R1 veto falls back to Pipeline on homogeneous rig");
        require(p.tp_vetoed && p.tp_veto_reason == "ineligible(tp=4)", "R1 records tp_vetoed reason");
        require(p.head_tp_status == "off(tp-vetoed)", "R1 reports head_tp=off(tp-vetoed)");
        const std::string s = format_tp_split_summary(p, {0, 1, 2, 3}, "none");
        require(s.find("tp_veto=ineligible(tp=4)") != std::string::npos, "R1 summary reports tp_veto");
    }

    // 5.2 P1-01/P1-02: real GLM53 routed-width / head-pair eligibility inside standalone multi_gpu_plan.cpp
    // (n_ff=1536 is refused at TP=8 because glm53_tp_can_shard requires 256-block FFN sharding with
    // n_ff >= tp_degree*256; n_ff=1536 succeeds at TP=4 and n_ff=2048 succeeds at TP=8!)
    {
        std::vector<DeviceBudget> homog8(8);
        std::vector<int> phys8(8);
        for (int i = 0; i < 8; ++i) {
            homog8[i] = DeviceBudget{i + 1, 15ull << 30, 448.0 * 10.0, 448.0, false, 36, "arch_w", "Worker"};
            phys8[i]  = i + 1;
        }
        TopologyInput tin{};
        tin.module_id              = "glm53";
        tin.architecture           = "glm5-next";
        tin.layer_in.n_layer       = 40u;
        tin.layer_in.layer_bytes.assign(40u, 1536ull << 20);
        tin.n_head                 = 64u;
        tin.n_kv_head              = 8u;
        tin.n_expert               = 128u;
        tin.n_vocab                = 151552u;
        tin.n_ff                   = 1536u;
        tin.expert_bytes_per_layer = 1280ull << 20;
        tin.dense_bytes_total      = 4ull << 30;
        tin.has_shared_experts     = true;

        require(!is_glm53_ep8_eligible(tin, 8u), "P1-01/P1-02: glm53 n_ff=1536 refused for unimplemented EP8");
        const MultiGpuPlan p8_1536 = plan_multi_gpu_topology(homog8, tin);
        require(p8_1536.topology == MultiGpuTopology::Pipeline && p8_1536.tp_vetoed,
                "P1-01/P1-02: standalone glm53 n_ff=1536 refuses TP=8 and falls back to Pipeline");

        // Real executable geometry: n_ff=1536 on 4 GPUs (1536 >= 4*256) and n_ff=2048 on 8 GPUs!
        std::vector<DeviceBudget> homog4(homog8.begin(), homog8.begin() + 4);
        TopologyInput tin4 = tin;
        tin4.layer_in.n_layer = 16u;
        tin4.layer_in.layer_bytes.assign(16u, 512ull << 20);
        tin4.expert_bytes_per_layer = 400ull << 20;
        const MultiGpuPlan p4_1536 = plan_multi_gpu_topology(homog4, tin4);
        require(p4_1536.topology == MultiGpuTopology::TensorParallel && !p4_1536.use_expert_parallel,
                "P1-01/P1-02: standalone glm53 n_ff=1536 selects executable TP=4");

        TopologyInput tin2048 = tin;
        tin2048.n_ff = 2048u;
        const MultiGpuPlan p8_2048 = plan_multi_gpu_topology(homog8, tin2048);
        require(p8_2048.topology == MultiGpuTopology::TensorParallel && !p8_2048.use_expert_parallel,
                "P1-01/P1-02: standalone glm53 n_ff=2048 selects executable TP=8");

        // Head-pair eligibility enforced in standalone planner (n_head=8 < 2*8, or odd n_head=17).
        TopologyInput tin_bad_h = tin2048;
        tin_bad_h.n_head = 8u;
        const MultiGpuPlan p8_bh = plan_multi_gpu_topology(homog8, tin_bad_h);
        require(p8_bh.topology == MultiGpuTopology::Pipeline && p8_bh.tp_vetoed,
                "P1-01/P1-02: standalone glm53 enforces head-pair eligibility (n_head >= 2*tp)");

        // P1-01/P1-02: plug-in LeadHelper routes do NOT emit unused weighted ownership maps,
        // and native/qwen4moe weighted routes enforce shared GQA group boundaries!
        std::vector<DeviceBudget> asym2 = {
            DeviceBudget{0, 22ull << 30, 936.0 * 12.0, 936.0, false, 82, "a", "Fast"},
            DeviceBudget{1, 14ull << 30, 448.0 * 10.0, 448.0, false, 36, "b", "Slow"},
        };
        for (const char *pmid : {"ik2", "nemochonk", "glm53", "ds4", "hy4"}) {
            require(!supports_weighted_asymmetric_tp(pmid),
                    std::string("P1-01: supports_weighted_asymmetric_tp must be false for ") + pmid);
            TopologyInput t_lh{};
            t_lh.module_id = pmid;
            t_lh.architecture = (std::strcmp(pmid, "glm53") == 0) ? "glm5-next" : pmid;
            t_lh.layer_in.n_layer = 8u;
            t_lh.layer_in.layer_bytes.assign(8u, 256ull << 20);
            t_lh.n_head = 16u; t_lh.n_kv_head = 4u; t_lh.n_expert = 16u; t_lh.n_ff = 512u;
            t_lh.preferred_mode = "lead-helper";
            t_lh.ds4_rhelper_tp_override = 0;
            const MultiGpuPlan plh = plan_multi_gpu_topology(asym2, t_lh);
            require(plh.topology == MultiGpuTopology::LeadHelper && !plh.asymmetric_tp &&
                        !plh.weighted_tp_disabled_reason.empty() &&
                        plh.expert_ep.owner.empty() && plh.head_tp.shards.empty() && plh.kv_tp.shards.empty(),
                    std::string("P1-01: plug-in LeadHelper disables asymmetric_tp and omits weighted maps for ") + pmid);
        }
        {
            require(supports_weighted_asymmetric_tp("qwen4moe"), "P1-01: native qwen4moe supports weighted planning");
            TopologyInput t_q4{};
            t_q4.module_id = "qwen4moe"; t_q4.architecture = "qwen4exp";
            t_q4.layer_in.n_layer = 8u; t_q4.layer_in.layer_bytes.assign(8u, 256ull << 20);
            t_q4.n_head = 24u; t_q4.n_kv_head = 6u; t_q4.n_expert = 12u; t_q4.n_ff = 512u;
            t_q4.preferred_mode = "lead-helper";
            const MultiGpuPlan pq4 = plan_multi_gpu_topology(asym2, t_q4);
            const uint64_t gqa_group = t_q4.n_head / t_q4.n_kv_head;
            require(pq4.asymmetric_tp && pq4.head_tp.shards.size() == 2u && pq4.kv_tp.shards.size() == 2u &&
                        pq4.head_tp.shards[0].begin == pq4.kv_tp.shards[0].begin * gqa_group &&
                        pq4.head_tp.shards[0].end == pq4.kv_tp.shards[0].end * gqa_group &&
                        pq4.head_tp.shards[1].end == pq4.kv_tp.shards[1].end * gqa_group,
                    "P1-01: native weighted LeadHelper aligns Q/KV on shared GQA group boundaries");
        }
        // P1-02: Standalone planning with incomplete geometry (probe_plan style) MUST be flagged
        // as an estimate pending execution checks and NOT certified as execution-verified!
        {
            TopologyInput inc{};
            inc.layer_in.n_layer = 8u;
            inc.layer_in.layer_bytes.assign(8u, 256ull << 20);
            inc.n_head = 16u; inc.n_kv_head = 4u; inc.n_expert = 16u;
            const MultiGpuPlan p_inc = plan_multi_gpu_topology(homog4, inc);
            require(p_inc.is_incomplete_geometry_estimate && !p_inc.execution_verified &&
                        !is_plan_execution_verified(p_inc) &&
                        p_inc.incomplete_geometry_reason.find("module_id") != std::string::npos &&
                        p_inc.incomplete_geometry_reason.find("architecture") != std::string::npos &&
                        p_inc.incomplete_geometry_reason.find("ff_width") != std::string::npos &&
                        p_inc.incomplete_geometry_reason.find("active_worker_set") != std::string::npos &&
                        p_inc.incomplete_geometry_reason.find("tp_can_shard_predicate") != std::string::npos,
                    "P1-02: incomplete standalone geometry flagged as estimate pending execution checks");

            TopologyInput comp = tin4;
            comp.active_worker_ranks = {0, 1, 2, 3};
            comp.tp_can_shard        = [](uint32_t w) { return w == 4u; };
            const MultiGpuPlan p_comp = plan_multi_gpu_topology(homog4, comp);
            require(!p_comp.is_incomplete_geometry_estimate && p_comp.execution_verified &&
                        is_plan_execution_verified(p_comp) && p_comp.incomplete_geometry_reason.empty(),
                    "P1-02: complete geometry with active workers + live predicate certifies execution_verified");
        }
    }

    // 5.3 P1-01/P1-02/P1-03: Generalized 9-GPU TP+helper (HY4 separate head helper vs non-HY4 worker-0
    // head owner & full head byte charge, IK2 TP refusal, forced tp + explicit DS4 routed_helper_degree)
    {
        std::vector<DeviceBudget> rig9;
        rig9.push_back(DeviceBudget{0, 22ull << 30, 936.0 * 12.0, 936.0, false, 82, "arch_lead", "FastLead"});
        for (int i = 1; i <= 8; ++i) {
            rig9.push_back(DeviceBudget{i, 15ull << 30, 448.0 * 10.0, 448.0, false, 36, "arch_w", "Worker"});
        }
        const std::vector<int> phys9 = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        const char *all6[]           = {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"};
        for (const char *mid : all6) {
            TopologyInput tin{};
            tin.module_id              = mid;
            tin.architecture           = (std::strcmp(mid, "glm53") == 0) ? "glm5-next" : mid;
            tin.layer_in.n_layer       = 32u;
            tin.layer_in.layer_bytes.assign(32u, 1536ull << 20);
            tin.layer_in.head_bytes    = 512ull << 20;
            tin.n_head                 = 32u;
            tin.n_kv_head              = 8u;
            tin.n_expert               = 128u;
            tin.n_vocab                = 131072u;
            tin.n_ff                   = 2048u;
            tin.expert_bytes_per_layer = 1400ull << 20;
            tin.dense_bytes_total      = 1600ull << 20;
            tin.has_shared_experts     = (std::strcmp(mid, "ik2") != 0);
            std::unique_ptr<ScopedEnvVar> ds4_guard;
            if (std::strcmp(mid, "ds4") == 0) {
                ds4_guard = std::make_unique<ScopedEnvVar>("MAYA_DS4_TP_GROUPS", "0");
            }

            const MultiGpuPlan p = plan_multi_gpu_topology(rig9, tin);
            ds4_guard.reset();
            if (std::strcmp(mid, "ik2") == 0) {
                require(p.topology == MultiGpuTopology::LeadHelper && p.tp_vetoed,
                        "P1-01/P1-02: 9-GPU ik2 refuses TP and falls back to LeadHelper");
                continue;
            }
            require(p.topology == MultiGpuTopology::TensorParallel,
                    std::string("9-GPU TP+helper must select TP for ") + mid);
            require(p.tp_worker_ranks.size() == 8u, std::string("9-GPU TP+helper 8 workers for ") + mid);
            require(p.layer_plan.stage_ranks == p.tp_worker_ranks,
                    std::string("P1-14: layer_plan.stage_ranks maps workers 1..8 for ") + mid);
            const std::string sum = format_tp_split_summary(p, phys9, "p2p-bf16-direct");
            if (std::strcmp(mid, "hy4") == 0) {
                require(p.tp_head_helper_rank == 0 && sum.find("+helper(head=gpu0)") != std::string::npos,
                        "P1-03: 9-GPU hy4 uses dedicated head_helper=0");
            } else {
                require(p.tp_head_helper_rank == -1 && p.lead_rank == p.tp_worker_ranks[0],
                        std::string("P1-03: non-HY4 9-GPU route assigns head to worker 0 (no fake helper) for ") + mid);
            }
        }

        // P1-03: Non-HY4 routes MUST charge full head_bytes to worker 0 (decline TP when worker 0
        // cannot hold full head_bytes even if excluded GPU 0 has plenty of VRAM!).
        {
            std::vector<DeviceBudget> tight_w0 = rig9;
            // Workers have 8 GiB each; exp/8 = 5.5 GiB, dense = 1.5 GiB -> 7.0 GiB without head,
            // but head_bytes = 2.0 GiB -> 9.0 GiB > 8.0 GiB on worker 0!
            for (int i = 1; i <= 8; ++i) tight_w0[static_cast<size_t>(i)].usable_vram = 8ull << 30;
            TopologyInput tin_w0{};
            tin_w0.module_id              = "nemochonk";
            tin_w0.layer_in.n_layer       = 32u;
            tin_w0.layer_in.layer_bytes.assign(32u, 1536ull << 20);
            tin_w0.layer_in.embed_bytes   = 256ull << 20;
            tin_w0.layer_in.head_bytes    = 2ull << 30;
            tin_w0.n_head                 = 32u;
            tin_w0.n_kv_head              = 8u;
            tin_w0.n_expert               = 128u;
            tin_w0.n_vocab                = 131072u;
            tin_w0.expert_bytes_per_layer = 1400ull << 20;
            tin_w0.dense_bytes_total      = (1536ull << 20) + tin_w0.layer_in.embed_bytes + tin_w0.layer_in.head_bytes;
            const MultiGpuPlan p_nc_w0 = plan_multi_gpu_topology(tight_w0, tin_w0);
            require(p_nc_w0.topology != MultiGpuTopology::TensorParallel,
                    "P1-03: non-HY4 worker-0 head budget check declines TP when worker 0 cannot fit full head_bytes");
            // Same budget on HY4 (where separate helper GPU 0 holds the 2 GiB head) MUST fit!
            tin_w0.module_id = "hy4";
            tin_w0.dense_bytes_total = 1536ull << 20;
            const MultiGpuPlan p_hy4_w0 = plan_multi_gpu_topology(tight_w0, tin_w0);
            require(p_hy4_w0.topology == MultiGpuTopology::TensorParallel && p_hy4_w0.tp_head_helper_rank == 0,
                    "P1-03: HY4 separate head helper offloads 2 GiB head to GPU 0 so 8 GiB workers fit");
        }

        // P1-03: Explicit DS4 routed-helper override MUST behave consistently across auto, lead-helper, AND forced tp!
        for (const char *pmode : {"auto", "lead-helper", "tp"}) {
            TopologyInput tin_rh{};
            tin_rh.module_id               = "ds4";
            tin_rh.architecture            = "ds4";
            tin_rh.layer_in.n_layer        = 32u;
            tin_rh.layer_in.layer_bytes.assign(32u, 1536ull << 20);
            tin_rh.layer_in.embed_bytes    = 512ull << 20;
            tin_rh.layer_in.head_bytes     = 512ull << 20;
            tin_rh.n_head                  = 32u;
            tin_rh.n_kv_head               = 8u;
            tin_rh.n_expert                = 128u;
            tin_rh.n_vocab                 = 131072u;
            tin_rh.expert_bytes_per_layer  = 1400ull << 20;
            tin_rh.dense_bytes_total       = 1600ull << 20;
            tin_rh.preferred_mode          = pmode;
            tin_rh.ds4_rhelper_tp_override = 4;
            const MultiGpuPlan p_rh = plan_multi_gpu_topology(rig9, tin_rh);
            require(p_rh.topology == MultiGpuTopology::LeadHelper && p_rh.lead_helper.active &&
                        p_rh.lead_helper.ds4_rhelper_tp.tp_degree == 4u &&
                        p_rh.lead_rank == p_rh.lead_helper.lead_rank &&
                        p_rh.helper_ranks == p_rh.lead_helper.helper_ranks,
                    std::string("P1-03: explicit DS4 routed-helper override=4 consistent under mode=") + pmode);
        }

        // P1-03: Preliminary LeadHelper fit check uses selected lead_rank (not speed_score fastest_rank).
        {
            // GPU 0: integrated with high speed_score=5000, small VRAM=1 GiB (NOT selected as lead!).
            // GPU 1: discrete with speed_score=4000, large VRAM=24 GiB (selected as lead!).
            std::vector<DeviceBudget> mixed_lead = {
                DeviceBudget{0, 1ull << 30, 5000.0, 200.0, /*integrated=*/true, 16, "igpu", "IntGPU", true},
                DeviceBudget{1, 24ull << 30, 4000.0, 900.0, /*integrated=*/false, 80, "dgpu", "DiscGPU", true},
            };
            TopologyInput tin_ml{};
            tin_ml.module_id              = "";
            tin_ml.layer_in.n_layer       = 8u;
            tin_ml.layer_in.layer_bytes.assign(8u, 256ull << 20);
            tin_ml.n_head                 = 16u;
            tin_ml.n_kv_head              = 4u;
            tin_ml.n_expert               = 8u;
            tin_ml.expert_bytes_per_layer = 256ull << 20;  // 2 GiB total -> 256 MiB/exp
            tin_ml.dense_bytes_total      = 4ull << 30;    // exceeds GPU 0 (1 GiB), fits GPU 1 (24 GiB)!
            const MultiGpuPlan p_ml = plan_multi_gpu_topology(mixed_lead, tin_ml);
            require(p_ml.topology == MultiGpuTopology::LeadHelper && p_ml.lead_rank == 1,
                    "P1-03: preliminary LeadHelper fit check checks selected lead_rank=1 (not fastest_rank=0)");
        }

        // Verify R1 veto step-down inside try_build_tp_with_helper on glm53: n_ff=1536 vetoes W=8 -> steps down to W=4!
        TopologyInput tin_step{};
        tin_step.module_id              = "glm53";
        tin_step.architecture           = "glm5-next";
        tin_step.layer_in.n_layer       = 24u;
        tin_step.layer_in.layer_bytes.assign(24u, 512ull << 20);
        tin_step.n_head                 = 32u;
        tin_step.n_kv_head              = 8u;
        tin_step.n_expert               = 64u;
        tin_step.n_ff                   = 1536u;
        tin_step.n_vocab                = 65536u;
        tin_step.expert_bytes_per_layer = 400ull << 20;
        tin_step.dense_bytes_total      = 2ull << 30;
        const MultiGpuPlan p_step       = plan_multi_gpu_topology(rig9, tin_step);
        require(p_step.topology == MultiGpuTopology::TensorParallel && p_step.tp_worker_ranks.size() == 4u &&
                    p_step.tp_head_helper_rank == -1 && p_step.lead_rank == p_step.tp_worker_ranks[0],
                "P1-01/P1-03: glm53 n_ff=1536 steps down from W=8 to W=4 with head on worker 0");
    }

    // 5.4 Task 6: Capability-derived 2:1 BW-weighted asymmetric TP / Expert-Helper (zero GPU names!)
    {
        std::vector<DeviceBudget> pair21 = {
            DeviceBudget{0, 22ull << 30, 936.0 * 12.0, 936.0, false, 82, "arch_fast", "DeviceFast"},
            DeviceBudget{4, 14ull << 30, 448.0 * 10.0, 448.0, false, 36, "arch_slow", "DeviceSlow"},
        };
        const auto ratio = compute_bw_ratio_parts(pair21);
        require(ratio.size() == 2u && ratio[0] == 2u && ratio[1] == 1u, "936 vs 448 GB/s derives 2:1 ratio");
        std::vector<DeviceBudget> rev = {pair21[1], pair21[0]};
        const auto ratio_rev = compute_bw_ratio_parts(rev);
        require(ratio_rev.size() == 2u && ratio_rev[0] == 1u && ratio_rev[1] == 2u, "448 vs 936 GB/s derives 1:2");

        const auto wtp = plan_bw_weighted_tp(pair21, 192u, 32u);
        require(wtp.check().empty() && wtp.shards[0].count() == 128u && wtp.shards[1].count() == 64u,
                "2:1 BW-weighted tp_plan splits 192 (align=32) as 128 + 64");

        const auto wep = plan_bw_weighted_ep(pair21, 24u, 256ull << 20, 2ull << 30, 0);
        require(wep.check().empty(), "2:1 BW-weighted ep_plan valid");
        uint32_t c0 = 0, c1 = 0;
        for (uint32_t ow : wep.owner) (ow == 0u ? c0 : c1)++;
        require(c0 == 16u && c1 == 8u, "2:1 BW-weighted ep_plan assigns 16 experts to Lead, 8 to Helper");

        // Live 2:1 asymmetric Col/Row/MoE execution parity vs TP=1
        g_mock_cfg = MockMultiGpuConfig{/*homogeneous=*/false, true, true, true, 16ull << 30};
        constexpr int32_t E = 192, NFF = 192, NE = 12, NEU = 4;
        const uint64_t rb_e = static_cast<uint64_t>(E / 32) * 34u;
        std::vector<uint8_t> w_col, w_row, w_g, w_u, w_d;
        fill_q8_0_mat(w_col, NFF, E);
        fill_q8_0_mat(w_row, E, E);
        fill_q8_0_mat(w_g, NE * NFF, E);
        fill_q8_0_mat(w_u, NE * NFF, E);
        fill_q8_0_mat(w_d, NE * E, NFF);
        std::vector<float> hx(E);
        for (float &v : hx) v = h21_frand();
        const int32_t sel[NEU] = {0, 3, 8, 11};
        const float   wts[NEU] = {0.35f, 0.25f, 0.22f, 0.18f};

        HostMultiGpuDev ops1({0});
        void *dx1 = ops1.alloc(0, static_cast<size_t>(E) * 4u, q4_mem::device);
        void *dy1 = ops1.alloc(0, static_cast<size_t>(E) * 4u, q4_mem::device);
        ops1.copy(q4_launch{0, q4_queue_compute}, dx1, hx.data(), static_cast<size_t>(E) * 4u);
        std::vector<float> ref_col, ref_composed(E), ref_moe(E);
        {
            TpColumnParallelLinear c1l(ops1, {0}, q4::T_Q8_0, E, NFF, true);
            c1l.upload_column_parallel(w_col.data(), rb_e);
            c1l.forward_gather({static_cast<const float *>(dx1)}, 1, ref_col);

            // P1-13(c): TP=1 composed col -> row reference (feed actual column output into row operator!)
            void *dmid1 = ops1.alloc(0, static_cast<size_t>(NFF) * 4u, q4_mem::device);
            c1l.forward_sharded({static_cast<const float *>(dx1)}, {static_cast<float *>(dmid1)}, 1);
            TpRowParallelLinear r1l(ops1, {0}, q4::T_Q8_0, NFF, E, true);
            r1l.upload_row_parallel(w_row.data(), rb_e, 32u);
            r1l.forward({static_cast<const float *>(dmid1)}, {static_cast<float *>(dy1)}, 1, false);
            ops1.copy(q4_launch{0, q4_queue_compute}, ref_composed.data(), dy1, static_cast<size_t>(E) * 4u);
            ops1.release(0, dmid1, q4_mem::device);

            std::vector<uint64_t> eb(NE, 1ull);
            auto ep1 = maya::multigpu::plan_expert_parallel(1u, eb.data(), NE, nullptr);
            TpMoELayer m1l(ops1, {0}, ep1, 0, q4::T_Q8_0, E, NFF, true);
            m1l.upload_experts(w_g.data(), w_u.data(), w_d.data(), rb_e, rb_e);
            m1l.forward(static_cast<const float *>(dx1), 1, NEU, sel, wts, static_cast<float *>(dy1));
            ops1.copy(q4_launch{0, q4_queue_compute}, ref_moe.data(), dy1, static_cast<size_t>(E) * 4u);
        }
        ops1.release(0, dx1, q4_mem::device);
        ops1.release(0, dy1, q4_mem::device);

        HostMultiGpuDev ops2({0, 1});
        void *dx0 = ops2.alloc(0, static_cast<size_t>(E) * 4u, q4_mem::device);
        void *dx1b = ops2.alloc(1, static_cast<size_t>(E) * 4u, q4_mem::device);
        void *dy0 = ops2.alloc(0, static_cast<size_t>(E) * 4u, q4_mem::device);
        void *dy1b = ops2.alloc(1, static_cast<size_t>(E) * 4u, q4_mem::device);
        ops2.copy(q4_launch{0, q4_queue_compute}, dx0, hx.data(), static_cast<size_t>(E) * 4u);
        ops2.copy(q4_launch{1, q4_queue_compute}, dx1b, hx.data(), static_cast<size_t>(E) * 4u);

        {
            TpColumnParallelLinear col21(ops2, {0, 1}, q4::T_Q8_0, E, NFF, wtp, true);
            col21.upload_column_parallel(w_col.data(), rb_e);
            require(col21.rank_vram_bytes(0) == 2ull * col21.rank_vram_bytes(1),
                    "2:1 asymmetric ColParallel places 2x weights on faster GPU");
            std::vector<float> got_col;
            col21.forward_gather({static_cast<const float *>(dx0), static_cast<const float *>(dx1b)}, 1, got_col);
            require(has_nonzero_signal(got_col, static_cast<size_t>(NFF)) &&
                        max_abs_diff(got_col, ref_col, static_cast<size_t>(NFF)) < 1e-5,
                    "2:1 asymmetric ColParallel non-zero exact parity");

            // P1-13(c): feed ACTUAL local sharded column outputs directly into row operator for weighted composition!
            TpRowParallelLinear row21(ops2, {0, 1}, q4::T_Q8_0, NFF, E, true);
            row21.upload_row_parallel(w_row.data(), rb_e, 32u, col21.shard_plan());
            require(row21.rank_vram_bytes(0) == 2ull * row21.rank_vram_bytes(1),
                    "2:1 asymmetric RowParallel places 2x quant blocks on faster GPU");
            const auto &rsp = row21.shard_plan();
            void *mid0 = ops2.alloc(0, static_cast<size_t>(rsp.shards[0].count()) * 4u, q4_mem::device);
            void *mid1 = ops2.alloc(1, static_cast<size_t>(rsp.shards[1].count()) * 4u, q4_mem::device);
            col21.forward_sharded({static_cast<const float *>(dx0), static_cast<const float *>(dx1b)},
                                  {static_cast<float *>(mid0), static_cast<float *>(mid1)}, 1);
            row21.forward({static_cast<const float *>(mid0), static_cast<const float *>(mid1)},
                          {static_cast<float *>(dy0), static_cast<float *>(dy1b)}, 1, true, &col21.shard_plan());
            std::vector<float> got_composed(E);
            ops2.copy(q4_launch{0, q4_queue_compute}, got_composed.data(), dy0, static_cast<size_t>(E) * 4u);
            require_logits_parity(got_composed, ref_composed, static_cast<size_t>(E), 1e-5,
                                  "P1-13(c): 2:1 weighted Col->Row composed parity");
            ops2.release(0, mid0, q4_mem::device);
            ops2.release(1, mid1, q4_mem::device);

            const auto ep21 = plan_bw_weighted_ep(pair21, NE, 1ull, 0ull, 0);
            TpMoELayer moe21(ops2, {0, 1}, ep21, 0, q4::T_Q8_0, E, NFF, true);
            moe21.upload_experts(w_g.data(), w_u.data(), w_d.data(), rb_e, rb_e);
            require(moe21.rank_vram_bytes(0) == 2ull * moe21.rank_vram_bytes(1),
                    "2:1 asymmetric Expert-Helper places 2x routed experts on faster GPU");
            moe21.forward(static_cast<const float *>(dx0), 1, NEU, sel, wts, static_cast<float *>(dy0));
            std::vector<float> got_moe(E);
            ops2.copy(q4_launch{0, q4_queue_compute}, got_moe.data(), dy0, static_cast<size_t>(E) * 4u);
            require(max_abs_diff(got_moe, ref_moe) < 1e-5, "2:1 asymmetric Expert-Helper exact parity");
        }
        ops2.release(0, dx0, q4_mem::device);
        ops2.release(1, dx1b, q4_mem::device);
        ops2.release(0, dy0, q4_mem::device);
        ops2.release(1, dy1b, q4_mem::device);
    }

    // 5.5 Task 2 (ik2 R4) & Task 3 (nc-tp with opt.mtp == true) live backend verification
    {
        ScopedTempDir tmp("maya_n3_live");
        const maya_backend_ops_v1 *ops_tbl = host_multigpu_table();

        // Task 2: ik2 heterogeneous 2:1 LeadHelper + P0-04 (>=64 tok without prefill_slice) + P0-02 (8+1 backend construction)
        const std::string ik2_path = tmp.file("tiny_ik2_n3.gguf");
        write_tiny_8layer_fixture(ik2_path, kPluginModels[0]);
        const int32_t prompt[4] = {1, 5, 9, 13};
        std::vector<int32_t> long_prompt(72);
        for (size_t i = 0; i < long_prompt.size(); ++i) long_prompt[i] = static_cast<int32_t>((i * 7 + 1) % kVocab);
        std::vector<float> ik2_ref, ik2_long_ref;
        {
            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            module_backend_options o1{};
            o1.model_path = ik2_path; o1.backend_name = "gpu"; o1.gpu_ops = ops_tbl; o1.devices = {0}; o1.repeatable = true;
            auto b1 = make_module_backend(o1);
            int32_t s = b1->seq_new();
            q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &ik2_ref;
            q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
            b1->append(s, sin, ao);
            b1->seq_clear(s);
            q4::append_options ao_long{}; ao_long.logits = q4::logits_mode::last; ao_long.logits_out = &ik2_long_ref;
            q4::seq_input sin_long{}; sin_long.n = static_cast<int64_t>(long_prompt.size()); sin_long.tokens = long_prompt.data();
            b1->append(s, sin_long, ao_long);
            b1->seq_free(s);
        }
        {
            g_mock_cfg = MockMultiGpuConfig{/*homogeneous=*/false, true, true, true, 16ull << 30};
            const uint64_t c0 = MultiGpuAllReduce::total_comms_created();
            module_backend_options o2{};
            o2.model_path = ik2_path; o2.backend_name = "gpu"; o2.gpu_ops = ops_tbl; o2.devices = {0, 1}; o2.repeatable = true;
            loaded_module_info info2{};
            auto b2 = make_module_backend(o2, &info2);
            require(!info2.asymmetric_tp, "ik2 pipeline stages do not falsely claim asymmetric_tp");
            require(MultiGpuAllReduce::total_comms_created() == c0, "ik2 LeadHelper creates zero orphan comms");
            int32_t s = b2->seq_new();
            std::vector<float> got;
            q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &got;
            q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
            b2->append(s, sin, ao);
            require(max_abs_diff(got, ik2_ref) < 1e-5, "ik2 2-GPU heterogeneous exact full logits parity vs 1-GPU");

            // P0-04: 2-stage IK2 with >= 64 tokens must not hit unsupported run_stage_prefill_slice or run_stage_head!
            b2->seq_clear(s);
            std::vector<float> got_long;
            q4::append_options ao_long{}; ao_long.logits = q4::logits_mode::last; ao_long.logits_out = &got_long;
            q4::seq_input sin_long{}; sin_long.n = static_cast<int64_t>(long_prompt.size()); sin_long.tokens = long_prompt.data();
            b2->append(s, sin_long, ao_long);
            require(max_abs_diff(got_long, ik2_long_ref) < 1e-4, "P0-04: IK2 2-stage 72-token prefill exact parity vs 1-GPU");

            // P1-09 + P1-13: REAL mid-layer cancellation (inside stage 0 BEFORE position increments)
            // at both pre_pos == 0 and pre_pos == 4, followed by fresh replay comparison!
            b2->seq_clear(s);
            std::atomic<bool> cancel_flag{false};
            g_mock_mm_calls.store(0);
            g_mock_cancel_flag = &cancel_flag;
            g_mock_cancel_after_mm.store(2);  // trigger mid-layer during layer 0!
            q4::append_options ao_c{};
            ao_c.cancel = &cancel_flag;
            q4::seq_input sin_c{};
            sin_c.n      = 4;
            sin_c.tokens = prompt;
            auto cres = b2->append(s, sin_c, ao_c);
            g_mock_cancel_after_mm.store(0);
            g_mock_cancel_flag = nullptr;
            require(cres.n_done == 0 && b2->seq_len(s) == 0 && cancel_flag.load(),
                    "P1-09: mid-layer cancel at pre_pos=0 aborted cleanly");
            cancel_flag.store(false);
            b2->append(s, sin, ao);
            require(b2->seq_len(s) == 4 && max_abs_diff(got, ik2_ref) < 1e-5,
                    "P1-09: post mid-layer cancel at pre_pos=0 matches fresh replay");

            // Now cancel mid-layer at pre_pos == 4 (after committed prompt) and compare continuation!
            const int32_t next_toks[2] = {3, 6};
            std::vector<float> ref_cont;
            {
                g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
                module_backend_options o1c{};
                o1c.model_path = ik2_path; o1c.backend_name = "gpu"; o1c.gpu_ops = ops_tbl;
                o1c.devices = {0}; o1c.repeatable = true;
                auto b1c = make_module_backend(o1c);
                int32_t s1c = b1c->seq_new();
                q4::append_options a1{}; a1.logits = q4::logits_mode::last; a1.logits_out = &ref_cont;
                q4::seq_input i1{}; i1.n = 4; i1.tokens = prompt;
                b1c->append(s1c, i1, a1);
                i1.n = 2; i1.tokens = next_toks;
                b1c->append(s1c, i1, a1);
                b1c->seq_free(s1c);
            }
            cancel_flag.store(false);
            g_mock_mm_calls.store(0);
            g_mock_cancel_flag = &cancel_flag;
            g_mock_cancel_after_mm.store(2);
            q4::seq_input sin_n{};
            sin_n.n      = 2;
            sin_n.tokens = next_toks;
            auto cres2 = b2->append(s, sin_n, ao_c);
            g_mock_cancel_after_mm.store(0);
            g_mock_cancel_flag = nullptr;
            require(cres2.n_done == 0 && b2->seq_len(s) == 4 && cancel_flag.load(),
                    "P1-09: mid-layer cancel at pre_pos=4 preserved committed seq_len=4");
            std::vector<float> got_cont;
            q4::append_options ao_cont{};
            ao_cont.logits     = q4::logits_mode::last;
            ao_cont.logits_out = &got_cont;
            b2->append(s, sin_n, ao_cont);
            require(b2->seq_len(s) == 6 && max_abs_diff(got_cont, ref_cont) < 1e-5,
                    "P1-09/P1-13: post mid-layer cancel continuation matches fresh replay");
            std::vector<uint8_t> st_bytes;
            b2->seq_write(s, st_bytes);
            require(!st_bytes.empty(), "P1-09: seq_write succeeds with consistent stage positions");

            // P1-18 + P1-13(a): Pin EXACT failure phase on post-reset second-stage reload!
            // Use a 2-stage KDA-equipped fixture (layers 0 & 2 recurrent) so reset_model()
            // genuinely executes fill(0) on BOTH stage 0 and stage 1, then stage-0 load_state
            // copy succeeds, and stage-1 load_state copy throws -> propagates recovery error
            // and invalidates the sequence cleanly.
            {
                const std::string p18_path = tmp.file("tiny_kda_p18_reload.gguf");
                write_tiny_8layer_fixture(p18_path, kPluginModels[1]);
                g_mock_cfg = MockMultiGpuConfig{/*homogeneous=*/true, true, true, true, 16ull << 30};
                module_backend_options op18{};
                op18.model_path     = p18_path;
                op18.backend_name   = "gpu";
                op18.gpu_ops        = ops_tbl;
                op18.devices        = {0, 1};
                op18.repeatable     = true;
                op18.mtp            = false;
                op18.multi_gpu_mode = "pipeline";
                auto bp18           = make_module_backend(op18);
                int32_t sp18        = bp18->seq_new();
                std::vector<float> lp18;
                q4::append_options aop18{}; aop18.logits = q4::logits_mode::last; aop18.logits_out = &lp18;
                bp18->append(sp18, sin, aop18);  // committed len = 4 (populates KDA state on both stages)
                cancel_flag.store(false);
                g_mock_mm_calls.store(0);
                g_mock_cancel_flag = &cancel_flag;
                g_mock_cancel_after_mm.store(2);
                g_mock_stage0_reset_fills.store(0);
                g_mock_stage1_reset_fills.store(0);
                g_mock_stage0_reload_copies.store(0);
                g_mock_stage1_reload_throws.store(0);
                g_mock_reload_phase.store(1, std::memory_order_release);
                bool caught_recovery_err = false;
                try {
                    (void)bp18->append(sp18, sin_n, ao_c);
                } catch (const q4::error &e) {
                    caught_recovery_err =
                        (std::string(e.what()).find("rollback recovery failed") != std::string::npos);
                }
                g_mock_cancel_after_mm.store(0);
                g_mock_cancel_flag = nullptr;
                g_mock_reload_phase.store(0, std::memory_order_release);
                require(caught_recovery_err &&
                            g_mock_stage0_reset_fills.load() > 0 &&
                            g_mock_stage1_reset_fills.load() > 0 &&
                            g_mock_stage0_reload_copies.load() == 1 &&
                            g_mock_stage1_reload_throws.load() == 1,
                        "P1-18/P1-13(a): pinned exact post-reset stage-1 reload failure phase & propagated error");
                bool seq_len_refused = false;
                try { (void)bp18->seq_len(sp18); } catch (const q4::error &) { seq_len_refused = true; }
                bool append_refused = false;
                try { (void)bp18->append(sp18, sin_n, ao_cont); } catch (const q4::error &) { append_refused = true; }
                require(seq_len_refused && append_refused,
                        "P1-18: sequence is invalidated after failed post-reset reload (no stale length)");
                bp18->seq_clear(sp18);  // seq_clear recovers the slot cleanly
                require(bp18->seq_len(sp18) == 0, "P1-18: seq_clear resets invalidated sequence slot cleanly");
                bp18->seq_free(sp18);
                g_mock_cfg = MockMultiGpuConfig{/*homogeneous=*/false, true, true, true, 16ull << 30};
            }
            // P1-22: seq_copy failure on stage 1 invalidates dst (host/device never diverge) while src stays intact!
            {
                g_mock_cfg = MockMultiGpuConfig{/*homogeneous=*/false, true, true, true, 16ull << 30};
                module_backend_options o2c{};
                o2c.model_path = ik2_path; o2c.backend_name = "gpu"; o2c.gpu_ops = ops_tbl;
                o2c.devices = {0, 1}; o2c.repeatable = true; o2c.n_seq_max = 2;
                auto b2c = make_module_backend(o2c);
                int32_t src = b2c->seq_new();
                int32_t dst = b2c->seq_new();
                std::vector<float> l_src;
                q4::append_options aoc{}; aoc.logits = q4::logits_mode::last; aoc.logits_out = &l_src;
                b2c->append(src, sin, aoc);
                require_logits_parity(l_src, ik2_ref, kVocab, 1e-5, "P1-22: seq_copy src prefill parity");
                g_mock_fail_copy_dev.store(1);
                g_mock_fail_copy_armed.store(true);
                bool copy_threw = false;
                try {
                    b2c->seq_copy(src, dst);
                } catch (const q4::error &) {
                    copy_threw = true;
                }
                g_mock_fail_copy_armed.store(false);
                g_mock_fail_copy_dev.store(-1);
                bool dst_inv = false;
                try { (void)b2c->seq_len(dst); } catch (const q4::error &) { dst_inv = true; }
                require(copy_threw && dst_inv && b2c->seq_len(src) == 4,
                        "P1-22: failed seq_copy invalidates dst without corrupting src");
                b2c->seq_clear(dst);
                b2c->seq_copy(src, dst);
                require(b2c->seq_len(dst) == 4, "P1-22: seq_clear + seq_copy recovers cleanly");
                // P1-22: non-cancel device error during append invalidates slot!
                g_mock_cfg.fail_mm_dev = 1;
                auto b2f = make_module_backend(o2c);
                int32_t sf = b2f->seq_new();
                bool app_threw = false;
                try {
                    b2f->append(sf, sin, aoc);
                } catch (const q4::error &) {
                    app_threw = true;
                }
                g_mock_cfg.fail_mm_dev = -1;
                bool sf_inv = false;
                try { (void)b2f->seq_len(sf); } catch (const q4::error &) { sf_inv = true; }
                require(app_threw && sf_inv, "P1-22: post-mutation append error invalidates sequence slot");
                b2f->seq_free(sf);
                b2c->seq_free(dst);
                b2c->seq_free(src);
            }
            b2->seq_free(s);
        }
        // P1-14 + P1-13: Non-IK2 worker-only stage_ranks verification across planner + REAL staged
        // fallback path (module_backend.cpp:851-904) with excluded helper in FIRST, MIDDLE, and LAST positions!
        {
            std::vector<DeviceBudget> d81;
            d81.push_back(DeviceBudget{0, 22ull << 30, 936.0 * 12.0, 936.0, false, 82, "a", "Lead", true});
            for (int i = 1; i <= 8; ++i) {
                d81.push_back(DeviceBudget{i, 15ull << 30, 448.0 * 10.0, 448.0, false, 36, "b", "Worker", true});
            }
            const std::vector<int> expect_w8 = {1, 2, 3, 4, 5, 6, 7, 8};
            for (const char *mid : {"glm53", "nemochonk", "hy4"}) {
                TopologyInput tin81{};
                tin81.module_id = mid;
                tin81.architecture = (std::string(mid) == "glm53") ? "glm5-next" : mid;
                tin81.n_head = 64u; tin81.n_kv_head = 8u; tin81.n_expert = 128u;
                tin81.n_ff = 2048u; tin81.n_vocab = 65536u;
                tin81.layer_in.n_layer = 16u;
                tin81.layer_in.layer_bytes.assign(16u, 256ull << 20);
                const MultiGpuPlan p81 = plan_multi_gpu_topology(d81, tin81);
                require(p81.layer_plan.stage_ranks == expect_w8 &&
                            (std::string(mid) == "hy4" ? p81.tp_head_helper_rank == 0 : p81.tp_head_helper_rank == -1),
                        std::string("P1-14/P1-03: 8+1 ") + mid + " plan carries explicit worker stage_ranks {1..8}");
            }

            // P1-13: Force the ACTUAL staged fallback path (module_backend.cpp:851-904) on 3 GPUs
            // with an excluded GPU (exhausted via vram_reserves) in FIRST (0), MIDDLE (1), and LAST (2)
            // positions so stage_ranks is genuinely exercised end-to-end!
            const std::string hy4_st_path = tmp.file("tiny_hy4_stage_ranks.gguf");
            write_tiny_8layer_fixture(hy4_st_path, kPluginModels[4]);
            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            std::vector<float> hy4_ref;
            {
                module_backend_options o1{};
                o1.model_path = hy4_st_path; o1.backend_name = "gpu"; o1.gpu_ops = ops_tbl;
                o1.devices = {0}; o1.repeatable = true;
                auto b1 = make_module_backend(o1);
                int32_t s = b1->seq_new();
                q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &hy4_ref;
                q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
                b1->append(s, sin, ao);
                b1->seq_free(s);
            }
            for (int excl : {0, 1, 2}) {
                // Place heterogeneous Lead at excl (first/middle/last) and exhaust its usable VRAM
                // so plan_layer_split / lead_helper excludes it -> staged fallback runs strictly on
                // the other two GPUs via plan.stage_ranks!
                g_mock_cfg              = MockMultiGpuConfig{/*homogeneous=*/false, true, true, true, 16ull << 30};
                g_mock_cfg.fast_dev_idx = excl;
                g_mock_mm_dev_mask.store(0);
                module_backend_options ost{};
                ost.model_path     = hy4_st_path;
                ost.backend_name   = "gpu";
                ost.gpu_ops        = ops_tbl;
                ost.devices        = {0, 1, 2};
                ost.vram_reserves  = {512ull << 20, 512ull << 20, 512ull << 20};
                ost.vram_reserves[static_cast<size_t>(excl)] = 25ull << 30;  // exhaust excluded GPU to 0 usable
                ost.repeatable     = true;
                ost.multi_gpu_mode = "pipeline";
                loaded_module_info ist{};
                auto bst = make_module_backend(ost, &ist);
                int32_t s = bst->seq_new();
                std::vector<float> got_st;
                q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &got_st;
                q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
                bst->append(s, sin, ao);
                bst->seq_free(s);
                const uint64_t expected_mask = (0x7ull) & ~(1ull << static_cast<unsigned>(excl));
                require(!ist.tp_live_allreduce && ist.execution_mode == "pipeline-layer-split" &&
                            bst->info().gpus == 2 && g_mock_mm_dev_mask.load() == expected_mask &&
                            max_abs_diff(got_st, hy4_ref, kVocab) < 1e-4,
                        "P1-13: staged fallback (851-904) with excluded GPU at pos=" + std::to_string(excl) +
                            " exercises stage_ranks & matches 1-GPU parity");
            }
            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
        }

        // P0-02 + P0-03 + P0-05 + P0-06 + P1-08 + P1-15: real-format IK2 multi-GPU wiring & guards
        // (live CUDA append parity for real looped/EXL3 IK2 is additionally exercised in cuda_h21_tp_live_test)
        {
            const std::string ik2_10l_path = tmp.file("real_ik2_10l_noar.gguf");
            write_real_ik2_gguf(ik2_10l_path, 10u, /*with_attn_res=*/false);
            // P1-01/P1-15: 8-GPU homogeneous real 10L IK2 reports honest pipeline degree=1 & verify_window=0
            {
                g_mock_cfg = MockMultiGpuConfig{/*homogeneous=*/true, true, true, true, 16ull << 30};
                const uint64_t c0 = MultiGpuAllReduce::total_comms_created();
                module_backend_options o8{};
                o8.model_path = ik2_10l_path; o8.backend_name = "gpu"; o8.gpu_ops = ops_tbl;
                o8.devices = {0, 1, 2, 3, 4, 5, 6, 7}; o8.repeatable = true; o8.multi_gpu_mode = "auto";
                loaded_module_info info8{};
                auto b8 = make_module_backend(o8, &info8);
                require(info8.tp_degree == 1u && !info8.tp_live_allreduce && b8->info().gpus == 8,
                        "P1-01: 8-worker 10L real IK2 reports honest pipeline tp_degree=1 across 8 active stages");
                require(b8->info().verify_window == 0,
                        "P1-15: staged real IK2 advertises verify_window == 0 (never throws on advertised window)");
                require(MultiGpuAllReduce::total_comms_created() == c0, "8-worker IK2 creates zero orphan comms");
            }
            // P0-02: 8+1 (9-GPU heterogeneous) 10L real IK2 backend construction (never crashes configure_tp(9))
            {
                g_mock_cfg = MockMultiGpuConfig{/*homogeneous=*/false, true, true, true, 16ull << 30};
                const uint64_t c0 = MultiGpuAllReduce::total_comms_created();
                module_backend_options o9{};
                o9.model_path = ik2_10l_path; o9.backend_name = "gpu"; o9.gpu_ops = ops_tbl;
                o9.devices = {0, 1, 2, 3, 4, 5, 6, 7, 8}; o9.repeatable = true; o9.multi_gpu_mode = "auto";
                loaded_module_info info9{};
                auto b9 = make_module_backend(o9, &info9);
                require(info9.tp_degree == 1u && !info9.tp_live_allreduce && b9->info().gpus >= 2,
                        "P0-02/P1-01: 8+1 10L real IK2 constructs cleanly with honest pipeline degree 1");
                require(b9->info().verify_window == 0, "P1-15: 8+1 real IK2 advertises verify_window == 0");
                require(MultiGpuAllReduce::total_comms_created() == c0, "P0-02: 8+1 IK2 creates zero orphan comms");
            }

            // P0-03: real-format IK2 WITH output_res_query / attn_res_query declines multi-GPU split cleanly!
            const std::string ik2_ar_path = tmp.file("real_ik2_attnres.gguf");
            write_real_ik2_gguf(ik2_ar_path, 4u, /*with_attn_res=*/true);
            module_backend_options oar{};
            oar.model_path = ik2_ar_path; oar.backend_name = "gpu"; oar.gpu_ops = ops_tbl;
            oar.devices = {0, 1}; oar.repeatable = true; oar.multi_gpu_mode = "auto";
            loaded_module_info info_ar{};
            auto bar = make_module_backend(oar, &info_ar);
            require(info_ar.tp_vetoed && info_ar.execution_mode == "single-gpu" && bar->info().gpus == 1 &&
                        info_ar.split_summary == "single-gpu(ik2-attnres-cut-declined)",
                    "P0-03: real IK2 with attn_res/output_res_query cleanly declines multi-GPU split");

            // P0-06: real-format IK2 WITH separate EXL3 output matrix and NO plain output.weight
            // cleanly declines multi-stage split instead of binding out_w to tok_embd!
            const std::string ik2_exl3_path = tmp.file("real_ik2_exl3_out.gguf");
            write_real_ik2_gguf(ik2_exl3_path, 4u, /*with_attn_res=*/false, /*with_exl3_output_only=*/true);
            module_backend_options oex{};
            oex.model_path = ik2_exl3_path; oex.backend_name = "gpu"; oex.gpu_ops = ops_tbl;
            oex.devices = {0, 1}; oex.repeatable = true; oex.multi_gpu_mode = "auto";
            loaded_module_info info_ex{};
            auto bex = make_module_backend(oex, &info_ex);
            require(info_ex.tp_vetoed && info_ex.execution_mode == "single-gpu" && bex->info().gpus == 1 &&
                        info_ex.split_summary == "single-gpu(ik2-exl3-output-cut-declined)",
                    "P0-06: real IK2 with separate EXL3 output cleanly declines multi-stage split");

            // P0-09: real looped IK2 (num_loops=2, loop_core=[1,5), 6 physical / 10 logical layers)
            // keeps repeated core [1,5) AND all trailing layers (layer 5) on the final stage so
            // staged clear+reload and fixed-restore never omit second-pass visits [5..8]!
            // (Live CUDA clear+reload & fixed-restore continuation parity for {5,5} & {1,9} is verified
            // end-to-end in cuda_h21_tp_live_test.)
            const std::string ik2_loop_path = tmp.file("real_ik2_loop.gguf");
            write_real_ik2_gguf(ik2_loop_path, 6u, /*with_attn_res=*/false, /*with_exl3_output_only=*/false,
                                /*num_loops=*/2u, /*loop_start=*/1u, /*loop_end=*/5u);
            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            for (const std::vector<int> &lc : std::vector<std::vector<int>>{{2, 8}, {5, 5}, {1, 9}}) {
                module_backend_options o2l{};
                o2l.model_path = ik2_loop_path; o2l.backend_name = "gpu"; o2l.gpu_ops = ops_tbl;
                o2l.devices = {0, 1}; o2l.layer_counts = lc; o2l.repeatable = true;
                loaded_module_info info_l{};
                auto b2l = make_module_backend(o2l, &info_l);
                require(b2l->info().gpus == 2 && b2l->info().verify_window == 0 &&
                            info_l.split_summary.find("gpu0:1L") != std::string::npos &&
                            info_l.split_summary.find("gpu1:9L") != std::string::npos,
                        "P0-09: looped IK2 cut={" + std::to_string(lc[0]) + "," + std::to_string(lc[1]) +
                            "} keeps loop core + trailing layers on final stage (" + info_l.split_summary + ")");
            }
            // P0-09: incompatible max_layers cap (max_layers=6 < 10 logical visits) MUST be rejected
            // fail-closed BEFORE stage construction (both 1-GPU and 2-GPU with manual {1,5}) AND in
            // standalone multi_gpu_plan!
            {
                std::vector<DeviceBudget> d2_rc = {
                    DeviceBudget{0, 16ull << 30, 10.0, 500.0},
                    DeviceBudget{1, 16ull << 30, 10.0, 500.0},
                };
                LayerSplitInput rc_in{};
                rc_in.n_layer              = 6u;
                rc_in.layer_bytes          = std::vector<uint64_t>(6u, 128ull << 20);
                rc_in.manual_counts        = {1, 5};
                rc_in.max_layers           = 6u;
                rc_in.loop_count           = 2u;
                rc_in.loop_core_start      = 1u;
                rc_in.loop_core_end        = 5u;
                rc_in.total_logical_visits = 10u;
                bool plan_rej = false;
                try { (void)plan_layer_split(d2_rc, rc_in); } catch (const std::invalid_argument &) { plan_rej = true; }
                bool lh_rej = false;
                try { (void)plan_lead_helper_split(d2_rc, rc_in, "ik2"); } catch (const std::invalid_argument &) { lh_rej = true; }
                TopologyInput rc_tin{};
                rc_tin.module_id = "ik2"; rc_tin.layer_in = rc_in;
                bool topo_rej = false;
                try { (void)plan_multi_gpu_topology(d2_rc, rc_tin); } catch (const std::invalid_argument &) { topo_rej = true; }
                require(plan_rej && lh_rej && topo_rej,
                        "P0-09: standalone multi_gpu_plan rejects max_layers=6 on 10-visit repeated-core schedule");

                // Uncapped (max_layers=0) and exact cap (max_layers=10) are admitted by planner!
                rc_in.n_layer = 10u;
                rc_in.layer_bytes.assign(10u, 128ull << 20);
                rc_in.manual_counts = {1, 9};
                rc_in.max_layers    = 10u;
                const auto ok_rc = plan_layer_split(d2_rc, rc_in);
                require(ok_rc.tp.shards[0].count() == 1u && ok_rc.tp.shards[1].count() == 9u,
                        "P0-09: planner admits max_layers == total_logical_visits (10)");

                // Live make_module_backend MUST reject max_layers=6 on 10-visit looped IK2 (1-GPU & 2-GPU)!
                for (const std::vector<int> &devs_rc : std::vector<std::vector<int>>{{0}, {0, 1}}) {
                    module_backend_options orc{};
                    orc.model_path   = ik2_loop_path;
                    orc.backend_name = "gpu";
                    orc.gpu_ops      = ops_tbl;
                    orc.devices      = devs_rc;
                    orc.max_layers   = 6u;
                    if (devs_rc.size() == 2u) orc.layer_counts = {1, 5};
                    orc.repeatable   = true;
                    bool be_rej = false;
                    try {
                        (void)make_module_backend(orc);
                    } catch (const q4::error &e) {
                        be_rej = (std::string(e.what()).find("max_layers=6") != std::string::npos);
                    }
                    require(be_rej, "P0-09: ModuleBackend rejects max_layers=6 on 10-visit repeated-core IK2 (gpus=" +
                                        std::to_string(devs_rc.size()) + ")");
                }
            }
            // Looped IK2 whose loop core starts at layer 0 must decline multi-stage split cleanly!
            {
                const std::string ik2_loop0_path = tmp.file("real_ik2_loop0.gguf");
                write_real_ik2_gguf(ik2_loop0_path, 6u, false, false, 2u, 0u, 4u);
                module_backend_options o2l0{};
                o2l0.model_path = ik2_loop0_path; o2l0.backend_name = "gpu"; o2l0.gpu_ops = ops_tbl;
                o2l0.devices = {0, 1}; o2l0.repeatable = true;
                loaded_module_info info_l0{};
                auto b2l0 = make_module_backend(o2l0, &info_l0);
                require(info_l0.tp_vetoed && info_l0.execution_mode == "single-gpu" && b2l0->info().gpus == 1 &&
                            info_l0.split_summary == "single-gpu(ik2-loop-core-cut-declined)",
                        "P0-09: looped IK2 with loop_core_start==0 declines multi-stage split cleanly");
            }

            // P1-08: multi-GPU IK2 with valid DSpark XS2 drafter cleanly declines staged split
            // (falling back to single-GPU where has_h IS maintained on every append)!
            {
                const std::string xs_bin  = tmp.file("dspark_xs2_test.bin");
                const std::string xs_json = tmp.file("dspark_xs2_test.json");
                std::vector<float> f32_w(32, 0.1f);
                {
                    std::ofstream bf(xs_bin, std::ios::binary | std::ios::trunc);
                    bf.write(reinterpret_cast<const char *>(f32_w.data()), static_cast<std::streamsize>(f32_w.size() * 4));
                }
                {
                    std::ofstream jf(xs_json, std::ios::binary | std::ios::trunc);
                    jf << "{\"from\":[\"test\"],\"config\":{\"dspark_block_size\":4,\"dspark_num_layers\":1},"
                       << "\"tensors\":[[\"confidence_head.weight\",\"F32\",0,128,[32]]]}\n";
                }
                module_backend_options oxs{};
                oxs.model_path = ik2_10l_path; oxs.backend_name = "gpu"; oxs.gpu_ops = ops_tbl;
                oxs.devices = {0, 1}; oxs.repeatable = true; oxs.mtp_path = xs_bin;
                loaded_module_info info_xs{};
                auto bxs = make_module_backend(oxs, &info_xs);
                require(info_xs.tp_vetoed && info_xs.execution_mode == "single-gpu" && bxs->info().gpus == 1 &&
                            info_xs.split_summary == "single-gpu(ik2-dspark-cut-declined)" &&
                            info_xs.dspark_xs2_active && bxs->info().mtp,
                        "P1-08: multi-GPU IK2 declines staged split for DSpark XS2 and activates on single-GPU");
            }
        }
        // P1-08: multi-GPU IK2 must propagate invalid DSpark/MTP attach errors cleanly (never swallow).
        {
            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            module_backend_options obad{};
            obad.model_path = ik2_path; obad.backend_name = "gpu"; obad.gpu_ops = ops_tbl;
            obad.devices = {0, 1}; obad.repeatable = true; obad.mtp_path = tmp.file("nonexistent_dspark.gguf");
            bool threw = false;
            try {
                (void)make_module_backend(obad);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "P1-08: multi-GPU IK2 propagates invalid mtp_path attach error");
        }

        // P0-01 + P1-03 + P1-13: real-format nemochonk WITH REAL MTP DRAFT LAYERS + external MTP file:
        // verify (a) opt.mtp=false + external mtp_path + require_mtp=true vetoes TP BEFORE planning
        //            (0 orphan comms), enables MTP, drafts, partial window_keep, AND continuation logits match 1-GPU;
        //        (b) opt.mtp=true vetoes TP cleanly;
        //        (c) opt.mtp=false (no mtp_path) executes live nc-tp;
        //        (d) forced mixed/heterogeneous nc-tp honors head_tp=off(heterogeneous) (P1-03)!
        const std::string nc_path      = tmp.file("real_nc_mtp_tp.gguf");
        const std::string ext_mtp_path = tmp.file("ext_nc_mtp.gguf");
        {
            constexpr uint32_t NL = 2, E = 64, FF = 128, H = 4, KVH = 1, HD = 32, WR = 3, V = 64;
            constexpr uint32_t NE = 4, NEU = 2, EFF = 64, EL = 32, IH = 4, ID = 16, Q_DIM = H * HD, KV_DIM = KVH * HD;
            MiniKv kv;
            auto add_f32_kv = [&](const std::string &k, float v) {
                uint32_t bits = 0;
                std::memcpy(&bits, &v, 4);
                MiniKv::Entry e{k, 6u, {}};
                MiniKv::push_u32(e.val, bits);
                kv.items.push_back(std::move(e));
            };
            auto add_bool_kv = [&](const std::string &k, bool v) {
                MiniKv::Entry e{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}};
                kv.items.push_back(std::move(e));
            };
            kv.str("general.architecture", "nemochonk");
            kv.u32("nemochonk.block_count", NL);
            kv.u32("nemochonk.context_length", 256);
            kv.u32("nemochonk.embedding_length", E);
            kv.u32("nemochonk.feed_forward_length", FF);
            kv.u32("nemochonk.attention.head_count", H);
            kv.u32("nemochonk.attention.head_count_kv", KVH);
            kv.u32("nemochonk.attention.key_length", HD);
            kv.u32("nemochonk.attention.value_length", HD);
            kv.u32("nemochonk.expert_count", NE);
            kv.u32("nemochonk.expert_used_count", NEU);
            kv.u32("nemochonk.expert_feed_forward_length", EFF);
            kv.u32("nemochonk.expert_shared_count", 1);
            add_f32_kv("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
            add_f32_kv("nemochonk.rope.freq_base", 10000.0f);
            add_f32_kv("nemochonk.expert_weights_scale", 3.16f);
            add_f32_kv("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
            add_bool_kv("nemochonk.unemb_logits_in_fp32", true);
            add_bool_kv("nemochonk.tied_embeddings", false);
            kv.u32("nemochonk.vocab_size", V);
            kv.str("nemochonk.nope", "nope");
            kv.str("nemochonk.ffn_type", "squared_relu");
            kv.str("nemochonk.hybrid_layer_pattern", "--");
            kv.str("nemochonk.params_json",
                   "{\"dsa\":{\"fp8_kv_cache\":false,\"head_dim\":16,\"n_heads\":4,\"topk\":64},"
                   "\"moe\":{\"expert_latent_dim\":32,\"shortcut_moe_pos1\":true},"
                   "\"residual\":{\"wide_residual\":{\"num_residuals\":3}},"
                   "\"mtp\":{\"depth\":3,\"n_layers\":1}}");
            std::vector<MiniTensor> ts;
            auto add = [&](const std::string &nm, std::vector<int64_t> dm) {
                ts.push_back(make_f32_tensor(nm, dm));
            };
            add("tok_embeddings.weight", {E, V});
            add("norm.weight", {E});
            add("output.weight", {E, V});
            add("wide_residual_readout.read_logit", {WR});
            // Real MTP draft layer tensors (depth=3, n_layers=1)
            add("mtp_linear.weight", {2 * E, E});
            add("mtp_norm.weight", {E});
            add("mtp_norm_e.weight", {E});
            add("mtp_norm_h.weight", {E});
            const std::string mp = "mtp_layers.0.";
            add(mp + "attention_norm.weight", {E});
            add(mp + "attention.wq.weight", {E, Q_DIM});
            add(mp + "attention.wk.weight", {E, KV_DIM});
            add(mp + "attention.wv.weight", {E, KV_DIM});
            add(mp + "attention.wo.weight", {Q_DIM, E});
            add(mp + "attention.indexer.q_input_norm.weight", {E});
            add(mp + "attention.indexer.q_input_norm.bias", {E});
            add(mp + "attention.indexer.k_norm.weight", {ID});
            add(mp + "attention.indexer.k_norm.bias", {ID});
            add(mp + "attention.indexer.wq_b.weight", {E, IH * ID});
            add(mp + "attention.indexer.wk.weight", {E, ID});
            add(mp + "attention.indexer.weights_proj.weight", {E, IH});
            add(mp + "ffn_norm.weight", {E});
            add(mp + "shortcut_moe_pre_norm.weight", {E});
            add(mp + "gate.weight", {E, NE});
            add(mp + "router_biases", {NE});
            add(mp + "routed_expert_down_proj.weight", {E, EL});
            add(mp + "routed_expert_norm.weight", {EL});
            add(mp + "routed_expert_up_proj.weight", {EL, E});
            add(mp + "experts.w1.weight", {EL, EFF, NE});
            add(mp + "experts.w2.weight", {EFF, EL, NE});
            add(mp + "shared_experts.w1.weight", {E, EFF});
            add(mp + "shared_experts.w2.weight", {EFF, E});
            for (uint32_t il = 0; il < NL; ++il) {
                const std::string p = "layers." + std::to_string(il) + ".";
                add(p + "ffn_norm.weight", {E});
                add(p + "ffn_connection.reader.read_logit", {WR});
                add(p + "ffn_connection.writer.discount.retention_logit", {WR});
                add(p + "ffn_connection.writer.write_logit", {WR});
                add(p + "ffn.ffn.w1.weight", {E, FF});
                add(p + "ffn.ffn.w2.weight", {FF, E});
            }
            write_mini_gguf(nc_path, std::move(kv), ts);
            // External MtpGguf file (detected by probe_external_drafter via mtp.fc.weight)
            MiniKv mkv;
            mkv.str("general.architecture", "mtp");
            std::vector<MiniTensor> mts;
            mts.push_back(make_f32_tensor("mtp.fc.weight", {2 * E, E}));
            write_mini_gguf(ext_mtp_path, std::move(mkv), mts);
        }
        g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
        std::vector<float> nc_ref, nc_fresh_cont_ref;
        std::vector<int32_t> nc_draft_before_ref, nc_fresh_draft_after_ref;
        int32_t nc_cur_ref = 0;
        {
            module_backend_options o1{};
            o1.model_path = nc_path; o1.backend_name = "gpu"; o1.gpu_ops = ops_tbl; o1.devices = {0};
            o1.repeatable = true; o1.mtp = true; o1.require_mtp = true; o1.n_seq_max = 2;
            auto b1 = make_module_backend(o1);
            int32_t s = b1->seq_new();
            q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &nc_ref;
            q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
            b1->append(s, sin, ao);
            nc_cur_ref = q4::greedy_pick(nc_ref.data(), b1->info().n_vocab);
            b1->draft(s, nc_cur_ref, 3, 0.0f, nc_draft_before_ref);

            // P1-13: independent fresh retained-prefix reference ([1,2,3,4,cur] with NO verify_window/keep,
            // then [cont_tok]) so keep-continuation parity is validated against an independent fresh run!
            {
                int32_t sf = b1->seq_new();
                const int32_t kept_prefix[5] = {prompt[0], prompt[1], prompt[2], prompt[3], nc_cur_ref};
                std::vector<float> fl;
                q4::append_options fao{}; fao.logits = q4::logits_mode::last; fao.logits_out = &fl;
                q4::seq_input fsin{}; fsin.n = 5; fsin.tokens = kept_prefix;
                b1->append(sf, fsin, fao);
                b1->draft(sf, nc_cur_ref, 3, 0.0f, nc_fresh_draft_after_ref);
                const int32_t cont_tok = (nc_cur_ref + 5) % 64;
                fao.logits_out = &nc_fresh_cont_ref;
                fsin.n = 1; fsin.tokens = &cont_tok;
                b1->append(sf, fsin, fao);
                b1->seq_free(sf);
            }

            // P0-08: 1-GPU NemoChonk window_keep keeping 0 new rows (keep_len == win_start) MUST throw
            // without mutating sequence length, and subsequent valid keep_len == 5 matches fresh prefix!
            const int32_t vtoks[3] = {nc_cur_ref, (nc_cur_ref + 1) % 64, (nc_cur_ref + 2) % 64};
            std::vector<float> vlog;
            q4::append_options vao{}; vao.logits = q4::logits_mode::all; vao.verify_window = true; vao.logits_out = &vlog;
            q4::seq_input vsin{}; vsin.n = 3; vsin.tokens = vtoks;
            b1->append(s, vsin, vao);
            bool zero_keep_threw = false;
            try {
                b1->window_keep(s, 4);
            } catch (const q4::error &) {
                zero_keep_threw = true;
            }
            require(zero_keep_threw && b1->seq_len(s) == 7,
                    "P0-08: 1-GPU NemoChonk refuses zero-new-row window_keep(4) without mutating seq_len");
            b1->window_keep(s, 5);  // partial keep: 1 of 3 tokens
            std::vector<int32_t> d1_after;
            b1->draft(s, nc_cur_ref, 3, 0.0f, d1_after);
            std::vector<float> got1_cont;
            const int32_t cont_tok = (nc_cur_ref + 5) % 64;
            q4::append_options cao{}; cao.logits = q4::logits_mode::last; cao.logits_out = &got1_cont;
            q4::seq_input csin{}; csin.n = 1; csin.tokens = &cont_tok;
            b1->append(s, csin, cao);
            b1->seq_free(s);
            require(!d1_after.empty() && d1_after == nc_fresh_draft_after_ref &&
                        max_abs_diff(got1_cont, nc_fresh_cont_ref, 64u) < 1e-4,
                    "P1-13: 1-GPU NemoChonk partial window_keep matches independent fresh retained-prefix run");
        }
        {
            // P1-21: NemoChonk external mtp_path MUST be rejected explicitly (both 1-GPU and 2-GPU)
            // with 0 orphan comms until external NemoChonk MTP weight binding is implemented!
            const uint64_t c0 = MultiGpuAllReduce::total_comms_created();
            for (const std::vector<int> &devs_ext : std::vector<std::vector<int>>{{0}, {0, 1}}) {
                module_backend_options oext{};
                oext.model_path = nc_path; oext.backend_name = "gpu"; oext.gpu_ops = ops_tbl; oext.devices = devs_ext;
                oext.repeatable = true; oext.mtp = false; oext.mtp_path = ext_mtp_path;
                oext.require_mtp = true; oext.multi_gpu_mode = "tp";
                bool rejected = false;
                try {
                    (void)make_module_backend(oext);
                } catch (const q4::error &e) {
                    rejected = (std::string(e.what()).find("external --mtp") != std::string::npos);
                }
                require(rejected && MultiGpuAllReduce::total_comms_created() == c0,
                        "P1-21: NemoChonk explicitly rejects external mtp_path (gpus=" +
                            std::to_string(devs_ext.size()) + ", 0 orphan comms)");
            }
        }
        {
            // P0-01 + P0-08 + P1-09 + P1-13: 2-GPU NemoChonk opt.mtp=true cleanly vetoes nc-tp,
            // refuses zero-new-row keep, matches independent fresh retained-prefix run on partial keep,
            // AND rebuilds MTP drafter across committed prefix on mid-layer cancel (no silent 0 drafts)!
            const uint64_t c0 = MultiGpuAllReduce::total_comms_created();
            module_backend_options o2{};
            o2.model_path = nc_path; o2.backend_name = "gpu"; o2.gpu_ops = ops_tbl; o2.devices = {0, 1};
            o2.repeatable = true; o2.mtp = true; o2.require_mtp = true; o2.multi_gpu_mode = "tp"; o2.n_seq_max = 2;
            loaded_module_info info2{};
            auto b2 = make_module_backend(o2, &info2);
            require(info2.tp_vetoed && info2.tp_degree == 1u && !info2.tp_live_allreduce &&
                        b2->info().mtp && b2->info().verify_window == 16,
                    "P0-01: nemochonk opt.mtp=true cleanly vetoes nc-tp & enables MTP");
            require(MultiGpuAllReduce::total_comms_created() == c0,
                    "P0-01: vetoed nemochonk opt.mtp=true allocates zero orphan comms");
            int32_t s = b2->seq_new();
            std::vector<float> got, got_cont;
            q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &got;
            q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
            b2->append(s, sin, ao);
            require(max_abs_diff(got, nc_ref, 64u) < 1e-4, "P0-01: vetoed nemochonk pipeline full logits parity vs 1-GPU");
            const int32_t cur = q4::greedy_pick(got.data(), b2->info().n_vocab);
            std::vector<int32_t> d_before, d_after;
            b2->draft(s, cur, 3, 0.0f, d_before);
            require(!d_before.empty() && d_before == nc_draft_before_ref,
                    "P0-01: 2-GPU NemoChonk prefill drafts match 1-GPU");

            // P1-09: mid-layer cancel during append rebuilds MTP drafter across committed prefix [1,2,3,4]
            {
                std::atomic<bool> cancel_flag{false};
                g_mock_mm_calls.store(0);
                g_mock_cancel_flag     = &cancel_flag;
                g_mock_cancel_after_mm = 2;
                const int32_t ctoks[2] = {cur, (cur + 1) % 64};
                q4::append_options cao{}; cao.cancel = &cancel_flag;
                q4::seq_input csin{}; csin.n = 2; csin.tokens = ctoks;
                const auto cres = b2->append(s, csin, cao);
                g_mock_cancel_flag     = nullptr;
                g_mock_cancel_after_mm = 0;
                std::vector<int32_t> d_post_cancel;
                b2->draft(s, cur, 3, 0.0f, d_post_cancel);
                require(cres.n_done == 0 && b2->seq_len(s) == 4 &&
                            !d_post_cancel.empty() && d_post_cancel == d_before,
                        "P1-09: mid-layer cancel rebuilds MTP drafter state across committed prefix (no silent 0 drafts)");
            }
            // P1-09: cancel after seq_read (no token history) marks drafter desynced and throws on draft()
            {
                std::vector<uint8_t> nc_st_bytes;
                b2->seq_write(s, nc_st_bytes);
                int32_t s_ro = b2->seq_new();
                b2->seq_read(s_ro, nc_st_bytes.data(), nc_st_bytes.size());
                std::atomic<bool> cancel_flag{false};
                g_mock_mm_calls.store(0);
                g_mock_cancel_flag     = &cancel_flag;
                g_mock_cancel_after_mm = 2;
                const int32_t ctoks[2] = {cur, (cur + 1) % 64};
                q4::append_options cao{}; cao.cancel = &cancel_flag;
                q4::seq_input csin{}; csin.n = 2; csin.tokens = ctoks;
                const auto cres = b2->append(s_ro, csin, cao);
                g_mock_cancel_flag     = nullptr;
                g_mock_cancel_after_mm = 0;
                bool draft_desync_threw = false;
                try {
                    std::vector<int32_t> d_bad;
                    b2->draft(s_ro, cur, 3, 0.0f, d_bad);
                } catch (const q4::error &) {
                    draft_desync_threw = true;
                }
                require(cres.n_done == 0 && b2->seq_len(s_ro) == 4 && draft_desync_threw,
                        "P1-09: cancel without token history marks drafter desynced and refuses silent zero drafts");
                b2->seq_free(s_ro);
            }

            // P0-08 + P0-10 + P1-15 on 2-GPU NemoChonk:
            // (a) P1-15: verify_window combined with logits_mode::last (or ::none) MUST reject BEFORE
            //     advancing any stage (seq_len unchanged, zero mm calls)!
            {
                const int mm_before = g_mock_mm_calls.load();
                for (q4::logits_mode bad_mode : {q4::logits_mode::last, q4::logits_mode::none}) {
                    bool bad_mode_rejected = false;
                    try {
                        const int32_t v2[2] = {cur, (cur + 1) % 64};
                        std::vector<float> bl;
                        q4::append_options bao{};
                        bao.logits        = bad_mode;
                        bao.verify_window = true;
                        bao.logits_out    = (bad_mode == q4::logits_mode::last) ? &bl : nullptr;
                        q4::seq_input bsin{}; bsin.n = 2; bsin.tokens = v2;
                        b2->append(s, bsin, bao);
                    } catch (const q4::error &) {
                        bad_mode_rejected = true;
                    }
                    require(bad_mode_rejected && b2->seq_len(s) == 4 && g_mock_mm_calls.load() == mm_before,
                            "P1-15: verify_window + non-all output mode rejected BEFORE advancing any stage");
                }
                // Also verify append_batch rejects verify_window + logits_mode::last before advancing!
                int32_t s_ab = b2->seq_new();
                bool ab_rejected = false;
                try {
                    const int32_t v2[2] = {cur, (cur + 1) % 64};
                    std::vector<float> l1, l2;
                    q4::append_options bao{}; bao.logits = q4::logits_mode::last; bao.verify_window = true;
                    q4::seq_input vin{}; vin.n = 2; vin.tokens = v2;
                    q4::append_entry e1{s, vin, bao};
                    e1.opt.logits_out = &l1;
                    q4::append_entry e2{s_ab, vin, bao};
                    e2.opt.logits_out = &l2;
                    b2->append_batch({e1, e2});
                } catch (const q4::error &) {
                    ab_rejected = true;
                }
                require(ab_rejected && b2->seq_len(s) == 4 && b2->seq_len(s_ab) == 0 &&
                            g_mock_mm_calls.load() == mm_before,
                        "P1-15: append_batch rejects verify_window + last-row output BEFORE advancing any stage");
                b2->seq_free(s_ab);
            }

            // (b) P0-08: skipped step_batch entry (logits_out == nullptr) between verification and keep
            //     MUST NOT clear host win_active; zero-row keep MUST still be rejected, and subsequent
            //     valid partial keep matches independent fresh retained-prefix run!
            const int32_t vtoks[3] = {cur, (cur + 1) % 64, (cur + 2) % 64};
            std::vector<float> vlog;
            q4::append_options vao{}; vao.logits = q4::logits_mode::all; vao.verify_window = true; vao.logits_out = &vlog;
            q4::seq_input vsin{}; vsin.n = 3; vsin.tokens = vtoks;
            b2->append(s, vsin, vao);
            {
                // Skipped entry for `s` (logits_out == nullptr) between verify and keep!
                q4::step_input skipped_s{};
                skipped_s.seq        = s;
                skipped_s.token      = 55;
                skipped_s.logits_out = nullptr;
                b2->step_batch({skipped_s});
                require(b2->seq_len(s) == 7,
                        "P0-08: skipped step_batch entry leaves target seq_len untouched");
            }
            bool zero_keep_threw_2 = false;
            try {
                b2->window_keep(s, 4);
            } catch (const q4::error &) {
                zero_keep_threw_2 = true;
            }
            require(zero_keep_threw_2 && b2->seq_len(s) == 7,
                    "P0-08: 2-GPU NemoChonk STILL refuses zero-row keep(4) after skipped step_batch entry");
            b2->window_keep(s, 5);
            b2->draft(s, cur, 3, 0.0f, d_after);
            const int32_t cont_tok = (cur + 5) % 64;
            q4::append_options cao{}; cao.logits = q4::logits_mode::last; cao.logits_out = &got_cont;
            q4::seq_input csin{}; csin.n = 1; csin.tokens = &cont_tok;
            b2->append(s, csin, cao);
            require(!d_after.empty() && d_after == nc_fresh_draft_after_ref,
                    "P0-08/P1-13: 2-GPU NemoChonk drafts after skipped step_batch + partial keep match fresh prefix");
            require_logits_parity(got_cont, nc_fresh_cont_ref, 64u, 1e-4,
                                  "P0-08/P1-13(b): 2-GPU NemoChonk partial keep continuation matches fresh prefix");

            // (c) P0-10: skipped step_batch token X (logits_out == nullptr) MUST NEVER enter replay history!
            //     Sequence: prompt [1,2,3,4] -> skipped step_batch token X -> committed token A ->
            //     rp_take(pos=5) -> advance token B -> seq_restore(rp) -> mid-layer cancel during next append ->
            //     verify replayed prefix is [1,2,3,4,A] (matches fresh [1,2,3,4,A], NOT [1,2,3,4,X])!
            {
                const int32_t tok_A = cur;
                const int32_t tok_X = (tok_A + 17) % 64;
                const int32_t tok_B = (tok_A + 9) % 64;
                // Compute independent fresh [1,2,3,4,A] and corrupted [1,2,3,4,X] draft_p references
                // (MTP has full attention over [0..4] + last hidden state h[4], so X vs A strongly diverges!).
                std::vector<int32_t> fresh_a_draft, bad_x_draft;
                std::vector<float>   fresh_a_probs, bad_x_probs;
                {
                    int32_t sa = b2->seq_new();
                    const int32_t pa[5] = {prompt[0], prompt[1], prompt[2], prompt[3], tok_A};
                    std::vector<float> la_ref;
                    q4::append_options aa{}; aa.logits = q4::logits_mode::last; aa.logits_out = &la_ref;
                    q4::seq_input ia{}; ia.n = 5; ia.tokens = pa;
                    b2->append(sa, ia, aa);
                    b2->draft_p(sa, tok_A, 3, 0.0f, fresh_a_draft, fresh_a_probs);
                    b2->seq_free(sa);

                    int32_t sx = b2->seq_new();
                    const int32_t px[5] = {prompt[0], prompt[1], prompt[2], prompt[3], tok_X};
                    std::vector<float> lx;
                    q4::append_options ax{}; ax.logits = q4::logits_mode::last; ax.logits_out = &lx;
                    q4::seq_input ix{}; ix.n = 5; ix.tokens = px;
                    b2->append(sx, ix, ax);
                    b2->draft_p(sx, tok_A, 3, 0.0f, bad_x_draft, bad_x_probs);
                    b2->seq_free(sx);
                }

                b2->seq_clear(s);
                b2->append(s, sin, ao);  // pos = 4: [1,2,3,4]
                int32_t s_peer = b2->seq_new();
                std::vector<float> peer_l;
                // Skipped token X (logits_out == nullptr) + active peer!
                q4::step_input skip_x{};
                skip_x.seq        = s;
                skip_x.token      = tok_X;
                skip_x.logits_out = nullptr;
                q4::step_input act_peer{};
                act_peer.seq        = s_peer;
                act_peer.token      = 2;
                act_peer.logits_out = &peer_l;
                b2->step_batch({skip_x, act_peer});
                b2->seq_free(s_peer);
                require(b2->seq_len(s) == 4, "P0-10: skipped token X did not advance seq_len");
                // Commit token A via append (pos = 5)
                q4::seq_input in_a{}; in_a.n = 1; in_a.tokens = &tok_A;
                std::vector<float> la;
                q4::append_options ao_a{}; ao_a.logits = q4::logits_mode::last; ao_a.logits_out = &la;
                b2->append(s, in_a, ao_a);
                require(b2->seq_len(s) == 5, "P0-10: committed token A advanced seq_len to 5");
                const auto rp5 = b2->rp_take(s);
                // Advance past restore point with B, then restore to pos 5
                q4::seq_input in_b{}; in_b.n = 1; in_b.tokens = &tok_B;
                q4::append_options ao_none{}; ao_none.logits = q4::logits_mode::none;
                b2->append(s, in_b, ao_none);
                b2->seq_restore(s, rp5.id);
                b2->rp_free(rp5.id);
                // Mid-layer cancel during next append triggers replay of committed_tokens[0..5)!
                std::atomic<bool> cflag{false};
                g_mock_mm_calls.store(0);
                g_mock_cancel_flag     = &cflag;
                g_mock_cancel_after_mm = 2;
                q4::append_options ao_canc{}; ao_canc.cancel = &cflag;
                const int32_t c_in[2] = {tok_B, (tok_B + 1) % 64};
                q4::seq_input in_c{}; in_c.n = 2; in_c.tokens = c_in;
                const auto cres_p10 = b2->append(s, in_c, ao_canc);
                g_mock_cancel_flag     = nullptr;
                g_mock_cancel_after_mm = 0;
                require(cres_p10.n_done == 0 && b2->seq_len(s) == 5 && cflag.load(),
                        "P0-10: mid-layer cancel after restore point rolled back to pos=5");
                // Draft & continuation MUST match clean fresh [1,2,3,4,A] (and NOT [1,2,3,4,X])!
                std::vector<int32_t> d_p10;
                std::vector<float>   p_p10;
                b2->draft_p(s, tok_A, 3, 0.0f, d_p10, p_p10);
                std::vector<float> got_p10_cont;
                cao.logits_out = &got_p10_cont;
                b2->append(s, csin, cao);
                const double d_vs_a = max_abs_diff(p_p10, fresh_a_probs);
                const double d_vs_x = max_abs_diff(p_p10, bad_x_probs);
                require(!d_p10.empty() && d_p10 == fresh_a_draft && d_vs_a < 1e-6,
                        "P0-10: post-cancel replay drafts & probs match committed token A (d_vs_a=" +
                            std::to_string(d_vs_a) + ")");
                require_logits_parity(got_p10_cont, nc_fresh_cont_ref, 64u, 1e-4,
                                      "P0-10: post-cancel replay continuation matches committed token A");
                require(d_p10 != bad_x_draft || d_vs_x > 1e-6,
                        "P0-10: skipped token X was NOT replayed (d_vs_a=" + std::to_string(d_vs_a) +
                            ", d_vs_x=" + std::to_string(d_vs_x) + ")");
            }
            b2->seq_free(s);
        }
        {
            // opt.mtp=false (homogeneous) still executes live nc-tp with head_tp=true & full logits parity!
            module_backend_options o2_nomtp{};
            o2_nomtp.model_path = nc_path; o2_nomtp.backend_name = "gpu"; o2_nomtp.gpu_ops = ops_tbl;
            o2_nomtp.devices = {0, 1}; o2_nomtp.repeatable = true; o2_nomtp.mtp = false; o2_nomtp.multi_gpu_mode = "tp";
            o2_nomtp.head_tp = true;
            loaded_module_info info_tp{};
            auto b2tp = make_module_backend(o2_nomtp, &info_tp);
            require(info_tp.execution_mode == "nc-tp" && info_tp.tp_live_allreduce && info_tp.tp_degree == 2u &&
                        info_tp.head_tp,
                    "homogeneous nemochonk opt.mtp=false executes live nc-tp with head_tp=true");
            int32_t s = b2tp->seq_new();
            std::vector<float> got;
            q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &got;
            q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
            b2tp->append(s, sin, ao);
            b2tp->seq_free(s);
            require(max_abs_diff(got, nc_ref) < 1e-4, "nc-tp (opt.mtp=false) full logits parity vs 1-GPU");
        }
        {
            // P1-03: forced mixed/heterogeneous nc-tp (mode="tp", head_tp=true) MUST keep head_tp=false
            // matching the planner's off(heterogeneous) decision and budget!
            g_mock_cfg = MockMultiGpuConfig{/*homogeneous=*/false, true, true, true, 16ull << 30};
            module_backend_options o2_mix{};
            o2_mix.model_path = nc_path; o2_mix.backend_name = "gpu"; o2_mix.gpu_ops = ops_tbl;
            o2_mix.devices = {0, 1}; o2_mix.repeatable = true; o2_mix.mtp = false;
            o2_mix.multi_gpu_mode = "tp"; o2_mix.head_tp = true;
            loaded_module_info info_mix{};
            auto b2mix = make_module_backend(o2_mix, &info_mix);
            require(info_mix.execution_mode == "nc-tp" && info_mix.tp_live_allreduce && !info_mix.head_tp &&
                        info_mix.split_summary.find("head_tp=off(heterogeneous)") != std::string::npos,
                    "P1-03: forced mixed NemoChonk nc-tp honors head_tp=off(heterogeneous)");
            int32_t s = b2mix->seq_new();
            std::vector<float> got;
            q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &got;
            q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
            b2mix->append(s, sin, ao);
            b2mix->seq_free(s);
            require(max_abs_diff(got, nc_ref) < 1e-4, "P1-03: forced mixed NemoChonk nc-tp full logits parity");
            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
        }
        {
            // P1-13 + P1-14: Real 8-worker (0..7) pipeline append AND 8+1 (helper 0 + workers 1..8)
            // live append on 8-layer NemoChonk verifying ALL 8 worker ranks actually execute and
            // match 1-GPU logits!
            const std::string nc8_path = tmp.file("real_nc_8l_workers.gguf");
            constexpr uint32_t NL8 = 8, E = 64, FF = 128, H = 8, KVH = 2, HD = 32, WR = 3, V = 64;
            MiniKv kv8;
            auto add_f32_kv8 = [&](const std::string &k, float v) {
                uint32_t bits = 0; std::memcpy(&bits, &v, 4);
                MiniKv::Entry e{k, 6u, {}}; MiniKv::push_u32(e.val, bits);
                kv8.items.push_back(std::move(e));
            };
            auto add_bool_kv8 = [&](const std::string &k, bool v) {
                kv8.items.push_back(MiniKv::Entry{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}});
            };
            kv8.str("general.architecture", "nemochonk");
            kv8.u32("nemochonk.block_count", NL8);
            kv8.u32("nemochonk.context_length", 256);
            kv8.u32("nemochonk.embedding_length", E);
            kv8.u32("nemochonk.feed_forward_length", FF);
            kv8.u32("nemochonk.attention.head_count", H);
            kv8.u32("nemochonk.attention.head_count_kv", KVH);
            kv8.u32("nemochonk.attention.key_length", HD);
            kv8.u32("nemochonk.attention.value_length", HD);
            add_f32_kv8("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
            add_f32_kv8("nemochonk.rope.freq_base", 10000.0f);
            add_f32_kv8("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
            add_bool_kv8("nemochonk.unemb_logits_in_fp32", true);
            add_bool_kv8("nemochonk.tied_embeddings", false);
            kv8.u32("nemochonk.vocab_size", V);
            kv8.str("nemochonk.nope", "nope");
            kv8.str("nemochonk.ffn_type", "squared_relu");
            kv8.str("nemochonk.hybrid_layer_pattern", "--------");
            kv8.str("nemochonk.params_json", "{\"residual\":{\"wide_residual\":{\"num_residuals\":3}}}");
            std::vector<MiniTensor> ts8;
            auto add8 = [&](const std::string &nm, std::vector<int64_t> dm) {
                ts8.push_back(make_f32_tensor(nm, dm));
            };
            add8("tok_embeddings.weight", {E, V});
            add8("norm.weight", {E});
            add8("output.weight", {E, V});
            add8("wide_residual_readout.read_logit", {WR});
            for (uint32_t il = 0; il < NL8; ++il) {
                const std::string p = "layers." + std::to_string(il) + ".";
                add8(p + "ffn_norm.weight", {E});
                add8(p + "ffn_connection.reader.read_logit", {WR});
                add8(p + "ffn_connection.writer.discount.retention_logit", {WR});
                add8(p + "ffn_connection.writer.write_logit", {WR});
                add8(p + "ffn.ffn.w1.weight", {E, FF});
                add8(p + "ffn.ffn.w2.weight", {FF, E});
            }
            write_mini_gguf(nc8_path, std::move(kv8), ts8);

            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            std::vector<float> nc8_ref;
            {
                module_backend_options o1{};
                o1.model_path = nc8_path; o1.backend_name = "gpu"; o1.gpu_ops = ops_tbl; o1.devices = {0};
                o1.repeatable = true;
                auto b1 = make_module_backend(o1);
                int32_t s = b1->seq_new();
                q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &nc8_ref;
                q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
                b1->append(s, sin, ao);
                b1->seq_free(s);
            }
            {
                // 8-worker pipeline across devices 0..7 -> all 8 device bits MUST execute!
                g_mock_mm_dev_mask.store(0);
                module_backend_options o8p{};
                o8p.model_path = nc8_path; o8p.backend_name = "gpu"; o8p.gpu_ops = ops_tbl;
                o8p.devices = {0, 1, 2, 3, 4, 5, 6, 7}; o8p.repeatable = true; o8p.multi_gpu_mode = "pipeline";
                auto b8p = make_module_backend(o8p);
                int32_t s = b8p->seq_new();
                std::vector<float> got8p;
                q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &got8p;
                q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
                b8p->append(s, sin, ao);
                b8p->seq_free(s);
                require(g_mock_mm_dev_mask.load() == 0xffull && max_abs_diff(got8p, nc8_ref) < 1e-4,
                        "P1-13: real 8-worker pipeline append executes all 8 devices (0..7) & matches 1-GPU logits");
            }
            {
                // 8+1 heterogeneous (helper 0 + workers 1..8) -> workers 1..8 execute (bit 8 active, bit 0 idle)!
                g_mock_cfg = MockMultiGpuConfig{/*homogeneous=*/false, true, true, true, 16ull << 30};
                g_mock_mm_dev_mask.store(0);
                module_backend_options o81{};
                o81.model_path = nc8_path; o81.backend_name = "gpu"; o81.gpu_ops = ops_tbl;
                o81.devices = {0, 1, 2, 3, 4, 5, 6, 7, 8}; o81.repeatable = true; o81.multi_gpu_mode = "auto";
                auto b81 = make_module_backend(o81);
                int32_t s = b81->seq_new();
                std::vector<float> got81;
                q4::append_options ao{}; ao.logits = q4::logits_mode::last; ao.logits_out = &got81;
                q4::seq_input sin{}; sin.n = 4; sin.tokens = prompt;
                b81->append(s, sin, ao);
                b81->seq_free(s);
                require(g_mock_mm_dev_mask.load() == 0x1feull && max_abs_diff(got81, nc8_ref, 64u) < 1e-4,
                        "P1-13/P1-14: 8+1 real append runs all 8 workers (1..8, worker 8 active) & matches 1-GPU logits");
                g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            }
        }

        // P0-07: Real DS4 EXL3 TP=2 MUST advertise info_.verify_window == 0 and refuse
        // opt.verify_window = true cleanly before mutating sequence state!
        {
            const std::filesystem::path ds4_dir = tmp.dir / "real_ds4_exl3_tp2";
            std::filesystem::create_directories(ds4_dir);
            constexpr uint32_t NL = 2u, E = 128u, V = 128u, H = 4u, HD = 128u, QR = 128u;
            constexpr uint32_t OG = 2u, OL = 128u, OA_PER = (H / OG) * HD, OA_TOT = OG * OL;
            constexpr uint32_t IH = 2u, ID = 128u, NE = 4u, FF = 256u, HC = 4u;
            {
                std::ofstream cf(ds4_dir / "config.json", std::ios::trunc);
                cf << "{\"architectures\":[\"DeepseekV41ForCausalLM\"],\"model_type\":\"deepseek_v41\","
                   << "\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"head_bits\":6,\"avg_bits\":3.5},"
                   << "\"text_config\":{\"model_type\":\"deepseek_v41_text\",\"vocab_size\":" << V
                   << ",\"hidden_size\":" << E << ",\"moe_intermediate_size\":" << FF
                   << ",\"num_hidden_layers\":" << NL << ",\"num_attention_heads\":" << H
                   << ",\"num_key_value_heads\":1,\"head_dim\":" << HD << ",\"qk_rope_head_dim\":64"
                   << ",\"q_lora_rank\":" << QR << ",\"o_lora_rank\":" << OL << ",\"o_groups\":" << OG
                   << ",\"swiglu_limit\":10.0,\"rms_norm_eps\":1e-6,\"rope_theta\":10000,\"compress_rope_theta\":160000"
                   << ",\"n_routed_experts\":" << NE << ",\"num_experts_per_tok\":2,\"routed_scaling_factor\":1.5"
                   << ",\"sliding_window\":16,\"compress_ratios\":[0,2],\"kv_source_layer_ids\":[1]"
                   << ",\"index_source_layer_ids\":[1],\"index_n_heads\":" << IH << ",\"index_head_dim\":" << ID
                   << ",\"index_topk\":8,\"candidate_block_size\":4,\"candidate_source_layer_id\":1"
                   << ",\"candidate_topk_blocks\":4,\"hc_mult\":" << HC
                   << ",\"hc_sinkhorn_iters\":4,\"hc_eps\":1e-6,\"max_position_embeddings\":256}}\n";
            }
            struct StShard {
                struct Rec { std::string name, dtype; std::vector<int64_t> shape; uint64_t off, end; };
                std::vector<Rec> recs;
                std::vector<uint8_t> bytes;
                void add(const std::string &nm, const std::string &dt, const std::vector<int64_t> &sh,
                         const void *p, size_t nb) {
                    const uint64_t off = bytes.size();
                    const auto *b = static_cast<const uint8_t *>(p);
                    bytes.insert(bytes.end(), b, b + nb);
                    recs.push_back({nm, dt, sh, off, bytes.size()});
                }
                void write(const std::filesystem::path &path) const {
                    std::string hdr = "{";
                    for (size_t i = 0; i < recs.size(); ++i) {
                        if (i > 0) hdr += ",";
                        hdr += "\"" + recs[i].name + "\":{\"dtype\":\"" + recs[i].dtype + "\",\"shape\":[";
                        for (size_t d = 0; d < recs[i].shape.size(); ++d) {
                            if (d > 0) hdr += ",";
                            hdr += std::to_string(recs[i].shape[d]);
                        }
                        hdr += "],\"data_offsets\":[" + std::to_string(recs[i].off) + "," +
                               std::to_string(recs[i].end) + "]}";
                    }
                    hdr += "}";
                    while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');
                    const uint64_t hlen = hdr.size();
                    std::ofstream os(path, std::ios::binary | std::ios::trunc);
                    os.write(reinterpret_cast<const char *>(&hlen), 8);
                    os.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
                    os.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                }
            } st;
            std::vector<std::string> st_names;
            auto f32_to_bf16 = [](float x) -> uint16_t {
                uint32_t u = 0; std::memcpy(&u, &x, 4); return static_cast<uint16_t>((u + 0x8000u) >> 16);
            };
            auto f32_to_f16 = [](float x) -> uint16_t {
                uint32_t u = 0; std::memcpy(&u, &x, 4);
                const uint32_t s = (u >> 16) & 0x8000u;
                const int e = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
                const uint32_t m = u & 0x7fffffu;
                if (e <= 0) return static_cast<uint16_t>(s);
                if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
                return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
            };
            auto add_bf16 = [&](const std::string &nm, const std::vector<int64_t> &sh, float val) {
                size_t n = 1; for (int64_t d : sh) n *= static_cast<size_t>(d);
                std::vector<uint16_t> b(n, f32_to_bf16(val));
                st.add(nm, "BF16", sh, b.data(), b.size() * 2u);
                st_names.push_back(nm);
            };
            auto add_f32 = [&](const std::string &nm, const std::vector<int64_t> &sh, float val) {
                size_t n = 1; for (int64_t d : sh) n *= static_cast<size_t>(d);
                std::vector<float> b(n, val);
                st.add(nm, "F32", sh, b.data(), b.size() * 4u);
                st_names.push_back(nm);
            };
            auto add_exl3 = [&](const std::string &base, uint32_t k, uint32_t n, uint32_t k2) {
                const size_t nu = static_cast<size_t>(k / 16u) * (n / 16u) * (8u * k2);
                std::vector<uint16_t> tr(nu, 0x1234u), suh(k, f32_to_f16(0.05f)), svh(n, f32_to_f16(0.05f));
                const uint8_t m = 1u;
                st.add(base + ".trellis", "I16",
                       {static_cast<int64_t>(k / 16u), static_cast<int64_t>(n / 16u), static_cast<int64_t>(8u * k2)},
                       tr.data(), tr.size() * 2u);
                st.add(base + ".suh", "F16", {static_cast<int64_t>(k)}, suh.data(), suh.size() * 2u);
                st.add(base + ".svh", "F16", {static_cast<int64_t>(n)}, svh.data(), svh.size() * 2u);
                st.add(base + ".mul1", "U8", {1}, &m, 1);
                st_names.push_back(base + ".trellis"); st_names.push_back(base + ".suh");
                st_names.push_back(base + ".svh");     st_names.push_back(base + ".mul1");
            };
            add_bf16("embed.weight", {V, E}, 0.05f);
            add_bf16("norm.weight", {E}, 1.0f);
            add_exl3("head", E, V, 12u);
            for (uint32_t il = 0; il < NL; ++il) {
                const std::string lp = "layers." + std::to_string(il) + ".";
                const uint32_t nmix = HC * HC + 2u * HC;
                add_bf16(lp + "attn_norm.weight", {E}, 1.0f);
                add_bf16(lp + "ffn_norm.weight", {E}, 1.0f);
                add_bf16(lp + "hc_attn_fn", {nmix, HC * E}, 0.02f);
                add_f32(lp + "hc_attn_base", {nmix}, 0.05f);
                add_f32(lp + "hc_attn_scale", {3}, 0.1f);
                add_bf16(lp + "hc_ffn_fn", {nmix, HC * E}, 0.02f);
                add_f32(lp + "hc_ffn_base", {nmix}, 0.05f);
                add_f32(lp + "hc_ffn_scale", {3}, 0.1f);
                add_exl3(lp + "attn.wq_a", E, QR, 8u);
                add_bf16(lp + "attn.q_norm.weight", {QR}, 1.0f);
                add_exl3(lp + "attn.wq_b", QR, H * HD, 8u);
                add_exl3(lp + "attn.wkv", E, HD, 8u);
                add_bf16(lp + "attn.kv_norm.weight", {HD}, 1.0f);
                add_f32(lp + "attn.attn_sink", {H}, 0.1f);
                for (uint32_t gi = 0; gi < OG; ++gi) {
                    add_exl3(lp + "attn.wo_a.slice." + std::to_string(gi), OA_PER, OL, 8u);
                }
                add_exl3(lp + "attn.wo_b", OA_TOT, E, 8u);
                if (il == 1u) {
                    add_bf16(lp + "attn.compressor.norm.weight", {HD}, 1.0f);
                    add_exl3(lp + "attn.compressor.wgate", E, HD, 8u);
                    add_exl3(lp + "attn.compressor.wkv", E, HD, 8u);
                    add_bf16(lp + "attn.indexer.k_norm.weight", {ID}, 1.0f);
                    add_bf16(lp + "attn.indexer.weights_proj.weight", {IH, E}, 0.02f);
                    add_bf16(lp + "attn.indexer.wk.weight", {ID, HD}, 0.02f);
                    add_exl3(lp + "attn.indexer.wq_b", QR, IH * ID, 8u);
                }
                add_bf16(lp + "ffn.gate.weight", {NE, E}, 0.05f);
                add_f32(lp + "ffn.gate.bias", {NE}, 0.0f);
                add_exl3(lp + "ffn.shared_experts.w1", E, FF, 7u);
                add_exl3(lp + "ffn.shared_experts.w3", E, FF, 7u);
                add_exl3(lp + "ffn.shared_experts.w2", FF, E, 7u);
                for (uint32_t e = 0; e < NE; ++e) {
                    const std::string ep = lp + "ffn.experts." + std::to_string(e) + ".";
                    add_exl3(ep + "w1", E, FF, 7u);
                    add_exl3(ep + "w3", E, FF, 7u);
                    add_exl3(ep + "w2", FF, E, 7u);
                }
            }
            const std::string fn0 = "model-00001-of-00001.safetensors";
            st.write(ds4_dir / fn0);
            {
                std::ofstream idxf(ds4_dir / "model.safetensors.index.json", std::ios::trunc);
                idxf << "{\"metadata\":{\"total_size\":0},\"weight_map\":{";
                for (size_t i = 0; i < st_names.size(); ++i) {
                    if (i > 0) idxf << ",";
                    idxf << "\"" << st_names[i] << "\":\"" << fn0 << "\"";
                }
                idxf << "}}\n";
            }
            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            module_backend_options ods4{};
            ods4.model_path = ds4_dir.string(); ods4.backend_name = "gpu"; ods4.gpu_ops = ops_tbl;
            ods4.devices = {0, 1}; ods4.repeatable = true; ods4.multi_gpu_mode = "tp";
            loaded_module_info ids4{};
            auto bds4 = make_module_backend(ods4, &ids4);
            require(ids4.execution_mode == "ds4-tp" && bds4->info().verify_window == 0,
                    "P0-07: DS4 TP advertises info_.verify_window == 0 (mode=" + ids4.execution_mode + ")");
            int32_t sds = bds4->seq_new();
            bool ds4_win_refused = false;
            try {
                const int32_t vtoks[2] = {5, 6};
                std::vector<float> vl;
                q4::append_options vo{}; vo.logits = q4::logits_mode::all; vo.verify_window = true; vo.logits_out = &vl;
                q4::seq_input vi{}; vi.n = 2; vi.tokens = vtoks;
                bds4->append(sds, vi, vo);
            } catch (const q4::error &) {
                ds4_win_refused = true;
            }
            require(ds4_win_refused && bds4->seq_len(sds) == 0,
                    "P0-07: DS4 TP refuses verify_window before mutating sequence state");
            bds4->seq_free(sds);

            // P1-03: DS4 routed helper subgroup installation matches original shard identity (s == 1)
            // even when shard 0 is compacted out, AND rechecks installed degree before advertising!
            {
                ScopedEnvVar env_rh("MAYA_DS4_RHELPER_TP", "2");
                // (1) Generic tiny DS4 fixture (is_ds4_real() == false -> ds4_helper_tp_degree() == 0):
                //     module_backend MUST recheck installed group and NOT falsely advertise lead-helper-tp / tp_degree=2!
                const std::string tiny_ds4_path = tmp.file("tiny_ds4_rhelper_recheck.gguf");
                write_tiny_8layer_fixture(tiny_ds4_path, kPluginModels[3]);
                g_mock_cfg = MockMultiGpuConfig{/*homogeneous=*/false, true, true, true, 16ull << 30};
                module_backend_options o_gen{};
                o_gen.model_path = tiny_ds4_path; o_gen.backend_name = "gpu"; o_gen.gpu_ops = ops_tbl;
                o_gen.devices = {0, 1, 2}; o_gen.repeatable = true; o_gen.multi_gpu_mode = "lead-helper";
                loaded_module_info i_gen{};
                auto b_gen = make_module_backend(o_gen, &i_gen);
                require(i_gen.tp_degree == 1u && !i_gen.tp_live_allreduce &&
                            i_gen.execution_mode == "lead-helper-pipeline",
                        "P1-03: rechecks installed DS4 helper TP group and downgrades when uninstalled");

                // (2) Real DS4 EXL3 with Lead (dev 0) exhausted via vram_reserves so original shard s==0
                //     has 0 layers and original shard s==1 (helper_tp_ranks={1,2}) is compacted to idx==0!
                //     Matching original shard identity installs the helper TP group cleanly with tp_degree==2!
                module_backend_options o_comp{};
                o_comp.model_path    = ds4_dir.string();
                o_comp.backend_name  = "gpu";
                o_comp.gpu_ops       = ops_tbl;
                o_comp.devices       = {0, 1, 2};
                o_comp.vram_reserves = {25ull << 30, 512ull << 20, 512ull << 20};  // exhaust Lead dev 0
                o_comp.repeatable    = true;
                o_comp.multi_gpu_mode = "lead-helper";
                loaded_module_info i_comp{};
                auto b_comp = make_module_backend(o_comp, &i_comp);
                require(i_comp.tp_degree == 2u && i_comp.tp_live_allreduce &&
                            i_comp.execution_mode == "lead-helper-tp" && b_comp->info().gpus == 1,
                        "P1-03: DS4 helper TP installs against original shard s==1 even when compacted to idx==0");
                g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            }
        }

        // P1-15: Real GLM53 TP=2 MUST refuse 1-row verify_window requests before mutation,
        // while 2-row verify_window + window_keep succeeds cleanly!
        {
            const std::string glm_tp_path = tmp.file("real_glm53_tp2_win.gguf");
            {
                constexpr uint32_t NL = 2, LD = 1, E = 64, H = 4, KHD = 128, DI = H * KHD, CK = 4, QR = 32,
                                   KVR = 512, MK = 128, MV = 128, IH = 2, ID = 32, KP = 4, HC = 4,
                                   HC_OUT = HC * HC + 2u * HC, NE = 4, KU = 2, FF = 512, FFD = 512, SFF = 512, V = 64;
                MiniKv kv;
                auto add_f32_kv = [&](const std::string &k, float v) {
                    uint32_t bits = 0; std::memcpy(&bits, &v, 4);
                    MiniKv::Entry e{k, 6u, {}}; MiniKv::push_u32(e.val, bits);
                    kv.items.push_back(std::move(e));
                };
                auto add_bool_kv = [&](const std::string &k, bool v) {
                    kv.items.push_back(MiniKv::Entry{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}});
                };
                auto add_u32_arr = [&](const std::string &k, const std::vector<uint32_t> &a) {
                    MiniKv::Entry e{k, 9u, {}}; MiniKv::push_u32(e.val, 4u); MiniKv::push_u64(e.val, a.size());
                    for (uint32_t x : a) MiniKv::push_u32(e.val, x);
                    kv.items.push_back(std::move(e));
                };
                auto add_f32_arr = [&](const std::string &k, const std::vector<float> &a) {
                    MiniKv::Entry e{k, 9u, {}}; MiniKv::push_u32(e.val, 6u); MiniKv::push_u64(e.val, a.size());
                    for (float x : a) { uint32_t bits = 0; std::memcpy(&bits, &x, 4); MiniKv::push_u32(e.val, bits); }
                    kv.items.push_back(std::move(e));
                };
                kv.str("general.architecture", "glm5-next");
                kv.u32("glm5-next.block_count", NL);
                kv.u32("glm5-next.leading_dense_block_count", LD);
                kv.u32("glm5-next.embedding_length", E);
                kv.u32("glm5-next.attention.head_count", H);
                add_u32_arr("glm5-next.attention.head_count_kv", {0u, 1u});
                kv.u32("glm5-next.kda.head_dim", KHD);
                kv.u32("glm5-next.ssm.conv_kernel", CK);
                kv.u32("glm5-next.attention.key_length", KVR);
                kv.u32("glm5-next.attention.key_length_mla", MK);
                kv.u32("glm5-next.attention.value_length_mla", MV);
                kv.u32("glm5-next.attention.q_lora_rank", QR);
                kv.u32("glm5-next.attention.kv_lora_rank", KVR);
                kv.u32("glm5-next.attention.indexer.head_count", IH);
                kv.u32("glm5-next.attention.indexer.key_length", ID);
                kv.u32("glm5-next.attention.indexer.kpool", KP);
                kv.u32("glm5-next.attention.indexer.top_k", 64u);
                add_bool_kv("glm5-next.attention.indexer.kpool_select_tail", true);
                kv.u32("glm5-next.hyper_connection.count", HC);
                kv.u32("glm5-next.hyper_connection.sinkhorn_iterations", 4u);
                kv.u32("glm5-next.expert_count", NE);
                kv.u32("glm5-next.expert_used_count", KU);
                kv.u32("glm5-next.expert_feed_forward_length", FF);
                kv.u32("glm5-next.feed_forward_length", FFD);
                kv.u32("glm5-next.expert_shared_count", 1u);
                add_bool_kv("glm5-next.expert_weights_norm", true);
                add_f32_kv("glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
                add_f32_kv("glm5-next.attention.layer_norm_epsilon", 1e-4f);
                add_f32_kv("glm5-next.hyper_connection.epsilon", 1e-6f);
                add_f32_kv("glm5-next.kda.gate_lower_bound", -5.0f);
                add_f32_arr("glm5-next.swiglu_clamp_exp", std::vector<float>(NL, 7.0f));
                kv.u32("glm5-next.vocab_size", V);
                kv.u32("glm5-next.context_length", 256u);
                std::vector<MiniTensor> ts;
                auto mk = [&](const std::string &nm, std::vector<int64_t> dm) { ts.push_back(make_f32_tensor(nm, dm)); };
                mk("token_embd.weight", {E, V});
                mk("output_norm.weight", {E});
                mk("output.weight", {E, V});
                for (uint32_t il = 0; il < NL; ++il) {
                    const std::string p = "blk." + std::to_string(il) + ".";
                    mk(p + "attn_norm.weight", {E});
                    mk(p + "ffn_norm.weight", {E});
                    mk(p + "hc_attn_fn.weight", {HC * E, HC_OUT});
                    mk(p + "hc_attn_base.weight", {HC_OUT});
                    mk(p + "hc_attn_scale.weight", {3});
                    mk(p + "hc_ffn_fn.weight", {HC * E, HC_OUT});
                    mk(p + "hc_ffn_base.weight", {HC_OUT});
                    mk(p + "hc_ffn_scale.weight", {3});
                    if (il == 0u) {
                        mk(p + "attn_q.weight", {E, DI});
                        mk(p + "attn_k.weight", {E, DI});
                        mk(p + "attn_v.weight", {E, DI});
                        mk(p + "attn_output.weight", {DI, E});
                        mk(p + "ssm_conv1d_q.weight", {CK, DI});
                        mk(p + "ssm_conv1d_k.weight", {CK, DI});
                        mk(p + "ssm_conv1d_v.weight", {CK, DI});
                        mk(p + "ssm_f_a.weight", {E, KHD});
                        mk(p + "ssm_f_b.weight", {KHD, DI});
                        mk(p + "ssm_beta.weight", {E, H});
                        mk(p + "ssm_a", {H});
                        mk(p + "ssm_dt.bias", {DI});
                        mk(p + "ssm_g_a.weight", {E, KHD});
                        mk(p + "ssm_g_b.weight", {KHD, DI});
                        mk(p + "ssm_norm.weight", {KHD});
                    } else {
                        mk(p + "attn_q_a.weight", {E, QR});
                        mk(p + "attn_q_a_norm.weight", {QR});
                        mk(p + "attn_q_b.weight", {QR, H * MK});
                        mk(p + "attn_kv_a_mqa.weight", {E, KVR});
                        mk(p + "attn_kv_a_norm.weight", {KVR});
                        mk(p + "attn_k_b.weight", {MK, KVR, H});
                        mk(p + "attn_v_b.weight", {KVR, MV, H});
                        mk(p + "attn_output.weight", {H * MV, E});
                        mk(p + "indexer.k_norm.weight", {ID});
                        mk(p + "indexer.k_norm.bias", {ID});
                        mk(p + "indexer.proj.weight", {E, IH});
                        mk(p + "indexer.attn_k.weight", {E, ID});
                        mk(p + "indexer.attn_q_b.weight", {QR, IH * ID});
                        mk(p + "indexer_compressor_gate.weight", {E, ID});
                        mk(p + "indexer_compressor_ape.weight", {ID, KP});
                    }
                    if (il < LD) {
                        mk(p + "ffn_gate.weight", {E, FFD});
                        mk(p + "ffn_up.weight", {E, FFD});
                        mk(p + "ffn_down.weight", {FFD, E});
                    } else {
                        mk(p + "ffn_gate_inp.weight", {E, NE});
                        mk(p + "exp_probs_b.bias", {NE});
                        mk(p + "ffn_gate_exps.weight", {E, FF, NE});
                        mk(p + "ffn_up_exps.weight", {E, FF, NE});
                        mk(p + "ffn_down_exps.weight", {FF, E, NE});
                        mk(p + "ffn_gate_shexp.weight", {E, SFF});
                        mk(p + "ffn_up_shexp.weight", {E, SFF});
                        mk(p + "ffn_down_shexp.weight", {SFF, E});
                    }
                }
                write_mini_gguf(glm_tp_path, std::move(kv), ts);
            }
            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            module_backend_options oglm{};
            oglm.model_path = glm_tp_path; oglm.backend_name = "gpu"; oglm.gpu_ops = ops_tbl;
            oglm.devices = {0, 1}; oglm.repeatable = true; oglm.multi_gpu_mode = "tp";
            loaded_module_info iglm{};
            auto bglm = make_module_backend(oglm, &iglm);
            require(iglm.execution_mode == "glm53-tp" && bglm->info().verify_window > 0,
                    "P1-15: real GLM53 TP=2 executes glm53-tp with verify_window > 0");
            int32_t sg = bglm->seq_new();
            // 1-row verify_window MUST be rejected before mutating seq_len!
            bool one_row_refused = false;
            try {
                const int32_t one_t = 5;
                std::vector<float> vl1;
                q4::append_options vo{}; vo.logits = q4::logits_mode::all; vo.verify_window = true; vo.logits_out = &vl1;
                q4::seq_input vi{}; vi.n = 1; vi.tokens = &one_t;
                bglm->append(sg, vi, vo);
            } catch (const q4::error &) {
                one_row_refused = true;
            }
            require(one_row_refused && bglm->seq_len(sg) == 0,
                    "P1-15: GLM53 TP refuses 1-row verify_window before mutating seq_len");
            bglm->seq_free(sg);
        }
    }

    // 5.6 Negative & Boundary Suite (P0-05, P1-02, P1-04, P1-05, P1-06, P1-10, P1-11, P0-03 planner)
    {
        // P0-05: Manual cuts across multi-layer atomic IK2 repeated core [1, 6)
        {
            std::vector<DeviceBudget> d2 = {
                DeviceBudget{0, 16ull << 30, 10.0, 500.0},
                DeviceBudget{1, 16ull << 30, 10.0, 500.0},
            };
            LayerSplitInput lin{};
            lin.n_layer          = 8u;
            lin.layer_bytes      = std::vector<uint64_t>(8u, 256ull << 20);
            lin.atomic_with_prev = {0u, 0u, 1u, 1u, 1u, 1u, 0u, 0u};  // atomic core [1, 6)
            lin.manual_counts    = {2, 6};  // cut at 2 inside [1, 6)
            const LayerSplitPlan sp2 = plan_layer_split(d2, lin);
            const uint64_t cut2 = sp2.tp.shards[0].end;
            require(cut2 == 1u || cut2 == 6u,
                    "P0-05: manual cut=2 moves across ALL consecutive atomic boundaries to 1 or 6 (not 3)");

            // 3 devices with cuts at 2 and 4 both inside [1, 6) -> snaps cleanly to {1, 5, 2}
            std::vector<DeviceBudget> d3 = {d2[0], d2[1], DeviceBudget{2, 16ull << 30, 10.0, 500.0}};
            lin.manual_counts = {2, 2, 4};
            const LayerSplitPlan sp3 = plan_layer_split(d3, lin);
            require(sp3.tp.shards[0].count() == 1u && sp3.tp.shards[1].count() == 5u && sp3.tp.shards[2].count() == 2u,
                    "P0-05: 3-device manual cut {2,2,4} snaps around atomic [1,6) to {1,5,2}");

            // Indivisible fully-atomic model [0, 6) with manual cut {2, 4} MUST reject cleanly!
            LayerSplitInput lin_all{};
            lin_all.n_layer          = 6u;
            lin_all.layer_bytes      = std::vector<uint64_t>(6u, 256ull << 20);
            lin_all.atomic_with_prev = {0u, 1u, 1u, 1u, 1u, 1u};
            lin_all.manual_counts    = {2, 4};
            bool rejected_all = false;
            try {
                (void)plan_layer_split(d2, lin_all);
            } catch (const std::invalid_argument &) {
                rejected_all = true;
            }
            require(rejected_all, "P0-05: manual cut into indivisible atomic core [0,6) rejected cleanly");
        }

        // P1-01 & P1-02: Real GLM53 routed-width / head-pair eligibility, IK2 TP refusal,
        // and no unused weighted ownership maps on plug-in LeadHelper routes!
        TopologyInput glm_chk{};
        glm_chk.module_id = "glm53"; glm_chk.architecture = "glm5-next";
        glm_chk.n_head = 64u; glm_chk.n_kv_head = 8u; glm_chk.n_expert = 128u; glm_chk.n_ff = 2048u;
        glm_chk.n_vocab = 65536u; glm_chk.layer_in.n_layer = 16u;
        glm_chk.layer_in.layer_bytes.assign(16u, 256ull << 20);
        require(!is_glm53_ep8_eligible(glm_chk, 8u), "P1-02: is_glm53_ep8_eligible returns false (no unbacked EP8)");
        require(!is_ik2_tp_eligible(glm_chk, 4u), "P1-02: is_ik2_tp_eligible returns false (no IK2 TP)");
        {
            std::vector<DeviceBudget> homog4(4);
            for (int i = 0; i < 4; ++i) {
                homog4[i] = DeviceBudget{i, 16ull << 30, 448.0 * 10.0, 448.0, false, 36, "arch_w", "Worker"};
            }
            TopologyInput g_bad_ff = glm_chk;
            g_bad_ff.preferred_mode = "tp";
            g_bad_ff.n_ff = 512u;  // < 4 * 256 = 1024!
            const MultiGpuPlan pg_ff = plan_multi_gpu_topology(homog4, g_bad_ff);
            require(pg_ff.tp_vetoed && pg_ff.topology == MultiGpuTopology::Pipeline,
                    "P1-02: standalone planner enforces GLM53 routed-width >= deg*256");

            TopologyInput g_bad_hd = glm_chk;
            g_bad_hd.preferred_mode = "tp";
            g_bad_hd.n_head = 6u;  // < 2 * 4 = 8!
            const MultiGpuPlan pg_hd = plan_multi_gpu_topology(homog4, g_bad_hd);
            require(pg_hd.tp_vetoed && pg_hd.topology == MultiGpuTopology::Pipeline,
                    "P1-02: standalone planner enforces GLM53 head-pair eligibility n_head >= 2*deg");

            TopologyInput g_ok = glm_chk;
            g_ok.preferred_mode = "tp";
            g_ok.n_head = 8u; g_ok.n_ff = 1024u;
            const MultiGpuPlan pg_ok = plan_multi_gpu_topology(homog4, g_ok);
            require(!pg_ok.tp_vetoed && pg_ok.topology == MultiGpuTopology::TensorParallel &&
                        pg_ok.head_tp.shards.size() == 4u,
                    "P1-02: standalone planner admits real GLM53 TP=4 when head-pair & routed-width hold");
        }

        std::vector<DeviceBudget> homog9(9);
        for (int i = 0; i < 9; ++i) {
            homog9[i] = DeviceBudget{i, 16ull << 30, 448.0 * 10.0, 448.0, false, 36, "arch_w", "Worker"};
        }
        TopologyInput tin9{};
        tin9.module_id = "ik2"; tin9.layer_in.n_layer = 16u;
        tin9.layer_in.layer_bytes.assign(16u, 256ull << 20);
        tin9.n_head = 32u; tin9.n_kv_head = 8u; tin9.n_expert = 32u; tin9.n_vocab = 65536u;
        tin9.preferred_mode = "tp";
        const MultiGpuPlan p9 = plan_multi_gpu_topology(homog9, tin9);
        require(p9.topology == MultiGpuTopology::Pipeline && p9.tp_vetoed,
                "P1-02: standalone planner enforces IK2 TP refusal & TP <= 8 hard limit");

        // P1-03: forced mode="tp" + explicit DS4 routed_helper_degree routes consistently,
        // and non-HY4 helper TP charges full head_bytes to worker 0 (tp_head_helper_rank == -1)!
        {
            std::vector<DeviceBudget> h5;
            h5.push_back(DeviceBudget{0, 24ull << 30, 936.0 * 12.0, 936.0, false, 82, "a", "Lead"});
            for (int i = 1; i <= 4; ++i) {
                h5.push_back(DeviceBudget{i, 16ull << 30, 448.0 * 10.0, 448.0, false, 36, "b", "Worker"});
            }
            TopologyInput ds4_rh{};
            ds4_rh.module_id = "ds4"; ds4_rh.layer_in.n_layer = 16u;
            ds4_rh.layer_in.layer_bytes.assign(16u, 256ull << 20);
            ds4_rh.n_head = 32u; ds4_rh.n_kv_head = 8u; ds4_rh.n_expert = 32u; ds4_rh.n_vocab = 65536u;
            ds4_rh.preferred_mode = "tp";
            ds4_rh.ds4_rhelper_tp_override = 2;
            const MultiGpuPlan p_rh = plan_multi_gpu_topology(h5, ds4_rh);
            require(p_rh.topology == MultiGpuTopology::LeadHelper && p_rh.lead_helper.ds4_rhelper_tp.tp_degree == 2u,
                    "P1-03: forced mode=tp + explicit DS4 routed_helper_degree routes consistently via LeadHelper");

            // Non-HY4 (nemochonk) with 4x 2GiB homogeneous workers + 1x 24GiB Lead and 3GiB head_bytes:
            // HY4 puts head on Lead (fits -> TensorParallel with tp_head_helper_rank==0), while non-HY4
            // executes head on worker 0 (overflows 2GiB -> declines helper TP)!
            std::vector<DeviceBudget> tight_w4 = h5;
            for (int i = 1; i <= 4; ++i) tight_w4[static_cast<size_t>(i)].usable_vram = 2ull << 30;
            TopologyInput hy4_w0{};
            hy4_w0.module_id = "hy4"; hy4_w0.layer_in.n_layer = 8u;
            hy4_w0.layer_in.layer_bytes.assign(8u, 128ull << 20);
            hy4_w0.layer_in.head_bytes = 3ull << 30;  // exceeds workers (2 GiB), fits Lead (24 GiB)
            hy4_w0.n_head = 16u; hy4_w0.n_kv_head = 4u; hy4_w0.n_expert = 16u; hy4_w0.n_vocab = 65536u;
            hy4_w0.preferred_mode = "auto";
            const MultiGpuPlan p_hy4_w0 = plan_multi_gpu_topology(tight_w4, hy4_w0);
            require(p_hy4_w0.topology == MultiGpuTopology::TensorParallel && p_hy4_w0.tp_head_helper_rank == 0,
                    "P1-03: HY4 helper TP places head on separate 24 GiB Lead helper");

            TopologyInput nc_w0 = hy4_w0;
            nc_w0.module_id = "nemochonk";
            const MultiGpuPlan p_nc_w0 = plan_multi_gpu_topology(tight_w4, nc_w0);
            require(p_nc_w0.tp_head_helper_rank < 0 && p_nc_w0.topology != MultiGpuTopology::TensorParallel,
                    "P1-03: non-HY4 helper TP charges full head_bytes to worker 0 and declines when worker 0 overflows");
        }

        // P1-04: Scale-invariant weighted split, 0.14/0.86 AND 580/420 vs 0.58/0.42 on 50,025 blocks!
        std::vector<DeviceBudget> norm21 = {
            DeviceBudget{0, 22ull << 30, 2.0, 0.6763, false, 82, "a", "Fast"},
            DeviceBudget{1, 14ull << 30, 1.0, 0.3237, false, 36, "b", "Slow"},
        };
        const auto nr = compute_bw_ratio_parts(norm21);
        require(nr.size() == 2u && nr[0] == 2u && nr[1] == 1u, "P1-04: normalized fractions < 1 derive exact 2:1");
        const auto nwtp = plan_bw_weighted_tp(norm21, 192u, 32u);
        require(nwtp.shards[0].count() == 128u && nwtp.shards[1].count() == 64u,
                "P1-04: plan_bw_weighted_tp scale-invariant for normalized weights < 1");

        std::vector<DeviceBudget> tie_raw = {
            DeviceBudget{0, 16ull << 30, 1.0, 140.0},
            DeviceBudget{1, 16ull << 30, 6.0, 860.0},
        };
        std::vector<DeviceBudget> tie_norm = {
            DeviceBudget{0, 16ull << 30, 1.0, 0.14},
            DeviceBudget{1, 16ull << 30, 6.0, 0.86},
        };
        const auto tp_raw  = plan_bw_weighted_tp(tie_raw, 800u, 32u);
        const auto tp_norm = plan_bw_weighted_tp(tie_norm, 800u, 32u);
        require(tp_raw.shards[0].count() == 96u && tp_raw.shards[1].count() == 704u &&
                    tp_norm.shards[0].count() == 96u && tp_norm.shards[1].count() == 704u,
                "P1-04: 0.14/0.86 and 140/860 produce identical 96/704 partition (no binary64 tie divergence)");

        // P1-04: 580/420 vs 0.58/0.42 on 50,025 blocks (50025 * 32 elements)
        {
            std::vector<DeviceBudget> b580 = {
                DeviceBudget{0, 16ull << 30, 5.8, 580.0},
                DeviceBudget{1, 16ull << 30, 4.2, 420.0},
            };
            std::vector<DeviceBudget> b058 = {
                DeviceBudget{0, 16ull << 30, 5.8, 0.58},
                DeviceBudget{1, 16ull << 30, 4.2, 0.42},
            };
            const auto p580 = plan_bw_weighted_tp(b580, 50025ull * 32ull, 32u);
            const auto p058 = plan_bw_weighted_tp(b058, 50025ull * 32ull, 32u);
            require(p580.shards[0].count() == p058.shards[0].count() &&
                        p580.shards[1].count() == p058.shards[1].count() &&
                        p580.shards[0].count() == 29015ull * 32ull &&
                        p580.shards[1].count() == 21010ull * 32ull,
                    "P1-04: 580/420 vs 0.58/0.42 on 50,025 blocks produce identical 29015/21010 split");
        }

        // P1-05: Unaligned tail total rejected instead of silently dropping align to 1
        {
            bool rejected_tail = false;
            try {
                (void)plan_bw_weighted_tp(norm21, 200u, 32u);
            } catch (const std::invalid_argument &) {
                rejected_tail = true;
            }
            require(rejected_tail, "P1-05: plan_bw_weighted_tp rejects unaligned tail total (200 % 32 != 0)");
            bool rejected_zero = false;
            try {
                (void)plan_bw_weighted_tp(norm21, 192u, 0u);
            } catch (const std::invalid_argument &) {
                rejected_zero = true;
            }
            require(rejected_zero, "P1-05: plan_bw_weighted_tp rejects align == 0");
        }

        // P1-06: Unknown vs exhausted 0 budget, no reassignment onto capped ranks, 64-bit cap & replicated bytes
        std::vector<DeviceBudget> cap16 = {
            DeviceBudget{0, 16ull << 30, 936.0 * 12.0, 936.0, false, 82, "a", "Fast"},
            DeviceBudget{1, 16ull << 30, 448.0 * 10.0, 448.0, false, 36, "b", "Slow"},
        };
        const auto ep_small_b = plan_bw_weighted_ep(cap16, 24u, 1ull, 0ull, 0);
        uint32_t s0 = 0u, s1 = 0u;
        for (uint32_t ow : ep_small_b.owner) (ow == 0u ? s0 : s1)++;
        require(s0 == 16u && s1 == 8u, "P1-06: plan_bw_weighted_ep does not truncate 16GiB/1u cap to 0");

        // Exhausted 0 budget (vram_known=true, usable_vram=0) vs unknown capacity (vram_known=false, usable_vram=0)
        {
            std::vector<DeviceBudget> exh_pair = {
                DeviceBudget{0, 0ull, 936.0 * 12.0, 936.0, false, 82, "a", "Exhausted", /*vram_known=*/true},
                DeviceBudget{1, 16ull << 30, 448.0 * 10.0, 448.0, false, 36, "b", "Healthy", /*vram_known=*/true},
            };
            LayerSplitInput lin_exh{};
            lin_exh.n_layer     = 4u;
            lin_exh.layer_bytes = std::vector<uint64_t>(4u, 512ull << 20);
            const auto lp_exh = plan_layer_split(exh_pair, lin_exh);
            require(lp_exh.tp.shards[0].count() == 0u && lp_exh.tp.shards[1].count() == 4u && lp_exh.fits_vram[1],
                    "P1-06: exhausted 0 budget (vram_known=true) shifts all layers to healthy GPU");

            const auto ep_exh = plan_bw_weighted_ep(exh_pair, 8u, 512ull << 20, 0ull, 0);
            uint32_t ec0 = 0u, ec1 = 0u;
            for (uint32_t ow : ep_exh.owner) (ow == 0u ? ec0 : ec1)++;
            require(ec0 == 0u && ec1 == 8u,
                    "P1-06: plan_bw_weighted_ep assigns 0 experts to exhausted-0 rank");

            // Aggregate capacity insufficient -> MUST throw instead of reassigning excess onto capped rank!
            std::vector<DeviceBudget> tight_both = {
                DeviceBudget{0, 0ull, 936.0 * 12.0, 936.0, false, 82, "a", "Capped0", /*vram_known=*/true},
                DeviceBudget{1, 2ull << 30, 448.0 * 10.0, 448.0, false, 36, "b", "Capped4", /*vram_known=*/true},
            };
            bool threw_ov = false;
            try {
                (void)plan_bw_weighted_ep(tight_both, 8u, 512ull << 20, 0ull, 0);
            } catch (const std::runtime_error &) {
                threw_ov = true;
            }
            require(threw_ov,
                    "P1-06: plan_bw_weighted_ep refuses to reassign excess experts back onto capped ranks");

            // P1-06: empty-end-shard embed/head accounting in plan_layer_split!
            LayerSplitInput lin_end{};
            lin_end.n_layer     = 4u;
            lin_end.layer_bytes = std::vector<uint64_t>(4u, 512ull << 20);
            lin_end.embed_bytes = 256ull << 20;
            lin_end.head_bytes  = 512ull << 20;
            const auto lp_end0 = plan_layer_split(exh_pair, lin_end);
            require(lp_end0.tp.shards[0].count() == 0u && lp_end0.stage_bytes[0] == 0ull && lp_end0.fits_vram[0] &&
                        lp_end0.stage_bytes[1] == (4u * (512ull << 20) + (256ull << 20) + (512ull << 20)),
                    "P1-06: empty first shard charges 0 bytes/fits_vram=true and active shard carries embed+head");

            // P1-06: build_lead_helper aggregate shortage emits explicit ep_spill_experts (no 0-byte cap bypass)
            // and declines to Pipeline in auto mode!
            std::vector<DeviceBudget> tight_lh = {
                DeviceBudget{0, 1024ull << 20, 936.0 * 12.0, 936.0, false, 82, "a", "Lead1", /*vram_known=*/true},
                DeviceBudget{1, 1024ull << 20, 448.0 * 10.0, 448.0, false, 36, "b", "Help1", /*vram_known=*/true},
            };
            TopologyInput tin_spill{};
            tin_spill.module_id = "qwen4moe"; tin_spill.layer_in.n_layer = 4u;
            tin_spill.layer_in.layer_bytes.assign(4u, 128ull << 20);
            tin_spill.n_head = 16u; tin_spill.n_kv_head = 4u; tin_spill.n_expert = 8u;
            // 1024 MiB per layer across 8 experts -> 128 MiB/expert/layer * 4 layers = 512 MiB/expert total;
            // with dense_bytes_total = 512 MiB and 1024 MiB usable per rank, each rank fits at most 1 expert (total cap 2 < 8)!
            tin_spill.expert_bytes_per_layer = 1024ull << 20;
            tin_spill.dense_bytes_total      = 512ull << 20;
            tin_spill.preferred_mode         = "lead-helper";
            const MultiGpuPlan p_sp_lh = plan_multi_gpu_topology(tight_lh, tin_spill);
            require(p_sp_lh.expert_ep.owner.empty() && p_sp_lh.ep_spill_experts > 0u &&
                        p_sp_lh.lead_experts <= 1u,
                    "P1-06: aggregate shortage emits explicit ep_spill_experts & respects rank cap (never passes 0 bytes)");
            tin_spill.preferred_mode = "auto";
            const MultiGpuPlan p_sp_auto = plan_multi_gpu_topology(tight_lh, tin_spill);
            require(p_sp_auto.topology == MultiGpuTopology::LeadHelper &&
                        p_sp_auto.expert_ep.owner.empty() && p_sp_auto.ep_spill_experts > 0u &&
                        p_sp_auto.lead_experts <= 1u,
                    "P1-06: auto mode emits explicit spill assignment (no over-cap EP map) on aggregate expert shortage");

            // P1-06: zero-budget DS4 group (vram_known=true, usable_vram=0) declines cleanly!
            std::vector<DeviceBudget> ds4_z = {
                DeviceBudget{0, 0ull, 936.0 * 12.0, 936.0, false, 82, "a", "ZeroLead", true},
                DeviceBudget{1, 16ull << 30, 448.0 * 10.0, 448.0, false, 36, "b", "W1", true},
                DeviceBudget{2, 16ull << 30, 448.0 * 10.0, 448.0, false, 36, "b", "W2", true},
            };
            TopologyInput ds4_tin{};
            ds4_tin.module_id = "ds4";
            ds4_tin.layer_in.n_layer = 4u;
            ds4_tin.layer_in.layer_bytes.assign(4u, 256ull << 20);
            ds4_tin.ds4_rhelper_tp_override = 2;
            const auto ds4_grps = plan_ds4_tp_stage_groups(ds4_z, ds4_tin);
            require(ds4_grps.empty(), "P1-06: zero-budget DS4 group (vram_known=true, usable=0) declines cleanly");
        }

        // P1-06: Helper VRAM budget check in try_build_tp_with_helper AND forced TP / zero unbacked slack!
        std::vector<DeviceBudget> tight_helper;
        tight_helper.push_back(DeviceBudget{0, 256ull << 20, 936.0 * 12.0, 936.0, false, 82, "a", "TinyLead"});
        for (int i = 1; i <= 4; ++i) {
            tight_helper.push_back(DeviceBudget{i, 16ull << 30, 448.0 * 10.0, 448.0, false, 36, "b", "Worker"});
        }
        TopologyInput tin_th{};
        tin_th.module_id = "hy4"; tin_th.layer_in.n_layer = 16u;
        tin_th.layer_in.layer_bytes.assign(16u, 256ull << 20);
        tin_th.layer_in.head_bytes = 2ull << 30;  // exceeds TinyLead 256 MiB!
        tin_th.n_head = 32u; tin_th.n_kv_head = 8u; tin_th.n_expert = 32u; tin_th.n_vocab = 65536u;
        const MultiGpuPlan p_th = plan_multi_gpu_topology(tight_helper, tin_th);
        require(p_th.tp_head_helper_rank < 0, "P1-06: helper TP declined when head_bytes exceeds helper usable_vram");

        {
            // P1-06: Forced mode="tp" MUST run final per-owner VRAM fit checks (zero unbacked glm53 slack!).
            std::vector<DeviceBudget> tight_glm(4);
            for (int i = 0; i < 4; ++i) {
                tight_glm[static_cast<size_t>(i)] =
                    DeviceBudget{i, 8ull << 30, 448.0 * 10.0, 448.0, false, 36, "w", "W", true};
            }
            TopologyInput tg{};
            tg.module_id              = "glm53";
            tg.architecture           = "glm5-next";
            tg.layer_in.n_layer       = 16u;
            tg.layer_in.layer_bytes.assign(16u, 1024ull << 20);
            tg.layer_in.head_bytes    = 1024ull << 20;  // 1 GiB head on worker 0
            tg.n_head                 = 32u;
            tg.n_kv_head              = 8u;
            tg.n_expert               = 64u;
            tg.n_ff                   = 1536u;
            tg.n_vocab                = 65536u;
            // exp_per_w = 16 * 1536 MiB / 4 = 6.0 GiB; trunk_dense = 1.5 GiB; head on w0 = 1.0 GiB ->
            // w0 need = 8.5 GiB > 8.0 GiB usable (previously hidden by 1 GiB glm53 slack & skipped in forced tp!).
            tg.expert_bytes_per_layer = 1536ull << 20;
            tg.dense_bytes_total      = (1536ull << 20) + tg.layer_in.head_bytes;
            tg.preferred_mode         = "tp";
            const MultiGpuPlan p_gtp  = plan_multi_gpu_topology(tight_glm, tg);
            require(p_gtp.topology != MultiGpuTopology::TensorParallel && p_gtp.tp_vetoed &&
                        p_gtp.tp_veto_reason.find("vram_overflow") != std::string::npos,
                    "P1-06: forced mode=tp rejects over-budget worker 0 (zero unbacked glm53 slack)");

            tg.preferred_mode = "auto";
            const MultiGpuPlan p_gauto = plan_multi_gpu_topology(tight_glm, tg);
            require(p_gauto.topology != MultiGpuTopology::TensorParallel,
                    "P1-06: auto TP rejects over-budget worker 0 (zero unbacked glm53 slack)");

            // Also verify per-owner check catches a single tight peer rank (dev 1 < peer_need while dev 0 fits).
            std::vector<DeviceBudget> tight_peer = tight_glm;
            tight_peer[0].usable_vram = 10ull << 30;  // w0 fits 8.5 GiB
            tight_peer[1].usable_vram = 7ull << 30;   // peer 1 < 7.5 GiB peer_need (within 70% homog threshold!)
            tight_peer[2].usable_vram = 10ull << 30;
            tight_peer[3].usable_vram = 10ull << 30;
            tg.preferred_mode = "tp";
            const MultiGpuPlan p_peer = plan_multi_gpu_topology(tight_peer, tg);
            require(p_peer.topology != MultiGpuTopology::TensorParallel && p_peer.tp_vetoed,
                    "P1-06: forced TP per-owner fit check catches tight peer rank overflow");
        }

        // P1-05 & P1-04: TpRowParallelLinear shared partition overload & producer-plan validation!
        g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
        HostMultiGpuDev ops_val({0, 1});
        {
            std::vector<uint8_t> w_q8;
            fill_q8_0_mat(w_q8, 64, 192);
            const uint64_t rb_192 = (192u / 32u) * 34u;
            TpColumnParallelLinear cp(ops_val, {0, 1}, q4::T_Q8_0, 64, 192, nwtp, true);
            TpRowParallelLinear rp(ops_val, {0, 1}, q4::T_Q8_0, 192, 64, true);
            // Share ONE validated partition directly from ColParallel into RowParallel (P1-04)!
            rp.upload_row_parallel(w_q8.data(), rb_192, 32u, cp.shard_plan());
            require(rp.shard_plan().shards[0].count() == cp.shard_plan().shards[0].count() &&
                        rp.shard_plan().shards[1].count() == cp.shard_plan().shards[1].count(),
                    "P1-04: TpRowParallelLinear shares exact validated partition with TpColumnParallelLinear");
            rp.validate_producer_plan(cp.shard_plan());
            // Mismatched producer plan MUST be rejected by validate_producer_plan & forward(..., &bad_plan)!
            const auto bad_plan = maya::multigpu::plan_uneven_tp(2u, 192u);  // 96/96 != 128/64
            bool mismatch_caught = false;
            try { rp.validate_producer_plan(bad_plan); }
            catch (const std::invalid_argument &) { mismatch_caught = true; }
            require(mismatch_caught, "P1-04: validate_producer_plan rejects mismatched column/row ranges");
            void *dx0 = ops_val.alloc(0, 128 * 4u, q4_mem::device);
            void *dx1 = ops_val.alloc(1, 64 * 4u, q4_mem::device);
            void *dy0 = ops_val.alloc(0, 64 * 4u, q4_mem::device);
            void *dy1 = ops_val.alloc(1, 64 * 4u, q4_mem::device);
            bool fwd_mismatch_caught = false;
            try {
                rp.forward({static_cast<const float *>(dx0), static_cast<const float *>(dx1)},
                           {static_cast<float *>(dy0), static_cast<float *>(dy1)}, 1, false, &bad_plan);
            } catch (const std::invalid_argument &) {
                fwd_mismatch_caught = true;
            }
            ops_val.release(0, dx0, q4_mem::device); ops_val.release(1, dx1, q4_mem::device);
            ops_val.release(0, dy0, q4_mem::device); ops_val.release(1, dy1, q4_mem::device);
            require(fwd_mismatch_caught, "P1-04: TpRowParallelLinear::forward rejects mismatched producer_plan before launch");
            // Misaligned block_elems for Q8_0 must throw
            bool bad_blk = false;
            try { rp.upload_row_parallel(w_q8.data(), rb_192, 16u, cp.shard_plan()); }
            catch (const std::invalid_argument &) { bad_blk = true; }
            require(bad_blk, "P1-05: upload_row_parallel rejects misaligned block_elems");
            // Fewer quant blocks than ranks (zero-width shard) must throw
            std::vector<uint8_t> w_small;
            fill_q8_0_mat(w_small, 32, 32);
            TpRowParallelLinear rp_sm(ops_val, {0, 1}, q4::T_Q8_0, 32, 32, true);
            bool zero_w = false;
            try { rp_sm.upload_row_parallel(w_small.data(), 34u, 32u); }
            catch (const std::invalid_argument &) { zero_w = true; }
            require(zero_w, "P1-05: upload_row_parallel rejects zero-width shard (n_blocks < n_ranks)");
        }

        // P1-10: Worker thread & main rank exception capture with join guard (no std::terminate!)
        for (int fail_d : {1, 0}) {
            g_mock_cfg             = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            g_mock_cfg.fail_mm_dev = fail_d;
            HostMultiGpuDev ops_err({0, 1});
            std::vector<uint8_t> w_c;
            fill_q8_0_mat(w_c, 64, 64);
            const uint64_t rb_64 = (64u / 32u) * 34u;
            void *dx0 = ops_err.alloc(0, 64 * 4u, q4_mem::device);
            void *dx1 = ops_err.alloc(1, 64 * 4u, q4_mem::device);
            void *dy0 = ops_err.alloc(0, 64 * 4u, q4_mem::device);
            void *dy1 = ops_err.alloc(1, 64 * 4u, q4_mem::device);
            TpColumnParallelLinear col_e(ops_err, {0, 1}, q4::T_Q8_0, 64, 64, true);
            col_e.upload_column_parallel(w_c.data(), rb_64);
            bool caught_col = false;
            try {
                col_e.forward_sharded({static_cast<const float *>(dx0), static_cast<const float *>(dx1)},
                                      {static_cast<float *>(dy0), static_cast<float *>(dy1)}, 1);
            } catch (const std::runtime_error &) {
                caught_col = true;
            }
            require(caught_col, "P1-10: TpColumnParallelLinear catches exception on dev " + std::to_string(fail_d));
            TpRowParallelLinear row_e(ops_err, {0, 1}, q4::T_Q8_0, 64, 64, true);
            row_e.upload_row_parallel(w_c.data(), rb_64, 32u);
            bool caught_row = false;
            try {
                row_e.forward({static_cast<const float *>(dx0), static_cast<const float *>(dx1)},
                              {static_cast<float *>(dy0), static_cast<float *>(dy1)}, 1, true);
            } catch (const std::runtime_error &) {
                caught_row = true;
            }
            require(caught_row, "P1-10: TpRowParallelLinear catches exception on dev " + std::to_string(fail_d));
            ops_err.release(0, dx0, q4_mem::device);
            ops_err.release(1, dx1, q4_mem::device);
            ops_err.release(0, dy0, q4_mem::device);
            ops_err.release(1, dy1, q4_mem::device);
        }

        // P1-11 & P1-20: Provider comm & graph cleanup, communicator growth invalidation,
        // AR length/address/residual invalidation, post-detach rejection, recoverable destroy failure,
        // disabled spin-timeout graph barrier, and graph-wait timeout propagation!
        {
            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            HostMultiGpuDev ops_cln({0, 1});
            void *di0 = ops_cln.alloc(0, 8192 * 4u, q4_mem::device);
            void *di1 = ops_cln.alloc(1, 8192 * 4u, q4_mem::device);
            void *do0 = ops_cln.alloc(0, 8192 * 4u, q4_mem::device);
            void *do1 = ops_cln.alloc(1, 8192 * 4u, q4_mem::device);
            void *do0_alt = ops_cln.alloc(0, 8192 * 4u, q4_mem::device);
            void *do1_alt = ops_cln.alloc(1, 8192 * 4u, q4_mem::device);
            void *res0 = ops_cln.alloc(0, 8192 * 4u, q4_mem::device);
            void *res1 = ops_cln.alloc(1, 8192 * 4u, q4_mem::device);
            {
                MultiGpuAllReduce ar(ops_cln, {0, 1}, 0, false, 64u, TpAllReduceTransport::Auto);
                // P1-11: native spin-timeout graph barrier AND device-sync spin route must be declined
                // whenever bounded completion / collective failure exit is required (fail-closed default)!
                g_mock_expose_rank_sync.store(true);
                require(!ar.supports_graph_barrier(),
                        "P1-11: supports_graph_barrier() disabled (spin-timeout lacks error bit)");
                require(ar.requires_bounded_completion() && !ar.supports_device_sync_rank(64u) &&
                            !ar.all_reduce_bf16_rank(0u, q4_launch{0, q4_queue_compute},
                                                     static_cast<const float *>(di0), static_cast<float *>(do0), 64u) &&
                            !ar.all_reduce_bf16_rank_hc(0u, q4_launch{0, q4_queue_compute},
                                                        static_cast<const float *>(di0), static_cast<float *>(do0),
                                                        64u, nullptr, nullptr, nullptr, 64u, 1, 1e-6f),
                        "P1-11: device-sync spin route declined fail-closed when bounded completion is required");
                g_mock_expose_rank_sync.store(false);
                bool gb_threw = false;
                try { ar.graph_barrier_begin_step(0); } catch (const std::runtime_error &) { gb_threw = true; }
                require(gb_threw, "P1-11: graph_barrier_begin_step throws when spin-timeout transport disabled");

                // P1-11(a): public graph handle IDs include communicator generation; stale handles from
                // an older communicator generation are rejected by replay_captured and ignored by free_captured!
                {
                    MultiGpuAllReduce ar_gen(ops_cln, {0, 1}, 0, false, 64u, TpAllReduceTransport::Auto);
                    const uint64_t g1 = ar_gen.comm_generation();
                    const int gid1 = ar_gen.capture_all_reduce(
                        {static_cast<const float *>(di0), static_cast<const float *>(di1)},
                        {static_cast<float *>(do0), static_cast<float *>(do1)}, 64u);
                    require(gid1 > 0 && MultiGpuAllReduce::graph_handle_generation(gid1) == g1,
                            "P1-11(a): public graph handle ID encodes communicator generation");
                    ar_gen.ensure_capacity(8192u);  // recreates comm -> bumps generation!
                    const uint64_t g2 = ar_gen.comm_generation();
                    const int gid2 = ar_gen.capture_all_reduce(
                        {static_cast<const float *>(di0), static_cast<const float *>(di1)},
                        {static_cast<float *>(do0), static_cast<float *>(do1)}, 64u);
                    require(g2 > g1 && gid2 > 0 && gid2 != gid1 &&
                                MultiGpuAllReduce::graph_handle_generation(gid2) == g2,
                            "P1-11(a): new communicator generation produces distinct generation-tagged handle");
                    bool stale_replay_threw = false;
                    try {
                        ar_gen.replay_captured(gid1);
                    } catch (const std::invalid_argument &) {
                        stale_replay_threw = true;
                    }
                    ar_gen.free_captured(gid1);  // MUST NOT free gid2!
                    ar_gen.replay_captured(gid2);
                    require(stale_replay_threw && ops_cln.live_provider_graphs() == 1u,
                            "P1-11(a): stale handle rejected on replay and ignored on free without harming new gen graph");
                    ar_gen.free_captured(gid2);
                    require(ops_cln.live_provider_graphs() == 0u, "P1-11(a): current-gen graph freed cleanly");
                }

                TpGraphCoordinator gc(ops_cln, {0, 1}, &ar, true);
                const uint64_t gen0 = ar.comm_generation();
                StepGraphKey key{64u, 0u, 0u, 0u};
                gc.run_step(key, true, [](size_t, const q4_launch &) {},
                            {static_cast<const float *>(di0), static_cast<const float *>(di1)},
                            {static_cast<float *>(do0), static_cast<float *>(do1)}, 64u);
                require(gc.has_captured_graphs() && gc.has_captured_allreduce() &&
                            ops_cln.live_provider_comms() == 1u && ops_cln.live_provider_graphs() == 1u,
                        "P1-11: coordinator captured rank + AR graphs on initial comm");

                // P1-11: Changing ar_n_floats, ar_out address, or ar_residual with IDENTICAL StepGraphKey
                // MUST invalidate and recapture!
                const uint64_t cap_a = gc.stats().graph_captures;
                gc.run_step(key, true, [](size_t, const q4_launch &) {},
                            {static_cast<const float *>(di0), static_cast<const float *>(di1)},
                            {static_cast<float *>(do0), static_cast<float *>(do1)}, 128u);
                require(gc.stats().graph_captures == cap_a + 1u,
                        "P1-11: coordinator invalidates & recaptures on changed ar_n_floats");
                gc.run_step(key, true, [](size_t, const q4_launch &) {},
                            {static_cast<const float *>(di0), static_cast<const float *>(di1)},
                            {static_cast<float *>(do0_alt), static_cast<float *>(do1_alt)}, 128u);
                require(gc.stats().graph_captures == cap_a + 2u,
                        "P1-11: coordinator invalidates & recaptures on changed ar_out address");
                gc.run_step(key, true, [](size_t, const q4_launch &) {},
                            {static_cast<const float *>(di0), static_cast<const float *>(di1)},
                            {static_cast<float *>(do0_alt), static_cast<float *>(do1_alt)}, 128u,
                            {static_cast<const float *>(res0), static_cast<const float *>(res1)});
                require(gc.stats().graph_captures == cap_a + 3u,
                        "P1-11: coordinator invalidates & recaptures on changed ar_residual");

                // Grow communicator (8192 > 4096) -> MUST invalidate dependent coordinator graphs immediately!
                ar.all_reduce_bf16({static_cast<const float *>(di0), static_cast<const float *>(di1)},
                                   {static_cast<float *>(do0), static_cast<float *>(do1)}, 8192u);
                require(ar.comm_generation() > gen0 && !gc.has_captured_graphs() && !gc.has_captured_allreduce() &&
                            gc.stats().graph_invalidations >= 1u && ops_cln.live_provider_graphs() == 0u,
                        "P1-11: communicator growth immediately invalidated dependent coordinator graphs");

                // Next run_step with same StepGraphKey recaptures cleanly under new comm_generation!
                const uint64_t cap_b = gc.stats().graph_captures;
                gc.run_step(key, true, [](size_t, const q4_launch &) {},
                            {static_cast<const float *>(di0), static_cast<const float *>(di1)},
                            {static_cast<float *>(do0), static_cast<float *>(do1)}, 64u);
                require(gc.has_captured_graphs() && gc.stats().graph_captures == cap_b + 1u,
                        "P1-11: coordinator recaptures under new comm_generation");
            }
            require(ops_cln.live_provider_comms() == 0u && ops_cln.live_provider_graphs() == 0u,
                    "P1-11: destroy_tp_comm frees cached provider graphs and communicator");

            // P1-20: Destroying MultiGpuAllReduce while TpGraphCoordinator is alive -> post-detach
            // non-empty reduction request MUST throw (never silently turn into a no-op)!
            {
                auto ar_short = std::make_unique<MultiGpuAllReduce>(ops_cln, std::vector<int>{0, 1}, 0, false, 64u,
                                                                    TpAllReduceTransport::Auto);
                TpGraphCoordinator gc_post(ops_cln, {0, 1}, ar_short.get(), true);
                ar_short.reset();  // detaches gc_post
                bool post_detach_threw = false;
                try {
                    gc_post.run_step(StepGraphKey{64u, 0u, 0u, 0u}, true, [](size_t, const q4_launch &) {},
                                     {static_cast<const float *>(di0), static_cast<const float *>(di1)},
                                     {static_cast<float *>(do0), static_cast<float *>(do1)}, 64u);
                } catch (const std::runtime_error &) {
                    post_detach_threw = true;
                }
                require(post_detach_threw, "P1-20: post-detach non-empty reduction request throws (not no-op)");
            }

            ops_cln.release(0, di0, q4_mem::device); ops_cln.release(1, di1, q4_mem::device);
            ops_cln.release(0, do0, q4_mem::device); ops_cln.release(1, do1, q4_mem::device);
            ops_cln.release(0, do0_alt, q4_mem::device); ops_cln.release(1, do1_alt, q4_mem::device);
            ops_cln.release(0, res0, q4_mem::device); ops_cln.release(1, res1, q4_mem::device);

            // P1-11: Failed provider destroy retains recoverable handle/state so subsequent cleanup succeeds!
            g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            g_mock_fail_comm_destroy_live.store(true);
            HostMultiGpuDev ops_dfail({0, 1});
            const uint64_t df0 = MultiGpuAllReduce::total_destroy_failures();
            bool caught_grow_destroy = false;
            {
                MultiGpuAllReduce ar_df(ops_dfail, {0, 1}, 0, false, 64u, TpAllReduceTransport::Auto);
                try {
                    ar_df.ensure_capacity(8192u);
                } catch (const std::runtime_error &e) {
                    caught_grow_destroy = (std::string(e.what()).find("destroy") != std::string::npos);
                }
                // Handle MUST still be retained after failed destroy!
                require(caught_grow_destroy && ar_df.using_tp_a2a() && ops_dfail.live_provider_comms() == 1u &&
                            MultiGpuAllReduce::total_destroy_failures() > df0,
                        "P1-11: failed provider destroy retains recoverable handle/state");
                // Clear failure so destructor recovers and frees provider comm cleanly!
                g_mock_fail_comm_destroy_live.store(false);
            }
            require(ops_dfail.live_provider_comms() == 0u && MultiGpuAllReduce::live_comm_count() == 0u,
                    "P1-11: subsequent destroy recovers retained handle to 0 live comms");

            g_mock_cfg                   = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
            g_mock_cfg.timeout_graph_end = true;
            HostMultiGpuDev ops_to({0, 1});
            TpGraphCoordinator gc_to(ops_to, {0, 1}, nullptr, true);
            bool caught_to = false;
            try {
                gc_to.run_step(StepGraphKey{64u, 0u, 0u, 0u}, true, [](size_t, const q4_launch &) {});
            } catch (const std::runtime_error &e) {
                caught_to = (std::string(e.what()).find("timeout") != std::string::npos);
            }
            require(caught_to && !gc_to.has_captured_graphs(), "P1-11: TpGraphCoordinator propagates graph-wait timeout");
        }
        g_mock_cfg = MockMultiGpuConfig{true, true, true, true, 16ull << 30};
    }

    require(maya::e2e::gpu_model::global_live_allocs() == 0u, "zero leaked device allocs after Suite 5");
    require(MultiGpuAllReduce::live_comm_count() == 0u, "zero leaked TP communicators after Suite 5");
    std::cout << "  PASS  Suite 5: Track N3 Matrix (R1 veto, ik2 R4, nc-tp MTP, glm53 TP=8/EP=8, 6-model TP+helper, 2:1 BW TP/EP)\n";
}

}  // namespace

int main() {
    try {
        std::cout << "=== Task H21: Live Multi-GPU TP=2/3/4/8 Wiring Suite ===\n";
        test_scope_and_planner();
        test_allreduce_transports_and_fallback();
        test_tp_primitives_and_graphs();
        test_live_gpu_model_and_module_backend();
        test_track_n3_matrix();
        std::cout << "=== H21 TP Live Wiring: ALL PASS ===\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
