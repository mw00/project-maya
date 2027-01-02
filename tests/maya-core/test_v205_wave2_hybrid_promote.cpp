// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// test_v205_wave2_hybrid_promote.cpp - Standalone unit tests for Blueprint Wave 2:
//   1. #2465 Pageable-RAM sub-tier: disk_slots == 0 when pin_budget < model < usable_ram,
//      module_backend shared-budget expansion, T=1 CPU SIMD parity, and 2-bank pinned DMA prefill
//   2. Lazy-decay heat + non-stalling 3-phase async hot-expert promotion (0.90 decay, 1e30 renorm,
//      oldest-16 LRU window with #1868 unused-since-last-step preference, +2.0 margin, <=2/step,
//      zero copy_syncs on hot path, allow_rebalance propagation through CpuRamExpertLane)
//   3. Heterogeneous multi-GPU TP (tp_same_kind 0.5% tolerance, partition_tp_device_groups,
//      kDmaF16Zc transport tier, and MultiGpuAllReduce::all_reduce_f16_zc parity)
//   4. GLM-5.3 zero-symbol-coupling 128B 0xA5-sentinel kv_fmt=3 self-probe & 544 B row math
//   5. #2465 A40 --parallel 4 DS4 GGUF VRAM scratch sizing (fused gu + host-pinned stager exclusion)
//   6. #2522 DS4 PLE partition row offset (local vs global head_offsets)

#include "gpu/q4a_glm53.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_os.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_model.h"
#include "src/exec/multi_gpu_tp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char *expr, const char *msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s -- %s\n", line, expr, msg);
        ++g_failures;
    }
}

#define CHECK(cond, msg) check_impl((cond), #cond, (msg), __LINE__)

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

inline float host_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

struct ScopedEnvVar {
    std::string name;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnvVar(const char *k, const char *v) : name(k) {
#if defined(_WIN32)
        char  *old_buf = nullptr;
        size_t old_len = 0;
        if (_dupenv_s(&old_buf, &old_len, k) == 0 && old_buf != nullptr) {
            had_prev = true;
            prev_val = old_buf;
            std::free(old_buf);
        }
#else
        const char *old = std::getenv(k);
        if (old != nullptr) {
            had_prev = true;
            prev_val = old;
        }
#endif
        set(v);
    }

    ~ScopedEnvVar() {
        if (had_prev) {
            set(prev_val.c_str());
        } else {
            unset();
        }
    }

    void set(const char *v) {
#if defined(_WIN32)
        _putenv_s(name.c_str(), v ? v : "");
#else
        if (v) {
            setenv(name.c_str(), v, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }

    void unset() {
#if defined(_WIN32)
        _putenv_s(name.c_str(), "");
#else
        unsetenv(name.c_str());
#endif
    }
};

enum class Glm53ProbeBehavior : uint8_t {
    Wave1Q8          = 0,  // writes 34 bytes for KVR=32, preserves 48..127 == 0xA5
    Wave1Q8Aligned48 = 1,  // Wave 1 q4glm_lat_q8_row_bytes: writes 34 B payload + 14 B zero pad = 48 B
    LegacyF32        = 2,  // pre-Wave-1 fallback: writes all 128 bytes
    F16Only          = 3,  // writes 64 bytes (overwrites 48..63)
    NoOp             = 4,  // touches nothing
};

// Host-backed multi-device mock q4_dev_ops for Wave 2 tests.
class MockWave2DevOps final : public q4_dev_ops {
public:
    std::string        backend_name       = "cuda";
    bool               integrated_gpu     = false;
    int                num_devices        = 1;
    uint64_t           total_vram         = 64ull << 20;
    uint64_t           max_host_pin_bytes = UINT64_MAX;
    uint64_t           live_dev_bytes     = 0;
    uint64_t           live_pinned_bytes  = 0;
    uint64_t           live_allocs        = 0;
    uint64_t           double_frees       = 0;
    uint64_t           event_records      = 0;
    uint64_t           event_waits        = 0;
    uint64_t           copy_queue_ops     = 0;
    uint64_t           sync_calls         = 0;
    uint64_t           copy_syncs         = 0;
    bool               event_ready_now    = true;
    Glm53ProbeBehavior glm53_probe_mode   = Glm53ProbeBehavior::Wave1Q8;

    std::unordered_map<void *, std::pair<size_t, q4_mem>> allocs;
    std::unordered_map<int, int>                          events;
    int                                                   next_ev = 1;

    int n_devices() const override { return num_devices; }

    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index      = dev;
        di.backend    = backend_name;
        di.name       = integrated_gpu ? "Mock Gorgon Halo UMA" : "Mock Discrete CUDA GPU";
        di.integrated = integrated_gpu;
        di.mem_total  = total_vram;
        di.mem_free   = (total_vram > live_dev_bytes) ? (total_vram - live_dev_bytes) : 0ull;
        di.max_alloc  = total_vram;
        return di;
    }

    void *alloc(int, size_t bytes, q4_mem kind) override {
        if (bytes == 0u) bytes = 1u;
        if (kind == q4_mem::device && live_dev_bytes + bytes > total_vram) {
            throw std::bad_alloc();
        }
        if ((kind == q4_mem::host_pinned || kind == q4_mem::host_mapped) &&
            max_host_pin_bytes != UINT64_MAX &&
            (bytes > max_host_pin_bytes || live_pinned_bytes > max_host_pin_bytes - bytes)) {
            throw std::bad_alloc();
        }
        void *p = ::operator new(bytes, std::align_val_t{256});
        std::memset(p, 0, bytes);
        allocs[p] = {bytes, kind};
        ++live_allocs;
        if (kind == q4_mem::device) {
            live_dev_bytes += bytes;
        } else if (kind == q4_mem::host_pinned || kind == q4_mem::host_mapped) {
            live_pinned_bytes += bytes;
        }
        return p;
    }

    void release(int, void *p, q4_mem kind) override {
        if (!p) return;
        auto it = allocs.find(p);
        if (it == allocs.end()) {
            ++double_frees;
            return;
        }
        const size_t sz = it->second.first;
        const q4_mem k  = it->second.second;
        if (k == q4_mem::device) {
            live_dev_bytes = (live_dev_bytes >= sz) ? (live_dev_bytes - sz) : 0ull;
        } else if (k == q4_mem::host_pinned || k == q4_mem::host_mapped) {
            live_pinned_bytes = (live_pinned_bytes >= sz) ? (live_pinned_bytes - sz) : 0ull;
        }
        (void) kind;
        allocs.erase(it);
        --live_allocs;
        ::operator delete(p, std::align_val_t{256});
    }

    void *device_ptr(void *host_mapped) const override {
        return host_mapped;
    }

    void copy(const q4_launch &l, void *dst, const void *src, size_t bytes) override {
        if (l.queue == q4_queue_copy) ++copy_queue_ops;
        if (bytes > 0u) std::memcpy(dst, src, bytes);
    }

    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0u) std::memcpy(dst, src, n);
    }

    void fill(const q4_launch &, void *dst, int byte, size_t bytes) override {
        if (bytes > 0u) std::memset(dst, byte, bytes);
    }

    void sync(const q4_launch &l) override {
        ++sync_calls;
        if (l.queue == q4_queue_copy) ++copy_syncs;
    }

    int event_record(const q4_launch &l) override {
        ++event_records;
        const int id = next_ev++;
        events[id]   = l.queue;
        return id;
    }

    void event_wait(const q4_launch &, int ev) override {
        ++event_waits;
        if (events.find(ev) == events.end()) {
            throw std::runtime_error("MockWave2DevOps::event_wait: unknown event");
        }
    }

    bool event_done(int ev) override {
        return event_ready_now && (events.find(ev) != events.end());
    }

    void event_free(int ev) override {
        events.erase(ev);
    }

    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 0; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    void glm53_ext(const q4_launch &, const q4a_glm53 &a) override {
        if (a.op != q4_glm53_dsa_cache_append || !a.state || !a.x || a.KVR <= 0 || a.T <= 0) {
            return;
        }
        auto *dst = reinterpret_cast<uint8_t *>(a.state);
        if (a.kv_fmt == 3) {
            switch (glm53_probe_mode) {
                case Glm53ProbeBehavior::Wave1Q8: {
                    const size_t nbytes = static_cast<size_t>(a.KVR) + static_cast<size_t>(a.KVR / 16);
                    std::memset(dst, 0x7Fu, nbytes);
                    break;
                }
                case Glm53ProbeBehavior::Wave1Q8Aligned48: {
                    const size_t payload = static_cast<size_t>(a.KVR) + static_cast<size_t>((a.KVR + 31) >> 5) * 2u;
                    const size_t aligned = (payload + 15u) & ~static_cast<size_t>(15u);
                    std::memset(dst, 0x7Fu, payload);
                    if (aligned > payload) std::memset(dst + payload, 0x00u, aligned - payload);
                    break;
                }
                case Glm53ProbeBehavior::LegacyF32: {
                    const size_t nbytes = static_cast<size_t>(a.KVR) * sizeof(float);
                    std::memcpy(dst, a.x, nbytes);
                    break;
                }
                case Glm53ProbeBehavior::F16Only: {
                    const size_t nbytes = static_cast<size_t>(a.KVR) * sizeof(uint16_t);
                    std::memset(dst, 0x3Cu, nbytes);
                    break;
                }
                case Glm53ProbeBehavior::NoOp:
                default:
                    break;
            }
        } else {
            const size_t nbytes = static_cast<size_t>(a.KVR) * sizeof(float);
            std::memcpy(dst, a.x, nbytes);
        }
    }

    void mm(const q4_launch &, const q4a_mm &a) override {
        const uint8_t *wbase = a.w.data;
        if (!wbase && a.w.experts) wbase = a.w.experts[0];
        if (!wbase) throw std::runtime_error("MockWave2DevOps::mm: null weight pointer");
        const float *wf = reinterpret_cast<const float *>(wbase);
        for (int32_t t = 0; t < a.T; ++t) {
            const float *xr = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.ldx);
            float       *yr = a.y + static_cast<size_t>(t) * static_cast<size_t>(a.ldy);
            for (int32_t r = 0; r < a.w.n_out; ++r) {
                float acc = 0.0f;
                const float *wr = wf + static_cast<size_t>(r) * static_cast<size_t>(a.w.n_in);
                for (int32_t k = 0; k < a.w.n_in; ++k) acc += wr[k] * xr[k];
                if (a.epi == q4_epi_scale) acc *= a.alpha;
                yr[r] = acc;
            }
        }
    }

    void elem(const q4_launch &, const q4a_elem &a) override {
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *ar = a.a + static_cast<size_t>(r) * static_cast<size_t>(a.lda);
            const float *br = a.b ? (a.b + static_cast<size_t>(r) * static_cast<size_t>(a.ldb)) : nullptr;
            float       *yr = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            for (int32_t i = 0; i < a.n; ++i) {
                if (a.op == q4_elem_add) {
                    yr[i] = ar[i] + br[i];
                } else if (a.op == q4_elem_scale) {
                    yr[i] = ar[i] * a.alpha;
                } else if (a.op == q4_elem_swiglu) {
                    yr[i] = host_silu(ar[i]) * br[i];
                }
            }
        }
    }

    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void norm(const q4_launch &, const q4a_norm &) override {}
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
    void draft_pick(const q4_launch &, const q4a_head &) override {}
    void decode_rows(const q4_launch &, const q4a_mm &) override {}
    void selftest(const q4_launch &, const q4a_selftest &) override {}
};

struct SyntheticMoEModel {
    uint32_t           n_expert = 16;
    int32_t            E        = 32;
    int32_t            NFF      = 32;
    std::vector<float> gate_w;
    std::vector<float> up_w;
    std::vector<float> down_w;
    q4::gguf_tensor    t_gate{};
    q4::gguf_tensor    t_up{};
    q4::gguf_tensor    t_down{};

    SyntheticMoEModel(uint32_t ne, int32_t e_dim, int32_t ff_dim)
        : n_expert(ne), E(e_dim), NFF(ff_dim) {
        gate_w.resize(static_cast<size_t>(ne) * static_cast<size_t>(ff_dim) * static_cast<size_t>(e_dim));
        up_w.resize(gate_w.size());
        down_w.resize(static_cast<size_t>(ne) * static_cast<size_t>(e_dim) * static_cast<size_t>(ff_dim));
        auto fill_det = [](std::vector<float> &v, uint32_t seed) {
            uint32_t s = seed;
            for (size_t i = 0; i < v.size(); ++i) {
                s    = s * 1664525u + 1013904223u;
                v[i] = (static_cast<float>((s >> 16) & 0xFFu) - 128.0f) * 0.005f;
            }
        };
        fill_det(gate_w, 101u);
        fill_det(up_w, 202u);
        fill_det(down_w, 303u);

        auto init_t = [](q4::gguf_tensor &t, const char *nm, int64_t ne0, int64_t ne1, int64_t ne2,
                         std::vector<float> &buf) {
            t.name   = nm;
            t.type   = q4::T_F32;
            t.n_dims = 3;
            t.ne[0]  = ne0;
            t.ne[1]  = ne1;
            t.ne[2]  = ne2;
            t.nbytes = buf.size() * sizeof(float);
            t.data   = reinterpret_cast<const uint8_t *>(buf.data());
        };
        init_t(t_gate, "blk.0.ffn_gate_exps.weight", E, NFF, n_expert, gate_w);
        init_t(t_up, "blk.0.ffn_up_exps.weight", E, NFF, n_expert, up_w);
        init_t(t_down, "blk.0.ffn_down_exps.weight", NFF, E, n_expert, down_w);
    }

    void eval_ref_expert(uint32_t eid, const float *x_row, float wt, float *out_row) const {
        const size_t Esz   = static_cast<size_t>(E);
        const size_t NFFsz = static_cast<size_t>(NFF);
        std::vector<float> g(NFFsz, 0.0f);
        const float *wg = gate_w.data() + static_cast<size_t>(eid) * NFFsz * Esz;
        const float *wu = up_w.data() + static_cast<size_t>(eid) * NFFsz * Esz;
        const float *wd = down_w.data() + static_cast<size_t>(eid) * Esz * NFFsz;
        for (size_t r = 0; r < NFFsz; ++r) {
            float ag = 0.0f, au = 0.0f;
            for (size_t k = 0; k < Esz; ++k) {
                ag += wg[r * Esz + k] * x_row[k];
                au += wu[r * Esz + k] * x_row[k];
            }
            g[r] = host_silu(ag) * au;
        }
        for (size_t r = 0; r < Esz; ++r) {
            float ad = 0.0f;
            for (size_t k = 0; k < NFFsz; ++k) {
                ad += wd[r * NFFsz + k] * g[k];
            }
            out_row[r] += ad * wt;
        }
    }

    void run_wdesc_batch(const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs,
                         const float *x, const float *wts, const float *shared_add,
                         int32_t T, int32_t K, bool accumulate, float *out) const {
        const size_t Esz   = static_cast<size_t>(E);
        const size_t NFFsz = static_cast<size_t>(NFF);
        if (!accumulate) {
            if (shared_add) {
                std::memcpy(out, shared_add, static_cast<size_t>(T) * Esz * sizeof(float));
            } else {
                std::memset(out, 0, static_cast<size_t>(T) * Esz * sizeof(float));
            }
        }
        std::vector<float> g(NFFsz);
        for (int32_t t = 0; t < T; ++t) {
            const float *xr = x + static_cast<size_t>(t) * Esz;
            float       *yr = out + static_cast<size_t>(t) * Esz;
            for (int32_t k = 0; k < K; ++k) {
                const size_t  idx = static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k);
                const int32_t e   = d_sel_use[idx];
                if (e < 0) continue;
                const uint32_t eu = static_cast<uint32_t>(e);
                auto get_ptr = [&](size_t ti) -> const float * {
                    const auto &wd = wdescs[ti];
                    if (wd.data) return reinterpret_cast<const float *>(wd.data + eu * wd.expert_stride);
                    return reinterpret_cast<const float *>(wd.experts[eu]);
                };
                const float *wg = get_ptr(0u);
                const float *wu = get_ptr(1u);
                const float *wd = get_ptr(2u);
                if (!wg || !wu || !wd) {
                    throw std::runtime_error("run_wdesc_batch: null expert pointer for unmasked pick");
                }
                for (size_t r = 0; r < NFFsz; ++r) {
                    float ag = 0.0f, au = 0.0f;
                    for (size_t j = 0; j < Esz; ++j) {
                        ag += wg[r * Esz + j] * xr[j];
                        au += wu[r * Esz + j] * xr[j];
                    }
                    g[r] = host_silu(ag) * au;
                }
                const float wt = wts[idx];
                for (size_t r = 0; r < Esz; ++r) {
                    float ad = 0.0f;
                    for (size_t j = 0; j < NFFsz; ++j) ad += wd[r * NFFsz + j] * g[j];
                    yr[r] += ad * wt;
                }
            }
        }
    }
};

// ============================================================================
// Test 1: #2465 Pageable-RAM Sub-Tier (disk_slots == 0 when pin < model < RAM)
// ============================================================================
void test_pageable_ram_subtier_no_disk_spill() {
    using namespace maya::exec;

    // 16 experts, each 3 * 128 * 128 * 4 = 196,608 B (~3.0 MiB total).
    // Allow 4 experts in VRAM, pin budget = 1 MiB (~5 experts), usable RAM = 98 GiB (128 GiB PC).
    // All remaining 12 experts MUST land in ExpertTier::Ram (5 pinned + 7 pageable)
    // with ZERO disk spill (disk_experts == 0), and execute cleanly on both T=1 CPU SIMD
    // decode and T=4 2-bank pinned DMA prefill staging!
    SyntheticMoEModel model(16u, 128, 128);
    const uint64_t    eb = 3ull * 128ull * 128ull * sizeof(float);  // 196,608 B

    MockWave2DevOps ops;
    ops.backend_name       = "cuda";
    ops.integrated_gpu     = false;
    ops.total_vram         = 64ull << 20;
    ops.max_host_pin_bytes = UINT64_MAX;

    ExpertPool pool;
    // Simulate a 128 GiB PC (102 GiB available) matching @DarkSkar's #2465 Windows 11 rig:
    // q4::os::pin_budget_for(mi) reserves 16 GiB (total/8) -> 86 GiB OS pin cap, while
    // usable_ram_budget_bytes reserves bounded 4 GiB -> 98 GiB usable host RAM!
    // Also simulate module_backend.cpp passing SharedRamBudget(os_pin_cap, os_pin_cap).
    q4::os::memory_info fake_mi{};
    fake_mi.ram_total           = 128ull << 30;
    fake_mi.ram_available       = 102ull << 30;
    fake_mi.ram_available_known = true;
    pool.set_host_memory_query_for_test([fake_mi]() { return fake_mi; });
    const uint64_t os_pin_cap = q4::os::pin_budget_for(fake_mi, true).bytes;
    auto shared_budget        = std::make_shared<SharedRamBudget>(os_pin_cap, os_pin_cap);
    pool.set_shared_ram_budget(shared_budget);

    const uint32_t gid = pool.register_group(0u, model.n_expert, {&model.t_gate, &model.t_up, &model.t_down});
    q4_launch launch{0, q4_queue_compute, {}};

    // Cap host pinning to 1 MiB (fits 5 of the 12 RAM experts; remaining 7 overflow into pageable RAM).
    {
        ScopedEnvVar pin_cap_env("MAYA_Q4_RAM_PIN_CAP_MIB", "1");
        pool.finalize(ops, 0, launch, /*reserve_bytes=*/0ull, /*profile_path=*/"",
                      /*vram_budget_override=*/4ull * eb, /*ram_budget_override=*/0ull);
    }

    const ExpertPoolStats st = pool.stats_snapshot();
    CHECK(st.vram_experts == 4u, "expected 4 experts in VRAM");
    CHECK(st.ram_experts == 12u, "expected all 12 overflow experts in RAM tier");
    CHECK(st.disk_experts == 0u, "#2465: disk_experts MUST be 0 when weights fit in VRAM + usable RAM");
    CHECK(pool.pageable_ram_bytes_allocated() >= 7ull * eb,
          "expected >= 7 experts backed by pageable RAM sub-tier");
    CHECK(pool.usable_ram_budget_bytes() > pool.pin_budget_bytes(),
          "usable_ram_budget_bytes must exceed pin_budget_bytes on 128 GB host");
    CHECK(shared_budget->limit_bytes() == pool.usable_ram_budget_bytes(),
          "SharedRamBudget pre-created as (os_pin_cap, os_pin_cap) must expand to usable_ram_budget_bytes");

    uint32_t n_pinned = 0u, n_pageable = 0u;
    for (uint32_t e = 0u; e < model.n_expert; ++e) {
        if (pool.is_ram_resident(gid, e)) {
            if (pool.is_ram_pinned(gid, e)) {
                ++n_pinned;
            } else {
                ++n_pageable;
            }
            const uint8_t *hp = pool.ram_host_ptr(gid, 0u, e);
            CHECK(hp != nullptr, "RAM expert (pinned or pageable) must have live host pointer");
            CHECK((reinterpret_cast<uintptr_t>(hp) & 63u) == 0u, "RAM expert pointer must be >= 64B aligned");
        }
    }
    CHECK(n_pinned > 0u && n_pageable > 0u, "expected both pinned and pageable sub-tier RAM experts");
    CHECK(pool.can_dma_stage_ram(), "can_dma_stage_ram must be true for pageable-RAM overflow (2-bank host staging)");

    // (a) Verify T=1 CPU SIMD decode execution on pageable RAM experts produces exact parity.
    CpuRamExpertLane cpu_lane(2, false);
    const int32_t    T1 = 1;
    const int32_t    K  = 4;
    std::vector<float> h_x1(static_cast<size_t>(T1 * model.E));
    for (size_t i = 0; i < h_x1.size(); ++i) h_x1[i] = 0.03f * static_cast<float>(static_cast<int>(i % 13u) - 6);
    // Pick 2 VRAM experts (0, 1) and 2 pageable RAM experts (14, 15).
    std::vector<int32_t> h_sel1 = {0, 1, 14, 15};
    std::vector<float>   h_wts1 = {0.25f, 0.25f, 0.25f, 0.25f};
    CHECK(pool.is_ram_resident(gid, 14u) && !pool.is_ram_pinned(gid, 14u), "expert 14 should be pageable RAM");
    CHECK(pool.is_ram_resident(gid, 15u) && !pool.is_ram_pinned(gid, 15u), "expert 15 should be pageable RAM");

    std::vector<float> ref1(static_cast<size_t>(T1 * model.E), 0.0f);
    for (int32_t k = 0; k < K; ++k) {
        model.eval_ref_expert(static_cast<uint32_t>(h_sel1[static_cast<size_t>(k)]),
                              h_x1.data(), h_wts1[static_cast<size_t>(k)], ref1.data());
    }

    float *d_x1   = static_cast<float *>(ops.alloc(0, h_x1.size() * sizeof(float), q4_mem::device));
    float *d_out1 = static_cast<float *>(ops.alloc(0, ref1.size() * sizeof(float), q4_mem::device));
    ops.copy(launch, d_x1, h_x1.data(), h_x1.size() * sizeof(float));

    HybridMoEArgs args1{};
    args1.group           = gid;
    args1.T               = T1;
    args1.E               = model.E;
    args1.NFF             = model.NFF;
    args1.k_used          = K;
    args1.d_x             = d_x1;
    args1.h_x_pre         = h_x1.data();
    args1.h_sel           = h_sel1.data();
    args1.h_wts           = h_wts1.data();
    args1.d_out           = d_out1;
    args1.allow_rebalance = false;
    args1.gpu_vram_batch_fn = [&](int32_t *d_sel_vram) {
        std::vector<q4_wdesc> wd = {pool.wdesc_gpu_visible(gid, 0u),
                                    pool.wdesc_gpu_visible(gid, 1u),
                                    pool.wdesc_gpu_visible(gid, 2u)};
        std::vector<int32_t> masked(h_sel1.size(), -1);
        for (size_t i = 0; i < h_sel1.size(); ++i) {
            if (d_sel_vram) {
                masked[i] = d_sel_vram[i];
            } else if (pool.is_vram_resident(gid, static_cast<uint32_t>(h_sel1[i]))) {
                masked[i] = h_sel1[i];
            }
        }
        model.run_wdesc_batch(masked.data(), wd, d_x1, h_wts1.data(), nullptr, T1, K, false, d_out1);
    };
    args1.gpu_vram_inits_out = true;

    cpu_lane.execute(ops, launch, pool, args1);
    std::vector<float> got1(ref1.size(), 0.0f);
    ops.copy(launch, got1.data(), d_out1, got1.size() * sizeof(float));
    CHECK(max_abs_diff(got1, ref1) < 1e-5f, "T=1 pageable RAM CPU SIMD + VRAM hybrid parity");

    // (b) Verify T=4 prefill 2-bank pinned host staging for pageable RAM experts via run_gpu_dma_split.
    const int32_t        T4 = 4;
    std::vector<float>   h_x4(static_cast<size_t>(T4 * model.E));
    for (size_t i = 0; i < h_x4.size(); ++i) h_x4[i] = 0.02f * static_cast<float>(static_cast<int>(i % 17u) - 8);
    std::vector<int32_t> h_sel4 = {
        0, 12, 13, 14,
        1, 13, 14, 15,
        2, 10, 11, 15,
        3,  9, 12, 14,
    };
    std::vector<float> h_wts4(h_sel4.size(), 0.25f);
    std::vector<float> ref4(static_cast<size_t>(T4 * model.E), 0.0f);
    for (int32_t t = 0; t < T4; ++t) {
        for (int32_t k = 0; k < K; ++k) {
            const size_t idx = static_cast<size_t>(t * K + k);
            model.eval_ref_expert(static_cast<uint32_t>(h_sel4[idx]),
                                  h_x4.data() + static_cast<size_t>(t * model.E),
                                  h_wts4[idx],
                                  ref4.data() + static_cast<size_t>(t * model.E));
        }
    }

    float   *d_x4   = static_cast<float *>(ops.alloc(0, h_x4.size() * sizeof(float), q4_mem::device));
    int32_t *d_sel4 = static_cast<int32_t *>(ops.alloc(0, h_sel4.size() * sizeof(int32_t), q4_mem::device));
    float   *d_out4 = static_cast<float *>(ops.alloc(0, ref4.size() * sizeof(float), q4_mem::device));
    ops.copy(launch, d_x4, h_x4.data(), h_x4.size() * sizeof(float));
    ops.copy(launch, d_sel4, h_sel4.data(), h_sel4.size() * sizeof(int32_t));

    // All non-VRAM picks sent via GPU DMA split (cpu_only_mask all 0) to stress pageable -> pinned bank -> H2D.
    std::vector<uint8_t> cpu_mask4(h_sel4.size(), 0u);
    bool used_multi_bank = false;
    const bool dma_ok = pool.run_gpu_dma_split(
        ops, launch, gid, d_sel4, h_sel4.size(), static_cast<uint32_t>(T4), cpu_mask4.data(),
        [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate) {
            model.run_wdesc_batch(d_sel_use, wdescs, d_x4, h_wts4.data(), nullptr, T4, K, accumulate, d_out4);
        },
        &used_multi_bank, /*allow_rebalance=*/false, h_sel4.data());
    CHECK(dma_ok, "run_gpu_dma_split must succeed for pageable RAM experts via 2-bank pinned host staging");

    std::vector<float> got4(ref4.size(), 0.0f);
    ops.copy(launch, got4.data(), d_out4, got4.size() * sizeof(float));
    CHECK(max_abs_diff(got4, ref4) < 1e-5f, "T=4 pageable RAM 2-bank pinned DMA prefill parity");

    // Clean teardown and zero leak check.
    cpu_lane.release_device(ops, 0);
    ops.release(0, d_x1, q4_mem::device);
    ops.release(0, d_out1, q4_mem::device);
    ops.release(0, d_x4, q4_mem::device);
    ops.release(0, d_sel4, q4_mem::device);
    ops.release(0, d_out4, q4_mem::device);
    pool.release();
    CHECK(ops.live_allocs == 0u, "zero leaked device/pinned allocs after pageable sub-tier test");
    CHECK(ops.double_frees == 0u, "zero double frees after pageable sub-tier test");
}

// ============================================================================
// Test 2: Lazy-Decay Heat + Non-Stalling 3-Phase Async Hot-Expert Promotion
// ============================================================================
void test_lazy_decay_and_async_promotion() {
    using namespace maya::exec;

    // 2a. Pure policy test: 0.90 decay, 1e30 renormalization over 750 steps,
    // oldest-16 VRAM LRU window preferring unused-since-last-step (#1868),
    // hot_heat >= cold_heat + 2.0 gate, <= 2 swaps/step cap.
    {
        ExpertPoolPolicy pol;
        pol.set_hysteresis(/*cooldown_steps=*/4u, /*cool_interval=*/0u);
        const uint32_t g = pol.add_group({0u, 32u, 1024ull, 1u, 0u});
        // Put 20 experts in VRAM (0..19) and 12 in RAM (20..31).
        pol.plan(20ull * 1024ull, 12ull * 1024ull);

        // Touch experts 16..19 on every step so they are newest by LRU (outside oldest-16),
        // touch expert 0 on the immediately preceding step (still inside oldest-16, but used last step),
        // leave experts 1..15 unused since step 0.
        std::vector<int32_t> hot_ram_picks = {20, 21, 22};
        // Step 1: pick RAM {20, 21, 22} + VRAM {16, 17, 18, 19} -> RAM heat = 1.0 (below +2.0 gate).
        {
            std::vector<int32_t> sel = {16, 17, 18, 19, 20, 21, 22};
            pol.record_picks(g, sel.data(), sel.size());
            auto sw1 = pol.propose_swaps_lazy_decay(g, sel.data(), sel.size(), 2u, 2.0);
            CHECK(sw1.empty(), "heat 1.0 < +2.0 margin must not propose swaps");
        }
        // Step 2: heat = 1.0*0.9 + 1.0 = 1.9 (still < 2.0).
        {
            std::vector<int32_t> sel = {16, 17, 18, 19, 20, 21, 22};
            pol.record_picks(g, sel.data(), sel.size());
            auto sw2 = pol.propose_swaps_lazy_decay(g, sel.data(), sel.size(), 2u, 2.0);
            CHECK(sw2.empty(), "heat 1.9 < +2.0 margin must not propose swaps");
        }
        // Step 3: pick VRAM 0 + 16..19 and RAM 20, 21, 22 -> RAM heat = 2.71 >= 0 + 2.0.
        // Victim MUST be chosen from oldest-16 unused-since-last-step (NOT 0, NOT 16..19), capped at <= 2.
        {
            std::vector<int32_t> sel = {0, 16, 17, 18, 19, 20, 21, 22};
            pol.record_picks(g, sel.data(), sel.size());
            const double h20 = pol.expert_heat(g, 20u);
            CHECK(std::fabs(h20 - 2.71) < 1e-6, "lazy decay heat after 3 consecutive picks must equal 2.71");
            auto sw3 = pol.propose_swaps_lazy_decay(g, sel.data(), sel.size(), 2u, 2.0);
            CHECK(sw3.size() == 2u, "cap <= 2 swaps/layer/step when 3 hot RAM candidates qualify");
            for (const auto &sw : sw3) {
                CHECK(sw.cold_expert != 0u && sw.cold_expert < 16u,
                      "victim must come from oldest-16 LRU window excluding slots used in current/last step (#1868)");
                CHECK(sw.hot_expert >= 20u && sw.hot_expert <= 22u, "hot expert must be from RAM candidates");
            }
        }

        // Verify 750+ steps trigger 1e30 renormalization cleanly without Inf/NaN.
        const int32_t steady[2] = {20, 21};
        for (int s = 0; s < 750; ++s) {
            pol.record_picks(g, steady, 2u);
        }
        const double h_steady = pol.expert_heat(g, 20u);
        const double sc_after = pol.group_heat_scale(g);
        CHECK(std::isfinite(h_steady) && std::fabs(h_steady - 10.0) < 1e-3,
              "steady-state geometric sum 1/(1-0.9)=10.0 must stay exact across 1e30 renormalization");
        CHECK(std::isfinite(sc_after) && sc_after > 0.0 && sc_after < 1e30,
              "heat_scale must remain bounded below 1e30 after renormalization");

        // Verify prefill chunk (count > 64) warms up to 8 hot RAM experts even when cold VRAM slots
        // appeared once in the chunk, while decode (count <= 64) stays strictly capped at <= 2.
        {
            ExpertPoolPolicy pf_pol;
            pf_pol.set_hysteresis(/*cooldown_steps=*/4u, /*cool_interval=*/0u);
            const uint32_t g2 = pf_pol.add_group({0u, 32u, 1024ull, 1u, 0u});
            pf_pol.plan(16ull * 1024ull, 16ull * 1024ull);  // 0..15 VRAM, 16..31 RAM
            std::vector<int32_t> pf_sel;
            // Every VRAM expert appears once (cold heat = 1.0); 10 RAM experts (16..25) appear 10x each (heat = 10.0).
            for (int32_t e = 0; e < 16; ++e) pf_sel.push_back(e);
            for (int rep = 0; rep < 10; ++rep) {
                for (int32_t e = 16; e < 26; ++e) pf_sel.push_back(e);
            }
            pf_pol.record_picks(g2, pf_sel.data(), pf_sel.size());
            auto sw_pf = pf_pol.propose_swaps_lazy_decay(g2, pf_sel.data(), pf_sel.size(), 8u, 2.0);
            CHECK(sw_pf.size() == 8u, "prefill chunk (count > 64) must propose up to 8 top-heat swaps");
        }
    }

    // 2b. End-to-end non-stalling 3-phase async promotion through ExpertPool + CpuRamExpertLane:
    //     Verify zero ops.copy_syncs on the hot path, allow_rebalance propagation (including
    //     use_gpu_dma_split=true), exact numerical parity before/during/after promotion,
    //     and VRAM residency climbing when hot RAM experts repeat.
    {
        SyntheticMoEModel model(16u, 32, 32);
        const uint64_t    eb = 3ull * 32ull * 32ull * sizeof(float);

        MockWave2DevOps ops;
        ops.backend_name   = "cuda";
        ops.integrated_gpu = false;
        ops.total_vram     = 64ull << 20;

        ExpertPool pool;
        pool.set_hysteresis(/*cooldown_steps=*/2u, /*cool_interval=*/0u);
        const uint32_t gid = pool.register_group(0u, model.n_expert, {&model.t_gate, &model.t_up, &model.t_down});
        q4_launch launch{0, q4_queue_compute, {}};

        // 4 VRAM experts (0..3), 12 RAM experts (4..15).
        pool.finalize(ops, 0, launch, 0ull, "", 4ull * eb, 12ull * eb);
        CHECK(pool.pre_reserve_dma_stage_banks(ops, launch), "pre_reserve_dma_stage_banks must succeed");

        // Verify T=1 DMA split gate: k_ram < 4 stays on CPU, k_ram >= 4 with fast PCIe routes to GPU.
        {
            maya::policy::CpuVsPcieSplitCosts fast_pcie{};
            fast_pcie.calibrated     = true;
            fast_pcie.cpu_expert_ms  = 1.00;
            fast_pcie.pcie_expert_ms = 0.15;
            fast_pcie.gpu_expert_ms  = 0.05;
            pool.set_pcie_split_costs_for_test(fast_pcie);

            std::vector<int32_t> sel_small = {0, 1, 10, 11};  // only 2 RAM experts
            std::vector<uint8_t> mask_small;
            const bool split_small = pool.plan_cpu_vs_pcie_split(gid, sel_small.data(), sel_small.size(), 1u, mask_small);
            CHECK(!split_small, "T=1 with <4 RAM experts must not split over PCIe");

            std::vector<int32_t> sel_big = {10, 11, 12, 13};  // 4 RAM experts, pcie+gpu < cpu
            std::vector<uint8_t> mask_big;
            const bool split_big = pool.plan_cpu_vs_pcie_split(gid, sel_big.data(), sel_big.size(), 1u, mask_big);
            CHECK(split_big, "T=1 with >=4 RAM experts and pcie+gpu < cpu should split over PCIe");
        }

        CpuRamExpertLane cpu_lane(2, false);
        const int32_t    T = 1;
        const int32_t    K = 4;
        std::vector<float> h_x(static_cast<size_t>(T * model.E));
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.025f * static_cast<float>(static_cast<int>(i % 11u) - 5);

        // Hot RAM experts {10, 11, 14, 15} repeated every step; initially all 4 are in RAM.
        std::vector<int32_t> h_sel = {10, 11, 14, 15};
        std::vector<float>   h_wts = {0.25f, 0.25f, 0.25f, 0.25f};
        std::vector<float>   ref(static_cast<size_t>(model.E), 0.0f);
        for (int32_t k = 0; k < K; ++k) {
            model.eval_ref_expert(static_cast<uint32_t>(h_sel[static_cast<size_t>(k)]),
                                  h_x.data(), h_wts[static_cast<size_t>(k)], ref.data());
        }

        float   *d_x   = static_cast<float *>(ops.alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        int32_t *d_sel = static_cast<int32_t *>(ops.alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device));
        float   *d_out = static_cast<float *>(ops.alloc(0, ref.size() * sizeof(float), q4_mem::device));
        ops.copy(launch, d_x, h_x.data(), h_x.size() * sizeof(float));
        ops.copy(launch, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));

        // Capture steady-state copy_syncs after step 0 (one-time lazy DMA mask buffer init).
        uint64_t copy_syncs_after_warmup = 0u;

        // Run 8 steps via CpuRamExpertLane with use_gpu_dma_split=true AND allow_rebalance=true.
        std::vector<uint8_t> cpu_only_mask = {1u, 1u, 0u, 0u};  // half CPU, half DMA split!
        for (int step = 0; step < 8; ++step) {
            if (step == 1) {
                copy_syncs_after_warmup = ops.copy_syncs;
            }
            HybridMoEArgs args{};
            args.group           = gid;
            args.T               = T;
            args.E               = model.E;
            args.NFF             = model.NFF;
            args.k_used          = K;
            args.d_x             = d_x;
            args.h_x_pre         = h_x.data();
            args.h_sel           = h_sel.data();
            args.h_wts           = h_wts.data();
            args.d_sel           = d_sel;
            args.d_out           = d_out;
            args.allow_rebalance = true;
            args.max_swaps       = 2u;
            args.min_heat_margin = 2.0;
            args.cpu_only_mask   = cpu_only_mask.data();
            args.use_gpu_dma_split = true;
            args.gpu_staged_batch_fn = [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool acc) {
                model.run_wdesc_batch(d_sel_use, wdescs, d_x, h_wts.data(), nullptr, T, K, acc, d_out);
            };
            args.gpu_vram_batch_fn = [&](int32_t *d_sel_vram) {
                std::vector<q4_wdesc> wd = {pool.wdesc_gpu_visible(gid, 0u),
                                            pool.wdesc_gpu_visible(gid, 1u),
                                            pool.wdesc_gpu_visible(gid, 2u)};
                std::vector<int32_t> masked(h_sel.size(), -1);
                for (size_t i = 0; i < h_sel.size(); ++i) {
                    if (d_sel_vram) {
                        masked[i] = d_sel_vram[i];
                    } else if (pool.is_vram_resident(gid, static_cast<uint32_t>(h_sel[i]))) {
                        masked[i] = h_sel[i];
                    }
                }
                model.run_wdesc_batch(masked.data(), wd, d_x, h_wts.data(), nullptr, T, K, false, d_out);
            };
            args.gpu_vram_inits_out = true;

            cpu_lane.execute(ops, launch, pool, args);

            std::vector<float> got(ref.size(), 0.0f);
            ops.copy(launch, got.data(), d_out, got.size() * sizeof(float));
            CHECK(max_abs_diff(got, ref) < 1e-5f, "exact parity during live non-stalling hot-expert promotion");
        }

        CHECK(ops.copy_syncs == copy_syncs_after_warmup,
              "hot-path non-stalling async promotion MUST execute ZERO blocking copy_syncs");
        pool.drain_async_swaps(ops, launch);

        uint32_t promoted_in_vram = 0u;
        for (int32_t e : h_sel) {
            if (pool.is_vram_resident(gid, static_cast<uint32_t>(e))) ++promoted_in_vram;
        }
        CHECK(promoted_in_vram == 4u, "all 4 hot RAM experts {10,11,14,15} must be promoted into VRAM");
        CHECK(pool.stats_snapshot().promotions >= 4u, "ExpertPool stats must record >= 4 promotions");

        cpu_lane.release_device(ops, 0);
        ops.release(0, d_x, q4_mem::device);
        ops.release(0, d_sel, q4_mem::device);
        ops.release(0, d_out, q4_mem::device);
        pool.release();
        CHECK(ops.live_allocs == 0u, "zero leaks after async promotion test");
        CHECK(ops.double_frees == 0u, "zero double frees after async promotion test");
    }
}

// ============================================================================
// Test 3: Heterogeneous Multi-GPU TP (tp_same_kind 0.5%, kDmaF16Zc, all_reduce_f16_zc)
// ============================================================================
void test_heterogeneous_multi_gpu_tp() {
    using namespace maya::exec;

    // 3a. tp_same_kind 0.5% tolerance.
    const size_t gib24 = 24ull << 30;
    const size_t mib3  = 3ull << 20;
    CHECK(tp_same_kind(gib24, gib24 - mib3), "24 GiB vs 24 GiB - 3 MiB (~0.01%) must be same kind");
    CHECK(tp_same_kind(gib24, gib24 - (100ull << 20)), "24 GiB vs -100 MiB (~0.41%) must be same kind");
    CHECK(!tp_same_kind(gib24, gib24 - (200ull << 20)), "24 GiB vs -200 MiB (~0.81%) must differ");
    CHECK(!tp_same_kind(32ull << 30, 48ull << 30), "32 GiB RTX 5090 vs 48 GiB RTX 8000 must differ");

    // 3b. partition_tp_device_groups on heterogeneous rig [32G, 48G, 32G-4M, 48G-2M].
    const std::vector<int>      devs  = {0, 1, 2, 3};
    const std::vector<uint64_t> vrams = {
        32ull << 30,
        48ull << 30,
        (32ull << 30) - (4ull << 20),
        (48ull << 30) - (2ull << 20),
    };
    const auto groups = partition_tp_device_groups(devs, vrams);
    CHECK(groups.size() == 2u, "expected 2 homogeneous VRAM groups");
    if (groups.size() == 2u) {
        CHECK(groups[0].size() == 2u && groups[0][0] == 0 && groups[0][1] == 2,
              "group 0 should pair the two 32 GiB cards (0, 2)");
        CHECK(groups[1].size() == 2u && groups[1][0] == 1 && groups[1][1] == 3,
              "group 1 should pair the two 48 GiB cards (1, 3)");
    }

    // 3c. ChunkArTransport selection: kDmaF16Zc for nm <= 4, kDmaF16Stage for nm > 4, plus DS4_AR_ZC env override.
    {
        {
            ScopedEnvVar zc_env("DS4_AR_ZC", "2");
            CHECK(ds4_ar_zc_max_env() == 2, "DS4_AR_ZC=2 must override ds4_ar_zc_max_env() to 2");
        }
        ChunkArConfig cfg{};
        cfg.nm         = 4;
        cfg.dma        = true;
        cfg.has_hred   = false;
        cfg.has_sums   = true;
        cfg.has_bflags = true;
        cfg.ar_f16     = true;
        cfg.zc_max     = 4;
        CHECK(chunk_ar_transport(cfg) == ChunkArTransport::kDmaF16Zc,
              "nm=4 with dma+sums+bflags+f16 (no hred) must select kDmaF16Zc");
        CHECK(chunk_ar_scratch_raw_bytes(cfg, 1024u) == 2048u, "FP16 raw scratch bytes = 2 * n_floats");
        CHECK(chunk_ar_slot_bytes(cfg, 1024u) == 2304u, "FP16 slot bytes = align256(2048 + 128)");

        cfg.nm = 5;
        CHECK(chunk_ar_transport(cfg) == ChunkArTransport::kDmaF16Stage,
              "nm=5 (> zc_max=4) must select kDmaF16Stage");
    }

    // 3d. MultiGpuAllReduce::all_reduce_f16_zc 3-rank numerical parity + zero leaks.
    {
        MockWave2DevOps ops;
        ops.num_devices = 3;
        ops.total_vram  = 16ull << 20;

        constexpr size_t N = 256u;
        std::vector<float *> d_in(3u, nullptr);
        std::vector<float *> d_out(3u, nullptr);
        std::vector<float *> d_res(3u, nullptr);
        std::vector<float>   expected(N, 0.0f);

        for (size_t r = 0u; r < 3u; ++r) {
            d_in[r]  = static_cast<float *>(ops.alloc(static_cast<int>(r), N * sizeof(float), q4_mem::device));
            d_out[r] = static_cast<float *>(ops.alloc(static_cast<int>(r), N * sizeof(float), q4_mem::device));
            d_res[r] = static_cast<float *>(ops.alloc(static_cast<int>(r), N * sizeof(float), q4_mem::device));
            std::vector<float> h_in(N), h_res(N);
            for (size_t i = 0u; i < N; ++i) {
                h_in[i]  = static_cast<float>(r + 1u) * 0.125f * static_cast<float>(static_cast<int>(i % 9u) - 4);
                h_res[i] = 0.5f;
                expected[i] += h_in[i];
            }
            q4_launch l{static_cast<int>(r), q4_queue_compute, {}};
            ops.copy(l, d_in[r], h_in.data(), N * sizeof(float));
            ops.copy(l, d_res[r], h_res.data(), N * sizeof(float));
        }
        for (size_t i = 0u; i < N; ++i) expected[i] += 0.5f;

        {
            MultiGpuAllReduce ar(ops, {0, 1, 2}, /*root_rank=*/0, /*repeatable=*/false, /*max_floats=*/N);
            CHECK(ar.chunk_ar_transport_tier() == ChunkArTransport::kDmaF16Zc,
                  "3-rank MultiGpuAllReduce must advertise kDmaF16Zc tier");

            std::vector<const float *> c_in  = {d_in[0], d_in[1], d_in[2]};
            std::vector<const float *> c_res = {d_res[0], d_res[1], d_res[2]};
            ar.all_reduce_f16_zc(c_in, d_out, N, c_res);

            for (size_t r = 0u; r < 3u; ++r) {
                std::vector<float> got(N, 0.0f);
                ops.copy(q4_launch{static_cast<int>(r), q4_queue_compute, {}}, got.data(), d_out[r], N * sizeof(float));
                CHECK(max_abs_diff(got, expected) < 5e-3f,
                      "all_reduce_f16_zc output must match FP16-rounded sum + residual across all ranks");
            }
        }

        for (size_t r = 0u; r < 3u; ++r) {
            ops.release(static_cast<int>(r), d_in[r], q4_mem::device);
            ops.release(static_cast<int>(r), d_out[r], q4_mem::device);
            ops.release(static_cast<int>(r), d_res[r], q4_mem::device);
        }
        CHECK(ops.live_allocs == 0u, "zero leaks after MultiGpuAllReduce::all_reduce_f16_zc test");
        CHECK(ops.double_frees == 0u, "zero double frees after MultiGpuAllReduce::all_reduce_f16_zc test");
    }
}

// ============================================================================
// Test 4: GLM-5.3 0xA5 Sentinel kv_fmt=3 Self-Probe & 544 B Row Math
// ============================================================================
void test_glm53_kv_q8_sentinel_probe() {
    using namespace maya::e2e;

    CHECK(glm53_q8_row_bytes(512u) == 544ull, "GLM-5.3 Q8 row bytes for KVR=512 must be 544 B");
    CHECK(glm53_q8_row_bytes(32u) == 48ull, "GLM-5.3 Q8 row bytes for KVR=32 must be 48 B (16B aligned)");
    CHECK(glm53_kv_row_bytes(MAYA_KV_Q8, 512u) == 544ull, "glm53_kv_row_bytes(MAYA_KV_Q8, 512) == 544");
    CHECK(glm53_kv_row_bytes(MAYA_KV_F16, 512u) == 1024ull, "glm53_kv_row_bytes(MAYA_KV_F16, 512) == 1024");
    CHECK(glm53_kv_row_bytes(MAYA_KV_F32, 512u) == 2048ull, "glm53_kv_row_bytes(MAYA_KV_F32, 512) == 2048");

    MockWave2DevOps ops;
    q4_launch       launch{0, q4_queue_compute, {}};

    ops.glm53_probe_mode = Glm53ProbeBehavior::Wave1Q8;
    CHECK(probe_glm53_backend_kv_q8(ops, 0, launch),
          "Wave-1 kv_fmt=3 unpadded (34 B write, bytes 48..127 == 0xA5) MUST probe true");

    ops.glm53_probe_mode = Glm53ProbeBehavior::Wave1Q8Aligned48;
    CHECK(probe_glm53_backend_kv_q8(ops, 0, launch),
          "Wave-1 kv_fmt=3 16B-aligned (34 B payload + 14 B zero pad = 48 B, bytes 48..127 == 0xA5) MUST probe true");

    ops.glm53_probe_mode = Glm53ProbeBehavior::LegacyF32;
    CHECK(!probe_glm53_backend_kv_q8(ops, 0, launch),
          "pre-Wave-1 F32 fallback (128 B write overwriting sentinel) MUST probe false");

    ops.glm53_probe_mode = Glm53ProbeBehavior::F16Only;
    CHECK(!probe_glm53_backend_kv_q8(ops, 0, launch),
          "F16 fallback (64 B write overwriting bytes 48..63) MUST probe false");

    ops.glm53_probe_mode = Glm53ProbeBehavior::NoOp;
    CHECK(!probe_glm53_backend_kv_q8(ops, 0, launch),
          "no-op mock (zero prefix writes) MUST probe false");

    CHECK(ops.live_allocs == 0u, "probe_glm53_backend_kv_q8 must release all temporary device buffers");
    CHECK(ops.double_frees == 0u, "probe_glm53_backend_kv_q8 must have zero double frees");
}

// ============================================================================
// Test 5: #2465 A40 --parallel 4 DS4 GGUF VRAM Scratch Sizing
// ============================================================================
void test_ds4_parallel4_vram_sizing() {
    using namespace maya::e2e;

    // Realistic DS4 dimensions with --parallel 4 chunk=512, k=8, ff=2048, embd=7168,
    // 2 Engram layers, 24 cols, 4096 B raw row bytes.
    const uint32_t chunk   = 512u;
    const uint32_t k_exp   = 8u;
    const uint32_t ff      = 2048u;
    const uint32_t embd    = 7168u;
    const uint32_t n_eg    = 2u;
    const uint32_t eg_cols = 24u;
    const uint32_t eg_raw  = 4096u;

    const uint64_t split_bytes = compute_ds4_gguf_extra_scratch_bytes(
        chunk, k_exp, ff, embd, /*needs_split_gu=*/true, n_eg, eg_cols, eg_raw);
    const uint64_t fused_bytes = compute_ds4_gguf_extra_scratch_bytes(
        chunk, k_exp, ff, embd, /*needs_split_gu=*/false, n_eg, eg_cols, eg_raw);

    const uint64_t expected_saving = 2ull * chunk * k_exp * ff * sizeof(float);  // 64 MiB saved!
    CHECK(split_bytes > fused_bytes, "fused gu path must charge less VRAM scratch than split gate/up");
    CHECK((split_bytes - fused_bytes) == expected_saving,
          "dropping unused d_ds4_eg_/d_ds4_eu_ must save exactly 2 * chunk * K * FF * 4 bytes");

    // Verify host-pinned q4g_ple_stager (2 * n_eg * chunk * eg_cols * eg_raw) is NOT charged against GPU VRAM.
    const uint64_t expected_eg_dev =
        static_cast<uint64_t>(n_eg) * chunk * eg_cols * (static_cast<uint64_t>(eg_raw) + sizeof(float));
    const uint64_t expected_fused =
        static_cast<uint64_t>(chunk) * k_exp * (static_cast<uint64_t>(ff) + embd) * sizeof(float) + expected_eg_dev;
    CHECK(fused_bytes == expected_fused,
          "DS4 extra GPU scratch must include only device buffers, excluding host_pinned ple stager");
}

// ============================================================================
// Test 6: #2522 DS4 PLE Partition Row Offset (Local vs Global head_offsets)
// ============================================================================
void test_ds4_ple_partition_row_offset() {
    using namespace maya::e2e;

    // 2 PLE layers, 4 heads (cols=4).
    // Layer 0 primes sum = 1000 + 2000 + 3000 + 4000 = 10000.
    // Layer 1 primes sum = 1500 + 2500 + 3500 + 4500 = 12000.
    const std::vector<int64_t> primes = {
        1000, 2000, 3000, 4000,
        1500, 2500, 3500, 4500,
    };

    // Case A: per-layer local 0-based head_offsets -> layer 0 gets 0, layer 1 gets 10000.
    const std::vector<int64_t> local_offsets = {
        0, 1000, 3000, 6000,
        0, 1500, 4000, 7500,
    };
    CHECK(compute_ds4_ple_partition_row_offset(0u, 4u, local_offsets, primes) == 0ull,
          "PLE layer 0 partition row offset must be 0");
    CHECK(compute_ds4_ple_partition_row_offset(1u, 4u, local_offsets, primes) == 10000ull,
          "PLE layer 1 with per-layer local offsets must return cum_prev_rows = 10000");

    // Case B: already-global head_offsets (>= 10000 on layer 1) -> must return 0 (no double-counting!).
    const std::vector<int64_t> global_offsets = {
        0, 1000, 3000, 6000,
        10000, 11500, 14000, 17500,
    };
    CHECK(compute_ds4_ple_partition_row_offset(0u, 4u, global_offsets, primes) == 0ull,
          "PLE layer 0 with global offsets must return 0");
    CHECK(compute_ds4_ple_partition_row_offset(1u, 4u, global_offsets, primes) == 0ull,
          "PLE layer 1 with already-global head_offsets must return 0 to prevent double-counting");

    // Case C: empty head_offsets -> defaults to cum_prev_rows for layer 1.
    const std::vector<int64_t> empty_offsets;
    CHECK(compute_ds4_ple_partition_row_offset(1u, 4u, empty_offsets, primes) == 10000ull,
          "PLE layer 1 with empty offsets must return cum_prev_rows = 10000");
}

}  // namespace

int main() {
    test_pageable_ram_subtier_no_disk_spill();
    test_lazy_decay_and_async_promotion();
    test_heterogeneous_multi_gpu_tp();
    test_glm53_kv_q8_sentinel_probe();
    test_ds4_parallel4_vram_sizing();
    test_ds4_ple_partition_row_offset();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_v205_wave2_hybrid_promote: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_v205_wave2_hybrid_promote: ALL 6 TEST SUITES PASSED\n");
    return 0;
}
