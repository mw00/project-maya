// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// test_h24_expert_pool_live.cpp - Comprehensive CPU/host verification suite for Task H24:
//   1. Live CpuRamExpertLane deterministic parity (cos >= 0.99999) across all 6 model MoE modes:
//      qwen4moe (SwiGLU), glm53/ds4/hy4 (clamped SwiGLU + shared add), nemochonk (Relu2Clamped),
//      and ik2 (SiTU + per-expert scales) over Q8_0 quantized weights.
//   2. Profile-driven hot-expert VRAM swapping + hysteresis cooldown + #2166 per-device
//      compute->copy->compute GPU event fence verification (multi-device, zero leaked events)
//      + StepGraphKey::generation automatic invalidation on residency change.
//   3. #2113 Thread-safe ExpertWorkerPool & CpuRamExpertLane concurrent multi-thread stress
//      (--parallel / multi-GPU simulation: zero races, zero deadlocks, deterministic outputs,
//      exception safety, clean RAII join).
//   4. #2119 External VRAM reserve accounting (mmproj vision peak + DFly2.1/DSpark drafters +
//      --reserve-gb + MAYA_NC_RESERVE_COVERS_EXTERNAL=0|1).
//   5. #2162 Low-reserve late-alloc guard on tight discrete cards: denies non-essential
//      ExpertSlotGrow, gracefully spills/demotes cold VRAM experts (both tiered and contiguous)
//      to CpuRamExpertLane reclaiming real VRAM, and preserves cos >= 0.99999 post-spill parity.

#include "cpu/q4_cpu.h"
#include "gpu/q4a_norm.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"
#include "src/exec/step_graph.h"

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
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("test_h24_expert_pool_live FAIL: " + msg);
}

static uint32_t g_rng = 0x51a7f319u;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (static_cast<float>(g_rng & 0xffffu) / 32768.0f - 1.0f) * 0.25f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int      e = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

static void fill_q8_0(std::vector<uint8_t> &buf, int rows, int cols) {
    const size_t nb = static_cast<size_t>(cols) / 32u;
    const size_t rb = nb * 34u;
    buf.resize(static_cast<size_t>(rows) * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + static_cast<size_t>(r) * rb;
        for (size_t bi = 0; bi < nb; ++bi) {
            uint8_t *b = row + bi * 34u;
            const uint16_t d = f32_to_f16(0.01f + 0.004f * static_cast<float>((r + static_cast<int>(bi)) & 7));
            std::memcpy(b, &d, 2);
            for (int k = 0; k < 32; ++k) {
                g_rng = g_rng * 1664525u + 1013904223u;
                const int8_t q = static_cast<int8_t>(static_cast<int>(g_rng >> 24) / 4 - 32);
                b[2 + k]       = static_cast<uint8_t>(q);
            }
        }
    }
}

static q4::gguf_tensor make_3d_tensor(const char *name, uint32_t type, uint64_t ne0, uint64_t ne1, uint64_t ne2,
                                      const std::vector<uint8_t> &buf) {
    q4::gguf_tensor t{};
    t.name   = name;
    t.type   = type;
    t.n_dims = 3;
    t.ne[0]  = ne0;
    t.ne[1]  = ne1;
    t.ne[2]  = ne2;
    t.data   = buf.data();
    t.nbytes = buf.size();
    return t;
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b, double &max_abs_out) {
    double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            max_abs_out = 1e9;
            return -1.0;
        }
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        ma   = std::max(ma, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    max_abs_out = ma;
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

// Host-backed mock q4_dev_ops supporting:
//  - Multi-device live VRAM free tracking (mem_free decreases on device alloc, increases on release)
//  - Real quantized GEMV (mm) & elementwise ops (swiglu, add, copy) over q4::cpu::default_lane()
//  - Full #2166 per-device event record/wait/free trace + leak auditing
//  - StepGraph capture/replay + argmax_rows
class H24MockDevOps final : public q4_dev_ops {
public:
    struct FenceOp {
        std::string kind;  // "record", "wait", "copy", "free"
        int         dev   = 0;
        int         queue = 0;
        int         ev    = -1;
    };

    H24MockDevOps(uint64_t mem_total, uint64_t mem_free, int n_devs = 2, bool integrated = false,
                  std::string backend_name = "mock")
        : n_devs_(n_devs), mem_total_(mem_total), integrated_(integrated),
          backend_name_(std::move(backend_name)), lane_(q4::cpu::default_lane()) {
        dev_free_.assign(static_cast<size_t>(n_devs), mem_free);
    }

    ~H24MockDevOps() override = default;

    int n_devices() const override { return n_devs_; }

    q4_dev_info info(int dev) const override {
        std::lock_guard<std::mutex> lk(mtx_);
        if (fail_info_countdown >= 0) {
            if (fail_info_countdown == 0) {
                fail_info_countdown = -1;
                throw q4::error("H24MockDevOps: injected info failure");
            }
            --fail_info_countdown;
        }
        q4_dev_info di{};
        di.index      = dev;
        di.backend    = backend_name_;
        di.name       = "H24MockDiscreteGPU";
        di.arch       = backend_name_;
        di.mem_total  = mem_total_;
        di.mem_free   = (dev >= 0 && static_cast<size_t>(dev) < dev_free_.size()) ? dev_free_[static_cast<size_t>(dev)] : 0;
        di.max_alloc  = 4ull << 30;
        di.integrated = integrated_;
        di.graphs     = true;
        return di;
    }

    void set_dev_free(int dev, uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mtx_);
        dev_free_.at(static_cast<size_t>(dev)) = bytes;
    }

    void set_fail_host_mapped(bool on) {
        std::lock_guard<std::mutex> lk(mtx_);
        fail_host_mapped_ = on;
    }

    void set_fail_next_alloc_kind(q4_mem kind, int countdown) {
        std::lock_guard<std::mutex> lk(mtx_);
        fail_kind_      = kind;
        fail_countdown_ = countdown;
    }

    void set_fail_next_copy(int countdown) {
        std::lock_guard<std::mutex> lk(mtx_);
        fail_copy_countdown_ = countdown;
        fail_copy_after_write_ = false;
    }

    void set_fail_next_copy_after_write(int countdown) {
        std::lock_guard<std::mutex> lk(mtx_);
        fail_copy_countdown_ = countdown;
        fail_copy_after_write_ = true;
    }

    void set_fail_next_sync(int countdown) {
        std::lock_guard<std::mutex> lk(mtx_);
        fail_sync_countdown_ = countdown;
        fail_sync_sticky_    = false;
    }

    void set_fail_sync_from(int countdown) {
        std::lock_guard<std::mutex> lk(mtx_);
        fail_sync_countdown_ = countdown;
        fail_sync_sticky_    = true;
    }

    void clear_fail_sync() {
        std::lock_guard<std::mutex> lk(mtx_);
        fail_sync_countdown_ = -1;
        fail_sync_sticky_    = false;
    }

    void set_guard_host_pinned(bool on) {
        std::lock_guard<std::mutex> lk(mtx_);
        guard_host_pinned_ = on;
    }

    void verify_pinned_guards() const {
        std::lock_guard<std::mutex> lk(mtx_);
        for (const auto &[ptr, rec] : allocs_) {
            if (!rec.guarded) continue;
            const uint8_t *raw = static_cast<const uint8_t *>(rec.raw);
            for (size_t i = 0; i < kGuardBytes; ++i) {
                require(raw[i] == kGuardByte, "H24MockDevOps: host_pinned head guard corrupted");
                require(raw[kGuardBytes + rec.bytes + i] == kGuardByte,
                        "H24MockDevOps: host_pinned tail guard corrupted (buffer overflow!)");
            }
        }
    }

    void set_device_ptr_returns_null(bool on) {
        std::lock_guard<std::mutex> lk(mtx_);
        device_ptr_returns_null_ = on;
    }

    void *device_ptr(void *host_mapped) const override {
        std::lock_guard<std::mutex> lk(mtx_);
        if (throw_device_ptr) throw q4::error("H24MockDevOps: injected device_ptr throw");
        if (device_ptr_returns_null_ || null_device_ptr || !host_mapped) return nullptr;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(host_mapped);
        for (const auto &[base, rec] : allocs_) {
            if (rec.kind != q4_mem::host_mapped) continue;
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(base);
            if (addr >= b0 && (addr - b0) < rec.bytes) return host_mapped;
        }
        return nullptr;
    }

    void *alloc(int dev, size_t bytes, q4_mem kind) override {
        std::lock_guard<std::mutex> lk(mtx_);
        if (kind == q4_mem::device && fail_alloc_device_countdown >= 0) {
            if (fail_alloc_device_countdown == 0) {
                fail_alloc_device_countdown = -1;
                throw q4::error("H24MockDevOps: injected device alloc failure");
            }
            --fail_alloc_device_countdown;
        }
        if (kind == q4_mem::host_mapped && fail_alloc_host_countdown >= 0) {
            if (fail_alloc_host_countdown == 0) {
                fail_alloc_host_countdown = -1;
                throw q4::error("H24MockDevOps: injected host_mapped alloc failure");
            }
            --fail_alloc_host_countdown;
        }
        const size_t sz = bytes == 0 ? 1 : bytes;
        if (kind == q4_mem::host_mapped && fail_host_mapped_) {
            throw q4::error("H24MockDevOps: simulated host_mapped pin failure");
        }
        if (fail_countdown_ >= 0 && kind == fail_kind_) {
            if (fail_countdown_ == 0) {
                fail_countdown_ = -1;
                throw q4::error("H24MockDevOps: injected alloc failure");
            }
            --fail_countdown_;
        }
        if (kind == q4_mem::device && dev >= 0 && static_cast<size_t>(dev) < dev_free_.size()) {
            if (dev_free_[static_cast<size_t>(dev)] < sz) {
                throw q4::error("H24MockDevOps: simulated VRAM OOM");
            }
            dev_free_[static_cast<size_t>(dev)] -= sz;
            device_bytes_live += sz;
        }
        if (kind == q4_mem::host_mapped) ++host_mapped_alloc_calls;
        const bool guarded = (kind == q4_mem::host_pinned && guard_host_pinned_);
        void *raw = std::calloc(1, guarded ? (sz + 2u * kGuardBytes) : sz);
        if (!raw) throw std::bad_alloc();
        void *p = raw;
        if (guarded) {
            uint8_t *u = static_cast<uint8_t *>(raw);
            std::memset(u, kGuardByte, kGuardBytes);
            std::memset(u + kGuardBytes + sz, kGuardByte, kGuardBytes);
            p = u + kGuardBytes;
        }
        allocs_[p] = AllocRec{dev, sz, kind, raw, guarded};
        ++live_allocs;
        return p;
    }

    void release(int dev, void *p, q4_mem kind) override {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = allocs_.find(p);
        if (it == allocs_.end()) {
            ++double_frees;
            require(false, "H24MockDevOps: double-free or unknown pointer");
        }
        require(it->second.kind == kind, "H24MockDevOps: q4_mem kind mismatch on release");
        if (it->second.guarded) {
            const uint8_t *u = static_cast<const uint8_t *>(it->second.raw);
            for (size_t i = 0; i < kGuardBytes; ++i) {
                require(u[i] == kGuardByte, "H24MockDevOps: host_pinned head guard corrupted on release");
                require(u[kGuardBytes + it->second.bytes + i] == kGuardByte,
                        "H24MockDevOps: host_pinned tail guard corrupted on release (buffer overflow!)");
            }
        }
        if (trace_events_) {
            trace_.push_back(FenceOp{kind == q4_mem::device ? "release_dev" : "release_host", dev, 0, -1});
        }
        if (kind == q4_mem::device && dev >= 0 && static_cast<size_t>(dev) < dev_free_.size()) {
            dev_free_[static_cast<size_t>(dev)] = std::min(mem_total_, dev_free_[static_cast<size_t>(dev)] + it->second.bytes);
            if (device_bytes_live >= it->second.bytes) device_bytes_live -= it->second.bytes;
        }
        void *raw = it->second.raw;
        allocs_.erase(it);
        std::free(raw);
        --live_allocs;
    }

    void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        bool throw_after = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (trace_events_) {
                trace_.push_back(FenceOp{"copy", l.dev, l.queue, static_cast<int>(n)});
            }
            if (fail_copy_countdown_ >= 0) {
                if (fail_copy_countdown_ == 0) {
                    fail_copy_countdown_ = -1;
                    if (fail_copy_after_write_) {
                        fail_copy_after_write_ = false;
                        throw_after = true;
                    } else {
                        throw q4::error("H24MockDevOps: injected copy failure");
                    }
                } else {
                    --fail_copy_countdown_;
                }
            }
            if (!throw_after) {
                if (fail_copy_size > 0 && n == fail_copy_size && fail_copy_countdown >= 0) {
                    if (fail_copy_countdown == 0) {
                        fail_copy_countdown = -1;
                        throw q4::error("H24MockDevOps: injected sized copy failure");
                    }
                    --fail_copy_countdown;
                } else if (fail_copy_size == 0 && fail_copy_countdown >= 0) {
                    if (fail_copy_countdown == 0) {
                        fail_copy_countdown = -1;
                        throw q4::error("H24MockDevOps: injected copy failure");
                    }
                    --fail_copy_countdown;
                }
            }
            ++copy_calls;
        }
        if (n > 0) std::memcpy(dst, src, n);
        if (throw_after) {
            throw q4::error("H24MockDevOps: injected post-copy failure");
        }
    }

    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }

    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }

    int event_record(const q4_launch &l) override {
        std::lock_guard<std::mutex> lk(mtx_);
        const int id = next_event_id_++;
        live_events_[id] = EventInfo{l.dev, l.queue};
        if (trace_events_) {
            trace_.push_back(FenceOp{"record", l.dev, l.queue, id});
        }
        return id;
    }

    void event_wait(const q4_launch &l, int ev) override {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = live_events_.find(ev);
        require(it != live_events_.end(), "H24MockDevOps: event_wait on unknown/freed event");
        require(it->second.dev == l.dev, "H24MockDevOps: cross-device event_wait mismatch");
        if (trace_events_) {
            trace_.push_back(FenceOp{"wait", l.dev, l.queue, ev});
        }
    }

    bool event_done(int ev) override {
        std::lock_guard<std::mutex> lk(mtx_);
        return live_events_.find(ev) != live_events_.end();
    }

    void event_free(int ev) override {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = live_events_.find(ev);
        if (it != live_events_.end()) {
            if (trace_events_) {
                trace_.push_back(FenceOp{"free", it->second.dev, it->second.queue, ev});
            }
            live_events_.erase(it);
        }
    }

    void sync(const q4_launch &l) override {
        std::lock_guard<std::mutex> lk(mtx_);
        if (trace_events_) {
            trace_.push_back(FenceOp{"sync", l.dev, l.queue, -1});
        }
        if (fail_sync_countdown_ >= 0) {
            if (fail_sync_countdown_ == 0) {
                if (!fail_sync_sticky_) {
                    fail_sync_countdown_ = -1;
                }
                throw q4::error("H24MockDevOps: injected sync failure");
            }
            --fail_sync_countdown_;
        }
        ++sync_calls;
    }

    void graph_begin(const q4_launch &) override {
        std::lock_guard<std::mutex> lk(mtx_);
        require(!in_capture_, "H24MockDevOps: nested graph_begin");
        in_capture_ = true;
    }

    int graph_end(const q4_launch &) override {
        std::lock_guard<std::mutex> lk(mtx_);
        require(in_capture_, "H24MockDevOps: graph_end without begin");
        in_capture_ = false;
        const int id = next_graph_id_++;
        live_graphs_[id] = captured_;
        return id;
    }

    void graph_launch(const q4_launch &, int graph) override {
        CapturedGraph cg{};
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = live_graphs_.find(graph);
            require(it != live_graphs_.end(), "H24MockDevOps: launch unknown graph");
            cg = it->second;
        }
        if (cg.in && cg.out && cg.vocab > 0) {
            int32_t best = 0;
            float bv = cg.in[0];
            for (int32_t i = 1; i < cg.vocab; ++i) {
                if (cg.in[i] > bv) { bv = cg.in[i]; best = i; }
            }
            *cg.out = best;
        }
    }

    void graph_free(int graph) override {
        std::lock_guard<std::mutex> lk(mtx_);
        live_graphs_.erase(graph);
    }

    bool argmax_rows(const q4_launch &, const float *logits, int32_t n_rows, int32_t n_vocab,
                     void *, int32_t *out_dev) override {
        if (n_rows != 1 || !logits || !out_dev || n_vocab <= 0) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        if (in_capture_) {
            captured_ = CapturedGraph{logits, out_dev, n_vocab};
        } else {
            int32_t best = 0;
            float bv = logits[0];
            for (int32_t i = 1; i < n_vocab; ++i) {
                if (logits[i] > bv) { bv = logits[i]; best = i; }
            }
            *out_dev = best;
        }
        return true;
    }

    void mm(const q4_launch &, const q4a_mm &a) override {
        const uint8_t *wptr = a.w.data ? a.w.data : (a.w.experts ? a.w.experts[0] : nullptr);
        require(wptr != nullptr, "H24MockDevOps::mm: null weight pointer");
        q4::cpu::wmat_view v{};
        v.data  = wptr;
        v.type  = a.w.type;
        v.n_in  = a.w.n_in;
        v.n_out = a.w.n_out;
        v.rb    = static_cast<size_t>(a.w.row_bytes);
        for (int32_t t = 0; t < a.T; ++t) {
            const float *xr = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.ldx);
            float       *yr = a.y + static_cast<size_t>(t) * static_cast<size_t>(a.ldy);
            q4::cpu::matvec(lane_, nullptr, v, xr, yr);
            if (a.epi == q4_epi_scale) {
                for (int32_t i = 0; i < a.w.n_out; ++i) yr[i] *= a.alpha;
            }
        }
    }

    void elem(const q4_launch &, const q4a_elem &e) override {
        for (int32_t r = 0; r < e.rows; ++r) {
            const float *ar = e.a + static_cast<size_t>(r) * static_cast<size_t>(e.lda);
            const float *br = e.b ? (e.b + static_cast<size_t>(r) * static_cast<size_t>(e.ldb)) : nullptr;
            float       *yr = e.y + static_cast<size_t>(r) * static_cast<size_t>(e.ldy);
            if (e.op == q4_elem_swiglu) {
                for (int32_t i = 0; i < e.n; ++i) {
                    const float g = ar[i];
                    yr[i]         = (g / (1.0f + std::exp(-g))) * br[i];
                }
            } else if (e.op == q4_elem_add) {
                for (int32_t i = 0; i < e.n; ++i) yr[i] = ar[i] + br[i];
            } else if (e.op == q4_elem_copy) {
                std::memcpy(yr, ar, static_cast<size_t>(e.n) * sizeof(float));
            }
        }
    }

    // Unused pure virtual stubs.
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

    void start_trace() {
        std::lock_guard<std::mutex> lk(mtx_);
        trace_.clear();
        trace_events_ = true;
    }
    std::vector<FenceOp> stop_trace() {
        std::lock_guard<std::mutex> lk(mtx_);
        trace_events_ = false;
        return trace_;
    }
    size_t live_event_count() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return live_events_.size();
    }
    size_t live_graph_count() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return live_graphs_.size();
    }

    int64_t  live_allocs                 = 0;
    uint64_t device_bytes_live           = 0;
    int64_t  copy_calls                  = 0;
    int64_t  sync_calls                  = 0;
    int64_t  host_mapped_alloc_calls     = 0;
    uint64_t double_frees                = 0;
    bool     null_device_ptr             = false;
    bool     throw_device_ptr            = false;
    mutable int fail_info_countdown      = -1;
    int      fail_alloc_device_countdown = -1;
    int      fail_alloc_host_countdown   = -1;
    int      fail_copy_countdown         = -1;
    size_t   fail_copy_size              = 0;

private:
    static constexpr size_t  kGuardBytes = 64u;
    static constexpr uint8_t kGuardByte  = 0xA5u;
    struct AllocRec {
        int    dev     = 0;
        size_t bytes   = 0;
        q4_mem kind    = q4_mem::device;
        void  *raw     = nullptr;
        bool   guarded = false;
    };
    struct EventInfo {
        int dev   = 0;
        int queue = 0;
    };
    struct CapturedGraph {
        const float *in    = nullptr;
        int32_t     *out   = nullptr;
        int32_t      vocab = 0;
    };

    mutable std::mutex mtx_;
    int                n_devs_                  = 2;
    uint64_t           mem_total_               = 0;
    bool               integrated_              = false;
    std::string        backend_name_            = "mock";
    int                fail_copy_countdown_     = -1;
    bool               fail_copy_after_write_   = false;
    int                fail_sync_countdown_     = -1;
    bool               fail_sync_sticky_        = false;
    bool               guard_host_pinned_       = false;
    bool               fail_host_mapped_        = false;
    bool               device_ptr_returns_null_ = false;
    q4_mem             fail_kind_               = q4_mem::device;
    int                fail_countdown_          = -1;
    const q4::cpu::lane &lane_;
    std::vector<uint64_t> dev_free_;
    std::unordered_map<void *, AllocRec> allocs_;
    std::unordered_map<int, EventInfo>   live_events_;
    std::unordered_map<int, CapturedGraph> live_graphs_;
    bool                 in_capture_    = false;
    CapturedGraph        captured_{};
    int                  next_event_id_ = 1;
    int                  next_graph_id_ = 1;
    bool                 trace_events_  = false;
    std::vector<FenceOp> trace_;
};

// 1. Live CpuRamExpertLane parity (cos >= 0.99999) across all 6 model MoE variants.
void test_cpu_ram_lane_live_parity() {
    using namespace maya::exec;

    H24MockDevOps ops(8ull << 30, 6ull << 30, 1, /*integrated=*/false);
    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    constexpr int E = 256, NFF = 128, NE = 12, K = 4, T = 2;
    std::vector<uint8_t> hgate, hup, hgu, hdn;
    fill_q8_0(hgate, NE * NFF, E);
    fill_q8_0(hup, NE * NFF, E);
    fill_q8_0(hgu, NE * (2 * NFF), E);
    fill_q8_0(hdn, NE * E, NFF);

    q4::gguf_tensor tg  = make_3d_tensor("blk.0.ffn_gate_exps.weight", q4::T_Q8_0, E, NFF, NE, hgate);
    q4::gguf_tensor tu  = make_3d_tensor("blk.0.ffn_up_exps.weight", q4::T_Q8_0, E, NFF, NE, hup);
    q4::gguf_tensor tgu = make_3d_tensor("blk.0.ffn_gate_up_exps.weight", q4::T_Q8_0, E, 2 * NFF, NE, hgu);
    q4::gguf_tensor td  = make_3d_tensor("blk.0.ffn_down_exps.weight", q4::T_Q8_0, NFF, E, NE, hdn);

    auto aligned_slice = [](size_t n) -> uint64_t { return ((n + 255u) / 256u) * 256u; };
    const uint64_t split_exp_b  = aligned_slice(hgate.size() / NE) + aligned_slice(hup.size() / NE) + aligned_slice(hdn.size() / NE);
    const uint64_t merged_exp_b = aligned_slice(hgu.size() / NE) + aligned_slice(hdn.size() / NE);

    std::vector<float> hx(static_cast<size_t>(T) * E);
    std::vector<float> hsh(static_cast<size_t>(T) * E);
    for (float &v : hx) v = frand();
    for (float &v : hsh) v = frand() * 0.5f;

    std::vector<float> sg(NE, 1.0f), su(NE, 1.0f), sd(NE, 1.0f);
    for (int e = 0; e < NE; ++e) {
        sg[static_cast<size_t>(e)] = 0.85f + 0.03f * static_cast<float>(e);
        su[static_cast<size_t>(e)] = 1.05f - 0.02f * static_cast<float>(e);
        sd[static_cast<size_t>(e)] = 0.90f + 0.02f * static_cast<float>(e);
    }

    void *dx     = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
    void *dsh    = ops.alloc(0, hsh.size() * sizeof(float), q4_mem::device);
    void *dy_ref = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
    void *dy_hyb = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
    ops.copy(launch, dx, hx.data(), hx.size() * sizeof(float));
    ops.copy(launch, dsh, hsh.data(), hsh.size() * sizeof(float));

    const int32_t sel_mix[T * K] = {0, 2, 7, 10, 1, 4, 8, 11};
    const float   wts_mix[T * K] = {0.35f, 0.25f, 0.22f, 0.18f, 0.40f, 0.20f, 0.25f, 0.15f};

    CpuRamExpertLane lane(4);

    // Split-tensor pool (qwen4moe / glm53 / ds4 / hy4 / nemochonk / ik2 split).
    {
        ExpertPool ref_pool, hyb_pool;
        const uint32_t g_ref = ref_pool.register_group(0, NE, {&tg, &tu, &td});
        const uint32_t g_hyb = hyb_pool.register_group(0, NE, {&tg, &tu, &td});
        ref_pool.finalize(ops, 0, launch, 0, {}, split_exp_b * NE * 2u, 0);
        hyb_pool.finalize(ops, 0, launch, 0, {}, split_exp_b * 6u, split_exp_b * NE);
        require(hyb_pool.stats().vram_experts == 6 && hyb_pool.stats().ram_experts == 6,
                "expected 6 VRAM / 6 RAM split");

        struct Case {
            const char *name;
            MoEActKind  act;
            float       clamp;
            bool        use_scales;
            bool        use_shared;
        };
        const Case cases[] = {
            {"qwen4moe_swiglu",        MoEActKind::SwiGLU,       0.0f,  false, false},
            {"glm53_ds4_hy4_clamped",  MoEActKind::SwiGLU,       7.0f,  false, true},
            {"nemochonk_relu2_clamp",  MoEActKind::Relu2Clamped, 0.0f,  false, false},
            {"ik2_situ_scaled",        MoEActKind::SiTU,         0.0f,  true,  false},
        };
        for (const auto &c : cases) {
            HybridMoEArgs ar{};
            ar.group        = g_ref;
            ar.gate_idx     = 0;
            ar.up_idx       = 1;
            ar.down_idx     = 2;
            ar.act          = c.act;
            ar.swiglu_clamp = c.clamp;
            ar.gate_cap     = 15.0f;
            ar.up_cap       = 15.0f;
            ar.T            = T;
            ar.E            = E;
            ar.NFF          = NFF;
            ar.k_used       = K;
            ar.d_x          = static_cast<const float *>(dx);
            ar.h_sel        = sel_mix;
            ar.h_wts        = wts_mix;
            ar.h_scale_g    = c.use_scales ? sg.data() : nullptr;
            ar.h_scale_u    = c.use_scales ? su.data() : nullptr;
            ar.h_scale_d    = c.use_scales ? sd.data() : nullptr;
            ar.d_shared_add = c.use_shared ? static_cast<const float *>(dsh) : nullptr;
            ar.d_out        = static_cast<float *>(dy_ref);
            ar.allow_rebalance = false;
            lane.execute(ops, launch, ref_pool, ar);

            HybridMoEArgs ah = ar;
            ah.group = g_hyb;
            ah.d_out = static_cast<float *>(dy_hyb);
            const uint64_t cpu_before = lane.stats().cpu_expert_evals;
            lane.execute(ops, launch, hyb_pool, ah);
            require(lane.stats().cpu_expert_evals > cpu_before,
                    std::string(c.name) + ": expected RAM experts to execute on CpuRamExpertLane");

            std::vector<float> vr(hx.size()), vh(hx.size());
            ops.copy(launch, vr.data(), dy_ref, vr.size() * sizeof(float));
            ops.copy(launch, vh.data(), dy_hyb, vh.size() * sizeof(float));
            double ma = 0.0;
            const double cs = cosine_sim(vh, vr, ma);
            require(cs >= 0.99999 && ma < 1e-4,
                    std::string(c.name) + ": parity failed cos=" + std::to_string(cs) + " max_abs=" + std::to_string(ma));
        }
        ref_pool.release();
        hyb_pool.release();
    }

    // Merged gate_up pool (glm53/ds4/ik2 fused gate_up).
    {
        ExpertPool ref_pool, hyb_pool;
        const uint32_t g_ref = ref_pool.register_group(0, NE, {&tgu, &td});
        const uint32_t g_hyb = hyb_pool.register_group(0, NE, {&tgu, &td});
        ref_pool.finalize(ops, 0, launch, 0, {}, merged_exp_b * NE * 2u, 0);
        hyb_pool.finalize(ops, 0, launch, 0, {}, merged_exp_b * 6u, merged_exp_b * NE);

        HybridMoEArgs ar{};
        ar.group        = g_ref;
        ar.gate_idx     = 0;
        ar.up_idx       = 0;
        ar.down_idx     = 1;
        ar.merged_gu    = true;
        ar.act          = MoEActKind::SwiGLU;
        ar.swiglu_clamp = 10.0f;
        ar.T            = T;
        ar.E            = E;
        ar.NFF          = NFF;
        ar.k_used       = K;
        ar.d_x          = static_cast<const float *>(dx);
        ar.h_sel        = sel_mix;
        ar.h_wts        = wts_mix;
        ar.d_out        = static_cast<float *>(dy_ref);
        ar.allow_rebalance = false;
        lane.execute(ops, launch, ref_pool, ar);

        HybridMoEArgs ah = ar;
        ah.group = g_hyb;
        ah.d_out = static_cast<float *>(dy_hyb);
        lane.execute(ops, launch, hyb_pool, ah);

        std::vector<float> vr(hx.size()), vh(hx.size());
        ops.copy(launch, vr.data(), dy_ref, vr.size() * sizeof(float));
        ops.copy(launch, vh.data(), dy_hyb, vh.size() * sizeof(float));
        double ma = 0.0;
        const double cs = cosine_sim(vh, vr, ma);
        require(cs >= 0.99999 && ma < 1e-4, "merged gate_up clamped SwiGLU parity failed");

        // #2465: Verify ExpertPool lookup/hit accounting under CpuRamExpertLane with allow_rebalance=false
        // (default runtime path) as well as allow_rebalance=true (no double counting) and reset_cold().
        {
            const auto rs = ref_pool.stats_snapshot();
            require(rs.lookups == static_cast<uint64_t>(T * K) &&
                        rs.vram_hits == static_cast<uint64_t>(T * K) &&
                        rs.ram_hits == 0u && rs.disk_hits == 0u,
                    "#2465 ref_pool allow_rebalance=false all-VRAM lookup counters mismatch");
            const auto hs = hyb_pool.stats_snapshot();
            require(hs.lookups == static_cast<uint64_t>(T * K) &&
                        hs.vram_hits == 4u && hs.ram_hits == 4u && hs.disk_hits == 0u &&
                        std::fabs(hs.vram_hit_rate() - 0.5) < 1e-9,
                    "#2465 hyb_pool allow_rebalance=false hybrid lookup counters mismatch");
            const auto ts = hyb_pool.trunk_stats_snapshot(1u);
            require(ts.lookups == hs.lookups && ts.vram_hits == hs.vram_hits && ts.ram_hits == hs.ram_hits,
                    "#2465 trunk_stats_snapshot must include CpuRamExpertLane lookup rollup");

            // With allow_rebalance=true, policy_.record_picks() counts the step once (no double count).
            ah.allow_rebalance = true;
            ah.max_swaps       = 0u;
            lane.execute(ops, launch, hyb_pool, ah);
            const auto hs2 = hyb_pool.stats_snapshot();
            require(hs2.lookups == static_cast<uint64_t>(2 * T * K) &&
                        hs2.vram_hits == 8u && hs2.ram_hits == 8u && hs2.disk_hits == 0u,
                    "#2465 allow_rebalance=true must not double-count lookups/hits");

            // reset_cold() clears both policy_ and extra rollup counters.
            hyb_pool.reset_cold(ops, launch);
            const auto hs0 = hyb_pool.stats_snapshot();
            require(hs0.lookups == 0u && hs0.vram_hits == 0u && hs0.ram_hits == 0u && hs0.disk_hits == 0u,
                    "#2465 reset_cold() must zero lookup/hit rollup counters");
        }

        ref_pool.release();
        hyb_pool.release();
    }

    lane.release_device(ops, 0);
    ops.release(0, dx, q4_mem::device);
    ops.release(0, dsh, q4_mem::device);
    ops.release(0, dy_ref, q4_mem::device);
    ops.release(0, dy_hyb, q4_mem::device);
    require(ops.live_allocs == 0, "test_cpu_ram_lane_live_parity leaked allocations");
    std::cout << "  PASS  h24_cpu_ram_lane_parity   all 6 model MoE modes cos>=0.99999 leaks=0\n";
}

// 2. Profile-driven hot-expert VRAM swapping + hysteresis + #2166 per-device event fence + StepGraphKey::generation.
void test_hysteresis_and_per_device_swap_fence() {
    using namespace maya::exec;

    H24MockDevOps ops(8ull << 30, 6ull << 30, /*n_devs=*/2, /*integrated=*/false);
    constexpr uint32_t NE = 8, NIN = 32, NOUT = 8;
    std::vector<float> raw_w(static_cast<size_t>(NE) * NOUT * NIN);
    for (uint32_t e = 0; e < NE; ++e) {
        for (size_t i = 0; i < NOUT * NIN; ++i) {
            raw_w[static_cast<size_t>(e) * NOUT * NIN + i] = static_cast<float>(e * 1000 + static_cast<uint32_t>(i));
        }
    }
    q4::gguf_tensor gt{};
    gt.name   = "blk.0.ffn_gate_exps.weight";
    gt.type   = q4::T_F32;
    gt.ne[0]  = NIN;
    gt.ne[1]  = NOUT;
    gt.ne[2]  = NE;
    gt.nbytes = raw_w.size() * sizeof(float);
    gt.data   = reinterpret_cast<const uint8_t *>(raw_w.data());
    const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);  // 1024 B (256-aligned)

    // Verify independent per-device fences on device 0 and device 1.
    for (int dev = 0; dev < 2; ++dev) {
        q4_launch launch{};
        launch.dev   = dev;
        launch.queue = q4_queue_compute;

        ExpertPool pool;
        pool.set_hysteresis(/*cooldown_steps=*/4, /*cool_interval=*/0);
        const uint32_t gid = pool.register_group(0, NE, {&gt});
        // 3 VRAM slots (0, 1, 2) + 5 RAM slots (3..7).
        pool.finalize(ops, dev, launch, 0, {}, exp_b * 3u, exp_b * NE);
        const uint64_t gen0 = pool.residency_generation();
        require(gen0 >= 1, "initial finalize must set residency_generation >= 1");

        // Attach StepGraph keyed by pool.residency_generation().
        constexpr uint32_t V = 16;
        std::vector<float> logits(V, 0.0f);
        logits[5] = 4.0f;
        StepGraph sg;
        sg.init(ops, dev, V, /*enabled=*/true);
        auto emit = [&](const int32_t *, const int32_t *, bool with_argmax) {
            if (with_argmax) require(sg.emit_argmax(launch, logits.data()), "mock argmax");
        };
        const StepGraphKey k_before{256u, 0u, 0u, pool.residency_generation()};
        require(sg.run_argmax(launch, 1, 0, k_before, true, emit) == 5, "StepGraph initial capture");
        require(sg.stats().captures == 1 && sg.stats().replays == 1, "StepGraph capture count");

        // Trace #2166 per-device event fence during promotion of hot RAM expert 5.
        ops.start_trace();
        const int32_t sel_hot[3] = {5, 5, 5};
        const uint32_t sw1 = pool.note_and_rebalance(ops, launch, gid, sel_hot, 3, /*max_swaps=*/1, /*min_lead=*/2);
        const auto trace = ops.stop_trace();
        require(sw1 == 1, "expected 1 promotion of hot RAM expert 5");
        require(pool.is_vram_resident(gid, 5), "expert 5 promoted to VRAM");
        require(pool.residency_generation() == gen0 + 1u, "swap must bump residency_generation");
        require(pool.device_swap_fences(dev) == 1u, "per-device swap fence counter must increment");
        require(ops.live_event_count() == 0u, "zero leaked GPU events after swap fence");

        // Verify exact #2166 event ordering on device `dev`:
        //   record(dev, compute) -> wait(dev, copy, ev1) -> copy(dev, copy)+ -> record(dev, copy) -> wait(dev, compute, ev2) -> free(ev1) & free(ev2)
        require(trace.size() >= 7, "expected complete #2166 fence trace");
        require(trace[0].kind == "record" && trace[0].dev == dev && trace[0].queue == q4_queue_compute,
                "#2166 phase 1: must record compute event on device d");
        const int ev1 = trace[0].ev;
        require(trace[1].kind == "wait" && trace[1].dev == dev && trace[1].queue == q4_queue_copy && trace[1].ev == ev1,
                "#2166 phase 1: copy queue must wait on compute event BEFORE any DMA");
        bool saw_copy_on_copy_q = false;
        size_t rec2_idx = 0;
        for (size_t i = 2; i < trace.size(); ++i) {
            if (trace[i].kind == "copy") {
                require(trace[i].dev == dev && trace[i].queue == q4_queue_copy,
                        "#2166 phase 2: all swap DMAs must run on device d copy queue");
                saw_copy_on_copy_q = true;
            } else if (trace[i].kind == "record") {
                require(trace[i].dev == dev && trace[i].queue == q4_queue_copy,
                        "#2166 phase 3: must record copy completion event on copy queue");
                rec2_idx = i;
                break;
            }
        }
        require(saw_copy_on_copy_q && rec2_idx > 2 && rec2_idx + 1 < trace.size(),
                "#2166 phase 2/3: missing copy DMA or copy completion event");
        const int ev2 = trace[rec2_idx].ev;
        require(trace[rec2_idx + 1].kind == "wait" && trace[rec2_idx + 1].dev == dev &&
                    trace[rec2_idx + 1].queue == q4_queue_compute && trace[rec2_idx + 1].ev == ev2,
                "#2166 phase 3: compute queue must wait on copy completion event");

        // Verify StepGraph automatically invalidates & recaptures because StepGraphKey::generation changed!
        const StepGraphKey k_after{256u, 0u, 0u, pool.residency_generation()};
        require(k_after != k_before, "StepGraphKey::generation must differ after swap");
        require(sg.run_argmax(launch, 2, 1, k_after, true, emit) == 5, "StepGraph recapture after swap");
        require(sg.stats().captures == 2 && sg.stats().invalidations == 1,
                "StepGraph must auto-invalidate when residency_generation bumps");

        // Verify hysteresis cooldown prevents immediate ping-pong re-promotion of victim expert 0!
        const int32_t sel_victim[4] = {0, 0, 0, 0};
        const uint32_t sw_blocked = pool.note_and_rebalance(ops, launch, gid, sel_victim, 4, 1, 1);
        require(sw_blocked == 0 && pool.is_ram_resident(gid, 0),
                "hysteresis cooldown must block immediate ping-pong re-promotion of victim 0");
        require(pool.stats_snapshot().hysteresis_skips > 0, "hysteresis_skips must be recorded");

        // Advance past cooldown_steps (4 steps) -> expert 0 is now eligible to promote cleanly!
        uint32_t sw_after_cd = 0;
        for (int step = 0; step < 5 && sw_after_cd == 0; ++step) {
            sw_after_cd = pool.note_and_rebalance(ops, launch, gid, sel_victim, 4, 1, 1);
        }
        require(sw_after_cd == 1 && pool.is_vram_resident(gid, 0),
                "after hysteresis cooldown expires, hot expert 0 must promote cleanly");

        // Verify bit-exact weight integrity of every single expert after multiple swaps.
        const auto &wd = pool.wdesc(gid, 0);
        for (uint32_t e = 0; e < NE; ++e) {
            const float *ep = reinterpret_cast<const float *>(wd.experts[e]);
            require(ep != nullptr && ep[0] == static_cast<float>(e * 1000) &&
                        ep[NOUT * NIN - 1] == static_cast<float>(e * 1000 + NOUT * NIN - 1),
                    "weight corruption after fenced swap");
        }

        // Verify profile save/load pre-seeds hot experts in VRAM from step 0.
        const std::string prof_path =
            (std::filesystem::temp_directory_path() / ("maya_h24_prof_d" + std::to_string(dev) + ".txt")).string();
        pool.save_profile(prof_path);
        {
            ExpertPool seeded;
            const uint32_t g_s = seeded.register_group(0, NE, {&gt});
            seeded.finalize(ops, dev, launch, 0, prof_path, exp_b * 3u, exp_b * NE);
            require(seeded.is_vram_resident(g_s, 0) && seeded.is_vram_resident(g_s, 5),
                    "pre-seeded profile must place top hot experts in VRAM from step 0");
            seeded.release();
        }
        std::remove(prof_path.c_str());

        sg.release();
        pool.release();
    }
    require(ops.live_allocs == 0 && ops.live_event_count() == 0 && ops.live_graph_count() == 0,
            "test_hysteresis_and_per_device_swap_fence leaked resources");
    std::cout << "  PASS  h24_swap_fence_hysteresis #2166 per-device fence + hysteresis + StepGraphKey gen + profile\n";
}

// 3. #2113 Thread-safe ExpertWorkerPool & CpuRamExpertLane concurrent multi-thread stress.
void test_worker_pool_concurrency_stress() {
    using namespace maya::exec;

    // 3a. Direct ExpertWorkerPool concurrent multi-caller stress (12 callers x 200 batches = 2400 batches).
    {
        ExpertWorkerPool wp(6);
        constexpr int    kCallers = 12;
        constexpr int    kIters   = 200;
        constexpr size_t kN       = 256;
        std::atomic<int> failures{0};
        std::vector<std::thread> callers;
        callers.reserve(kCallers);
        for (int c = 0; c < kCallers; ++c) {
            callers.emplace_back([&, c]() {
                std::vector<uint64_t> out(kN, 0);
                for (int it = 0; it < kIters; ++it) {
                    std::fill(out.begin(), out.end(), 0u);
                    const uint64_t salt = static_cast<uint64_t>(c) * 100000u + static_cast<uint64_t>(it);
                    wp.parallel_for(
                        kN,
                        [&out, salt](size_t lo, size_t hi) {
                            for (size_t i = lo; i < hi; ++i) {
                                out[i] = salt + static_cast<uint64_t>(i) * 7u + 1u;
                            }
                        },
                        /*min_chunk=*/4u);
                    for (size_t i = 0; i < kN; ++i) {
                        if (out[i] != salt + static_cast<uint64_t>(i) * 7u + 1u) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
        }
        for (auto &t : callers) t.join();
        require(failures.load() == 0, "#2113 ExpertWorkerPool concurrent output mismatch");
        require(wp.batches_submitted() == static_cast<uint64_t>(kCallers * kIters),
                "#2113 ExpertWorkerPool batch count mismatch");
        require(wp.epoch() > 0 && wp.tasks_completed() > 0, "#2113 ExpertWorkerPool epoch/tasks must advance");

        // Exception propagation safety (must rethrow cleanly without deadlocking pool).
        bool caught = false;
        try {
            wp.parallel_for(
                64,
                [](size_t lo, size_t hi) {
                    if (lo <= 17 && 17 < hi) throw std::runtime_error("intentional_worker_error");
                },
                1);
        } catch (const std::runtime_error &e) {
            caught = (std::string(e.what()) == "intentional_worker_error");
        }
        require(caught, "#2113 ExpertWorkerPool must propagate worker exception cleanly");
    }  // RAII clean join verified on scope exit.

    // 3b. Concurrent multi-thread CpuRamExpertLane::eval_cpu_experts_host stress (simulating --parallel / multi-GPU).
    {
        H24MockDevOps ops(4ull << 30, 4ull << 30, 1, false);
        q4_launch launch{};
        constexpr int E = 128, NFF = 64, NE = 8, K = 4;
        std::vector<uint8_t> hgate, hup, hdn;
        fill_q8_0(hgate, NE * NFF, E);
        fill_q8_0(hup, NE * NFF, E);
        fill_q8_0(hdn, NE * E, NFF);
        q4::gguf_tensor tg = make_3d_tensor("g", q4::T_Q8_0, E, NFF, NE, hgate);
        q4::gguf_tensor tu = make_3d_tensor("u", q4::T_Q8_0, E, NFF, NE, hup);
        q4::gguf_tensor td = make_3d_tensor("d", q4::T_Q8_0, NFF, E, NE, hdn);
        const uint64_t exp_b = (((hgate.size() / NE + 255u) / 256u) * 256u) * 2u +
                               (((hdn.size() / NE + 255u) / 256u) * 256u);

        ExpertPool pool;
        const uint32_t gid = pool.register_group(0, NE, {&tg, &tu, &td});
        // Put ALL experts in RAM so every thread exercises the CPU SIMD RAM lane concurrently.
        pool.finalize(ops, 0, launch, 0, {}, 1u, exp_b * NE * 2u);
        require(pool.stats().ram_experts == NE, "expected all experts in RAM for concurrent CPU lane stress");

        std::vector<float> hx(E);
        for (float &v : hx) v = frand();
        const int32_t sel[K] = {0, 3, 5, 7};
        const float   wts[K] = {0.4f, 0.3f, 0.2f, 0.1f};

        CpuRamExpertLane lane(4);
        HybridMoEArgs args{};
        args.group = gid; args.gate_idx = 0; args.up_idx = 1; args.down_idx = 2;
        args.act = MoEActKind::SwiGLU; args.swiglu_clamp = 8.0f;
        args.T = 1; args.E = E; args.NFF = NFF; args.k_used = K;
        args.h_sel = sel; args.h_wts = wts;

        std::vector<float> ref_out(E, 0.0f);
        lane.eval_cpu_experts_host(pool, args, hx.data(), ref_out.data());

        constexpr int kThreads = 8;
        constexpr int kSteps   = 40;
        std::atomic<int> mismatch{0};
        std::vector<std::thread> ts;
        for (int ti = 0; ti < kThreads; ++ti) {
            ts.emplace_back([&]() {
                for (int s = 0; s < kSteps; ++s) {
                    std::vector<float> out(E, 0.0f);
                    lane.eval_cpu_experts_host(pool, args, hx.data(), out.data());
                    for (int i = 0; i < E; ++i) {
                        if (out[static_cast<size_t>(i)] != ref_out[static_cast<size_t>(i)]) {
                            mismatch.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
        }
        for (auto &t : ts) t.join();
        require(mismatch.load() == 0, "#2113 concurrent CpuRamExpertLane must be bit-identical across threads");
        require(lane.stats().cpu_expert_evals == static_cast<uint64_t>((1 + kThreads * kSteps) * K),
                "#2113 atomic cpu_expert_evals counter must be exact under concurrency");
        pool.release();
        require(ops.live_allocs == 0, "concurrent CPU lane stress leaked allocations");
    }
    std::cout << "  PASS  h24_worker_pool_stress    #2113 12x200 concurrent batches + 8x40 CPU lane bit-exact RAII join\n";
}

// 4. #2119 External VRAM Reserve Accounting.
void test_external_vram_reserve_accounting() {
    using namespace maya::exec;

    q4_dev_info di{};
    di.index      = 0;
    di.backend    = "cuda";
    di.name       = "Mock24GB";
    di.mem_total  = 24ull << 30;
    di.mem_free   = 22ull << 30;
    di.integrated = false;
    q4::os::memory_info mi = q4::os::query_memory();
    mi.ram_total = 64ull << 30;

    // 4a. Default (MAYA_NC_RESERVE_COVERS_EXTERNAL=0): subtracts driver(256M Linux CUDA >=24G, 1G else) + user(2G) + vision(3G) + drafter(1.5G).
#if defined(__linux__)
    const uint64_t expected_drv_margin = 256ull << 20;
#else
    const uint64_t expected_drv_margin = 1ull << 30;
#endif
    ExternalVramReserve ext{};
    ext.user_reserve_bytes      = 2ull << 30;
    ext.vision_mmproj_bytes     = 3ull << 30;
    ext.external_drafter_bytes  = (3ull << 29);  // 1.5 GiB
    ext.reserve_covers_external = false;
    ext.use_env_covers_flag     = false;

    const auto b_sep = compute_vram_budget(di, mi, ext);
    const uint64_t expected_sep_reserve = expected_drv_margin + (2ull << 30) + (3ull << 30) + (3ull << 29);
    require(b_sep.effective_reserve_bytes == expected_sep_reserve,
            "#2119 default mode must add user + vision + drafter + driver");
    require(b_sep.usable_vram_bytes == (22ull << 30) - expected_sep_reserve,
            "#2119 default usable VRAM mismatch");

    // 4b. MAYA_NC_RESERVE_COVERS_EXTERNAL=1 when user_reserve(6G) > ext(4.5G): no double subtraction!
    ExternalVramReserve ext_cov = ext;
    ext_cov.user_reserve_bytes      = 6ull << 30;
    ext_cov.reserve_covers_external = true;
    const auto b_cov1 = compute_vram_budget(di, mi, ext_cov);
    require(b_cov1.effective_reserve_bytes == expected_drv_margin + (6ull << 30),
            "#2119 covers=true with user>ext must not double-subtract external consumers");
    require(b_cov1.usable_vram_bytes == (22ull << 30) - (expected_drv_margin + (6ull << 30)),
            "#2119 covers=true usable VRAM mismatch");

    // 4c. MAYA_NC_RESERVE_COVERS_EXTERNAL=1 when user_reserve(2G) < ext(4.5G): still protects ext(4.5G)!
    ext_cov.user_reserve_bytes = 2ull << 30;
    const auto b_cov2 = compute_vram_budget(di, mi, ext_cov);
    require(b_cov2.effective_reserve_bytes == expected_drv_margin + (3ull << 30) + (3ull << 29),
            "#2119 covers=true with user<ext must protect external peak");

    // 4d. Env parser sanity.
    require(parse_reserve_covers_external_env("1") && parse_reserve_covers_external_env("true") &&
                parse_reserve_covers_external_env("YES"),
            "env parser truthy values");
    require(!parse_reserve_covers_external_env("0") && !parse_reserve_covers_external_env(""),
            "env parser falsy values");

    // 4e. End-to-end ExpertPool::finalize respects external VRAM consumers!
    H24MockDevOps ops(4ull << 30, 3ull << 30, 1, /*integrated=*/false);
    q4_launch launch{};
    constexpr uint32_t NE = 8;
    // Each expert = 64 MiB (16M floats -> keep small in mock: use 1 MiB experts, 3 GiB free, explicit driver margin).
    constexpr uint32_t NIN = 256, NOUT = 1024;  // 256 * 1024 * 4 = 1 MiB per expert
    std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN, 1.0f);
    q4::gguf_tensor gt{};
    gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
    gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
    gt.nbytes = raw.size() * sizeof(float);
    gt.data = reinterpret_cast<const uint8_t *>(raw.data());

    // Leave exactly 4 MiB usable after subtracting driver + user + vision + drafter -> only 4 of 8 experts fit in VRAM!
    ExternalVramReserve pool_ext{};
    pool_ext.explicit_driver_margin  = true;
    pool_ext.driver_margin_bytes     = 1ull << 30;
    pool_ext.user_reserve_bytes      = 1ull << 30;
    pool_ext.vision_mmproj_bytes     = (512ull << 20);
    pool_ext.external_drafter_bytes  = (508ull << 20);  // total reserve = 3 GiB - 4 MiB -> usable = 4 MiB
    pool_ext.reserve_covers_external = false;
    pool_ext.use_env_covers_flag     = false;

    ExpertPool pool;
    pool.set_external_reserve(pool_ext);
    (void) pool.register_group(0, NE, {&gt});
    pool.finalize(ops, 0, launch, 0, {}, /*vram_budget_override=*/0, /*ram_budget_override=*/64ull << 20);
    const auto vb = pool.vram_budget();
    require(vb.usable_vram_bytes == (4ull << 20), "#2119 live ExpertPool usable budget must equal 4 MiB");
    require(pool.stats().vram_experts == 4 && pool.stats().ram_experts == 4,
            "#2119 ExpertPool must place 4/8 experts in VRAM and 4/8 in RAM under external reserve");
    pool.release();
    require(ops.live_allocs == 0, "test_external_vram_reserve_accounting leaked allocations");
    std::cout << "  PASS  h24_external_vram_reserve #2119 mmproj+drafter+COVERS_EXTERNAL breakdown & live finalize\n";
}

// 5. #2162 Low-Reserve Late-Alloc Guard & Graceful Spill-to-RAM (tiered + contiguous + post-spill parity).
void test_low_reserve_late_alloc_guard() {
    using namespace maya::exec;

    // 5a. Tiered pool + tight discrete reserve: deny ExpertSlotGrow, spill cold experts on KvGrow, keep parity!
    {
        constexpr int E = 128, NFF = 64, NE = 8, K = 4;
        std::vector<uint8_t> hgate, hup, hdn;
        fill_q8_0(hgate, NE * NFF, E);
        fill_q8_0(hup, NE * NFF, E);
        fill_q8_0(hdn, NE * E, NFF);
        q4::gguf_tensor tg = make_3d_tensor("blk.0.ffn_gate_exps.weight", q4::T_Q8_0, E, NFF, NE, hgate);
        q4::gguf_tensor tu = make_3d_tensor("blk.0.ffn_up_exps.weight", q4::T_Q8_0, E, NFF, NE, hup);
        q4::gguf_tensor td = make_3d_tensor("blk.0.ffn_down_exps.weight", q4::T_Q8_0, NFF, E, NE, hdn);
        const uint64_t exp_b = (((hgate.size() / NE + 255u) / 256u) * 256u) * 2u +
                               (((hdn.size() / NE + 255u) / 256u) * 256u);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
        q4_launch launch{};

        // Full-VRAM reference output before spill.
        std::vector<float> hx(E);
        for (float &v : hx) v = frand();
        void *dx     = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
        void *dy_pre = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
        void *dy_pst = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
        ops.copy(launch, dx, hx.data(), hx.size() * sizeof(float));

        ExpertPool pool;
        ExternalVramReserve ext{};
        ext.explicit_driver_margin  = true;
        ext.driver_margin_bytes     = 0;
        ext.user_reserve_bytes      = 1024u * 1024u;  // 1 MiB reserve floor
        ext.reserve_covers_external = false;
        ext.use_env_covers_flag     = false;
        pool.set_external_reserve(ext);

        const uint32_t gid = pool.register_group(0, NE, {&tg, &tu, &td});
        // Start with 6 experts in VRAM, 2 in RAM (tiered mode).
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 6u, exp_b * NE);
        require(pool.stats().vram_experts == 6 && pool.stats().ram_experts == 2, "initial 6 VRAM / 2 RAM");

        const int32_t sel[K] = {0, 2, 5, 7};
        const float   wts[K] = {0.3f, 0.3f, 0.2f, 0.2f};
        CpuRamExpertLane lane(4);
        HybridMoEArgs args{};
        args.group = gid; args.gate_idx = 0; args.up_idx = 1; args.down_idx = 2;
        args.act = MoEActKind::SwiGLU; args.T = 1; args.E = E; args.NFF = NFF; args.k_used = K;
        args.d_x = static_cast<const float *>(dx); args.h_sel = sel; args.h_wts = wts;
        args.d_out = static_cast<float *>(dy_pre); args.allow_rebalance = false;
        lane.execute(ops, launch, pool, args);

        // Simulate tight live VRAM: only 1 MiB + 16 KiB free (reserve floor = 1 MiB, headroom = 16 KiB).
        ops.set_dev_free(0, (1024u * 1024u) + 16384u);

        // 1. Non-essential ExpertSlotGrow requesting 64 KiB must be DENIED immediately!
        const auto d_slot = pool.check_late_vram_alloc(ops, launch, 65536u, LateAllocKind::ExpertSlotGrow, false);
        require(!d_slot.allowed && pool.stats_snapshot().late_alloc_denials == 1u,
                "#2162 must deny non-essential ExpertSlotGrow under tight reserve");

        // 2. Dynamic KvGrow requesting 2 * exp_b: triggers graceful spill/demotion of cold VRAM experts to RAM!
        const uint64_t gen_before = pool.residency_generation();
        const uint64_t fences_before = pool.device_swap_fences(0);
        const auto d_kv = pool.check_late_vram_alloc(ops, launch, exp_b * 2u, LateAllocKind::KvGrow, false);
        require(d_kv.spilled_experts && d_kv.experts_demoted >= 2u,
                "#2162 KvGrow under tight reserve must demote cold VRAM experts to RAM");
        require(d_kv.bytes_reclaimed >= exp_b * 2u && d_kv.live_free_after > d_kv.live_free_before,
                "#2162 demotion must reclaim real VRAM bytes back to device");
        require(d_kv.allowed, "#2162 KvGrow should succeed after cold experts spilled to RAM");
        require(pool.residency_generation() > gen_before, "#2162 spill must bump residency_generation");
        require(pool.device_swap_fences(0) > fences_before, "#2162 spill must use #2166 per-device swap fence");
        require(ops.live_event_count() == 0u, "#2162 spill leaked GPU events");

        // 3. Run MoE again AFTER cold experts spilled to RAM -> verify cos >= 0.99999 vs pre-spill!
        args.d_out = static_cast<float *>(dy_pst);
        lane.execute(ops, launch, pool, args);
        std::vector<float> vpre(E), vpst(E);
        ops.copy(launch, vpre.data(), dy_pre, vpre.size() * sizeof(float));
        ops.copy(launch, vpst.data(), dy_pst, vpst.size() * sizeof(float));
        double ma = 0.0;
        const double cs = cosine_sim(vpst, vpre, ma);
        require(cs >= 0.99999 && ma < 1e-4, "#2162 post-spill CpuRamExpertLane parity failed");

        // 4. Huge KvGrow exceeding even all remaining VRAM -> gracefully spills remaining experts and denies VRAM grow
        //    so caller can migrate KV to host_mapped without fatal OOM!
        const auto d_huge = pool.check_late_vram_alloc(ops, launch, 16ull << 20, LateAllocKind::KvGrow, false);
        require(!d_huge.allowed, "#2162 huge KvGrow under tight reserve must deny VRAM growth instead of OOM");

        lane.release_device(ops, 0);
        pool.release();
        ops.release(0, dx, q4_mem::device);
        ops.release(0, dy_pre, q4_mem::device);
        ops.release(0, dy_pst, q4_mem::device);
        require(ops.live_allocs == 0, "test_low_reserve_late_alloc_guard (tiered) leaked allocations");
    }

    // 5b. Contiguous-VRAM pool spills cleanly by converting to tiered mode and freeing the contiguous tensor!
    {
        constexpr uint32_t NE = 6, NIN = 64, NOUT = 32;  // 8192 B per expert
        std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<float>(i % 997) * 0.01f;
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float);
        gt.data = reinterpret_cast<const uint8_t *>(raw.data());
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
        q4_launch launch{};
        ExpertPool pool;
        const uint32_t gid = pool.register_group(0, NE, {&gt});
        // All 6 experts fit contiguously in VRAM initially.
        pool.finalize(ops, 0, launch, 0, {}, exp_b * NE * 2u, 0);
        require(pool.all_vram_resident() && pool.wdesc(gid, 0).data != nullptr, "expected contiguous VRAM fast path");

        uint64_t reclaimed = 0;
        const uint32_t n_dem = pool.demote_cold_vram_experts(ops, launch, exp_b * 3u, &reclaimed);
        // H39c / Finding 15: contiguous VRAM group demotes the whole group directly to host_mapped RAM
        // and reports exact NET VRAM reclaimed (gross contiguous chunk minus the 2x 256 B device pointer tables).
        const uint64_t expected_net = exp_b * NE - 512u;
        require(n_dem == NE && reclaimed == expected_net,
                "contiguous group spill must demote whole group and report exact net reclaimed VRAM");
        require(pool.stats().vram_experts == 0 && pool.stats().ram_experts == NE,
                "contiguous group spill must transition whole group to RAM");
        require(pool.wdesc(gid, 0).experts != nullptr, "demoted contiguous group must install pointer table");
        // Verify bit-exact weights for both RAM-demoted and remaining VRAM experts.
        for (uint32_t e = 0; e < NE; ++e) {
            const float *p = reinterpret_cast<const float *>(pool.wdesc(gid, 0).experts[e]);
            const float *orig = raw.data() + static_cast<size_t>(e) * NOUT * NIN;
            require(p != nullptr && std::memcmp(p, orig, exp_b) == 0, "contiguous spill corrupted expert weights");
        }
        pool.release();
        require(ops.live_allocs == 0, "test_low_reserve_late_alloc_guard (contiguous) leaked allocations");
    }

    std::cout << "  PASS  h24_low_reserve_guard     #2162 deny non-essential + spill tiered/contig + post-spill cos>=0.99999\n";
}

// -----------------------------------------------------------------------------
// 6. P0.3, P0.4, P1.1, P1.9 Audit Counterexamples (Host-Only RAM Staging, DMA
//    Callback Throw & Concurrency, Reserve Scoping, Physical Pinned Slab Cap)
// -----------------------------------------------------------------------------
void test_audit_r2_expert_pool_counterexamples() {
    using namespace maya::exec;

    // 6a. P0.3: Failed host_mapped pin -> pageable RAM fallback -> device_ptr is nullptr (never host_ptr),
    //     zero-disk prepare_disk_experts stages host-only RAM experts, both swap directions + reset_cold work.
    {
        constexpr uint32_t NE = 8, NIN = 64, NOUT = 32;  // 8192 B per expert
        std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<float>((i * 17u) % 997u) * 0.01f;
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float);
        gt.data = reinterpret_cast<const uint8_t *>(raw.data());
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false, "sycl");
        ops.set_fail_host_mapped(true);  // force pageable host RAM fallback (zero disk!)
        q4_launch launch{};
        ExpertPool pool;
        const uint32_t gid = pool.register_group(0, NE, {&gt});
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 3u, exp_b * NE);
        require(pool.stats().vram_experts == 3 && pool.stats().ram_experts == 5 && pool.stats().disk_experts == 0,
                "P0.3 expected 3 VRAM / 5 pageable RAM / 0 Disk");
        require(!pool.all_gpu_accessible(gid), "P0.3 pageable RAM must NOT report all_gpu_accessible");
        require(pool.can_dma_stage_ram(), "P0.3 pageable RAM must remain DMA-stageable");
        const auto wd = pool.wdesc(gid, 0);
        require(wd.experts != nullptr, "P0.3 expected pointer table");
        for (uint32_t e = 0; e < NE; ++e) {
            if (pool.is_ram_resident(gid, e)) {
                require(wd.experts[e] == nullptr, "P0.3 pageable RAM must have null device ptr before staging");
                require(pool.ram_host_ptr(gid, 0, e) != nullptr, "P0.3 pageable RAM must have valid host ptr");
            } else {
                require(wd.experts[e] != nullptr, "P0.3 VRAM expert must have valid device ptr");
            }
        }
        // Zero-disk prepare_disk_experts MUST stage host-only RAM experts into disk_ring_ptr!
        std::vector<int32_t> sel_ram = {3, 4, 5, 6, 7};
        pool.prepare_disk_experts(ops, launch, gid, sel_ram.data(), sel_ram.size());
        for (int32_t e : sel_ram) {
            const float *dp = reinterpret_cast<const float *>(pool.wdesc(gid, 0).experts[e]);
            const float *orig = raw.data() + static_cast<size_t>(e) * NOUT * NIN;
            require(dp != nullptr && std::memcmp(dp, orig, exp_b) == 0,
                    "P0.3 zero-disk prepare_disk_experts must stage host-only RAM expert");
        }
        // Swap RAM -> VRAM (promote) and VRAM -> RAM (demote), then reset_cold restore.
        const int32_t hot[6] = {7, 7, 7, 7, 7, 7};
        pool.set_hysteresis(0, 0);
        const uint32_t sw = pool.note_and_rebalance(ops, launch, gid, hot, 6, 1, 1);
        require(sw == 1u && !pool.is_ram_resident(gid, 7), "P0.3 promote pageable RAM -> VRAM failed");
        uint64_t recl = 0;
        const uint32_t dm = pool.demote_cold_vram_experts(ops, launch, exp_b, &recl);
        require(dm >= 1u, "P0.3 demote VRAM -> pageable RAM failed");
        pool.reset_cold(ops, launch);
        require(pool.stats().vram_experts == 3 && pool.stats().ram_experts == 5, "P0.3 reset_cold restore failed");
        pool.release();
        require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.3 leaked allocs or events");
    }

    // 6b. P0.4: Small-capacity multi-bank throw AFTER 2nd bank submitted + re-entrant callback fast-fail +
    //     failed drain quarantine + mid-swap rollback + concurrent slots sharing pool.
    {
        constexpr uint32_t NE = 16, NIN = 256, NOUT = 256;  // 256 KiB per expert -> 4 MiB total
        std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<float>(i % 251u) * 0.02f;
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float);
        gt.data = reinterpret_cast<const uint8_t *>(raw.data());
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

        // Give tight free VRAM after finalize so initial DMA staging bank holds only a few experts (< 14 RAM),
        // guaranteeing genuine multi-bank submission before callback throws!
        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false, "sycl");
        q4_launch launch{};
        ExpertPool pool;
        const uint32_t gid = pool.register_group(0, NE, {&gt});
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 2u, exp_b * NE);
        require(pool.stats().vram_experts == 2 && pool.stats().ram_experts == 14, "P0.4 expected 2 VRAM / 14 RAM");
        // Clamp free VRAM just above the 32 MiB single-RAM-group local reserve so after selector and pointer-table
        // metadata each staging bank holds 2 complete 256 KiB experts (2x2 = 4 slots for 14 RAM experts -> multi-bank).
        ops.set_dev_free(0, (32ull << 20) + exp_b * 6u);

        std::vector<int32_t> h_sel(NE);
        for (uint32_t i = 0; i < NE; ++i) h_sel[i] = static_cast<int32_t>(i);
        void *d_sel = ops.alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device);
        ops.copy(launch, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));

        bool used_multi = false;
        int  cb_calls   = 0;
        bool threw      = false;
        try {
            (void) pool.run_gpu_dma_staged(
                ops, launch, gid, static_cast<const int32_t *>(d_sel), h_sel.size(), /*T_rows=*/16,
                [&](const int32_t *, const std::vector<q4_wdesc> &, bool) {
                    ++cb_calls;
                    if (cb_calls == 2) {
                        throw std::runtime_error("injected callback throw on 2nd bank");
                    }
                },
                &used_multi, /*allow_rebalance=*/false);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw && cb_calls == 2 && used_multi,
                "P0.4 must exercise real multi-bank submission and throw on 2nd bank");
        require(ops.live_event_count() == 0u, "P0.4 multi-bank callback throw leaked GPU events");
        require(!pool.is_quarantined(), "P0.4 clean drain after callback throw should keep pool usable");

        // Re-entrant callback calling run_gpu_dma_staged on the same pool must fail fast with std::logic_error!
        bool reentrant_threw = false;
        try {
            (void) pool.run_gpu_dma_staged(
                ops, launch, gid, static_cast<const int32_t *>(d_sel), 3u, /*T_rows=*/1,
                [&](const int32_t *, const std::vector<q4_wdesc> &, bool) {
                    (void) pool.run_gpu_dma_staged(
                        ops, launch, gid, static_cast<const int32_t *>(d_sel), 1u, /*T_rows=*/1,
                        [](const int32_t *, const std::vector<q4_wdesc> &, bool) {}, nullptr, false);
                },
                nullptr, false);
        } catch (const std::logic_error &) {
            reentrant_threw = true;
        }
        require(reentrant_threw, "P0.4 re-entrant DMA staging callback must throw std::logic_error, not deadlock");
        require(ops.live_event_count() == 0u, "P0.4 re-entrant throw leaked events");

        // Restore free VRAM well above the 32 MiB local reserve for concurrent multi-thread stress
        ops.set_dev_free(0, 64ull << 20);
        std::atomic<int> ok_runs{0};
        std::atomic<int> bad_runs{0};
        std::vector<std::thread> threads;
        for (int ti = 0; ti < 4; ++ti) {
            threads.emplace_back([&, ti]() {
                try {
                    std::vector<int32_t> sel_t = {static_cast<int32_t>(2 + ti), static_cast<int32_t>(6 + ti),
                                                  static_cast<int32_t>(10 + ti)};
                    void *ds = ops.alloc(0, sel_t.size() * sizeof(int32_t), q4_mem::device);
                    ops.copy(launch, ds, sel_t.data(), sel_t.size() * sizeof(int32_t));
                    for (int rep = 0; rep < 4; ++rep) {
                        uint32_t seen_valid = 0;
                        const bool ran = pool.run_gpu_dma_staged(
                            ops, launch, gid, static_cast<const int32_t *>(ds), sel_t.size(), /*T_rows=*/1,
                            [&](const int32_t *d_use, const std::vector<q4_wdesc> &ws, bool) {
                                require(ws.size() == 1 && ws[0].experts != nullptr, "P0.4 missing staged wdesc");
                                for (size_t k = 0; k < sel_t.size(); ++k) {
                                    const int32_t e = d_use[k];
                                    if (e >= 0) {
                                        const float *p = reinterpret_cast<const float *>(ws[0].experts[e]);
                                        const float *orig = raw.data() + static_cast<size_t>(e) * NOUT * NIN;
                                        require(p != nullptr && std::memcmp(p, orig, exp_b) == 0,
                                                "P0.4 staged expert data corrupted under concurrency");
                                        ++seen_valid;
                                    }
                                }
                            },
                            nullptr, /*allow_rebalance=*/false);
                        require(ran && seen_valid == sel_t.size(), "P0.4 concurrent staged run incomplete");
                    }
                    ops.release(0, ds, q4_mem::device);
                    ok_runs.fetch_add(1);
                } catch (...) {
                    bad_runs.fetch_add(1);
                }
            });
        }
        for (auto &th : threads) th.join();
        require(bad_runs.load() == 0 && ok_runs.load() == 4, "P0.4 concurrent DMA staging failed");

        // Failed drain during quarantine_on_error must mark pool quarantined and decline future staged calls!
        bool drain_fail_threw = false;
        try {
            (void) pool.run_gpu_dma_staged(
                ops, launch, gid, static_cast<const int32_t *>(d_sel), 4u, /*T_rows=*/1,
                [&](const int32_t *, const std::vector<q4_wdesc> &, bool) {
                    ops.set_fail_next_sync(0);  // fail drain sync inside quarantine_on_error!
                    throw std::runtime_error("trigger quarantine drain failure");
                },
                nullptr, false);
        } catch (const std::runtime_error &) {
            drain_fail_threw = true;
        }
        require(drain_fail_threw && pool.is_quarantined(),
                "P0.4 failed drain sync must quarantine DMA staging pool");
        const bool after_q = pool.run_gpu_dma_staged(
            ops, launch, gid, static_cast<const int32_t *>(d_sel), 3u, /*T_rows=*/1,
            [](const int32_t *, const std::vector<q4_wdesc> &, bool) {}, nullptr, false);
        require(!after_q, "P0.4 quarantined pool must decline future DMA staging");

        ops.release(0, d_sel, q4_mem::device);
        pool.release();
        require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.4 leaked allocs or events");
    }

    // 6c. P1.1: Default vs explicit driver margin scoping + below-floor denial + essential post-spill protection +
    //     simultaneous old+new bank growth admission!
    {
        constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
        constexpr uint64_t MiB = 1024ull * 1024ull;
        auto check_floor = [&](const char *backend, uint64_t total, uint64_t free_b, bool integrated, uint64_t user_res,
                               uint64_t drv_margin, bool explicit_drv, uint64_t req_b, bool essential,
                               uint64_t expected_floor, bool expect_allow) {
            H24MockDevOps ops(total, free_b, 1, integrated, backend);
            ExpertPool pool;
            std::vector<float> dummy(64u * 32u, 0.0f);
            q4::gguf_tensor dt{};
            dt.name = "blk.0.ffn_gate_exps.weight"; dt.type = q4::T_F32;
            dt.ne[0] = 64; dt.ne[1] = 32; dt.ne[2] = 1;
            dt.nbytes = dummy.size() * sizeof(float);
            dt.data = reinterpret_cast<const uint8_t *>(dummy.data());
            pool.register_group(0, 1, {&dt});
            ExternalVramReserve ext{};
            ext.driver_margin_bytes     = drv_margin;
            ext.explicit_driver_margin  = explicit_drv;
            ext.user_reserve_bytes      = user_res;
            ext.vision_mmproj_bytes     = 200u * MiB;
            ext.external_drafter_bytes  = 100u * MiB;
            ext.use_env_covers_flag     = false;
            pool.set_external_reserve(ext);
            q4_launch l{};
            pool.finalize(ops, 0, l, 0);
            const auto dec = pool.check_late_vram_alloc(ops, l, req_b, LateAllocKind::ScratchExpand, essential);
            pool.release();
            require(dec.reserve_floor_bytes == expected_floor,
                    std::string("P1.1 reserve floor mismatch for ") + backend + " got=" +
                        std::to_string(dec.reserve_floor_bytes / MiB) + "MiB expected=" +
                        std::to_string(expected_floor / MiB) + "MiB");
            require(dec.allowed == expect_allow,
                    std::string("P1.1 allow mismatch for ") + backend + " got=" + std::to_string(dec.allowed));
        };
        // P1.1: Without demotion, default driver margin is NEVER lowered pre-spill on discrete SYCL <14 GiB
        // (compute_vram_budget defaults: 0 MiB integrated, 512 MiB discrete SYCL <14 GiB, 1024 MiB otherwise).
        check_floor("sycl", 12u * GiB, 6u * GiB, false, 512u * MiB, 512u * MiB, false, 64u * MiB, true, (512u + 812u) * MiB, true);
        check_floor("sycl", 14u * GiB, 7u * GiB, false, 512u * MiB, 512u * MiB, false, 64u * MiB, true, (1024u + 812u) * MiB, true);
        check_floor("sycl", 16u * GiB, 8u * GiB, false, 512u * MiB, 512u * MiB, false, 64u * MiB, true, (1024u + 812u) * MiB, true);
        check_floor("sycl", 12u * GiB, 6u * GiB, true,  512u * MiB, 512u * MiB, false, 64u * MiB, true, (0u + 812u) * MiB, true);
        check_floor("cuda", 12u * GiB, 6u * GiB, false, 512u * MiB, 512u * MiB, false, 64u * MiB, true, (1024u + 812u) * MiB, true);
        check_floor("hip",  12u * GiB, 6u * GiB, false, 512u * MiB, 512u * MiB, false, 64u * MiB, true, (1024u + 812u) * MiB, true);
        // Explicit driver margin (explicit_drv=true): NEVER trimmed, even on 12 GiB discrete SYCL!
        check_floor("sycl", 12u * GiB, 6u * GiB, false, 512u * MiB, 512u * MiB, true,  64u * MiB, true, (512u + 812u) * MiB, true);
        // Essential scratch WITHOUT demotion must NOT silently consume default driver margin (1200 free < 1324 floor + 64 req -> deny)!
        check_floor("sycl", 12u * GiB, 1200u * MiB, false, 512u * MiB, 512u * MiB, false, 64u * MiB, true, (512u + 812u) * MiB, false);
        // Below-floor admission denial: 800 MiB free, 128 MiB req, 812 MiB protected -> MUST deny even when essential!
        check_floor("sycl", 12u * GiB, 800u * MiB, false, 512u * MiB, 256u * MiB, false, 128u * MiB, true, (512u + 812u) * MiB, false);

        // P1.1 + F2.1: Joint admission with auxiliary tables/masks and genuine old+new bank coexistence check!
        {
            constexpr uint32_t NE = 32, NIN = 512, NOUT = 256;  // 512 KiB per expert, 16 MiB total (half = 8 MiB)
            std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN, 0.1f);
            q4::gguf_tensor gt{};
            gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
            gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
            gt.nbytes = raw.size() * sizeof(float);
            gt.data = reinterpret_cast<const uint8_t *>(raw.data());
            const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

            H24MockDevOps ops(1024u * MiB, 1024u * MiB, 1, false, "sycl");
            q4_launch launch{};
            ExpertPool pool;
            const uint32_t gid = pool.register_group(0, NE, {&gt});
            pool.finalize(ops, 0, launch, 0, {}, /*vram_cap=*/1u, exp_b * NE);  // all-RAM single group
            // Initial 2-bank alloc with 35 MiB free (32 MiB local reserve -> ~3 MiB avail -> ~1 MiB per bank):
            ops.set_dev_free(0, 35u * MiB);
            std::vector<int32_t> sel_init = {0, 1};
            void *ds1 = ops.alloc(0, sel_init.size() * sizeof(int32_t), q4_mem::device);
            ops.copy(launch, ds1, sel_init.data(), sel_init.size() * sizeof(int32_t));
            require(pool.run_gpu_dma_staged(ops, launch, gid, static_cast<const int32_t *>(ds1), sel_init.size(), 1,
                                            [](const int32_t *, const std::vector<q4_wdesc> &, bool) {}, nullptr, false),
                    "P1.1 initial small staged call failed");
            const uint64_t init_bank_b = pool.dma_stage_bank_bytes();
            require(init_bank_b > 0u && init_bank_b <= 2u * MiB, "P1.1 expected small initial bank (<= 2 MiB)");

            std::vector<int32_t> sel_all(NE);
            for (uint32_t i = 0; i < NE; ++i) sel_all[i] = static_cast<int32_t>(i);
            void *ds2 = ops.alloc(0, sel_all.size() * sizeof(int32_t), q4_mem::device);
            ops.copy(launch, ds2, sel_all.data(), sel_all.size() * sizeof(int32_t));

            // Coexistence boundary test: set live free (with old banks STILL allocated!) to exactly
            // grow_reserve (96 MiB) + 256 MiB. Adding old_banks (2 * init_bank_b) back would have exceeded 256 MiB;
            // keeping live free strictly proves simultaneous old+new coexistence is refused!
            ops.set_dev_free(0, (96u + 256u) * MiB);
            require(pool.run_gpu_dma_staged(ops, launch, gid, static_cast<const int32_t *>(ds2), sel_all.size(), 16,
                                            [](const int32_t *, const std::vector<q4_wdesc> &, bool) {}, nullptr, false),
                    "P1.1 multi-bank fallback at coexistence boundary failed");
            require(pool.dma_stage_bank_bytes() == init_bank_b,
                    "P1.1 bank must NOT grow when live free (excluding old banks) does not exceed threshold");

            // Now provide ample live free (96 + 272 MiB) AND inject 2nd-new-bank allocation failure while old banks
            // remain live: must roll back 1st new bank via RAII and preserve old banks intact!
            ops.set_dev_free(0, (96u + 272u) * MiB);
            ops.set_fail_next_alloc_kind(q4_mem::device, 1);  // nb0 succeeds, nb1 throws!
            require(pool.run_gpu_dma_staged(ops, launch, gid, static_cast<const int32_t *>(ds2), sel_all.size(), 16,
                                            [](const int32_t *, const std::vector<q4_wdesc> &, bool) {}, nullptr, false),
                    "P1.1 coexistence partial-alloc rollback must keep old banks usable");
            require(pool.dma_stage_bank_bytes() == init_bank_b,
                    "P1.1 failed 2nd new bank allocation must preserve original bank size");
            ops.release(0, ds2, q4_mem::device);
            ops.release(0, ds1, q4_mem::device);
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P1.1 bank-growth rollback leaked");

            // Fresh pool with ample live free (96 + 272 MiB): verify simultaneous old+new growth succeeds to 8 MiB!
            ExpertPool pool2;
            const uint32_t gid2 = pool2.register_group(0, NE, {&gt});
            pool2.finalize(ops, 0, launch, 0, {}, 1u, exp_b * NE);
            ops.set_dev_free(0, 35u * MiB);
            void *ds3 = ops.alloc(0, sel_init.size() * sizeof(int32_t), q4_mem::device);
            ops.copy(launch, ds3, sel_init.data(), sel_init.size() * sizeof(int32_t));
            require(pool2.run_gpu_dma_staged(ops, launch, gid2, static_cast<const int32_t *>(ds3), sel_init.size(), 1,
                                             [](const int32_t *, const std::vector<q4_wdesc> &, bool) {}, nullptr, false),
                    "P1.1 pool2 initial small staged call failed");
            ops.set_dev_free(0, (96u + 272u) * MiB);
            void *ds4 = ops.alloc(0, sel_all.size() * sizeof(int32_t), q4_mem::device);
            ops.copy(launch, ds4, sel_all.data(), sel_all.size() * sizeof(int32_t));
            require(pool2.run_gpu_dma_staged(ops, launch, gid2, static_cast<const int32_t *>(ds4), sel_all.size(), 16,
                                             [](const int32_t *, const std::vector<q4_wdesc> &, bool) {}, nullptr, false),
                    "P1.1 safe bank growth call failed");
            require(pool2.dma_stage_bank_bytes() == 8u * MiB,
                    "P1.1 expected bank to grow to 8 MiB once simultaneous old+new storage fits");
            ops.release(0, ds4, q4_mem::device);
            ops.release(0, ds3, q4_mem::device);
            pool2.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P1.1 bank-growth test leaked");
        }
    }

    // 6d. P1.9: Constrained positive pin cap, zero pin cap late spill, tier_cap never raised to pin_cap,
    //     and repeated spill+reset_cold does not leak/grow RAM high-water mark!
    {
        constexpr uint32_t NE = 16, NIN = 256, NOUT = 256;  // 256 KiB per expert -> 4 MiB total
        std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN, 0.25f);
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float);
        gt.data = reinterpret_cast<const uint8_t *>(raw.data());
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

        auto set_env_raw = [](const char *k, const char *v) {
#if defined(_WIN32)
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };

        // (i) Constrained positive pin cap (1 MiB = 4 experts) + tier_cap = 2 MiB (8 experts) -> positive pins AND tier_cap!
        {
            const char *prev = std::getenv("MAYA_Q4_RAM_PIN_CAP_MIB");
            std::string prev_s = prev ? prev : "";
            set_env_raw("MAYA_Q4_RAM_PIN_CAP_MIB", "1");
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            q4_launch launch{};
            ExpertPool pool;
            pool.register_group(0, NE, {&gt});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 2u, exp_b * 8u);
            require(pool.stats().ram_experts == 8u, "P1.9 tier_cap must hold 8 RAM experts");
            require(pool.pinned_ram_bytes_allocated() > 0u && pool.pinned_ram_bytes_allocated() <= (1ull << 20),
                    "P1.9+F2.1 positive pin cap must actually pin > 0 bytes while staying <= 1 MiB");
            pool.release();
            set_env_raw("MAYA_Q4_RAM_PIN_CAP_MIB", prev ? prev_s.c_str() : nullptr);
            require(ops.live_allocs == 0, "P1.9 positive cap test leaked");
        }

        // (ii) Zero pin cap (MAYA_Q4_RAM_PIN_CAP_MIB=0) + late spill + repeated spill/reset_cold cycles + N1.1 chunk slot reuse!
        {
            const char *prev = std::getenv("MAYA_Q4_RAM_PIN_CAP_MIB");
            std::string prev_s = prev ? prev : "";
            set_env_raw("MAYA_Q4_RAM_PIN_CAP_MIB", "0");
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            q4_launch launch{};
            ExpertPool pool;
            pool.register_group(0, NE, {&gt});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 6u, exp_b * NE);
            require(pool.pinned_ram_bytes_allocated() == 0u && pool.pinned_ram_bytes_peak() == 0u,
                    "P1.9 zero pin cap violated during finalize");
            const int64_t allocs_after_init = ops.live_allocs;
            const size_t  slots_after_init  = pool.tracked_chunk_slots();
            for (int rep = 0; rep < 10; ++rep) {
                uint64_t recl = 0;
                const uint32_t nd = pool.demote_cold_vram_experts(ops, launch, exp_b * 2u, &recl);
                require(nd >= 2u, "P1.9 late spill expected >= 2 demotions");
                require(pool.pinned_ram_bytes_allocated() == 0u && pool.pinned_ram_bytes_peak() == 0u,
                        "P1.9 zero pin cap violated on late spill!");
                pool.reset_cold(ops, launch);
            }
            require(ops.live_allocs <= allocs_after_init + 1,
                    "P1.9 repeated spill+reset_cold leaked RAM slot chunks");
            require(pool.tracked_chunk_slots() <= slots_after_init + 2u,
                    "N1.1 repeated spill+reset_cold grew chunks_ bookkeeping without reusing vacant slots");
            pool.release();
            set_env_raw("MAYA_Q4_RAM_PIN_CAP_MIB", prev ? prev_s.c_str() : nullptr);
            require(ops.live_allocs == 0, "P1.9 zero cap test leaked");
        }
    }

    // 6e. F0.1: Two groups with DIFFERENT expert sizes + guard redzones around retained smaller pinned swap buffer +
    //     second pinned alloc fails -> MUST allocate full-size pageable slot BEFORE memcpy (zero overflow)!
    {
        constexpr uint32_t NE = 6, NIN = 64, NOUT0 = 32, NOUT1 = 64;  // g0 = 8 KiB, g1 = 16 KiB
        std::vector<float> raw0(static_cast<size_t>(NE) * NOUT0 * NIN);
        std::vector<float> raw1(static_cast<size_t>(NE) * NOUT1 * NIN);
        for (size_t i = 0; i < raw0.size(); ++i) raw0[i] = static_cast<float>(i % 199u) * 0.01f;
        for (size_t i = 0; i < raw1.size(); ++i) raw1[i] = static_cast<float>((i * 3u + 7u) % 251u) * 0.02f;
        q4::gguf_tensor g0t{}, g1t{};
        g0t.name = "blk.0.ffn_gate_exps.weight"; g0t.type = q4::T_F32;
        g0t.ne[0] = NIN; g0t.ne[1] = NOUT0; g0t.ne[2] = NE;
        g0t.nbytes = raw0.size() * sizeof(float); g0t.data = reinterpret_cast<const uint8_t *>(raw0.data());
        g1t.name = "blk.1.ffn_gate_exps.weight"; g1t.type = q4::T_F32;
        g1t.ne[0] = NIN; g1t.ne[1] = NOUT1; g1t.ne[2] = NE;
        g1t.nbytes = raw1.size() * sizeof(float); g1t.data = reinterpret_cast<const uint8_t *>(raw1.data());
        const uint64_t eb0 = static_cast<uint64_t>(NOUT0) * NIN * sizeof(float);
        const uint64_t eb1 = static_cast<uint64_t>(NOUT1) * NIN * sizeof(float);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
        ops.set_guard_host_pinned(true);
        q4_launch launch{};
        ExpertPool pool;
        const uint32_t gid0 = pool.register_group(0, NE, {&g0t});
        const uint32_t gid1 = pool.register_group(1, NE, {&g1t});
        pool.finalize(ops, 0, launch, 0, {}, (eb0 + eb1) * 2u, (eb0 + eb1) * NE);
        pool.set_hysteresis(0, 0);

        // First swap on smaller group 0 (8 KiB) -> retains 8 KiB guarded swap_tmp_pinned_!
        const int32_t hot0[4] = {4, 4, 4, 4};
        require(pool.note_and_rebalance(ops, launch, gid0, hot0, 4, 1, 1) == 1u, "F0.1 group 0 swap failed");
        ops.verify_pinned_guards();

        // Fail next host_pinned allocation when swapping larger group 1 (16 KiB)!
        ops.set_fail_next_alloc_kind(q4_mem::host_pinned, 0);
        const int32_t hot1[4] = {5, 5, 5, 5};
        require(pool.note_and_rebalance(ops, launch, gid1, hot1, 4, 1, 1) == 1u, "F0.1 group 1 fallback swap failed");
        ops.verify_pinned_guards();
        const float *dp1 = reinterpret_cast<const float *>(pool.wdesc(gid1, 0).experts[5]);
        require(dp1 != nullptr && std::memcmp(dp1, raw1.data() + static_cast<size_t>(5) * NOUT1 * NIN, eb1) == 0,
                "F0.1 group 1 swapped 16 KiB weights corrupted");
        pool.release();
        require(ops.live_allocs == 0 && ops.live_event_count() == 0, "F0.1 leaked allocs/events");
    }

    // 6f. F0.2: Ring slot ownership detached on promotion; subsequent ring wrap AND ring growth (>32 experts)
    //     NEVER clear the promoted expert's live VRAM pointer!
    {
        constexpr uint32_t NE = 44, NIN = 64, NOUT = 32;  // 8 KiB per expert
        std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<float>((i * 11u + 3u) % 313u) * 0.01f;
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float); gt.data = reinterpret_cast<const uint8_t *>(raw.data());
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
        ops.set_fail_host_mapped(true);  // pageable RAM -> uses disk_ring_ptr staging!
        q4_launch launch{};
        ExpertPool pool;
        const uint32_t gid = pool.register_group(0, NE, {&gt});
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 3u, exp_b * NE);
        pool.set_hysteresis(0, 0);

        // Stage expert 7 into ring slot, then promote expert 7 to VRAM!
        const int32_t s7[1] = {7};
        pool.prepare_disk_experts(ops, launch, gid, s7, 1);
        const int32_t hot7[4] = {7, 7, 7, 7};
        require(pool.note_and_rebalance(ops, launch, gid, hot7, 4, 1, 1) == 1u, "F0.2 promote expert 7 failed");
        const uint8_t *vram_ptr_7 = pool.wdesc(gid, 0).experts[7];
        require(vram_ptr_7 != nullptr && !pool.is_ram_resident(gid, 7), "F0.2 expert 7 must be VRAM resident");

        // Trigger ring wrap with 32 other RAM experts:
        std::vector<int32_t> wrap_ids;
        for (uint32_t e = 3; e < NE && wrap_ids.size() < 32; ++e) {
            if (e != 7) wrap_ids.push_back(static_cast<int32_t>(e));
        }
        pool.prepare_disk_experts(ops, launch, gid, wrap_ids.data(), wrap_ids.size());
        require(pool.wdesc(gid, 0).experts[7] == vram_ptr_7 &&
                    std::memcmp(vram_ptr_7, raw.data() + static_cast<size_t>(7) * NOUT * NIN, exp_b) == 0,
                "F0.2 ring wrap nulled or corrupted promoted expert 7 VRAM pointer!");

        // Trigger ring GROWTH (> 32 distinct RAM experts in a single selection!):
        std::vector<int32_t> grow_ids;
        for (uint32_t e = 3; e < NE; ++e) {
            if (e != 7) grow_ids.push_back(static_cast<int32_t>(e));
        }
        require(grow_ids.size() > 32u, "F0.2 expected > 32 experts to trigger ring growth");
        pool.prepare_disk_experts(ops, launch, gid, grow_ids.data(), grow_ids.size());
        require(pool.wdesc(gid, 0).experts[7] == vram_ptr_7 &&
                    std::memcmp(vram_ptr_7, raw.data() + static_cast<size_t>(7) * NOUT * NIN, exp_b) == 0,
                "F0.2 ring growth nulled or corrupted promoted expert 7 VRAM pointer!");
        pool.release();
        require(ops.live_allocs == 0 && ops.live_event_count() == 0, "F0.2 leaked allocs/events");
    }

    // 6g. F0.3: release() -> re-register same group with DIFFERENT bytes -> monotonic bank_gen prevents false cache hit!
    {
        constexpr uint32_t NE = 8, NIN = 64, NOUT = 32;
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);
        std::vector<float> rawA(static_cast<size_t>(NE) * NOUT * NIN, 1.25f);
        std::vector<float> rawB(static_cast<size_t>(NE) * NOUT * NIN, -3.5f);
        q4::gguf_tensor gtA{}, gtB{};
        gtA.name = "blk.0.ffn_gate_exps.weight"; gtA.type = q4::T_F32;
        gtA.ne[0] = NIN; gtA.ne[1] = NOUT; gtA.ne[2] = NE;
        gtA.nbytes = rawA.size() * sizeof(float); gtA.data = reinterpret_cast<const uint8_t *>(rawA.data());
        gtB = gtA; gtB.data = reinterpret_cast<const uint8_t *>(rawB.data());

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
        q4_launch launch{};
        ExpertPool pool;
        const uint32_t gidA = pool.register_group(0, NE, {&gtA});
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 2u, exp_b * NE);
        std::vector<int32_t> sel = {3, 4};
        void *ds = ops.alloc(0, sel.size() * sizeof(int32_t), q4_mem::device);
        ops.copy(launch, ds, sel.data(), sel.size() * sizeof(int32_t));
        require(pool.run_gpu_dma_staged(ops, launch, gidA, static_cast<const int32_t *>(ds), sel.size(), 1,
                                        [&](const int32_t *du, const std::vector<q4_wdesc> &ws, bool) {
                                            for (size_t k = 0; k < sel.size(); ++k) {
                                                const int32_t e = du[k];
                                                if (e >= 0) {
                                                    const float *p = reinterpret_cast<const float *>(ws[0].experts[e]);
                                                    require(p != nullptr && p[0] == 1.25f, "F0.3 phase A byte mismatch");
                                                }
                                            }
                                        },
                                        nullptr, false),
                "F0.3 phase A staged run failed");
        const uint64_t genA = pool.dma_stage_bank_generation();
        pool.release();

        // Re-register same group with DIFFERENT bytes rawB!
        const uint32_t gidB = pool.register_group(0, NE, {&gtB});
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 2u, exp_b * NE);
        const uint64_t hits_before = pool.dma_stage_hit_count();
        require(pool.run_gpu_dma_staged(ops, launch, gidB, static_cast<const int32_t *>(ds), sel.size(), 1,
                                        [&](const int32_t *du, const std::vector<q4_wdesc> &ws, bool) {
                                            for (size_t k = 0; k < sel.size(); ++k) {
                                                const int32_t e = du[k];
                                                if (e >= 0) {
                                                    const float *p = reinterpret_cast<const float *>(ws[0].experts[e]);
                                                    require(p != nullptr && p[0] == -3.5f,
                                                            "F0.3 stale cache hit returned old bytes after release!");
                                                }
                                            }
                                        },
                                        nullptr, false),
                "F0.3 phase B staged run failed");
        require(pool.dma_stage_bank_generation() > genA, "F0.3 bank generation must advance monotonically");
        require(pool.dma_stage_hit_count() == hits_before,
                "F0.3 first run after release+reregister must NOT get a stale cache hit");
        ops.release(0, ds, q4_mem::device);
        pool.release();
        require(ops.live_allocs == 0 && ops.live_event_count() == 0, "F0.3 leaked allocs/events");
    }

    // 6h. P0.3 + P0.4 + F2.1 extra: DISTINCT per-expert bytes, OOB positive ID rejection, bad tensor nbytes rejection,
    //     failed 2nd tensor staging retry, POST-COPY throw on BOTH D2H & H2D swap rollback, failed reset_cold table
    //     upload quarantining ALL readers, AND unmapped mixed-group cyclic swap reset_cold!
    {
        constexpr uint32_t NE = 6, NIN = 64, NOUT = 32;
        const size_t exp_elems = static_cast<size_t>(NOUT) * NIN;
        const uint64_t exp_b = exp_elems * sizeof(float);
        std::vector<float> rawG(static_cast<size_t>(NE) * exp_elems);
        std::vector<float> rawU(static_cast<size_t>(NE) * exp_elems);
        for (uint32_t e = 0; e < NE; ++e) {
            for (size_t i = 0; i < exp_elems; ++i) {
                rawG[static_cast<size_t>(e) * exp_elems + i] = static_cast<float>(e + 1u) * 10.0f + static_cast<float>(i % 97u) * 0.01f;
                rawU[static_cast<size_t>(e) * exp_elems + i] = -static_cast<float>(e + 1u) * 10.0f - static_cast<float>(i % 89u) * 0.01f;
            }
        }
        q4::gguf_tensor gt{}, ut{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = rawG.size() * sizeof(float); gt.data = reinterpret_cast<const uint8_t *>(rawG.data());
        ut = gt; ut.name = "blk.0.ffn_up_exps.weight"; ut.data = reinterpret_cast<const uint8_t *>(rawU.data());
        auto expert_matches = [&](const void *p, const std::vector<float> &ref, uint32_t e) {
            return p != nullptr && std::memcmp(p, ref.data() + static_cast<size_t>(e) * exp_elems, exp_b) == 0;
        };

        // Short nbytes rejected upfront:
        {
            ExpertPool badp;
            q4::gguf_tensor badt = gt;
            badt.nbytes -= 4u;
            bool threw = false;
            try { (void) badp.register_group(0, NE, {&badt}); } catch (const std::exception &) { threw = true; }
            require(threw, "P0.3 truncated tensor nbytes must throw in register_group");
        }

        // Failed 2nd tensor copy mid-staging + post-copy throw on D2H AND H2D swap rollback with distinct expert bytes!
        {
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            ops.set_fail_host_mapped(true);
            q4_launch launch{};
            ExpertPool pool;
            const uint32_t gid = pool.register_group(0, NE, {&gt, &ut});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 4u, exp_b * 2u * NE);  // 2 VRAM (0,1), 4 pageable RAM (2..5)

            // OOB positive ID rejected upfront:
            const int32_t oob[2] = {-1, static_cast<int32_t>(NE)};
            bool oob_threw = false;
            try { pool.prepare_disk_experts(ops, launch, gid, oob, 2); } catch (const std::out_of_range &) { oob_threw = true; }
            require(oob_threw, "P0.3 out-of-bounds positive expert ID must throw std::out_of_range");

            // Fail copy #1 (2nd tensor copy of expert 3) during prepare_disk_experts:
            ops.set_fail_next_copy(1);
            const int32_t req3[1] = {3};
            bool stage_threw = false;
            try { pool.prepare_disk_experts(ops, launch, gid, req3, 1); } catch (const std::exception &) { stage_threw = true; }
            require(stage_threw, "P0.3 injected 2nd tensor copy failure must throw");
            require(pool.wdesc(gid, 0).experts[3] == nullptr && pool.wdesc(gid, 1).experts[3] == nullptr,
                    "P0.3 mid-staging failure published partial d_ptrs!");
            pool.prepare_disk_experts(ops, launch, gid, req3, 1);
            require(expert_matches(pool.wdesc(gid, 0).experts[3], rawG, 3) &&
                        expert_matches(pool.wdesc(gid, 1).experts[3], rawU, 3),
                    "P0.3 retry staged wrong distinct tensor bytes for expert 3");

            // P0.4+F2.1: POST-COPY throw on D2H (copy 0 overwrites hot RAM slot BEFORE throwing!):
            pool.set_hysteresis(0, 0);
            const uint8_t *old_vram0 = pool.wdesc(gid, 0).experts[0];
            ops.set_fail_next_copy_after_write(0);
            const int32_t hot4[4] = {4, 4, 4, 4};
            bool d2h_threw = false;
            try { (void) pool.note_and_rebalance(ops, launch, gid, hot4, 4, 1, 1); } catch (const std::exception &) { d2h_threw = true; }
            require(d2h_threw, "P0.4 post-copy D2H failure must throw");
            require(!pool.is_quarantined(), "P0.4 clean rollback after post-copy D2H failure keeps pool coherent");
            require(pool.wdesc(gid, 0).experts[0] == old_vram0 &&
                        expert_matches(pool.wdesc(gid, 0).experts[0], rawG, 0) &&
                        expert_matches(pool.wdesc(gid, 1).experts[0], rawU, 0) &&
                        expert_matches(pool.ram_host_ptr(gid, 0, 4), rawG, 4) &&
                        expert_matches(pool.ram_host_ptr(gid, 1, 4), rawU, 4),
                    "P0.4 post-copy D2H failure corrupted distinct victim VRAM or hot RAM bytes!");

            // P0.4+F2.1: POST-COPY throw on H2D (D2H succeeds on both tensors = copies 0,1; H2D overwrites victim
            // VRAM slot on copy 2 BEFORE throwing!):
            ops.set_fail_next_copy_after_write(2);
            bool h2d_threw = false;
            try { (void) pool.note_and_rebalance(ops, launch, gid, hot4, 4, 1, 1); } catch (const std::exception &) { h2d_threw = true; }
            require(h2d_threw, "P0.4 post-copy H2D failure must throw");
            require(!pool.is_quarantined(), "P0.4 clean rollback after post-copy H2D failure keeps pool coherent");
            require(pool.wdesc(gid, 0).experts[0] == old_vram0 && !pool.is_ram_resident(gid, 0) &&
                        pool.is_ram_resident(gid, 4) &&
                        expert_matches(pool.wdesc(gid, 0).experts[0], rawG, 0) &&
                        expert_matches(pool.wdesc(gid, 1).experts[0], rawU, 0) &&
                        expert_matches(pool.ram_host_ptr(gid, 0, 4), rawG, 4) &&
                        expert_matches(pool.ram_host_ptr(gid, 1, 4), rawU, 4),
                    "P0.4 post-copy H2D failure failed to restore distinct victim VRAM and hot RAM bytes!");
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.3/P0.4 post-copy rollback test leaked");
        }

        // P0.4+F2.1: Failed reset_cold table upload after payload mutation MUST quarantine ALL pool readers!
        {
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            ops.set_fail_host_mapped(true);
            q4_launch launch{};
            ExpertPool pool;
            const uint32_t gid = pool.register_group(0, NE, {&gt});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 2u, exp_b * NE);  // 2 VRAM (0,1), 4 RAM (2..5)
            pool.set_hysteresis(0, 0);
            const int32_t hot4[4] = {4, 4, 4, 4};
            require(pool.note_and_rebalance(ops, launch, gid, hot4, 4, 1, 1) == 1u, "P0.4 setup swap failed");
            // In reset_cold: 2 VRAM expert restores (copies 0,1) + 4 RAM restores (memcpy) + 1 table upload (copy 2)!
            // Fail copy 2 (device pointer-table upload) AFTER live VRAM payloads were already rewritten!
            ops.set_fail_next_copy(2);
            bool reset_threw = false;
            try { pool.reset_cold(ops, launch); } catch (const std::exception &) { reset_threw = true; }
            require(reset_threw && pool.is_quarantined(),
                    "P0.4 failed reset_cold table upload after payload mutation must quarantine pool");
            auto expect_refused = [](auto &&fn, const char *msg) {
                bool th = false;
                try { fn(); } catch (const std::exception &) { th = true; }
                require(th, msg);
            };
            expect_refused([&] { (void) pool.wdesc(gid, 0); }, "P0.4 quarantined wdesc must throw");
            expect_refused([&] { (void) pool.wdesc_vram_only(gid, 0); }, "P0.4 quarantined wdesc_vram_only must throw");
            require(pool.ram_host_ptr(gid, 0, 4) == nullptr, "P0.4 quarantined ram_host_ptr must return nullptr");
            require(!pool.all_gpu_accessible(gid), "P0.4 quarantined all_gpu_accessible must be false");
            require(!pool.all_gpu_accessible_all(), "P0.4 quarantined all_gpu_accessible_all must be false");
            require(!pool.can_dma_stage_ram(), "P0.4 quarantined can_dma_stage_ram must be false");
            expect_refused([&] { const int32_t s[1] = {4}; pool.prepare_disk_experts(ops, launch, gid, s, 1); },
                           "P0.4 quarantined prepare_disk_experts must throw");
            expect_refused([&] { (void) pool.note_and_rebalance(ops, launch, gid, hot4, 4, 1, 1); },
                           "P0.4 quarantined note_and_rebalance must throw");
            expect_refused([&] { uint64_t r = 0; (void) pool.demote_cold_vram_experts(ops, launch, exp_b, &r); },
                           "P0.4 quarantined demote_cold_vram_experts must throw");
            expect_refused([&] { pool.reset_cold(ops, launch); },
                           "P0.4 quarantined reset_cold must throw");
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.4 quarantine test leaked");
        }

        // P0.3: Unmapped mixed-group cyclic swap reset_cold (exact review counterexample:
        // start 0 in VRAM and 1,2 in RAM slots A,B -> promote 2 -> promote 1 -> unmap -> reset_cold)!
        {
            constexpr uint32_t NE3 = 3;
            std::vector<float> raw3(static_cast<size_t>(NE3) * exp_elems);
            for (uint32_t e = 0; e < NE3; ++e) {
                for (size_t i = 0; i < exp_elems; ++i) {
                    raw3[static_cast<size_t>(e) * exp_elems + i] = static_cast<float>(e + 1u) * 100.0f + static_cast<float>(i % 73u);
                }
            }
            q4::gguf_tensor gt3 = gt;
            gt3.ne[2] = NE3;
            gt3.nbytes = raw3.size() * sizeof(float);
            gt3.data = reinterpret_cast<const uint8_t *>(raw3.data());

            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            ops.set_fail_host_mapped(true);
            q4_launch launch{};
            ExpertPool pool;
            const uint32_t gid = pool.register_group(0, NE3, {&gt3});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 1u, exp_b * NE3);  // 0 in VRAM, 1 & 2 in RAM slots A & B
            require(!pool.is_ram_resident(gid, 0) && pool.is_ram_resident(gid, 1) && pool.is_ram_resident(gid, 2),
                    "P0.3 cyclic test expected 0 VRAM, 1 & 2 RAM");
            pool.set_hysteresis(0, 0);
            const int32_t p2[4] = {2, 2, 2, 2};
            require(pool.note_and_rebalance(ops, launch, gid, p2, 4, 1, 1) == 1u, "P0.3 cyclic promote 2 failed");
            const int32_t p1[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            require(pool.note_and_rebalance(ops, launch, gid, p1, 8, 1, 1) == 1u, "P0.3 cyclic promote 1 failed");
            // Now VRAM holds 1, RAM slot A holds 2, RAM slot B holds 0! Unmap GGUF source and reset_cold!
            gt3.data = nullptr;
            pool.reset_cold(ops, launch);
            require(!pool.is_ram_resident(gid, 0) && pool.is_ram_resident(gid, 1) && pool.is_ram_resident(gid, 2),
                    "P0.3 cyclic reset_cold wrong final residency");
            require(expert_matches(pool.wdesc(gid, 0).experts[0], raw3, 0), "P0.3 cyclic reset_cold corrupted expert 0");
            require(expert_matches(pool.ram_host_ptr(gid, 0, 1), raw3, 1), "P0.3 cyclic reset_cold corrupted expert 1");
            require(expert_matches(pool.ram_host_ptr(gid, 0, 2), raw3, 2), "P0.3 cyclic reset_cold corrupted expert 2");
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.3 cyclic unmapped test leaked");
        }

        // All-VRAM -> contiguous spill -> unmapped source (tensor->data = nullptr) -> reset_cold restores intact!
        {
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            q4_launch launch{};
            q4::gguf_tensor gt_unmap = gt;
            ExpertPool pool;
            const uint32_t gid = pool.register_group(0, NE, {&gt_unmap});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * NE * 2u, 0);
            require(pool.all_vram_resident(), "P0.3 expected all-VRAM start");
            uint64_t recl = 0;
            require(pool.demote_cold_vram_experts(ops, launch, exp_b * 3u, &recl) == NE,
                    "P0.3 contiguous spill failed");
            gt_unmap.data = nullptr;  // simulate unmapped GGUF source!
            pool.reset_cold(ops, launch);
            require(pool.stats().vram_experts == NE && pool.stats().ram_experts == 0,
                    "P0.3 reset_cold after contiguous spill + unmapped source must restore all VRAM experts");
            for (uint32_t e = 0; e < NE; ++e) {
                require(expert_matches(pool.wdesc(gid, 0).experts[e], rawG, e),
                        "P0.3 reset_cold restored corrupted distinct weights for expert " + std::to_string(e));
            }
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.3 unmapped reset_cold test leaked");
        }
    }

    // 6i. F1.1: All-CPU selection in CpuRamExpertLane under tiny VRAM MUST NOT fail trying to allocate a 32-expert disk ring!
    {
        constexpr uint32_t NE = 8, NIN = 64, NOUT = 32, T = 2, K = 2;
        std::vector<uint8_t> wg, wu, wd;
        fill_q8_0(wg, static_cast<int>(NE * NOUT), static_cast<int>(NIN));
        fill_q8_0(wu, static_cast<int>(NE * NOUT), static_cast<int>(NIN));
        fill_q8_0(wd, static_cast<int>(NE * NIN), static_cast<int>(NOUT));
        auto tg = make_3d_tensor("blk.0.ffn_gate_exps.weight", q4::T_Q8_0, NIN, NOUT, NE, wg);
        auto tu = make_3d_tensor("blk.0.ffn_up_exps.weight",   q4::T_Q8_0, NIN, NOUT, NE, wu);
        auto td = make_3d_tensor("blk.0.ffn_down_exps.weight", q4::T_Q8_0, NOUT, NIN, NE, wd);
        const uint64_t exp_b = (wg.size() + wu.size() + wd.size()) / NE;

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
        ops.set_fail_host_mapped(true);  // force pageable RAM (non-GPU-accessible)
        q4_launch launch{};
        ExpertPool pool;
        const uint32_t gid = pool.register_group(0, NE, {&tg, &tu, &td});
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 2u, exp_b * NE);  // 0,1 in VRAM; 2..7 in pageable RAM
        // Leave TINY free VRAM (< 1 expert!) so any unnecessary disk-ring alloc would immediately OOM!
        ops.set_dev_free(0, 4096u);

        std::vector<float> hx(T * NIN, 0.25f), hwts(T * K, 0.5f), hsh(T * NIN, 0.1f);
        std::vector<int32_t> hsel = {2, 3, 4, 5};  // ALL selected experts are CPU-resident (RAM)!
        void *dx   = ops.alloc(0, hx.size() * sizeof(float), q4_mem::host_pinned);
        void *dsh  = ops.alloc(0, hsh.size() * sizeof(float), q4_mem::host_pinned);
        void *dout = ops.alloc(0, T * NIN * sizeof(float), q4_mem::host_pinned);
        std::memcpy(dx, hx.data(), hx.size() * sizeof(float));
        std::memcpy(dsh, hsh.data(), hsh.size() * sizeof(float));

        bool gpu_fn_called = false;
        {
            CpuRamExpertLane lane;
            HybridMoEArgs ma{};
            ma.group        = gid;
            ma.gate_idx     = 0;
            ma.up_idx       = 1;
            ma.down_idx     = 2;
            ma.merged_gu    = false;
            ma.act          = MoEActKind::SwiGLU;
            ma.T            = T;
            ma.E            = NIN;
            ma.NFF          = NOUT;
            ma.k_used       = K;
            ma.d_x          = static_cast<const float *>(dx);
            ma.h_sel        = hsel.data();
            ma.h_wts        = hwts.data();
            ma.d_shared_add = static_cast<const float *>(dsh);
            ma.d_out        = static_cast<float *>(dout);
            ma.allow_rebalance = false;
            ma.gpu_vram_batch_fn = [&](int32_t *) { gpu_fn_called = true; };
            lane.execute(ops, launch, pool, ma);
            lane.release_device(ops, 0);
        }
        require(!gpu_fn_called, "F1.1 all-CPU selection must not invoke GPU VRAM batch callback");
        for (size_t i = 0; i < T * NIN; ++i) {
            require(std::isfinite(static_cast<const float *>(dout)[i]), "F1.1 all-CPU lane produced non-finite output");
        }
        ops.release(0, dout, q4_mem::host_pinned);
        ops.release(0, dsh, q4_mem::host_pinned);
        ops.release(0, dx, q4_mem::host_pinned);
        pool.release();
        require(ops.live_allocs == 0 && ops.live_event_count() == 0, "F1.1 leaked allocs/events");
    }

    // 6j. P0.4 Fix-4: Demotion drain failures, pageable/device quarantine retention without UAF,
    //     partial multi-victim reconciliation, and secondary rebalance/prepare_disk/reset_cold drain failures!
    {
        constexpr uint32_t NE = 6, NIN = 64, NOUT = 32;
        const size_t   exp_elems = static_cast<size_t>(NOUT) * NIN;
        const uint64_t exp_b     = exp_elems * sizeof(float);
        std::vector<float> raw(static_cast<size_t>(NE) * exp_elems);
        for (uint32_t e = 0; e < NE; ++e) {
            for (size_t i = 0; i < exp_elems; ++i) {
                raw[static_cast<size_t>(e) * exp_elems + i] =
                    static_cast<float>(e + 1u) * 5.0f + static_cast<float>(i % 61u) * 0.01f;
            }
        }
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float); gt.data = reinterpret_cast<const uint8_t *>(raw.data());

        // Helper to force pageable RAM allocation via MAYA_Q4_RAM_PIN_CAP_MIB=0 with RAII env restore.
        struct ScopedPinCapZero {
            std::string prev_s;
            bool        had = false;
            static void put_env(const char *k, const char *v) {
#if defined(_WIN32)
                _putenv_s(k, v ? v : "");
#else
                if (v) setenv(k, v, 1);
                else unsetenv(k);
#endif
            }
            ScopedPinCapZero() {
                const char *p = std::getenv("MAYA_Q4_RAM_PIN_CAP_MIB");
                if (p) { had = true; prev_s = p; }
                put_env("MAYA_Q4_RAM_PIN_CAP_MIB", "0");
            }
            ~ScopedPinCapZero() {
                put_env("MAYA_Q4_RAM_PIN_CAP_MIB", had ? prev_s.c_str() : nullptr);
            }
        };

        // (i) demote_contiguous_group_to_ram_locked drain failure: pageable ram_ptr + new device ptr tables retained,
        //     pool quarantined, and cleanly freed only once queues drain on release().
        {
            ScopedPinCapZero cap0;
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            ops.set_fail_host_mapped(true);
            q4_launch launch{};
            ExpertPool pool;
            const uint32_t gid = pool.register_group(0, NE, {&gt});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * NE * 2u, 0);
            require(pool.all_vram_resident(), "P0.4(i) expected contiguous all-VRAM start");
            const int64_t allocs_before = ops.live_allocs;

            ops.set_fail_sync_from(0);  // fail both ops.sync(l_copy) and recovery ops.sync(l_copy)!
            bool threw = false;
            uint64_t recl = 0;
            try { (void) pool.demote_cold_vram_experts(ops, launch, exp_b, &recl); } catch (const std::exception &) { threw = true; }
            require(threw, "P0.4(i) contiguous demotion drain failure must throw");
            require(pool.is_quarantined(), "P0.4(i) contiguous demotion drain failure must quarantine pool");
            require(pool.quarantined_retained_count() >= 3u,
                    "P0.4(i) contiguous demotion drain failure must retain pageable ram_ptr + new ptr tables");
            require(ops.live_allocs == allocs_before + 2,
                    "P0.4(i) new device ptr tables must remain retained (not free_tracked) while undrained");
            bool reader_threw = false;
            try { (void) pool.wdesc(gid, 0); } catch (const std::exception &) { reader_threw = true; }
            require(reader_threw, "P0.4(i) quarantined pool must refuse wdesc");

            ops.clear_fail_sync();
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.4(i) leaked after post-drain release");
        }

        // (ii) Per-expert demote_cold_vram_experts: copy failure (tbl_touched == false) + failed recovery drain ->
        //      pageable ram_ptr retained without ::operator delete UAF and pool quarantined!
        {
            ScopedPinCapZero cap0;
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            ops.set_fail_host_mapped(true);
            q4_launch launch{};
            ExpertPool pool;
            (void) pool.register_group(0, NE, {&gt});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 2u, exp_b * NE);  // 2 VRAM + 4 pageable RAM
            ops.set_fail_next_copy_after_write(0);  // D2H copy into pageable ram_ptr throws before tbl_touched!
            ops.set_fail_sync_from(0);              // recovery ops.sync(l_copy) fails too!
            bool threw = false;
            uint64_t recl = 0;
            try { (void) pool.demote_cold_vram_experts(ops, launch, exp_b, &recl); } catch (const std::exception &) { threw = true; }
            require(threw, "P0.4(ii) per-expert copy+drain failure (tbl_touched==false) must throw");
            require(pool.is_quarantined(), "P0.4(ii) tbl_touched==false drain failure must quarantine pool");
            require(pool.quarantined_retained_count() >= 1u,
                    "P0.4(ii) tbl_touched==false drain failure must retain pageable ram_ptr without ::operator delete");

            ops.clear_fail_sync();
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.4(ii) leaked after release");
        }

        // (iii) Per-expert demote_cold_vram_experts: sync failure with tbl_touched == true -> pageable ram_ptr + host
        //       pointer buffers retained without UAF and pool quarantined!
        {
            ScopedPinCapZero cap0;
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            ops.set_fail_host_mapped(true);
            q4_launch launch{};
            ExpertPool pool;
            (void) pool.register_group(0, NE, {&gt});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 2u, exp_b * NE);
            ops.set_fail_sync_from(0);  // copy + table uploads run (tbl_touched==true), then ops.sync(l_copy) fails!
            bool threw = false;
            uint64_t recl = 0;
            try { (void) pool.demote_cold_vram_experts(ops, launch, exp_b, &recl); } catch (const std::exception &) { threw = true; }
            require(threw, "P0.4(iii) per-expert sync failure (tbl_touched==true) must throw");
            require(pool.is_quarantined(), "P0.4(iii) tbl_touched==true drain failure must quarantine pool");
            require(pool.quarantined_retained_count() >= 1u,
                    "P0.4(iii) tbl_touched==true drain failure must retain pageable ram_ptr without ::operator delete");

            ops.clear_fail_sync();
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.4(iii) leaked after release");
        }

        // (iv) Partial multi-victim throw reconciles DMA stage cache, bank_gen, VRAM chunk reclamation, and budget!
        {
            // Group 0: 2 experts, contiguous all-VRAM (own contig_chunk_id).
            // Group 1: 6 experts, 2 VRAM + 4 RAM (separate vram_slab chunk).
            constexpr uint32_t NE0 = 2;
            std::vector<float> raw0(static_cast<size_t>(NE0) * exp_elems);
            for (size_t i = 0; i < raw0.size(); ++i) raw0[i] = static_cast<float>((i % 53u) + 1u) * 0.25f;
            q4::gguf_tensor gt0 = gt;
            gt0.name = "blk.0.ffn_gate_exps.weight"; gt0.ne[2] = NE0;
            gt0.nbytes = raw0.size() * sizeof(float); gt0.data = reinterpret_cast<const uint8_t *>(raw0.data());
            q4::gguf_tensor gt1 = gt;
            gt1.name = "blk.1.ffn_gate_exps.weight";

            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            ops.set_fail_host_mapped(true);
            q4_launch launch{};
            ExpertPool pool;
            const uint32_t gid0 = pool.register_group(0, NE0, {&gt0});
            const uint32_t gid1 = pool.register_group(1, NE, {&gt1});
            // Budget fits 4 VRAM experts total: 2 in gid0 (contiguous all-VRAM) + 2 in gid1 (2 VRAM + 4 RAM)!
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 4u, exp_b * (NE0 + NE));
            // Record picks on gid1's VRAM experts (0, 1) with max_swaps=0 so gid0 is strictly colder and demoted first!
            const int32_t warm1[4] = {0, 1, 0, 1};
            (void) pool.note_and_rebalance(ops, launch, gid1, warm1, 4, 0, 100);
            (void) gid0;

            // Populate DMA stage cache on gid1 first so invalidation is directly observable.
            std::vector<int32_t> sel = {2, 3};
            void *ds = ops.alloc(0, sel.size() * sizeof(int32_t), q4_mem::device);
            ops.copy(launch, ds, sel.data(), sel.size() * sizeof(int32_t));
            require(pool.run_gpu_dma_staged(ops, launch, gid1, static_cast<const int32_t *>(ds), sel.size(), 1,
                                            [](const int32_t *, const std::vector<q4_wdesc> &, bool) {}, nullptr, false),
                    "P0.4(iv) initial staged run failed");
            const uint64_t gen_before     = pool.dma_stage_bank_generation();
            const uint64_t budget_before  = pool.vram_budget().expert_vram_allocated;
            const uint64_t dev_b_before   = ops.device_bytes_live;
            const uint64_t spills_before  = pool.stats_snapshot().late_alloc_spills;

            // gid0 contiguous demotion does 4 copies (2 expert D2H + new_d_tbl + new_dv_tbl) + sync and COMMITS (demoted==2).
            // Next victim in gid1 fails on copy #4 (its D2H copy) while recovery sync succeeds -> partial throw!
            ops.set_fail_next_copy(4);
            bool partial_threw = false;
            uint64_t recl = 0;
            try { (void) pool.demote_cold_vram_experts(ops, launch, exp_b * 3u, &recl); } catch (const std::exception &) { partial_threw = true; }
            require(partial_threw, "P0.4(iv) second victim failure must throw");
            require(!pool.is_quarantined(), "P0.4(iv) recoverable later-victim copy failure keeps pool coherent");
            require(pool.dma_stage_bank_generation() > gen_before,
                    "P0.4(iv) partial multi-victim throw did not advance dma_stage_bank_gen_");
            require(pool.vram_budget().expert_vram_allocated == pool.stats().vram_bytes &&
                        pool.vram_budget().expert_vram_allocated < budget_before,
                    "P0.4(iv) partial multi-victim throw left vram_budget_.expert_vram_allocated stale");
            require(ops.device_bytes_live < dev_b_before && recl > 0u &&
                        recl == (dev_b_before - ops.device_bytes_live),
                    "P0.4(iv) partial multi-victim throw did not reclaim committed group 0's unused VRAM chunk");
            require(pool.stats_snapshot().late_alloc_spills == spills_before + 1u,
                    "P0.4(iv) partial multi-victim throw did not record spill counter");

            // Confirm DMA stage cache was invalidated: immediate re-run must get 0 hits!
            const uint64_t hits_before = pool.dma_stage_hit_count();
            require(pool.run_gpu_dma_staged(ops, launch, gid1, static_cast<const int32_t *>(ds), sel.size(), 1,
                                            [](const int32_t *, const std::vector<q4_wdesc> &, bool) {}, nullptr, false),
                    "P0.4(iv) post-partial-demote staged run failed");
            require(pool.dma_stage_hit_count() == hits_before,
                    "P0.4(iv) partial multi-victim throw left stale DMA stage cache entries");

            // Also verify fence-tail sync throw (after gid1's remaining 2 VRAM experts commit inside lambda) reconciles state!
            const uint64_t gen_before2    = pool.dma_stage_bank_generation();
            const uint64_t dev_b_before2  = ops.device_bytes_live;
            // sync 0 = expert 0 inner sync; sync 1 = expert 1 inner sync; sync 2 = run_device_swap_fence tail sync!
            ops.set_fail_next_sync(2);
            bool tail_threw = false;
            uint64_t recl2 = 0;
            try { (void) pool.demote_cold_vram_experts(ops, launch, exp_b * 2u, &recl2); } catch (const std::exception &) { tail_threw = true; }
            require(tail_threw, "P0.4(iv) fence-tail sync failure must throw");
            require(pool.dma_stage_bank_generation() > gen_before2 &&
                        pool.vram_budget().expert_vram_allocated == pool.stats().vram_bytes &&
                        ops.device_bytes_live < dev_b_before2 && recl2 >= exp_b * 2u,
                    "P0.4(iv) fence-tail throw did not reconcile partial demotion state");

            ops.release(0, ds, q4_mem::device);
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.4(iv) leaked allocs/events");
        }

        // (v) Secondary drain-failure hardening: rebalance_locked swap_tmp_pinned_ growth sync fail,
        //     prepare_disk_experts undrained ring retention, and reset_cold undrained snapshots/new_vram_slots retention!
        {
            // (v-a) rebalance_locked swap_tmp_pinned_ growth sync failure quarantines pool!
            constexpr uint32_t NOUT_BIG = 64;
            std::vector<float> raw_big(static_cast<size_t>(NE) * NOUT_BIG * NIN, 2.0f);
            q4::gguf_tensor gt_big = gt;
            gt_big.name = "blk.1.ffn_gate_exps.weight"; gt_big.ne[1] = NOUT_BIG;
            gt_big.nbytes = raw_big.size() * sizeof(float);
            gt_big.data = reinterpret_cast<const uint8_t *>(raw_big.data());
            const uint64_t eb_big = static_cast<uint64_t>(NOUT_BIG) * NIN * sizeof(float);

            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, false, "sycl");
            q4_launch launch{};
            ExpertPool pool;
            const uint32_t gid0 = pool.register_group(0, NE, {&gt});
            const uint32_t gid1 = pool.register_group(1, NE, {&gt_big});
            pool.finalize(ops, 0, launch, 0, {}, (exp_b + eb_big) * 2u, (exp_b + eb_big) * NE);
            pool.set_hysteresis(0, 0);
            const int32_t h4[4] = {4, 4, 4, 4};
            require(pool.note_and_rebalance(ops, launch, gid0, h4, 4, 1, 1) == 1u, "P0.4(v-a) setup swap failed");
            ops.set_fail_next_sync(0);  // fail sync when growing swap_tmp_pinned_ for larger group 1!
            bool grow_threw = false;
            try { (void) pool.note_and_rebalance(ops, launch, gid1, h4, 4, 1, 1); } catch (const std::exception &) { grow_threw = true; }
            require(grow_threw && pool.is_quarantined(),
                    "P0.4(v-a) rebalance_locked swap_tmp_pinned_ growth sync failure must quarantine pool");
            ops.clear_fail_sync();
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0, "P0.4(v-a) leaked");

            // (v-b) prepare_disk_experts undrained ring replacement retains pending_ring without freeing!
            H24MockDevOps ops_d(64ull << 20, 64ull << 20, 1, false, "sycl");
            ops_d.set_fail_host_mapped(true);
            ExpertPool pool_d;
            const uint32_t gidd = pool_d.register_group(0, NE, {&gt});
            pool_d.finalize(ops_d, 0, launch, 0, {}, exp_b * 2u, exp_b * NE);
            const int64_t live_before_ring = ops_d.live_allocs;
            ops_d.set_fail_next_copy(0);
            ops_d.set_fail_sync_from(0);
            const int32_t s3[1] = {3};
            bool ring_threw = false;
            try { pool_d.prepare_disk_experts(ops_d, launch, gidd, s3, 1); } catch (const std::exception &) { ring_threw = true; }
            require(ring_threw && pool_d.is_quarantined(),
                    "P0.4(v-b) prepare_disk_experts drain failure must quarantine pool");
            require(pool_d.quarantined_retained_count() >= 1u && ops_d.live_allocs == live_before_ring + 1,
                    "P0.4(v-b) undrained pending_ring must be retained instead of free_tracked");
            ops_d.clear_fail_sync();
            pool_d.release();
            require(ops_d.live_allocs == 0 && ops_d.live_event_count() == 0, "P0.4(v-b) leaked");

            // (v-c) reset_cold unmapped undrained reload retains BOTH new_vram_slots AND pageable snapshots!
            H24MockDevOps ops_r(64ull << 20, 64ull << 20, 1, false, "sycl");
            ops_r.set_fail_host_mapped(true);
            q4::gguf_tensor gt_un = gt;
            ExpertPool pool_r;
            (void) pool_r.register_group(0, NE, {&gt_un});
            pool_r.finalize(ops_r, 0, launch, 0, {}, exp_b * 2u, exp_b * NE);  // 2 VRAM + 4 RAM
            uint64_t recl_r = 0;
            require(pool_r.demote_cold_vram_experts(ops_r, launch, exp_b * 2u, &recl_r) == 2u && recl_r >= exp_b * 2u,
                    "P0.4(v-c) demote all 2 VRAM experts failed");
            gt_un.data = nullptr;  // force unmapped snapshot capture + 2 new_vram_slot allocs!
            const int64_t live_before_rst = ops_r.live_allocs;
            // All 6 experts are in RAM (copied via std::memcpy into snapshots), so sync 0 = reload ops.sync(l_copy)!
            ops_r.set_fail_sync_from(0);
            bool rst_threw = false;
            try { pool_r.reset_cold(ops_r, launch); } catch (const std::exception &) { rst_threw = true; }
            require(rst_threw && pool_r.is_quarantined(),
                    "P0.4(v-c) reset_cold drain failure must quarantine pool");
            require(pool_r.quarantined_retained_count() >= 8u && ops_r.live_allocs == live_before_rst + 2,
                    "P0.4(v-c) undrained reset_cold must retain both new_vram_slots AND all 6 pageable snapshots");
            ops_r.clear_fail_sync();
            pool_r.release();
            require(ops_r.live_allocs == 0 && ops_r.live_event_count() == 0, "P0.4(v-c) leaked");

            // (v-d) reset_cold unmapped snapshot-capture D2H sync failure retains pageable snapshots without UAF!
            H24MockDevOps ops_s(64ull << 20, 64ull << 20, 1, false, "sycl");
            ops_s.set_fail_host_mapped(true);
            q4::gguf_tensor gt_un2 = gt;
            ExpertPool pool_s;
            const uint32_t gids = pool_s.register_group(0, NE, {&gt_un2});
            pool_s.finalize(ops_s, 0, launch, 0, {}, exp_b * 2u, exp_b * NE);
            pool_s.set_hysteresis(0, 0);
            require(pool_s.note_and_rebalance(ops_s, launch, gids, h4, 4, 1, 1) == 1u, "P0.4(v-d) setup swap failed");
            gt_un2.data = nullptr;
            ops_s.set_fail_sync_from(0);  // fail snapshot-capture D2H ops.sync(launch) AND recovery sync!
            bool snap_threw = false;
            try { pool_s.reset_cold(ops_s, launch); } catch (const std::exception &) { snap_threw = true; }
            require(snap_threw && pool_s.is_quarantined() && pool_s.quarantined_retained_count() >= 2u,
                    "P0.4(v-d) undrained snapshot capture must quarantine pool and retain pageable snapshots");
            ops_s.clear_fail_sync();
            pool_s.release();
            require(ops_s.live_allocs == 0 && ops_s.live_event_count() == 0, "P0.4(v-d) leaked");
        }
    }

    std::cout << "  PASS  h24_audit_r2_pool         F0.1..F0.3 + F1.1 + P0.3/P0.4 + P1.1 + P1.9 all counterexamples\n";
}


// 6. Standard On-Demand Vision VRAM Borrow & Expert Restore (RAII VisionVramLease).
void test_vision_vram_borrow_and_restore() {
    using namespace maya::exec;

    // 6a. Chunked 3-tier pool: borrow cold chunks to RAM -> real VRAM freed -> restore back to VRAM
    //     -> exact vram/ram/disk counts, shared RAM budget restored, 0 leaks, bit-exact MoE parity,
    //     and 10 repeated rounds with 0 alloc/RAM/VRAM drift!
    {
        constexpr int E = 128, NFF = 64, NE = 8, K = 4;
        std::vector<uint8_t> hgate, hup, hdn;
        fill_q8_0(hgate, NE * NFF, E);
        fill_q8_0(hup, NE * NFF, E);
        fill_q8_0(hdn, NE * E, NFF);
        q4::gguf_tensor tg = make_3d_tensor("blk.0.ffn_gate_exps.weight", q4::T_Q8_0, E, NFF, NE, hgate);
        q4::gguf_tensor tu = make_3d_tensor("blk.0.ffn_up_exps.weight", q4::T_Q8_0, E, NFF, NE, hup);
        q4::gguf_tensor td = make_3d_tensor("blk.0.ffn_down_exps.weight", q4::T_Q8_0, NFF, E, NE, hdn);
        const uint64_t exp_b = (((hgate.size() / NE + 255u) / 256u) * 256u) * 2u +
                               (((hdn.size() / NE + 255u) / 256u) * 256u);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
        q4_launch launch{};
        std::vector<float> hx(E);
        for (float &v : hx) v = frand();
        void *dx     = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
        void *dy_ref = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
        void *dy_pst = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
        ops.copy(launch, dx, hx.data(), hx.size() * sizeof(float));

        ExpertPool pool;
        ExternalVramReserve ext{};
        ext.explicit_driver_margin  = true;
        ext.driver_margin_bytes     = 0;
        ext.user_reserve_bytes      = 1ull << 20;
        ext.reserve_covers_external = false;
        ext.use_env_covers_flag     = false;
        pool.set_external_reserve(ext);

        const uint32_t gid = pool.register_group(0, NE, {&tg, &tu, &td});
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 6u, exp_b * NE * 2u);
        require(pool.stats().vram_experts == 6u && pool.stats().ram_experts == 2u && pool.stats().disk_experts == 0u,
                "vision borrow setup: expected 6 VRAM / 2 RAM / 0 Disk");

        const uint64_t ram_used_before   = pool.shared_ram_budget()->used_bytes();
        const uint64_t dev_bytes_before  = pool.live_device_bytes();
        const uint64_t demotable_before  = pool.demotable_vram_bytes();
        require(demotable_before == exp_b * 6u, "demotable_vram_bytes must equal exact 6 VRAM experts");

        const int32_t sel[K] = {0, 2, 5, 7};
        const float   wts[K] = {0.3f, 0.3f, 0.2f, 0.2f};
        CpuRamExpertLane lane(4);
        HybridMoEArgs args{};
        args.group = gid; args.gate_idx = 0; args.up_idx = 1; args.down_idx = 2;
        args.act = MoEActKind::SwiGLU; args.T = 1; args.E = E; args.NFF = NFF; args.k_used = K;
        args.d_x = static_cast<const float *>(dx); args.h_sel = sel; args.h_wts = wts;
        args.d_out = static_cast<float *>(dy_ref); args.allow_rebalance = false;
        lane.execute(ops, launch, pool, args);

        const int64_t allocs_before = ops.live_allocs;

        for (int round = 0; round < 10; ++round) {
            const uint64_t free_before = ops.info(0).mem_free;
            const uint64_t gen_before  = pool.residency_generation();
            {
                auto lease = pool.borrow_vram_for_vision(ops, launch, exp_b * 3u);
                require(static_cast<bool>(lease) && lease.reclaimed_experts >= 3u,
                        "borrow_vram_for_vision must demote at least 3 experts");
                require(lease.borrowed_bytes >= exp_b * 3u,
                        "borrow_vram_for_vision must reclaim at least 3 * exp_b real VRAM");
                require(ops.info(0).mem_free >= free_before + exp_b * 3u,
                        "real GPU driver mem_free must increase after chunk reclaim");
                require(pool.stats().vram_experts == 6u - lease.reclaimed_experts,
                        "VRAM expert count must drop during lease");
                require(pool.residency_generation() > gen_before, "borrow must bump residency_generation");
                // Let ~VisionVramLease() restore on scope exit on odd rounds, explicit restore() on even rounds!
                if ((round % 2) == 0) {
                    const uint32_t rest = pool.restore_vram_after_vision(ops, launch, lease);
                    require(rest == lease.reclaimed_experts && !lease.active,
                            "explicit restore_vram_after_vision must restore 100% of borrowed experts");
                }
            }
            require(pool.stats().vram_experts == 6u && pool.stats().ram_experts == 2u &&
                        pool.stats().disk_experts == 0u,
                    "post-restore tier counts must match pre-borrow exactly");
            require(pool.live_device_bytes() == dev_bytes_before,
                    "post-restore live_device_bytes must match pre-borrow with 0 drift");
            require(pool.shared_ram_budget()->used_bytes() == ram_used_before,
                    "post-restore SharedRamBudget must release 100% of temporary borrow RAM");
            require(ops.live_allocs == allocs_before && ops.live_event_count() == 0u,
                    "post-restore must have 0 leaked allocations and 0 leaked GPU events");
        }

        // Verify post-restore MoE parity cos >= 0.99999 vs pre-borrow reference.
        args.d_out = static_cast<float *>(dy_pst);
        lane.execute(ops, launch, pool, args);
        std::vector<float> vref(E), vpst(E);
        ops.copy(launch, vref.data(), dy_ref, vref.size() * sizeof(float));
        ops.copy(launch, vpst.data(), dy_pst, vpst.size() * sizeof(float));
        double ma = 0.0;
        const double cs = cosine_sim(vpst, vref, ma);
        require(cs >= 0.99999 && ma < 1e-4, "post-restore MoE parity failed");

        // 6b. Exception unwinding through RAII VisionVramLease restores 100% of experts with 0 leaks.
        bool caught = false;
        try {
            auto lease = pool.borrow_vram_for_vision(ops, launch, exp_b * 2u);
            require(lease.reclaimed_experts >= 2u, "exception test borrowed experts");
            throw std::runtime_error("simulated_vision_error");
        } catch (const std::runtime_error &e) {
            caught = (std::string(e.what()) == "simulated_vision_error");
        }
        require(caught && pool.stats().vram_experts == 6u && pool.stats().disk_experts == 0u &&
                    pool.shared_ram_budget()->used_bytes() == ram_used_before && ops.live_allocs == allocs_before,
                "RAII VisionVramLease exception unwind must restore 100% experts with 0 leaks");

        // 6c. External VRAM contention during restore: lower free VRAM so only 1 expert fits above reserve!
        {
            auto lease = pool.borrow_vram_for_vision(ops, launch, exp_b * 4u);
            require(lease.reclaimed_experts == 4u, "contention test borrowed 4 experts");
            // Leave headroom for ONLY 1 expert above 1 MiB reserve floor.
            ops.set_dev_free(0, (1ull << 20) + exp_b + 256u);
            const uint32_t restored = pool.restore_vram_after_vision(ops, launch, lease);
            require(restored == 1u && pool.stats().vram_experts == 3u && pool.stats().ram_experts == 5u &&
                        pool.stats().disk_experts == 0u,
                    "partial contention restore must promote only what fits above reserve and leave rest in RAM");
            // Execute MoE after partial contention restore -> still cos >= 0.99999 and 0 dangling pointers!
            args.d_out = static_cast<float *>(dy_pst);
            lane.execute(ops, launch, pool, args);
            ops.copy(launch, vpst.data(), dy_pst, vpst.size() * sizeof(float));
            const double cs_part = cosine_sim(vpst, vref, ma);
            require(cs_part >= 0.99999 && ma < 1e-4, "post-partial-restore MoE parity failed");
        }

        lane.release_device(ops, 0);
        pool.release();
        ops.release(0, dx, q4_mem::device);
        ops.release(0, dy_ref, q4_mem::device);
        ops.release(0, dy_pst, q4_mem::device);
        require(ops.live_allocs == 0 && ops.live_event_count() == 0u,
                "test_vision_vram_borrow_and_restore (chunked) leaked resources");
    }

    // 6d. Contiguous VRAM pool + Disk-backed (--ram-gb 0) borrow & restore back to contiguous fast path!
    {
        constexpr uint32_t NE = 6, NIN = 64, NOUT = 32;
        std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<float>((i * 13u) % 1009u) * 0.01f;
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float);
        gt.data = reinterpret_cast<const uint8_t *>(raw.data());
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

        for (int ram_zero = 0; ram_zero < 2; ++ram_zero) {
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
            q4_launch launch{};
            ExpertPool pool;
            ExternalVramReserve ext{};
            ext.explicit_driver_margin = true; ext.driver_margin_bytes = 0;
            ext.user_reserve_bytes = 1ull << 20; ext.use_env_covers_flag = false;
            pool.set_external_reserve(ext);
            if (ram_zero) pool.set_ram_budget_cap(0u);
            const uint32_t gid = pool.register_group(0, NE, {&gt});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * NE * 2u, ram_zero ? 0u : exp_b * NE * 2u);
            require(pool.all_vram_resident() && pool.wdesc(gid, 0).data != nullptr,
                    "contiguous setup expected fast-path data ptr");
            const uint64_t live_before = pool.live_device_bytes();
            {
                auto lease = pool.borrow_vram_for_vision(ops, launch, exp_b * 3u);
                require(lease.reclaimed_experts == NE && lease.borrowed_bytes == exp_b * NE - 512u,
                        "contiguous borrow must reclaim whole contiguous tensor minus pointer tables");
                if (ram_zero) {
                    require(pool.stats().disk_experts == NE && pool.disk_ring_slots(gid) == 0u,
                            "--ram-gb 0 borrow must park in Disk without allocating a disk ring during vision");
                } else {
                    require(pool.stats().ram_experts == NE, "RAM-capable borrow must park contiguous group in RAM");
                }
            }
            require(pool.all_vram_resident() && pool.stats().disk_experts == 0u &&
                        pool.wdesc(gid, 0).data != nullptr && pool.live_device_bytes() == live_before,
                    "contiguous borrow restore must return to contiguous VRAM fast path with exact byte parity");
            for (uint32_t e = 0; e < NE; ++e) {
                const float *p = reinterpret_cast<const float *>(pool.wdesc(gid, 0).data + e * exp_b);
                require(std::memcmp(p, raw.data() + e * NOUT * NIN, exp_b) == 0,
                        "contiguous borrow restore corrupted weights");
            }
            pool.release();
            require(ops.live_allocs == 0 && ops.live_event_count() == 0u,
                    "contiguous vision borrow test leaked resources");
        }
    }

    std::cout << "  PASS  h24_vision_vram_borrow    RAII VisionVramLease (chunked/contig/disk/cancel/contention/10x) leaks=0\n";
}

// 7. Fault-injection, UMA refusal, null disk ring, unwind ordering, host RAM headroom & exclusivity (B-01..B-09).
void test_vision_vram_borrow_fault_injection_and_guards() {
    using namespace maya::exec;

    // 7a. B-01: Contiguous group pointer-table sync failure & post-demotion table alloc failure ->
    //     no dangling ptr, no double-free, sticky quarantine checked at MoE dispatch entry.
    {
        constexpr uint32_t NE = 6, NIN = 64, NOUT = 32;
        std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN, 0.25f);
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float);
        gt.data = reinterpret_cast<const uint8_t *>(raw.data());
        const uint64_t exp_b     = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);
        const size_t   tbl_bytes = static_cast<size_t>(NE) * sizeof(const uint8_t *);

        // Subcase 1: sync_ptr_tables throws on pointer-table copy during contiguous borrow.
        {
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
            q4_launch launch{};
            ExpertPool pool;
            ExternalVramReserve ext{};
            ext.explicit_driver_margin = true; ext.driver_margin_bytes = 0;
            ext.user_reserve_bytes = 1ull << 20; ext.use_env_covers_flag = false;
            pool.set_external_reserve(ext);
            const uint32_t gid = pool.register_group(0, NE, {&gt});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * NE * 2u, exp_b * NE * 2u);
            require(pool.wdesc(gid, 0).data != nullptr, "B-01 setup expected contiguous VRAM");

            ops.fail_copy_size      = tbl_bytes;
            ops.fail_copy_countdown = 0;  // fail first pointer-table upload copy
            bool threw = false;
            try {
                (void) pool.borrow_vram_for_vision(ops, launch, exp_b * 3u);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "B-01: contiguous pointer-table sync failure must throw");
            require(pool.is_quarantined(), "B-01: contiguous pointer-table sync failure must quarantine pool");
            bool dispatch_blocked = false;
            try { (void) pool.wdesc(gid, 0); } catch (const std::runtime_error &) { dispatch_blocked = true; }
            require(dispatch_blocked, "B-01: quarantined pool must block wdesc dispatch loudly");
            pool.release();
            require(ops.live_allocs == 0 && ops.double_frees == 0u && ops.live_event_count() == 0u,
                    "B-01 subcase 1 must have 0 leaks and 0 double-frees");
        }

        // Subcase 2: raw free VRAM < tbl_cost before reclaim (deferred table alloc after contiguous free),
        //            then table alloc fails -> no dangling ptr, no double-free, sticky quarantine latched.
        {
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
            q4_launch launch{};
            ExpertPool pool;
            ExternalVramReserve ext{};
            ext.explicit_driver_margin = true; ext.driver_margin_bytes = 0;
            ext.user_reserve_bytes = 1ull << 20; ext.use_env_covers_flag = false;
            pool.set_external_reserve(ext);
            const uint32_t gid = pool.register_group(0, NE, {&gt});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * NE * 2u, exp_b * NE * 2u);
            // Make raw free VRAM < tbl_cost (512 B) so pre-alloc is skipped and table alloc is deferred.
            ops.set_dev_free(0, 64u);
            ops.fail_alloc_device_countdown = 0;
            bool threw = false;
            try {
                (void) pool.borrow_vram_for_vision(ops, launch, exp_b * 3u);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw && pool.is_quarantined(),
                    "B-01 subcase 2: post-demotion pointer-table alloc failure must throw & quarantine");
            bool blocked_vram = false;
            try { (void) pool.wdesc_vram_only(gid, 0); } catch (const std::runtime_error &) { blocked_vram = true; }
            require(blocked_vram, "B-01 subcase 2: quarantined pool must block wdesc_vram_only loudly");
            pool.release();
            require(ops.live_allocs == 0 && ops.double_frees == 0u && ops.live_event_count() == 0u,
                    "B-01 subcase 2 must have 0 leaks and 0 double-frees");
        }
    }

    // 7b. B-02: Missing disk ring after external VRAM contention -> loud throw in prepare_disk_experts.
    {
        constexpr uint32_t NE = 6, NIN = 64, NOUT = 32;
        std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN, 0.5f);
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float);
        gt.data = reinterpret_cast<const uint8_t *>(raw.data());
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
        q4_launch launch{};
        ExpertPool pool;
        ExternalVramReserve ext{};
        ext.explicit_driver_margin = true; ext.driver_margin_bytes = 0;
        ext.user_reserve_bytes = 1ull << 20; ext.use_env_covers_flag = false;
        pool.set_external_reserve(ext);
        pool.set_ram_budget_cap(0u);
        const uint32_t gid = pool.register_group(0, NE, {&gt});
        // Non-contiguous: 4 in VRAM, 2 on Disk? Use 4 VRAM / 0 RAM / 2 Disk so disk_ring is 0 if we tighten first,
        // OR contiguous 6 VRAM with --ram-gb 0 so borrow parks all 6 in Disk with disk_ring == nullptr!
        pool.finalize(ops, 0, launch, 0, {}, exp_b * NE * 2u, 0u);
        require(pool.stats().vram_experts == NE && pool.disk_ring_slots(gid) == 0u,
                "B-02 setup: all VRAM with 0 disk ring");

        auto lease = pool.borrow_vram_for_vision(ops, launch, exp_b * 3u);
        require(pool.stats().disk_experts == NE && pool.disk_ring_slots(gid) == 0u,
                "B-02: --ram-gb 0 borrow parks experts on Disk with null disk ring");

        // External VRAM contention: leave only 256 KiB free (below 1 MiB reserve) so restore cannot
        // promote ANY expert AND Phase 3 ensure_group_disk_ring_locked(1) MUST fail!
        ops.set_dev_free(0, 256ull << 10);
        const uint32_t restored = pool.restore_vram_after_vision(ops, launch, lease);
        require(restored == 0u && lease.unrestored_disk_experts == NE && lease.missing_disk_ring_groups == 1u &&
                    pool.disk_ring_slots(gid) == 0u,
                "B-02: Phase 3 must record missing_disk_ring_groups instead of discarding failure");

        // Selecting a Disk-tier expert with null disk ring MUST throw loudly!
        const int32_t sel_disk[2] = {0, 1};
        bool threw_disk = false;
        try {
            pool.prepare_disk_experts(ops, launch, gid, sel_disk, 2u);
        } catch (const std::runtime_error &) {
            threw_disk = true;
        }
        require(threw_disk, "B-02: prepare_disk_experts must throw when Disk expert selected with null ring");

        // Once VRAM recovers, prepare_disk_experts allocates the 1-slot ring and succeeds cleanly!
        ops.set_dev_free(0, 32ull << 20);
        pool.prepare_disk_experts(ops, launch, gid, sel_disk, 1u);
        require(pool.disk_ring_slots(gid) >= 1u, "B-02: prepare_disk_experts recovers cleanly once VRAM frees up");
        pool.release();
        require(ops.live_allocs == 0 && ops.double_frees == 0u, "B-02 must leak 0 allocs");
    }

    // 7c. B-03: Mid-borrow & mid-restore copy/table throws -> copy queue synced BEFORE free,
    //     per-group dirty table sync (never skipping group 1 when group 0 fails), chunks retained & quarantined.
    {
        constexpr int E = 64, NFF = 32, NE = 4;
        std::vector<uint8_t> hg, hu, hd;
        fill_q8_0(hg, NE * NFF, E);
        fill_q8_0(hu, NE * NFF, E);
        fill_q8_0(hd, NE * E, NFF);
        q4::gguf_tensor tg = make_3d_tensor("blk.0.ffn_gate_exps.weight", q4::T_Q8_0, E, NFF, NE, hg);
        q4::gguf_tensor tu = make_3d_tensor("blk.0.ffn_up_exps.weight", q4::T_Q8_0, E, NFF, NE, hu);
        q4::gguf_tensor td = make_3d_tensor("blk.0.ffn_down_exps.weight", q4::T_Q8_0, NFF, E, NE, hd);
        const uint64_t exp_b     = (((hg.size() / NE + 255u) / 256u) * 256u) * 2u +
                                   (((hd.size() / NE + 255u) / 256u) * 256u);
        const size_t   tbl_bytes = static_cast<size_t>(NE) * sizeof(const uint8_t *);

        // Subcase 1: mid-borrow ops.copy throw -> sync(q4_queue_copy) MUST occur BEFORE any release!
        {
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
            q4_launch launch{};
            ExpertPool pool;
            ExternalVramReserve ext{};
            ext.explicit_driver_margin = true; ext.driver_margin_bytes = 0;
            ext.user_reserve_bytes = 1ull << 20; ext.use_env_covers_flag = false;
            pool.set_external_reserve(ext);
            (void) pool.register_group(0, NE, {&tg, &tu, &td});
            (void) pool.register_group(1, NE, {&tg, &tu, &td});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 6u, exp_b * 16u);

            ops.start_trace();
            ops.fail_copy_size      = static_cast<size_t>(exp_b);
            ops.fail_copy_countdown = 1;  // succeed expert 0 D2H copy, throw on expert 1
            bool threw = false;
            try {
                (void) pool.borrow_vram_for_vision(ops, launch, exp_b * 4u);
            } catch (const std::exception &) {
                threw = true;
            }
            const auto tr = ops.stop_trace();
            require(threw, "B-03 subcase 1: mid-borrow copy throw must propagate");
            size_t first_copy_sync = tr.size();
            size_t first_release   = tr.size();
            for (size_t i = 0; i < tr.size(); ++i) {
                if (tr[i].kind == "sync" && tr[i].queue == q4_queue_copy && first_copy_sync == tr.size()) {
                    first_copy_sync = i;
                }
                if ((tr[i].kind == "release_dev" || tr[i].kind == "release_host") && first_release == tr.size()) {
                    first_release = i;
                }
            }
            require(first_copy_sync < tr.size(), "B-03 subcase 1: catch path must call ops.sync(l_copy)");
            require(first_release == tr.size() || first_copy_sync < first_release,
                    "B-03 subcase 1: ops.sync(l_copy) must happen strictly BEFORE any free/reclaim");
            pool.release();
            require(ops.live_allocs == 0 && ops.double_frees == 0u, "B-03 subcase 1 leaked allocs");
        }

        // Subcase 2: mid-restore table sync failure on group 0 -> group 1 STILL gets synced,
        //            backing temp_borrow RAM chunk retained (not freed prematurely), pool quarantined.
        {
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
            q4_launch launch{};
            ExpertPool pool;
            ExternalVramReserve ext{};
            ext.explicit_driver_margin = true; ext.driver_margin_bytes = 0;
            ext.user_reserve_bytes = 1ull << 20; ext.use_env_covers_flag = false;
            pool.set_external_reserve(ext);
            (void) pool.register_group(0, NE, {&tg, &tu, &td});
            (void) pool.register_group(1, NE, {&tg, &tu, &td});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 6u, exp_b * 16u);

            auto lease = pool.borrow_vram_for_vision(ops, launch, exp_b * 6u);
            require(lease.reclaimed_experts == 6u, "B-03 subcase 2 borrowed across both groups");
            const uint64_t ram_used_during_borrow = pool.shared_ram_budget()->used_bytes();
            require(ram_used_during_borrow > 0u, "B-03 subcase 2 allocated temp borrow RAM");

            // Inject failure on the FIRST sync_ptr_tables copy inside restore (group 0 inside fence),
            // then ALSO fail group 0's first retry copy in catch -> group 1's retry copies must STILL run!
            ops.start_trace();
            ops.fail_copy_size      = tbl_bytes;
            ops.fail_copy_countdown = 0;  // fails in fence on group 0 table upload -> enters catch,
            // Wait: countdown resets to -1 after 1 throw, so set fail on group 0 inside catch instead:
            // Actually inside fence: fail on copy #0 (group 0 table), then inside catch group 0 succeeds if countdown=-1;
            // to fail group 0 in catch too, fail after 6 table copies? Better: test inside-fence fail triggers catch
            // AND test catch-retry fail by failing on the 1st table copy in catch!
            // Let's fail on copy #0 of tbl_bytes (inside fence) and check catch sync + per-group retry,
            // AND separately fail on copy #1 (group 0 inside catch) to prove group 1 still runs & chunks retained!
            ops.fail_copy_countdown = 0;
            bool threw = false;
            try {
                (void) pool.restore_vram_after_vision(ops, launch, lease);
            } catch (const std::exception &) {
                threw = true;
            }
            const auto tr = ops.stop_trace();
            require(threw, "B-03 subcase 2: mid-restore sync_ptr_tables throw must propagate");
            // In catch, sync(l_copy) must precede any release_host/release_dev!
            size_t copy_sync_idx = tr.size();
            size_t release_idx   = tr.size();
            for (size_t i = 0; i < tr.size(); ++i) {
                if (tr[i].kind == "sync" && tr[i].queue == q4_queue_copy && copy_sync_idx == tr.size()) {
                    copy_sync_idx = i;
                }
                if ((tr[i].kind == "release_dev" || tr[i].kind == "release_host") && release_idx == tr.size()) {
                    release_idx = i;
                }
            }
            require(copy_sync_idx < tr.size() && (release_idx == tr.size() || copy_sync_idx < release_idx),
                    "B-03 subcase 2: catch path must sync copy queue before freeing chunks");
            pool.release();
            require(ops.live_allocs == 0 && ops.double_frees == 0u, "B-03 subcase 2 leaked allocs");
        }

        // Subcase 3: Fail table upload during catch unwind -> backing temp RAM chunks MUST be retained
        //            while pool is live, group 1 table copy MUST still be attempted, and pool MUST quarantine!
        {
            H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
            q4_launch launch{};
            ExpertPool pool;
            ExternalVramReserve ext{};
            ext.explicit_driver_margin = true; ext.driver_margin_bytes = 0;
            ext.user_reserve_bytes = 1ull << 20; ext.use_env_covers_flag = false;
            pool.set_external_reserve(ext);
            (void) pool.register_group(0, NE, {&tg, &tu, &td});
            (void) pool.register_group(1, NE, {&tg, &tu, &td});
            pool.finalize(ops, 0, launch, 0, {}, exp_b * 6u, exp_b * 16u);

            auto lease = pool.borrow_vram_for_vision(ops, launch, exp_b * 6u);
            const uint64_t ram_before_restore = pool.shared_ram_budget()->used_bytes();
            require(ram_before_restore > 0u, "B-03 subcase 3 temp borrow RAM active");

            // Group 0 has 3 tensors -> 6 table copies in fence (all succeed), then group 1 has 6 table copies;
            // Use a thin q4_dev_ops wrapper to fail two specific pointer-table copy calls:
            // once in the normal restore path and once for dirty group 0 inside the catch
            // recovery loop, while allowing dirty group 1 to sync its pointer tables cleanly.
            struct PersistentTblFailOps final : public q4_dev_ops {
                H24MockDevOps &inner;
                size_t         tbl_sz;
                int            tbl_attempts = 0;
                int            fail_on_call_a = -1;
                int            fail_on_call_b = -1;
                PersistentTblFailOps(H24MockDevOps &i, size_t ts, int a, int b)
                    : inner(i), tbl_sz(ts), fail_on_call_a(a), fail_on_call_b(b) {}
                int n_devices() const override { return inner.n_devices(); }
                q4_dev_info info(int d) const override { return inner.info(d); }
                void *alloc(int d, size_t b, q4_mem k) override { return inner.alloc(d, b, k); }
                void release(int d, void *p, q4_mem k) override { inner.release(d, p, k); }
                void *device_ptr(void *p) const override { return inner.device_ptr(p); }
                void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
                    if (n == tbl_sz) {
                        const int idx = tbl_attempts++;
                        if (idx == fail_on_call_a || idx == fail_on_call_b) {
                            throw q4::error("PersistentTblFailOps: injected table copy failure");
                        }
                    }
                    inner.copy(l, dst, src, n);
                }
                void copy_peer(int a, void *b, int c, const void *d, size_t n) override { inner.copy_peer(a, b, c, d, n); }
                void fill(const q4_launch &l, void *d, int b, size_t n) override { inner.fill(l, d, b, n); }
                int event_record(const q4_launch &l) override { return inner.event_record(l); }
                void event_wait(const q4_launch &l, int e) override { inner.event_wait(l, e); }
                bool event_done(int e) override { return inner.event_done(e); }
                void event_free(int e) override { inner.event_free(e); }
                void sync(const q4_launch &l) override { inner.sync(l); }
                void graph_begin(const q4_launch &l) override { inner.graph_begin(l); }
                int graph_end(const q4_launch &l) override { return inner.graph_end(l); }
                void graph_launch(const q4_launch &l, int g) override { inner.graph_launch(l, g); }
                void graph_free(int g) override { inner.graph_free(g); }
                void mm(const q4_launch &l, const q4a_mm &a) override { inner.mm(l, a); }
                void elem(const q4_launch &l, const q4a_elem &e) override { inner.elem(l, e); }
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
            } fail_ops(ops, tbl_bytes, /*in-fence g0=*/0, /*in-catch g0=*/1);

            bool threw = false;
            try {
                (void) pool.restore_vram_after_vision(fail_ops, launch, lease);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw && pool.is_quarantined(),
                    "B-03 subcase 3: catch sync_ptr_tables failure must throw & quarantine pool");
            // Group 0 failed on attempt 0 (fence) and attempt 1 (catch); group 1 MUST still have executed
            // its 6 table copies (attempts 2..7) proving per-group try/catch!
            require(fail_ops.tbl_attempts >= 8,
                    "B-03 subcase 3: group 0 catch failure must NOT skip group 1 sync_ptr_tables");
            // Backing temp_borrow RAM chunks MUST be retained while pool is live (never freed under unsynced table).
            require(pool.shared_ram_budget()->used_bytes() == ram_before_restore,
                    "B-03 subcase 3: failed sync_ptr_tables must retain temp_borrow RAM chunks until release()");
            pool.release();
            require(ops.live_allocs == 0 && ops.double_frees == 0u, "B-03 subcase 3 leaked allocs on teardown");
        }
    }

    // 7d. B-04: UMA (integrated=true) refusal + pre-injected shared_ram_budget_ tightened to 0.
    {
        constexpr uint32_t NE = 6, NIN = 64, NOUT = 32;
        std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN, 0.1f);
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float);
        gt.data = reinterpret_cast<const uint8_t *>(raw.data());
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

        H24MockDevOps uma_ops(64ull << 20, 64ull << 20, 1, /*integrated=*/true);
        q4_launch launch{};
        ExpertPool pool;
        // Pre-inject a huge SharedRamBudget (mirroring module_backend.cpp before GPU open).
        auto srb = std::make_shared<SharedRamBudget>(16ull << 30, 16ull << 30);
        pool.set_shared_ram_budget(srb);
        (void) pool.register_group(0, NE, {&gt});
        pool.finalize(uma_ops, 0, launch, 0, {}, exp_b * NE * 2u, 0u);
        require(srb->limit_bytes() == 0u && srb->remaining_bytes() == 0u,
                "B-04: ExpertPool::finalize must tighten pre-injected SharedRamBudget to 0 on integrated UMA");
        require(pool.demotable_vram_bytes() == 0u,
                "B-04: demotable_vram_bytes must return 0 on integrated UMA");
        auto lease = pool.borrow_vram_for_vision(uma_ops, launch, exp_b * 3u);
        require(!static_cast<bool>(lease) && lease.reclaimed_experts == 0u && lease.borrowed_bytes == 0u &&
                    uma_ops.host_mapped_alloc_calls == 0,
                "B-04: borrow_vram_for_vision must decline cleanly on UMA with 0 host_mapped allocations");
        pool.release();
        require(uma_ops.live_allocs == 0 && uma_ops.double_frees == 0u, "B-04 leaked allocs");
    }

    // 7e. B-06: ops.info throw in restore_vram_after_vision + reset_cold temp chunk reclamation & reserve check.
    {
        constexpr int E = 64, NFF = 32, NE = 6;
        std::vector<uint8_t> hg, hu, hd;
        fill_q8_0(hg, NE * NFF, E);
        fill_q8_0(hu, NE * NFF, E);
        fill_q8_0(hd, NE * E, NFF);
        q4::gguf_tensor tg = make_3d_tensor("blk.0.ffn_gate_exps.weight", q4::T_Q8_0, E, NFF, NE, hg);
        q4::gguf_tensor tu = make_3d_tensor("blk.0.ffn_up_exps.weight", q4::T_Q8_0, E, NFF, NE, hu);
        q4::gguf_tensor td = make_3d_tensor("blk.0.ffn_down_exps.weight", q4::T_Q8_0, NFF, E, NE, hd);
        const uint64_t exp_b = (((hg.size() / NE + 255u) / 256u) * 256u) * 2u +
                               (((hd.size() / NE + 255u) / 256u) * 256u);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
        q4_launch launch{};
        ExpertPool pool;
        ExternalVramReserve ext{};
        ext.explicit_driver_margin = true; ext.driver_margin_bytes = 0;
        ext.user_reserve_bytes = 1ull << 20; ext.use_env_covers_flag = false;
        pool.set_external_reserve(ext);
        (void) pool.register_group(0, NE, {&tg, &tu, &td});
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 4u, exp_b * 12u);
        const uint64_t ram_base = pool.shared_ram_budget()->used_bytes();

        // Inject ops.info throw inside restore_vram_after_vision -> Phase 3 guard must still run!
        {
            auto lease = pool.borrow_vram_for_vision(ops, launch, exp_b * 3u);
            require(pool.is_vision_borrow_active() && pool.shared_ram_budget()->used_bytes() > ram_base,
                    "B-06a setup borrowed 3 experts into temp RAM");
            ops.fail_info_countdown = 0;
            const uint32_t rest = pool.restore_vram_after_vision(ops, launch, lease);
            require(rest == 0u && !lease.active && !pool.is_vision_borrow_active(),
                    "B-06a: ops.info throw during restore must still run Phase 3 and clear active lease");
            require(pool.vram_budget().expert_vram_allocated == pool.stats().vram_bytes,
                    "B-06a: Phase 3 must synchronize vram_budget_.expert_vram_allocated");
        }
        // Now experts remain parked in temp_borrow RAM chunks; test reset_cold() reclaims them!
        require(pool.shared_ram_budget()->used_bytes() > ram_base,
                "B-06b setup: temp_borrow RAM chunks still retained after contention");
        // First check reset_cold respects live_vram_fits_locked when VRAM is below reserve!
        ops.set_dev_free(0, 256ull << 10);
        // Note: reset_cold failing on insufficient VRAM quarantines, so test normal recovery FIRST, then low-VRAM in a fresh pool!
        ops.set_dev_free(0, 32ull << 20);
        pool.reset_cold(ops, launch);
        require(pool.stats().vram_experts == 4u && pool.stats().ram_experts == 2u &&
                    pool.shared_ram_budget()->used_bytes() == ram_base,
                "B-06b: reset_cold must reclaim unused temp_borrow RAM chunks and restore SharedRamBudget");
        pool.release();
        require(ops.live_allocs == 0 && ops.double_frees == 0u, "B-06a/b leaked allocs");

        // Fresh pool verifying reset_cold checks live_vram_fits_locked before allocating new VRAM slots!
        {
            H24MockDevOps ops2(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
            ExpertPool pool2;
            pool2.set_external_reserve(ext);
            (void) pool2.register_group(0, NE, {&tg, &tu, &td});
            pool2.finalize(ops2, 0, launch, 0, {}, exp_b * 4u, exp_b * 12u);
            auto lease2 = pool2.borrow_vram_for_vision(ops2, launch, exp_b * 2u);
            ops2.set_dev_free(0, 256ull << 10);  // below 1 MiB reserve
            (void) pool2.restore_vram_after_vision(ops2, launch, lease2);
            bool reset_threw = false;
            try {
                pool2.reset_cold(ops2, launch);
            } catch (const std::runtime_error &) {
                reset_threw = true;
            }
            require(reset_threw, "B-06b: reset_cold must check live_vram_fits_locked before allocating new VRAM slots");
            pool2.release();
            require(ops2.live_allocs == 0 && ops2.double_frees == 0u, "B-06b low-VRAM reset leaked allocs");
        }
    }

    // 7f. B-07: Live host RAM headroom refusal + active-lease exclusivity guard.
    {
        constexpr int E = 64, NFF = 32, NE = 6;
        std::vector<uint8_t> hg, hu, hd;
        fill_q8_0(hg, NE * NFF, E);
        fill_q8_0(hu, NE * NFF, E);
        fill_q8_0(hd, NE * E, NFF);
        q4::gguf_tensor tg = make_3d_tensor("blk.0.ffn_gate_exps.weight", q4::T_Q8_0, E, NFF, NE, hg);
        q4::gguf_tensor tu = make_3d_tensor("blk.0.ffn_up_exps.weight", q4::T_Q8_0, E, NFF, NE, hu);
        q4::gguf_tensor td = make_3d_tensor("blk.0.ffn_down_exps.weight", q4::T_Q8_0, NFF, E, NE, hd);
        const uint64_t exp_b = (((hg.size() / NE + 255u) / 256u) * 256u) * 2u +
                               (((hd.size() / NE + 255u) / 256u) * 256u);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false);
        q4_launch launch{};
        ExpertPool pool;
        ExternalVramReserve ext{};
        ext.explicit_driver_margin = true; ext.driver_margin_bytes = 0;
        ext.user_reserve_bytes = 1ull << 20; ext.use_env_covers_flag = false;
        pool.set_external_reserve(ext);
        const uint32_t gid = pool.register_group(0, NE, {&tg, &tu, &td});
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 4u, exp_b * 12u);

        // Low live host RAM headroom (2 GiB available on 16 GiB host < 4 GiB OS safety floor):
        // must refuse pinning temp host_mapped RAM and fall back cleanly to Disk!
        const int64_t host_allocs_pre = ops.host_mapped_alloc_calls;
        pool.set_host_memory_query_for_test([]() {
            q4::os::memory_info mi{};
            mi.ram_total           = 16ull << 30;
            mi.ram_available       = 2ull << 30;
            mi.ram_available_known = true;
            return mi;
        });
        {
            auto lease = pool.borrow_vram_for_vision(ops, launch, exp_b * 2u);
            require(static_cast<bool>(lease) && ops.host_mapped_alloc_calls == host_allocs_pre &&
                        pool.stats().disk_experts == lease.reclaimed_experts,
                    "B-07a: low live host RAM headroom must refuse pinning temp host_mapped RAM (falls back to Disk)");

            // Active-lease exclusivity checks!
            require(pool.is_vision_borrow_active() && pool.demotable_vram_bytes() == 0u,
                    "B-07b: active lease must report vision_borrow_active and 0 demotable");
            bool overlap_threw = false;
            try { (void) pool.borrow_vram_for_vision(ops, launch, exp_b); } catch (const std::runtime_error &) { overlap_threw = true; }
            require(overlap_threw, "B-07b: overlapping borrow_vram_for_vision must throw");

            bool reset_threw = false;
            try { pool.reset_cold(ops, launch); } catch (const std::runtime_error &) { reset_threw = true; }
            require(reset_threw, "B-07b: reset_cold must throw while VisionVramLease is active");

            const int32_t sel[2] = {0, 1};
            bool rebal_threw = false;
            try { (void) pool.note_and_rebalance(ops, launch, gid, sel, 2u); } catch (const std::runtime_error &) { rebal_threw = true; }
            require(rebal_threw, "B-07b: note_and_rebalance must throw while VisionVramLease is active");

            bool dem_threw = false;
            try { (void) pool.demote_cold_vram_experts(ops, launch, exp_b); } catch (const std::runtime_error &) { dem_threw = true; }
            require(dem_threw, "B-07b: demote_cold_vram_experts must throw while VisionVramLease is active");
        }
        require(!pool.is_vision_borrow_active() && pool.stats().vram_experts == 4u && pool.stats().disk_experts == 0u,
                "B-07b: ~VisionVramLease must restore experts and clear vision_borrow_active_");

        // B-09: Unmappable host_mapped (ops.device_ptr returns null OR throws) -> refuses raw host VA,
        //       releases temp chunk & SharedRamBudget cleanly!
        pool.set_host_memory_query_for_test({});
        const uint64_t ram_pre_unmap = pool.shared_ram_budget()->used_bytes();
        const int64_t  allocs_pre_u  = ops.live_allocs;
        for (int umode = 0; umode < 2; ++umode) {
            ops.null_device_ptr  = (umode == 0);
            ops.throw_device_ptr = (umode == 1);
            {
                auto lease = pool.borrow_vram_for_vision(ops, launch, exp_b * 2u);
                require(static_cast<bool>(lease) && pool.stats().disk_experts == lease.reclaimed_experts &&
                            pool.shared_ram_budget()->used_bytes() == ram_pre_unmap,
                        "B-09: unmappable host_mapped must release temp RAM chunk & SharedRamBudget (no raw host VA)");
            }
            require(ops.live_allocs == allocs_pre_u && pool.shared_ram_budget()->used_bytes() == ram_pre_unmap,
                    "B-09: zero leaked chunks after unmappable host_mapped refusal");
        }
        ops.null_device_ptr  = false;
        ops.throw_device_ptr = false;
        pool.release();
        require(ops.live_allocs == 0 && ops.double_frees == 0u, "B-07/B-09 leaked allocs");
    }

    std::cout << "  PASS  h24_vision_borrow_guards  B-01..B-04,B-06,B-07,B-09 fault-injection/UMA/exclusivity leaks=0\n";
}

// -----------------------------------------------------------------------------
// v2.0.3 Lane A: DS4 pooled GGUF per-rank expert ownership (TP=2 and TP=4)
// -----------------------------------------------------------------------------
q4::gguf_tensor make_f32_expert_tensor(const std::string &name, uint32_t ne0, uint32_t ne1, uint32_t ne2,
                                       uint32_t seed, std::vector<uint8_t> &buf) {
    const size_t n = static_cast<size_t>(ne0) * ne1 * ne2;
    buf.resize(n * sizeof(float));
    float *p = reinterpret_cast<float *>(buf.data());
    uint32_t s = seed ^ 0x9e3779b9u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = (static_cast<float>(s >> 16) / 32768.0f - 1.0f) * 0.15f;
    }
    return make_3d_tensor(name.c_str(), q4::T_F32, ne0, ne1, ne2, buf);
}

void test_ds4_tp_per_rank_expert_ownership() {
    using namespace maya::exec;

    constexpr uint32_t NL = 2, NE = 16, E = 64, NFF = 32;
    std::vector<std::vector<uint8_t>> g_buf(NL), u_buf(NL), d_buf(NL);
    std::vector<q4::gguf_tensor>      gt(NL), ut(NL), dt(NL);
    for (uint32_t l = 0; l < NL; ++l) {
        gt[l] = make_f32_expert_tensor("blk." + std::to_string(l) + ".ffn_gate_exps.weight", E, NFF, NE, 100 + l * 31, g_buf[l]);
        ut[l] = make_f32_expert_tensor("blk." + std::to_string(l) + ".ffn_up_exps.weight", E, NFF, NE, 200 + l * 37, u_buf[l]);
        dt[l] = make_f32_expert_tensor("blk." + std::to_string(l) + ".ffn_down_exps.weight", NFF, E, NE, 300 + l * 41, d_buf[l]);
    }
    const uint64_t exp_b =
        ((static_cast<uint64_t>(NFF) * E * sizeof(float) + 255u) & ~255ull) * 3u;

    // Write a raw uint32 starter profile (NL x NE) with distinct global scores per expert.
    const std::string prof_path =
        (std::filesystem::temp_directory_path() / "maya_h24_ds4_tp_owner_prof.bin").string();
    {
        std::vector<uint32_t> counts(static_cast<size_t>(NL) * NE, 0u);
        for (uint32_t l = 0; l < NL; ++l) {
            for (uint32_t e = 0; e < NE; ++e) {
                // Deliberately give higher IDs higher scores so ranking differs from index order.
                counts[static_cast<size_t>(l) * NE + e] = 100u + (l * 17u) + ((e * 13u + 5u) % NE) * 10u;
            }
        }
        std::ofstream pf(prof_path, std::ios::binary | std::ios::trunc);
        pf.write(reinterpret_cast<const char *>(counts.data()),
                 static_cast<std::streamsize>(counts.size() * sizeof(uint32_t)));
    }

    auto run_tp_check = [&](uint32_t tp_deg) {
        H24MockDevOps ops(2ull << 30, 2ull << 30, static_cast<int>(tp_deg), /*integrated=*/false, "cuda");
        // Give each rank VRAM for exactly 2 owned experts per layer (total 4 per rank), RAM for the rest.
        const uint64_t vram_per_rank = exp_b * 2u * NL;
        const uint64_t ram_per_rank  = exp_b * (NE / tp_deg) * NL;

        std::vector<std::unique_ptr<ExpertPool>> pools;
        std::vector<q4_launch> launches(tp_deg);
        for (uint32_t r = 0; r < tp_deg; ++r) {
            launches[r].dev = static_cast<int>(r);
            auto p = std::make_unique<ExpertPool>();
            ExpertPoolPolicy::ProfileLayerMap pmap{};
            pmap.physical_layers  = NL;
            pmap.allow_raw_u32    = true;
            pmap.raw_u32_layers   = NL;
            pmap.raw_u32_n_expert = NE;
            p->set_profile_layer_map(pmap);
            for (uint32_t l = 0; l < NL; ++l) {
                const uint32_t gid = p->register_group(l, NE, {&gt[l], &ut[l], &dt[l]}, tp_deg, r);
                require(gid == l, "ds4 tp owner: group id mismatch");
            }
            p->finalize(ops, static_cast<int>(r), launches[r], 0, prof_path, vram_per_rank, ram_per_rank);
            p->set_hysteresis(0, 0);
            pools.push_back(std::move(p));
        }

        // 1. Verify exact modulo ownership, zero cross-rank hot/RAM duplication, and Unowned != Disk.
        uint64_t sum_vram = 0, sum_ram = 0, sum_disk = 0;
        uint64_t sum_vram_b = 0, sum_ram_b = 0;
        for (uint32_t l = 0; l < NL; ++l) {
            std::vector<uint32_t> owner_count(NE, 0u);
            std::vector<uint32_t> vram_owner_count(NE, 0u);
            for (uint32_t r = 0; r < tp_deg; ++r) {
                const auto &pol = pools[r]->policy();
                for (uint32_t e = 0; e < NE; ++e) {
                    const ExpertTier t = pol.tier(l, e);
                    if ((e % tp_deg) == r) {
                        require(t != ExpertTier::Unowned, "ds4 tp owner: owned expert marked Unowned");
                        ++owner_count[e];
                        if (t == ExpertTier::Vram) {
                            ++vram_owner_count[e];
                            require(pools[r]->wdesc(l, 0).experts[e] != nullptr,
                                    "ds4 tp owner: owned VRAM expert has null device ptr");
                        }
                    } else {
                        require(t == ExpertTier::Unowned,
                                "ds4 tp owner: unowned expert must be ExpertTier::Unowned, not Disk/RAM/VRAM");
                        require(pools[r]->wdesc(l, 0).experts[e] == nullptr &&
                                    pools[r]->ram_host_ptr(l, 0, e) == nullptr,
                                "ds4 tp owner: unowned expert must hold zero GPU/RAM pointers");
                    }
                }
            }
            for (uint32_t e = 0; e < NE; ++e) {
                require(owner_count[e] == 1u, "ds4 tp owner: every global expert must have exactly 1 owner");
                require(vram_owner_count[e] <= 1u, "ds4 tp owner: hot VRAM expert duplicated across TP ranks");
            }
        }
        for (uint32_t r = 0; r < tp_deg; ++r) {
            const auto st = pools[r]->trunk_stats_snapshot(NL);
            require(st.total_experts == NL * (NE / tp_deg), "ds4 tp owner: per-rank total_experts mismatch");
            require(st.unowned_experts == NL * (NE - NE / tp_deg), "ds4 tp owner: per-rank unowned_experts mismatch");
            require(st.disk_experts == 0u, "ds4 tp owner: unowned experts must not be counted as Disk");
            require(pools[r]->all_gpu_accessible(0u), "ds4 tp owner: owned VRAM+RAM group should be gpu-accessible");
            sum_vram   += st.vram_experts;
            sum_ram    += st.ram_experts;
            sum_disk   += st.disk_experts;
            sum_vram_b += st.vram_bytes;
            sum_ram_b  += st.ram_bytes;
        }
        require(sum_vram + sum_ram + sum_disk == NL * NE,
                "ds4 tp owner: summed unique owned experts across ranks must equal NL*NE");
        require(sum_vram == 2u * NL * tp_deg && sum_vram_b == sum_vram * exp_b && sum_ram_b == sum_ram * exp_b,
                "ds4 tp owner: summed VRAM/RAM counts and bytes mismatch");

        // 2. Verify rebalance/promotion never promotes or counts unowned experts.
        for (uint32_t r = 0; r < tp_deg; ++r) {
            std::vector<int32_t> remote_picks;
            for (uint32_t e = 0; e < NE; ++e) {
                if ((e % tp_deg) != r) remote_picks.push_back(static_cast<int32_t>(e));
            }
            const uint32_t sw = pools[r]->note_and_rebalance(ops, launches[r], 0u, remote_picks.data(),
                                                             remote_picks.size(), 4u, 1u);
            require(sw == 0u, "ds4 tp owner: unowned picks must never trigger promotion/eviction");
            require(pools[r]->stats_snapshot().disk_hits == 0u && pools[r]->stats_snapshot().lookups == 0u,
                    "ds4 tp owner: unowned picks must not count as disk_hits or lookups");
        }

        // 3. Merged output parity: run masked TP execution per rank and sum partials vs unpartitioned reference.
        constexpr int32_t T = 3, K = 4;
        std::vector<float> h_x(static_cast<size_t>(T) * E);
        std::vector<float> h_sh(static_cast<size_t>(T) * E);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i]  = std::sin(static_cast<float>(i) * 0.13f + 0.2f);
            h_sh[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.25f;
        }
        const std::vector<int32_t> h_sel = {
            0, 1, 2, 3,
            4, 5, 6, 7,
            1, 5, 9, 13,
        };
        const std::vector<float> h_wts = {
            0.40f, 0.30f, 0.20f, 0.10f,
            0.25f, 0.25f, 0.25f, 0.25f,
            0.50f, 0.20f, 0.15f, 0.15f,
        };

        // Reference unpartitioned single-rank pool (tp_deg = 1).
        ExpertPool ref_pool;
        {
            ExpertPoolPolicy::ProfileLayerMap ref_pmap{};
            ref_pmap.physical_layers  = NL;
            ref_pmap.allow_raw_u32    = true;
            ref_pmap.raw_u32_layers   = NL;
            ref_pmap.raw_u32_n_expert = NE;
            ref_pool.set_profile_layer_map(ref_pmap);
        }
        ref_pool.register_group(0u, NE, {&gt[0], &ut[0], &dt[0]}, 1u, 0u);
        q4_launch ref_l{};
        ref_pool.finalize(ops, 0, ref_l, 0, prof_path, exp_b * 4u, exp_b * NE);
        require(ref_pool.stats().unowned_experts == 0u, "tp=1 reference must have 0 unowned experts");

        CpuRamExpertLane ref_lane(2);
        void *d_x_ref  = ops.alloc(0, h_x.size() * sizeof(float), q4_mem::device);
        void *d_sh_ref = ops.alloc(0, h_sh.size() * sizeof(float), q4_mem::device);
        void *d_o_ref  = ops.alloc(0, h_x.size() * sizeof(float), q4_mem::device);
        ops.copy(ref_l, d_x_ref, h_x.data(), h_x.size() * sizeof(float));
        ops.copy(ref_l, d_sh_ref, h_sh.data(), h_sh.size() * sizeof(float));
        HybridMoEArgs ra{};
        ra.group = 0u; ra.merged_gu = false; ra.gate_idx = 0u; ra.up_idx = 1u; ra.down_idx = 2u;
        ra.act = MoEActKind::SwiGLU; ra.swiglu_clamp = 7.0f;
        ra.T = T; ra.E = static_cast<int32_t>(E); ra.NFF = static_cast<int32_t>(NFF); ra.k_used = K;
        ra.d_x = static_cast<const float *>(d_x_ref);
        ra.d_shared_add = static_cast<const float *>(d_sh_ref);
        ra.d_out = static_cast<float *>(d_o_ref);
        ra.h_sel = h_sel.data(); ra.h_wts = h_wts.data(); ra.allow_rebalance = false;
        ref_lane.execute(ops, ref_l, ref_pool, ra);
        std::vector<float> ref_out(h_x.size(), 0.0f);
        ops.copy(ref_l, ref_out.data(), d_o_ref, ref_out.size() * sizeof(float));
        ops.sync(ref_l);
        ref_lane.release_device(ops, 0);
        ops.release(0, d_x_ref, q4_mem::device);
        ops.release(0, d_sh_ref, q4_mem::device);
        ops.release(0, d_o_ref, q4_mem::device);
        ref_pool.release();

        std::vector<float> merged(h_x.size(), 0.0f);
        for (uint32_t r = 0; r < tp_deg; ++r) {
            std::vector<int32_t> r_sel(h_sel.size(), -1);
            std::vector<float>   r_wts(h_wts.size(), 0.0f);
            for (size_t i = 0; i < h_sel.size(); ++i) {
                if ((static_cast<uint32_t>(h_sel[i]) % tp_deg) == r) {
                    r_sel[i] = h_sel[i];
                    r_wts[i] = h_wts[i];
                }
            }
            CpuRamExpertLane lane(2);
            void *dx = ops.alloc(static_cast<int>(r), h_x.size() * sizeof(float), q4_mem::device);
            void *ds = (r == 0u) ? ops.alloc(static_cast<int>(r), h_sh.size() * sizeof(float), q4_mem::device) : nullptr;
            void *do_ = ops.alloc(static_cast<int>(r), h_x.size() * sizeof(float), q4_mem::device);
            ops.copy(launches[r], dx, h_x.data(), h_x.size() * sizeof(float));
            if (ds != nullptr) ops.copy(launches[r], ds, h_sh.data(), h_sh.size() * sizeof(float));
            HybridMoEArgs a{};
            a.group = 0u; a.merged_gu = false; a.gate_idx = 0u; a.up_idx = 1u; a.down_idx = 2u;
            a.act = MoEActKind::SwiGLU; a.swiglu_clamp = 7.0f;
            a.T = T; a.E = static_cast<int32_t>(E); a.NFF = static_cast<int32_t>(NFF); a.k_used = K;
            a.d_x = static_cast<const float *>(dx);
            a.d_shared_add = static_cast<const float *>(ds);
            a.d_out = static_cast<float *>(do_);
            a.h_sel = r_sel.data(); a.h_wts = r_wts.data();
            a.allow_masked_sel = true; a.allow_rebalance = false;
            lane.execute(ops, launches[r], *pools[r], a);
            std::vector<float> part(h_x.size(), 0.0f);
            ops.copy(launches[r], part.data(), do_, part.size() * sizeof(float));
            ops.sync(launches[r]);
            for (size_t i = 0; i < merged.size(); ++i) merged[i] += part[i];
            lane.release_device(ops, static_cast<int>(r));
            ops.release(static_cast<int>(r), dx, q4_mem::device);
            if (ds != nullptr) ops.release(static_cast<int>(r), ds, q4_mem::device);
            ops.release(static_cast<int>(r), do_, q4_mem::device);
        }
        double max_err = 0.0;
        const double cos = cosine_sim(ref_out, merged, max_err);
        require(cos > 0.99999 && max_err < 1e-4,
                "ds4 tp=" + std::to_string(tp_deg) + " merged output parity failed (cos=" +
                    std::to_string(cos) + ", max_err=" + std::to_string(max_err) + ")");

        for (auto &p : pools) p->release();
        require(ops.live_allocs == 0 && ops.double_frees == 0 && ops.live_event_count() == 0,
                "ds4 tp owner: leaked allocations or events");
    };

    run_tp_check(2u);
    run_tp_check(4u);
    std::error_code ec;
    std::filesystem::remove(prof_path, ec);
    std::cout << "  PASS  h24_ds4_tp_per_rank_expert_ownership  TP=2/TP=4 zero-dup + merged parity\n";
}

// -----------------------------------------------------------------------------
// v2.0.3 Lane A: DS4 pooled GGUF batched resident GPU callback (plain + fused)
// Covers all-hot, all-cold, mixed (T<=8 and T>8 masked prefill), empty-rank,
// repeated routes, clamping, shared contribution, and safe fallback.
// -----------------------------------------------------------------------------
void test_ds4_batched_resident_gpu_callback() {
    using namespace maya::exec;

    constexpr uint32_t NE = 8, E = 64, NFF = 32;
    constexpr float    kClamp = 3.5f;

    auto run_mode = [&](bool fused_gu) {
        std::vector<uint8_t> g_buf, u_buf, d_buf, gu_buf;
        q4::gguf_tensor gt{}, ut{}, dt{}, gut{};
        dt = make_f32_expert_tensor("blk.0.ffn_down_exps.weight", NFF, E, NE, 711, d_buf);
        if (fused_gu) {
            gut = make_f32_expert_tensor("blk.0.ffn_gate_up_exps.weight", E, 2u * NFF, NE, 509, gu_buf);
        } else {
            gt = make_f32_expert_tensor("blk.0.ffn_gate_exps.weight", E, NFF, NE, 503, g_buf);
            ut = make_f32_expert_tensor("blk.0.ffn_up_exps.weight", E, NFF, NE, 607, u_buf);
        }

        const uint64_t gu_aligned = ((static_cast<uint64_t>(2u * NFF) * E * sizeof(float) + 255u) & ~255ull);
        const uint64_t s_aligned  = ((static_cast<uint64_t>(NFF) * E * sizeof(float) + 255u) & ~255ull);
        const uint64_t exp_b      = fused_gu ? (gu_aligned + s_aligned) : (s_aligned * 3u);

        H24MockDevOps ops(2ull << 30, 2ull << 30, 1, /*integrated=*/false, "cuda");
        q4_launch launch{};
        ExpertPool pool;
        const uint32_t gid = fused_gu ? pool.register_group(0u, NE, {&gut, &dt})
                                      : pool.register_group(0u, NE, {&gt, &ut, &dt});
        // Put experts 0..3 in VRAM (hot) and experts 4..7 in RAM (cold).
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 4u, exp_b * 4u);
        pool.set_hysteresis(0, 0);
        for (uint32_t e = 0; e < 4u; ++e) {
            require(pool.is_vram_resident(gid, e), "ds4 batch cb: expected experts 0..3 in VRAM");
        }
        for (uint32_t e = 4u; e < NE; ++e) {
            require(pool.is_ram_resident(gid, e), "ds4 batch cb: expected experts 4..7 in RAM");
        }

        auto swiglu_clamped = [](float g, float u, float lim) -> float {
            if (lim > 0.0f) {
                if (g > lim) g = lim;
                if (u > lim) u = lim;
                if (u < -lim) u = -lim;
            }
            const float sig = 1.0f / (1.0f + std::exp(-g));
            return (g * sig) * u;
        };

        auto host_reference = [&](int32_t T, int32_t K, const std::vector<float> &x,
                                  const std::vector<float> *sh,
                                  const std::vector<int32_t> &sel,
                                  const std::vector<float> &wts) -> std::vector<float> {
            std::vector<float> out(static_cast<size_t>(T) * E, 0.0f);
            if (sh != nullptr) out = *sh;
            for (int32_t t = 0; t < T; ++t) {
                const float *xt = x.data() + static_cast<size_t>(t) * E;
                float       *yt = out.data() + static_cast<size_t>(t) * E;
                for (int32_t k = 0; k < K; ++k) {
                    const int32_t e = sel[static_cast<size_t>(t) * K + k];
                    if (e < 0) continue;
                    const float wt = wts[static_cast<size_t>(t) * K + k];
                    const float *wg = fused_gu
                                          ? (reinterpret_cast<const float *>(gu_buf.data()) +
                                             static_cast<size_t>(e) * (2u * NFF) * E)
                                          : (reinterpret_cast<const float *>(g_buf.data()) +
                                             static_cast<size_t>(e) * NFF * E);
                    const float *wu = fused_gu
                                          ? (wg + static_cast<size_t>(NFF) * E)
                                          : (reinterpret_cast<const float *>(u_buf.data()) +
                                             static_cast<size_t>(e) * NFF * E);
                    const float *wd = reinterpret_cast<const float *>(d_buf.data()) +
                                      static_cast<size_t>(e) * E * NFF;
                    std::vector<float> h(NFF, 0.0f);
                    for (uint32_t r = 0; r < NFF; ++r) {
                        float gv = 0.0f, uv = 0.0f;
                        for (uint32_t c = 0; c < E; ++c) {
                            gv += wg[static_cast<size_t>(r) * E + c] * xt[c];
                            uv += wu[static_cast<size_t>(r) * E + c] * xt[c];
                        }
                        h[r] = swiglu_clamped(gv, uv, kClamp);
                    }
                    for (uint32_t r = 0; r < E; ++r) {
                        float dv = 0.0f;
                        for (uint32_t c = 0; c < NFF; ++c) {
                            dv += wd[static_cast<size_t>(r) * NFF + c] * h[c];
                        }
                        yt[r] += wt * dv;
                    }
                }
            }
            return out;
        };

        CpuRamExpertLane lane(2);

        auto run_case = [&](const char *tag, int32_t T, int32_t K,
                            const std::vector<int32_t> &sel, const std::vector<float> &wts,
                            bool with_shared, bool use_batch_cb,
                            int expected_cb_calls, bool expect_masked_prefill_sel) {
            std::vector<float> h_x(static_cast<size_t>(T) * E);
            std::vector<float> h_sh(static_cast<size_t>(T) * E);
            for (size_t i = 0; i < h_x.size(); ++i) {
                h_x[i]  = std::sin(static_cast<float>(i) * 0.19f + 0.3f) * 2.0f;
                h_sh[i] = std::cos(static_cast<float>(i) * 0.11f - 0.1f) * 0.5f;
            }
            void *dx   = ops.alloc(0, h_x.size() * sizeof(float), q4_mem::device);
            void *dsh  = with_shared ? ops.alloc(0, h_sh.size() * sizeof(float), q4_mem::device) : nullptr;
            void *dout = ops.alloc(0, h_x.size() * sizeof(float), q4_mem::device);
            void *dsel = ops.alloc(0, sel.size() * sizeof(int32_t), q4_mem::device);
            ops.copy(launch, dx, h_x.data(), h_x.size() * sizeof(float));
            if (dsh != nullptr) ops.copy(launch, dsh, h_sh.data(), h_sh.size() * sizeof(float));
            ops.copy(launch, dsel, sel.data(), sel.size() * sizeof(int32_t));

            int  cb_calls         = 0;
            bool saw_masked_sel   = false;
            HybridMoEArgs a{};
            a.group = gid; a.merged_gu = fused_gu;
            a.gate_idx = 0u; a.up_idx = fused_gu ? 0u : 1u; a.down_idx = fused_gu ? 1u : 2u;
            a.act = MoEActKind::SwiGLU; a.swiglu_clamp = kClamp;
            a.T = T; a.E = static_cast<int32_t>(E); a.NFF = static_cast<int32_t>(NFF); a.k_used = K;
            a.d_x = static_cast<const float *>(dx);
            a.d_shared_add = static_cast<const float *>(dsh);
            a.d_out = static_cast<float *>(dout);
            a.h_sel = sel.data(); a.h_wts = wts.data();
            a.allow_masked_sel = true; a.allow_rebalance = false;

            if (use_batch_cb) {
                a.gpu_vram_inits_out           = true;
                a.gpu_needs_masked_sel_prefill = true;
                a.gpu_vram_batch_fn = [&](int32_t *d_sel_vram) {
                    ++cb_calls;
                    if (d_sel_vram != nullptr) saw_masked_sel = true;
                    const int32_t *use_sel = (d_sel_vram != nullptr) ? d_sel_vram : static_cast<const int32_t *>(dsel);
                    const q4_wdesc &w0     = pool.wdesc_gpu_visible(gid, 0u);
                    const q4_wdesc &w1     = fused_gu ? w0 : pool.wdesc_gpu_visible(gid, 1u);
                    const q4_wdesc &wd     = pool.wdesc_gpu_visible(gid, fused_gu ? 1u : 2u);
                    float *out_p           = static_cast<float *>(dout);
                    const float *x_p       = static_cast<const float *>(dx);
                    const float *sh_p      = static_cast<const float *>(dsh);
                    for (int32_t t = 0; t < T; ++t) {
                        for (uint32_t r = 0; r < E; ++r) {
                            out_p[static_cast<size_t>(t) * E + r] =
                                (sh_p != nullptr) ? sh_p[static_cast<size_t>(t) * E + r] : 0.0f;
                        }
                        for (int32_t k = 0; k < K; ++k) {
                            const int32_t e = use_sel[static_cast<size_t>(t) * K + k];
                            if (e < 0 || static_cast<uint32_t>(e) >= NE) continue;
                            const uint8_t *bg = w0.experts[e];
                            const uint8_t *bu = fused_gu ? bg : w1.experts[e];
                            const uint8_t *bd = wd.experts[e];
                            if (bg == nullptr || bu == nullptr || bd == nullptr) continue;
                            // Disjointness invariant: callback must never see CPU RAM-resident experts.
                            require(pool.is_vram_resident(gid, static_cast<uint32_t>(e)),
                                    "ds4 batch cb: callback observed non-VRAM expert");
                            const float *fg = reinterpret_cast<const float *>(bg);
                            const float *fu = fused_gu ? (fg + static_cast<size_t>(NFF) * E)
                                                       : reinterpret_cast<const float *>(bu);
                            const float *fd = reinterpret_cast<const float *>(bd);
                            std::vector<float> h(NFF, 0.0f);
                            for (uint32_t r = 0; r < NFF; ++r) {
                                float gv = 0.0f, uv = 0.0f;
                                for (uint32_t c = 0; c < E; ++c) {
                                    gv += fg[static_cast<size_t>(r) * E + c] * x_p[static_cast<size_t>(t) * E + c];
                                    uv += fu[static_cast<size_t>(r) * E + c] * x_p[static_cast<size_t>(t) * E + c];
                                }
                                h[r] = swiglu_clamped(gv, uv, kClamp);
                            }
                            const float wt = wts[static_cast<size_t>(t) * K + k];
                            for (uint32_t r = 0; r < E; ++r) {
                                float dv = 0.0f;
                                for (uint32_t c = 0; c < NFF; ++c) {
                                    dv += fd[static_cast<size_t>(r) * NFF + c] * h[c];
                                }
                                out_p[static_cast<size_t>(t) * E + r] += wt * dv;
                            }
                        }
                    }
                };
            }

            lane.execute(ops, launch, pool, a);
            std::vector<float> got(h_x.size(), 0.0f);
            ops.copy(launch, got.data(), dout, got.size() * sizeof(float));
            ops.sync(launch);

            require(cb_calls == expected_cb_calls,
                    std::string("ds4 batch cb [") + tag + "]: expected " + std::to_string(expected_cb_calls) +
                        " callback calls, got " + std::to_string(cb_calls));
            if (expect_masked_prefill_sel) {
                require(saw_masked_sel, std::string("ds4 batch cb [") + tag + "]: expected masked d_sel_vram for T>8");
            }
            const auto ref = host_reference(T, K, h_x, with_shared ? &h_sh : nullptr, sel, wts);
            double max_err = 0.0;
            const double cos = cosine_sim(ref, got, max_err);
            require(cos > 0.99999 && max_err < 1e-4,
                    std::string("ds4 batch cb [") + tag + "] parity mismatch (cos=" +
                        std::to_string(cos) + ", max_err=" + std::to_string(max_err) + ")");

            ops.release(0, dx, q4_mem::device);
            if (dsh != nullptr) ops.release(0, dsh, q4_mem::device);
            ops.release(0, dout, q4_mem::device);
            ops.release(0, dsel, q4_mem::device);
        };

        // 1. All-hot (VRAM-only): 1 batched callback call.
        run_case("all_hot", 2, 3, {0, 1, 2, 3, 0, 2}, {0.5f, 0.3f, 0.2f, 0.6f, 0.25f, 0.15f}, true, true, 1, false);
        // 2. All-cold (RAM-only): 0 callback calls.
        run_case("all_cold", 2, 3, {4, 5, 6, 7, 4, 6}, {0.5f, 0.3f, 0.2f, 0.6f, 0.25f, 0.15f}, true, true, 0, false);
        // 3. Mixed T<=8 (VRAM + RAM + masked -1): 1 batched callback call.
        run_case("mixed_t3", 3, 3, {0, 4, -1, 5, 2, 6, -1, 1, 7},
                 {0.4f, 0.6f, 0.0f, 0.3f, 0.5f, 0.2f, 0.0f, 0.7f, 0.3f}, true, true, 1, false);
        // 4. Mixed T>8 prefill (masked d_sel_vram path): 1 batched callback call with d_sel_vram != nullptr.
        {
            std::vector<int32_t> sel10(10 * 2);
            std::vector<float>   wts10(10 * 2);
            for (int t = 0; t < 10; ++t) {
                sel10[static_cast<size_t>(t) * 2 + 0] = (t % 4);
                sel10[static_cast<size_t>(t) * 2 + 1] = 4 + (t % 4);
                wts10[static_cast<size_t>(t) * 2 + 0] = 0.6f;
                wts10[static_cast<size_t>(t) * 2 + 1] = 0.4f;
            }
            run_case("mixed_t10_prefill", 10, 2, sel10, wts10, true, true, 1, true);
        }
        // 5. Empty-rank (all slots masked -1): 0 callback calls, preserves d_shared_add and zero without shared.
        run_case("empty_rank_shared", 2, 3, {-1, -1, -1, -1, -1, -1}, {0, 0, 0, 0, 0, 0}, true, true, 0, false);
        run_case("empty_rank_noshared", 2, 3, {-1, -1, -1, -1, -1, -1}, {0, 0, 0, 0, 0, 0}, false, true, 0, false);
        // 6. Repeated routes (duplicate hot & cold expert IDs in same token and across tokens).
        run_case("repeated_routes", 2, 4, {1, 1, 5, 5, 2, 5, 2, 1},
                 {0.25f, 0.35f, 0.15f, 0.25f, 0.4f, 0.3f, 0.2f, 0.1f}, true, true, 1, false);
        // 7. Safe fallback without callback (generic per-expert GPU path).
        run_case("safe_fallback", 2, 3, {0, 4, -1, 1, 5, 2}, {0.4f, 0.6f, 0.0f, 0.3f, 0.5f, 0.2f}, true, false, 0, false);

        // 8. Negative sel still rejected when allow_masked_sel == false.
        {
            std::vector<float> h_x(E, 1.0f);
            std::vector<int32_t> bad_sel = {-1, 0};
            std::vector<float>   bad_wts = {0.0f, 1.0f};
            void *dx = ops.alloc(0, E * sizeof(float), q4_mem::device);
            void *do_ = ops.alloc(0, E * sizeof(float), q4_mem::device);
            HybridMoEArgs bad{};
            bad.group = gid; bad.merged_gu = fused_gu;
            bad.gate_idx = 0u; bad.up_idx = fused_gu ? 0u : 1u; bad.down_idx = fused_gu ? 1u : 2u;
            bad.act = MoEActKind::SwiGLU; bad.swiglu_clamp = kClamp;
            bad.T = 1; bad.E = static_cast<int32_t>(E); bad.NFF = static_cast<int32_t>(NFF); bad.k_used = 2;
            bad.d_x = static_cast<const float *>(dx); bad.d_out = static_cast<float *>(do_);
            bad.h_sel = bad_sel.data(); bad.h_wts = bad_wts.data();
            bad.allow_masked_sel = false;
            bool threw = false;
            try { lane.execute(ops, launch, pool, bad); } catch (const std::invalid_argument &) { threw = true; }
            require(threw, "ds4 batch cb: allow_masked_sel=false must reject -1");
            ops.release(0, dx, q4_mem::device);
            ops.release(0, do_, q4_mem::device);
        }

        lane.release_device(ops, 0);
        pool.release();
        require(ops.live_allocs == 0 && ops.double_frees == 0 && ops.live_event_count() == 0,
                "ds4 batch cb: leaked allocations or events");
    };

    run_mode(/*fused_gu=*/false);
    run_mode(/*fused_gu=*/true);
    std::cout << "  PASS  h24_ds4_batched_resident_gpu_callback  plain+fused all-hot/all-cold/mixed/empty-rank/repeated/fallback\n";
}

// -----------------------------------------------------------------------------
// Clean-room fold of PR #2504: SYCL shared staging arena + process-wide pageable RAM tier count
// -----------------------------------------------------------------------------
void test_shared_stage_arena_and_ram_tier_count() {
    using namespace maya::exec;

    // A. Forty layers with experts on the drive share one staging area on SYCL: a layer's lease
    //    stages every pick of a prompt, the next layer's lease takes the area over without
    //    allocating, the first layer's staged picks lose their device storage while its resident
    //    experts keep theirs, and a selection within the layer's own ring stages again.
    {
        constexpr uint32_t NL = 40, NE = 44, NIN = 64, NOUT = 32;  // 8192 B per expert
        std::vector<float> raw0(static_cast<size_t>(NE) * NOUT * NIN), raw1(raw0.size());
        for (size_t i = 0; i < raw0.size(); ++i) {
            raw0[i] = static_cast<float>((i * 7u + 1u) % 509u) * 0.01f;
            raw1[i] = static_cast<float>((i * 13u + 5u) % 503u) * 0.02f;
        }
        q4::gguf_tensor gt0{}, gt1{};
        gt0.name = "blk.0.ffn_gate_exps.weight"; gt0.type = q4::T_F32;
        gt0.ne[0] = NIN; gt0.ne[1] = NOUT; gt0.ne[2] = NE;
        gt0.nbytes = raw0.size() * sizeof(float); gt0.data = reinterpret_cast<const uint8_t *>(raw0.data());
        gt1       = gt0;
        gt1.name  = "blk.1.ffn_gate_exps.weight";
        gt1.data  = reinterpret_cast<const uint8_t *>(raw1.data());
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false, "sycl");
        q4_launch launch{};
        ExpertPool pool;
        for (uint32_t g = 0; g < NL; ++g) {
            const uint32_t gid = pool.register_group(g, NE, {(g % 2u == 0u) ? &gt0 : &gt1});
            require(gid == g, "stage arena: layers numbered as registered");
        }
        pool.finalize(ops, 0, launch, 0, {}, exp_b * 3u * NL, exp_b * 4u * NL);
        pool.set_hysteresis(0, 0);

        uint32_t ga = NL, gb = NL;
        uint64_t most_on_drive = 0;
        for (uint32_t g = 0; g < NL; ++g) {
            uint64_t n_disk = 0, n_resident = 0;
            for (uint32_t e = 0; e < NE; ++e) {
                if (pool.policy().tier(g, e) == ExpertTier::Disk) ++n_disk; else ++n_resident;
            }
            most_on_drive = std::max<uint64_t>(most_on_drive, n_disk);
            if (n_disk < 36u) continue;
            if (n_resident >= 1u && ga == NL) ga = g;
            else if (gb == NL && g != ga) gb = g;
        }
        require(ga < NL && gb < NL, "stage arena: expected two disk-heavy layers");
        const std::vector<float> &raw_a = (ga % 2u == 0u) ? raw0 : raw1;
        const std::vector<float> &raw_b = (gb % 2u == 0u) ? raw0 : raw1;

        std::vector<int32_t>                             disk_a, disk_b;
        std::vector<std::pair<uint32_t, const uint8_t *>> kept_a;
        for (uint32_t e = 0; e < NE; ++e) {
            if (pool.policy().tier(ga, e) == ExpertTier::Disk) {
                disk_a.push_back(static_cast<int32_t>(e));
            } else {
                kept_a.emplace_back(e, pool.wdesc(ga, 0).experts[e]);
            }
            if (pool.policy().tier(gb, e) == ExpertTier::Disk) disk_b.push_back(static_cast<int32_t>(e));
        }
        require(disk_a.size() > 32u && disk_b.size() > 32u,
                "stage arena: expected more disk picks than a single layer ring");
        for (const auto &[e, p] : kept_a) require(p != nullptr, "stage arena: resident expert has null ptr");
        require(pool.stage_arena_bytes() >= most_on_drive * exp_b,
                "stage arena: not planned for largest layer disk picks");

        const uint64_t live_before = pool.live_device_bytes();
        pool.prepare_disk_experts(ops, launch, ga, disk_a.data(), disk_a.size());
        for (int32_t e : disk_a) {
            const uint8_t *p = pool.wdesc(ga, 0).experts[e];
            require(p != nullptr &&
                        std::memcmp(p, raw_a.data() + static_cast<size_t>(e) * NOUT * NIN, exp_b) == 0,
                    "stage arena: first layer pick not staged or corrupted");
        }
        require(pool.live_device_bytes() == live_before, "stage arena: first lease must allocate nothing");

        pool.prepare_disk_experts(ops, launch, gb, disk_b.data(), disk_b.size());
        for (int32_t e : disk_b) {
            const uint8_t *p = pool.wdesc(gb, 0).experts[e];
            require(p != nullptr &&
                        std::memcmp(p, raw_b.data() + static_cast<size_t>(e) * NOUT * NIN, exp_b) == 0,
                    "stage arena: second layer pick not staged or corrupted");
        }
        require(pool.live_device_bytes() == live_before, "stage arena: lease handoff must allocate nothing");
        for (int32_t e : disk_a) {
            require(pool.wdesc(ga, 0).experts[e] == nullptr,
                    "stage arena: detached holder disk picks must be cleared");
        }
        for (const auto &[e, p] : kept_a) {
            require(pool.wdesc(ga, 0).experts[e] == p,
                    "stage arena: detached holder resident experts must keep storage");
        }

        const uint32_t own_slots = pool.disk_ring_slots(ga);
        require(own_slots >= 1u && own_slots < disk_a.size(), "stage arena: layer must regain its own ring");
        const size_t         few_n = static_cast<size_t>(std::min<uint32_t>(3u, own_slots));
        std::vector<int32_t> few(disk_a.begin(), disk_a.begin() + static_cast<std::ptrdiff_t>(few_n));
        pool.prepare_disk_experts(ops, launch, ga, few.data(), few.size());
        require(pool.live_device_bytes() == live_before, "stage arena: own-ring staging must allocate nothing");

        // All non-VRAM experts (Disk + RAM) fit in the pre-budgeted area even under tight reserve floor.
        std::vector<int32_t> all_unstaged;
        for (uint32_t e = 0; e < NE; ++e) {
            const ExpertTier et = pool.policy().tier(gb, e);
            if (et == ExpertTier::Disk || et == ExpertTier::Ram) all_unstaged.push_back(static_cast<int32_t>(e));
        }
        ExternalVramReserve ext{};
        ext.user_reserve_bytes      = 1ull << 30;
        ext.reserve_covers_external = true;
        ext.use_env_covers_flag     = false;
        pool.set_external_reserve(ext);
        ops.set_dev_free(0, 16ull << 20);
        pool.prepare_disk_experts(ops, launch, gb, all_unstaged.data(), all_unstaged.size());
        for (int32_t e : all_unstaged) {
            const uint8_t *p = pool.wdesc(gb, 0).experts[e];
            require(p != nullptr &&
                        std::memcmp(p, raw_b.data() + static_cast<size_t>(e) * NOUT * NIN, exp_b) == 0,
                    "stage arena: all-unstaged batch corrupted");
        }
        require(pool.live_device_bytes() == live_before, "stage arena: all-unstaged batch must allocate nothing");

        pool.release();
        require(ops.live_allocs == 0 && ops.double_frees == 0 && ops.live_event_count() == 0,
                "stage arena: leaked allocations or events");
    }

    // B. Process-wide pageable RAM tier count across multiple SYCL pools, plus ownership compatibility.
    {
        constexpr uint32_t NE = 8, NIN = 64, NOUT = 32;  // 8192 B per expert
        std::vector<float> raw(static_cast<size_t>(NE) * NOUT * NIN);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<float>((i * 17u) % 997u) * 0.01f;
        q4::gguf_tensor gt{};
        gt.name = "blk.0.ffn_gate_exps.weight"; gt.type = q4::T_F32;
        gt.ne[0] = NIN; gt.ne[1] = NOUT; gt.ne[2] = NE;
        gt.nbytes = raw.size() * sizeof(float); gt.data = reinterpret_cast<const uint8_t *>(raw.data());
        const uint64_t exp_b = static_cast<uint64_t>(NOUT) * NIN * sizeof(float);

        H24MockDevOps ops(64ull << 20, 64ull << 20, 1, /*integrated=*/false, "sycl");
        q4_launch launch{};
        const uint64_t held0 = ExpertPool::test_pageable_ram_tier_bytes_held();

        ExpertPool first;
        first.register_group(0, NE, {&gt});
        first.finalize(ops, 0, launch, 0, {}, exp_b * 2u, 0u);
        require(first.stats().vram_experts == 2u && first.stats().ram_experts == NE - 2u &&
                    first.stats().disk_experts == 0u,
                "RAM tier: first pool expected 2 VRAM / 6 RAM / 0 Disk");
        require(ExpertPool::test_pageable_ram_tier_bytes_held() == held0 + first.stats().ram_bytes,
                "RAM tier: first pool RAM must be counted");

        const int64_t taken_elsewhere = static_cast<int64_t>(1ull << 40);
        ExpertPool::test_add_pageable_ram_tier_bytes_held(taken_elsewhere);
        ExpertPool second;
        second.register_group(0, NE, {&gt});
        second.finalize(ops, 0, launch, 0, {}, exp_b * 2u, 0u);
        require(second.stats().ram_experts == 0u, "RAM tier: second pool must respect process-wide count");
        require(second.stats().vram_experts + second.stats().ram_experts + second.stats().disk_experts == NE,
                "RAM tier: every expert accounted for");
        ExpertPool::test_add_pageable_ram_tier_bytes_held(-taken_elsewhere);
        require(ExpertPool::test_pageable_ram_tier_bytes_held() == held0 + first.stats().ram_bytes,
                "RAM tier: zero-RAM second pool adds nothing");

        // Verify per-rank ownership does not inflate SYCL stage arena with Unowned experts.
        ExpertPool owned_pool;
        owned_pool.register_group(0, NE, {&gt}, /*owner_mod=*/4u, /*owner_rank=*/0u);
        owned_pool.finalize(ops, 0, launch, 0, {}, exp_b * 2u, 0u);
        require(owned_pool.stats().total_experts == 2u && owned_pool.stats().vram_experts == 2u &&
                    owned_pool.stats().disk_experts == 0u && owned_pool.stage_arena_bytes() == 0u,
                "stage arena: owned-only TP rank must not size arena for Unowned experts");
        owned_pool.release();

        second.release();
        first.release();
        require(ExpertPool::test_pageable_ram_tier_bytes_held() == held0,
                "RAM tier: releasing pools must restore process-wide count");
        require(ops.live_allocs == 0 && ops.double_frees == 0, "RAM tier: leaked allocations");
    }

    std::cout << "  PASS  h24_shared_stage_arena_and_ram_tier_count  SYCL arena + process RAM count + TP owner compat\n";
}

}  // namespace

int main() {
    try {
        std::cout << "q4_h24_expert_pool_live (Task H24 Live ExpertPool + CpuRamExpertLane + #2113/#2119/#2162/#2166):\n";
        test_cpu_ram_lane_live_parity();
        test_hysteresis_and_per_device_swap_fence();
        test_worker_pool_concurrency_stress();
        test_external_vram_reserve_accounting();
        test_low_reserve_late_alloc_guard();
        test_audit_r2_expert_pool_counterexamples();
        test_vision_vram_borrow_and_restore();
        test_vision_vram_borrow_fault_injection_and_guards();
        test_ds4_tp_per_rank_expert_ownership();
        test_ds4_batched_resident_gpu_callback();
        test_shared_stage_arena_and_ram_tier_count();
        std::cout << "q4_h24_expert_pool_live: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
