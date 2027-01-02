// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// test_v205_blitz_cpu_pool.cpp - Unit tests for V1-Speed Blitz Lane A (Pool/DMA/CPU):
//   1. Windows >64-LP multi-group physical-core discovery & pinning + synthetic 64c/128t & 96c/192t
//   2. Discrete HIP DMA enablement (prefer_gpu_mapped_ram_experts) & clean-room CpuVsPcieSplit solver
//   3. Bounded multi-wave run_gpu_disk_staged_masked & reserve-safe prepare_disk_experts_or_fit (#2495)
//   4. Two-bank async PCIe run_gpu_dma_split + calibrate_pcie_split + plan_cpu_vs_pcie_split parity
//   5. Dynamic chunk=1 descending-M group scheduling, row-parallel (< 2*nw), & adaptive prefill chunking

#include "cpu/cpu_schedule_policy.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_os.h"
#include "q4_threads.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"
#include "src/exec/runtime_policy.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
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

// Host-backed mock q4_dev_ops supporting FP32 mm/elem/copy/fill and event tracking.
class MockBlitzDevOps final : public q4_dev_ops {
public:
    std::string backend_name   = "hip";
    bool        integrated_gpu = false;
    uint64_t    total_vram     = 64ull << 20;
    uint64_t    live_dev_bytes = 0;
    uint64_t    live_allocs    = 0;
    uint64_t    double_frees   = 0;
    uint64_t    event_records  = 0;
    uint64_t    event_waits    = 0;
    uint64_t    copy_queue_ops = 0;
    uint64_t    sync_calls     = 0;
    uint64_t    copy_syncs     = 0;

    std::unordered_map<void *, std::pair<size_t, q4_mem>> allocs;
    std::unordered_map<int, int>                          events;
    int                                                   next_ev = 1;

    int n_devices() const override { return 1; }
    q4_dev_info info(int) const override {
        q4_dev_info di{};
        di.backend    = backend_name;
        di.name       = integrated_gpu ? "Mock Gorgon Halo UMA" : "Mock Discrete GPU";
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
        void *p = ::operator new(bytes, std::align_val_t{256});
        std::memset(p, 0, bytes);
        allocs[p] = {bytes, kind};
        ++live_allocs;
        if (kind == q4_mem::device) live_dev_bytes += bytes;
        return p;
    }

    void release(int, void *p, q4_mem kind) override {
        if (!p) return;
        auto it = allocs.find(p);
        if (it == allocs.end()) {
            ++double_frees;
            return;
        }
        if (it->second.second == q4_mem::device) {
            live_dev_bytes = (live_dev_bytes >= it->second.first) ? (live_dev_bytes - it->second.first) : 0ull;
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
            throw std::runtime_error("MockBlitzDevOps::event_wait: unknown event");
        }
    }

    bool event_done(int ev) override {
        return events.find(ev) != events.end();
    }

    void event_free(int ev) override {
        events.erase(ev);
    }

    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 0; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    void mm(const q4_launch &, const q4a_mm &a) override {
        const uint8_t *wbase = a.w.data;
        if (!wbase && a.w.experts) wbase = a.w.experts[0];
        if (!wbase) throw std::runtime_error("MockBlitzDevOps::mm: null weight pointer");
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
    uint32_t           n_expert = 12;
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

        auto init_t = [](q4::gguf_tensor &t, const char *nm, int64_t ne0, int64_t ne1, int64_t ne2, std::vector<float> &buf) {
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

    // Evaluates one expert on x_row[E] -> adds weighted output into out_row[E].
    void eval_ref_expert(uint32_t eid, const float *x_row, float wt, float *out_row) const {
        const size_t Esz   = static_cast<size_t>(E);
        const size_t NFFsz = static_cast<size_t>(NFF);
        std::vector<float> g(NFFsz, 0.0f);
        std::vector<float> u(NFFsz, 0.0f);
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

    // Reference GPU batch runner matching run_gpu_disk_staged_masked / run_gpu_dma_split callback signature.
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
        std::vector<float> g(NFFsz), u(NFFsz);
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

// ----------------------------------------------------------------------------
// Test 1: Synthetic 64c/128t (2x64 LP) & 96c/192t Windows Multi-Group Topology
//         + Live Host Discovery & Pinning (Windows GetLogicalProcessorInformationEx
//           & SetThreadGroupAffinity on Uranus, sysfs on Linux)
// ----------------------------------------------------------------------------
void test_multigroup_physical_core_topology() {
    // (a) Synthetic 64c/128t Threadripper: 2 processor groups of 64 LPs each (32 SMT cores/group).
    {
        const std::vector<int> group_caps = {64, 64};
        std::vector<maya::exec::PhysicalCoreDescriptor> cores;
        cores.reserve(64u);
        for (uint16_t g = 0; g < 2; ++g) {
            for (int c = 0; c < 32; ++c) {
                const uint64_t smt_pair = (3ull << (2 * c));
                cores.push_back(maya::exec::PhysicalCoreDescriptor{g, smt_pair, static_cast<int>(g)});
            }
        }
        const auto plan = maya::exec::build_interleaved_physical_core_plan(group_caps, cores, 64, 256);
        CHECK(plan.physical_cpus.size() == 64u, "64c/128t synthetic plan yields all 64 physical cores (NOT 16)");
        CHECK(plan.processor_groups == 2, "64c/128t plan spans both Windows processor groups");
        CHECK(plan.numa_nodes == 2, "64c/128t plan reports 2 NUMA nodes");

        int cnt_g0 = 0, cnt_g1 = 0;
        std::unordered_set<int> uniq;
        for (size_t i = 0; i < plan.physical_cpus.size(); ++i) {
            uniq.insert(plan.physical_cpus[i]);
            if (plan.physical_groups[i] == 0u) ++cnt_g0;
            if (plan.physical_groups[i] == 1u) ++cnt_g1;
        }
        CHECK(uniq.size() == 64u, "all 64 physical core global CPU IDs are distinct");
        CHECK(cnt_g0 == 32 && cnt_g1 == 32, "64c/128t plan assigns 32 physical cores in group 0 and 32 in group 1");
        // Verify interleaving: even indices in group 0 (<64), odd indices in group 1 (>=64).
        CHECK(plan.physical_groups[0] == 0u && plan.physical_groups[1] == 1u &&
              plan.physical_cpus[0] == 0 && plan.physical_cpus[1] == 64,
              "64c/128t plan interleaves physical cores across groups 0 and 1");
    }

    // (b) Synthetic 96c/192t (3 x 64-LP processor groups, 32 physical cores/group, cap > 64).
    {
        const std::vector<int> group_caps = {64, 64, 64};
        std::vector<maya::exec::PhysicalCoreDescriptor> cores;
        cores.reserve(96u);
        for (uint16_t g = 0; g < 3; ++g) {
            for (int c = 0; c < 32; ++c) {
                const uint64_t smt_pair = (3ull << (2 * c));
                cores.push_back(maya::exec::PhysicalCoreDescriptor{g, smt_pair, static_cast<int>(g)});
            }
        }
        const auto plan = maya::exec::build_interleaved_physical_core_plan(group_caps, cores, 96, 256);
        CHECK(plan.physical_cpus.size() == 96u, "96c/192t synthetic plan yields all 96 physical cores (>64 cap)");
        CHECK(plan.processor_groups == 3, "96c/192t plan spans all 3 processor groups");
        CHECK(plan.physical_cpus[0] == 0 && plan.physical_cpus[1] == 64 && plan.physical_cpus[2] == 128,
              "96c/192t plan interleaves groups 0, 1, and 2 round-robin");
    }

    // (c) Live host physical core discovery & ExpertWorkerPool + CpuRamExpertLane sizing/pinning.
    {
        const int phys = q4::physical_core_count();
        CHECK(phys >= 1, "q4::physical_core_count() returns >= 1");

        const auto host_plan = maya::exec::discover_host_physical_core_plan(256);
        CHECK(!host_plan.physical_cpus.empty(), "discover_host_physical_core_plan finds live host physical cores");
        CHECK(static_cast<int>(host_plan.physical_cpus.size()) <= std::max(phys, q4::os::cpu_count_online()),
              "discovered physical cores do not exceed online CPUs");

        // Passing n_threads == physical_core_count() with numa_pin=true MUST NOT clamp to 16!
        maya::exec::CpuRamExpertLane lane_phys(phys, /*numa_pin=*/true);
        CHECK(lane_phys.n_threads() == std::min(phys, 256),
              "CpuRamExpertLane(physical_core_count(), true) keeps exact physical core count");
        if (lane_phys.n_threads() > 1) {
            CHECK(lane_phys.pinned_workers() == lane_phys.n_threads() - 1,
                  "ExpertWorkerPool pins all worker threads via q4::os::set_thread_affinity");
        }

        // Verify live worker execution across all pinned threads.
        std::atomic<int> touched{0};
        lane_phys.worker_pool()->run_workers([&](int wid, int /*nd*/) {
            (void) wid;
            touched.fetch_add(1, std::memory_order_relaxed);
        });
        CHECK(touched.load() == lane_phys.n_threads(), "run_workers executes on all active threads");

        // Verify auto-sized NUMA-pinned pool (n_threads=0) uses all discovered physical cores (not 16 cap).
        maya::exec::ExpertWorkerPool auto_pool(0, /*numa_pin=*/true);
        CHECK(auto_pool.size() == std::min<int>(static_cast<int>(host_plan.physical_cpus.size()), 256),
              "ExpertWorkerPool(0, numa_pin=true) sizes to all discovered physical cores");
    }
}

// ----------------------------------------------------------------------------
// Test 2: Discrete HIP DMA Enablement & Clean-Room CpuVsPcieSplit Solver
// ----------------------------------------------------------------------------
void test_hip_dma_and_pcie_split_policy() {
    // (a) prefer_gpu_mapped_ram_experts: discrete HIP enabled alongside CUDA when can_dma_stage_ram=true;
    //     integrated UMA (Gorgon Halo) strictly false; repeatable strictly false.
    {
        const bool hip_disc_prefill = maya::policy::prefer_gpu_mapped_ram_experts(
            "hip", /*integrated=*/false, /*repeatable=*/false, /*allow_rep_def=*/false,
            /*can_dma=*/true, /*all_gpu_acc=*/true, /*cpu_lane_en=*/true, /*force_env=*/-1,
            /*T_rows=*/512u, /*caller_uses_dma=*/true, /*total=*/16384ull, /*ram=*/12288ull,
            /*n_ram_groups=*/64u, /*cold_bytes=*/2165ull << 20);
        const bool hip_disc_decode_light = maya::policy::prefer_gpu_mapped_ram_experts(
            "hip", false, false, false, true, true, true, -1,
            /*T_rows=*/1u, true, 10000ull, 3000ull, 40u, 300ull << 20);
        const bool hip_disc_no_dma = maya::policy::prefer_gpu_mapped_ram_experts(
            "hip", false, false, false, /*can_dma=*/false, true, false, -1);
        const bool hip_uma_gorgon_halo = maya::policy::prefer_gpu_mapped_ram_experts(
            "hip", /*integrated=*/true, false, false, /*can_dma=*/true, true, false, 0,
            /*T_rows=*/512u, true, 10000ull, 3000ull, 40u, 300ull << 20);
        const bool hip_repeatable = maya::policy::prefer_gpu_mapped_ram_experts(
            "hip", false, /*repeatable=*/true, false, true, true, false, 0, 512u, true);
        const bool cuda_disc_prefill = maya::policy::prefer_gpu_mapped_ram_experts(
            "cuda", false, false, false, true, true, true, -1,
            512u, true, 16384ull, 12288ull, 64u, 2165ull << 20);

        CHECK(hip_disc_prefill, "discrete HIP prefill with can_dma_stage_ram returns true");
        CHECK(hip_disc_decode_light, "discrete HIP light-spill decode with can_dma_stage_ram returns true");
        CHECK(!hip_disc_no_dma, "discrete HIP without can_dma_stage_ram stays false");
        CHECK(!hip_uma_gorgon_halo, "integrated HIP (Gorgon Halo UMA) strictly returns false");
        CHECK(!hip_repeatable, "discrete HIP under repeatable=true returns false");
        CHECK(cuda_disc_prefill, "discrete CUDA prefill with can_dma_stage_ram returns true");
    }

    // (b) Exact brute-force optimality check of compute_cpu_vs_pcie_split for n=8 with mixed hot + cold picks.
    {
        maya::policy::CpuVsPcieSplitCosts costs{};
        costs.cpu_expert_ms    = 1.20;
        costs.cpu_overhead_ms  = 0.15;
        costs.pcie_expert_ms   = 0.70;
        costs.pcie_overhead_ms = 0.08;
        costs.gpu_expert_ms    = 0.12;
        costs.disk_read_ms     = 0.90;
        costs.calibrated       = true;

        const uint32_t n         = 8u;
        const uint32_t cold_mask = 0b10100100u;  // 3 cold disk picks, 5 hot RAM picks
        const uint32_t max_slots = 5u;

        // Brute-force over all 2^8 subsets.
        double bf_best = std::numeric_limits<double>::infinity();
        for (uint32_t m = 0u; m < (1u << n); ++m) {
            uint32_t s = 0u;
            double tp = 0.0, tc = 0.0;
            for (uint32_t i = 0u; i < n; ++i) {
                const bool is_cold = ((cold_mask >> i) & 1u) != 0u;
                if (((m >> i) & 1u) != 0u) {
                    ++s;
                    tp += is_cold ? (costs.disk_read_ms + costs.pcie_expert_ms / 3.0) : costs.pcie_expert_ms;
                } else {
                    tc += costs.cpu_expert_ms + (is_cold ? costs.disk_read_ms : 0.0);
                }
            }
            if (s > max_slots) continue;
            if (s > 0u) tp += costs.pcie_overhead_ms;
            if (s < n) tc += costs.cpu_overhead_ms;
            const double val = std::fmax(tc, tp) + costs.gpu_expert_ms * static_cast<double>(s);
            if (val < bf_best) bf_best = val;
        }

        const auto sol = maya::policy::compute_cpu_vs_pcie_split(costs, n, cold_mask, max_slots, /*T_rows=*/1u,
                                                                 /*integrated=*/false, /*repeatable=*/false);
        CHECK(sol.pcie_count > 0u && sol.pcie_count <= max_slots,
              "compute_cpu_vs_pcie_split chooses a profitable hybrid split");
        CHECK(std::fabs(sol.est_total_ms - bf_best) < 1e-9,
              "compute_cpu_vs_pcie_split matches exact brute-force global optimum");
        CHECK(sol.est_total_ms < sol.est_cpu_only_ms, "hybrid split strictly beats CPU-only baseline");

        // Integrated UMA (Gorgon Halo) -> 0 PCIe copies.
        const auto sol_uma = maya::policy::compute_cpu_vs_pcie_split(costs, n, cold_mask, max_slots, 1u,
                                                                     /*integrated=*/true, false);
        CHECK(sol_uma.pcie_count == 0u && sol_uma.pcie_mask == 0u,
              "compute_cpu_vs_pcie_split returns 0 PCIe copies on integrated UMA");

        // Repeatable -> 0 PCIe copies.
        const auto sol_rep = maya::policy::compute_cpu_vs_pcie_split(costs, n, cold_mask, max_slots, 1u,
                                                                     false, /*repeatable=*/true);
        CHECK(sol_rep.pcie_count == 0u && sol_rep.pcie_mask == 0u,
              "compute_cpu_vs_pcie_split returns 0 PCIe copies under repeatable=true");

        // Prefill (T_rows = 512 > 16): selects 2-bank GPU H2D when profitable, 0 under UMA/repeatable.
        const auto sol_pf = maya::policy::compute_cpu_vs_pcie_split(costs, 64u, 0u, 32u, /*T_rows=*/512u,
                                                                    false, false);
        CHECK(sol_pf.use_gpu_prefill && sol_pf.pcie_count == 64u,
              "compute_cpu_vs_pcie_split selects 2-bank GPU H2D for profitable T_rows=512 prefill");
        const auto sol_pf_uma = maya::policy::compute_cpu_vs_pcie_split(costs, 64u, 0u, 32u, 512u, true, false);
        const auto sol_pf_rep = maya::policy::compute_cpu_vs_pcie_split(costs, 64u, 0u, 32u, 512u, false, true);
        CHECK(!sol_pf_uma.use_gpu_prefill && sol_pf_uma.pcie_count == 0u,
              "prefill split returns 0 PCIe copies on integrated UMA");
        CHECK(!sol_pf_rep.use_gpu_prefill && sol_pf_rep.pcie_count == 0u,
              "prefill split returns 0 PCIe copies under repeatable=true");

        // Low-reuse T=1 decode when calibrated parallel DDR4 beats contended PCIe:
        // T_rows=1 returns 0 PCIe copies, while prefill (T_rows=512) keeps 2-bank GPU H2D!
        maya::policy::CpuVsPcieSplitCosts cont_costs = costs;
        cont_costs.cpu_expert_ms      = 0.30;
        cont_costs.pcie_expert_ms     = 0.61;
        cont_costs.t1_pcie_contended  = true;
        const auto sol_t1_cont = maya::policy::compute_cpu_vs_pcie_split(
            cont_costs, 6u, /*cold_disk_mask=*/0u, 6u, /*T_rows=*/1u, false, false);
        CHECK(sol_t1_cont.pcie_count == 0u && sol_t1_cont.pcie_mask == 0u,
              "t1_pcie_contended keeps T=1 low-reuse decode on parallel DDR4 CPU lane");
        const auto sol_pf_cont = maya::policy::compute_cpu_vs_pcie_split(
            cont_costs, 64u, /*cold_disk_mask=*/0u, 32u, /*T_rows=*/512u, false, false);
        CHECK(sol_pf_cont.use_gpu_prefill && sol_pf_cont.pcie_count == 64u,
              "t1_pcie_contended preserves 2-bank GPU H2D for T_rows=512 prefill");
    }
}

// ----------------------------------------------------------------------------
// Test 3: Bounded Multi-Wave run_gpu_disk_staged_masked & Reserve-Safe
//         prepare_disk_experts_or_fit (#2495 249K fix)
// ----------------------------------------------------------------------------
void test_bounded_disk_staged_masked_and_reserve() {
    SyntheticMoEModel model(/*ne=*/12u, /*E=*/32, /*NFF=*/32);
    // Each expert has 3 FP32 matrices of 32*32*4 = 4096 B -> 12288 B/expert.
    const uint64_t eb = 3ull * 32ull * 32ull * sizeof(float);

    MockBlitzDevOps ops;
    ops.backend_name   = "cuda";
    ops.integrated_gpu = false;
    ops.total_vram     = 4ull << 20;

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    maya::exec::ExpertPool pool;
    const uint32_t gid = pool.register_group(0u, model.n_expert, {&model.t_gate, &model.t_up, &model.t_down});

    maya::exec::ExternalVramReserve ext{};
    ext.user_reserve_bytes     = 1ull << 20;
    ext.explicit_driver_margin = true;
    ext.driver_margin_bytes    = 0u;
    ext.use_env_covers_flag    = false;
    pool.set_external_reserve(ext);

    // Budget VRAM for ~2 experts + 1-slot disk ring, RAM for 4 experts, remaining 6 on Disk.
    const uint64_t vram_ov = 3ull * eb;
    const uint64_t ram_ov  = 4ull * eb;
    pool.finalize(ops, 0, launch, /*reserve_bytes=*/0u, "", vram_ov, ram_ov);

    const auto st = pool.stats_snapshot();
    CHECK(st.vram_experts >= 1u && st.ram_experts >= 1u && st.disk_experts >= 3u,
          "pool finalized with VRAM + RAM + Disk experts");
    CHECK(pool.disk_ring_slots(gid) >= 1u, "initial disk staging ring has >= 1 slot");

    // Tighten VRAM so live free - reserve < 2 * eb (cannot grow ring to hold all disk experts simultaneously).
    ops.total_vram = ops.live_dev_bytes + ext.user_reserve_bytes + eb / 2u;

    // Collect all disk experts.
    std::vector<int32_t> disk_ids;
    std::vector<int32_t> ram_ids;
    std::vector<int32_t> vram_ids;
    for (uint32_t e = 0; e < model.n_expert; ++e) {
        const auto tr = pool.policy().tier(gid, e);
        if (tr == maya::exec::ExpertTier::Disk) disk_ids.push_back(static_cast<int32_t>(e));
        else if (tr == maya::exec::ExpertTier::Ram) ram_ids.push_back(static_cast<int32_t>(e));
        else if (tr == maya::exec::ExpertTier::Vram) vram_ids.push_back(static_cast<int32_t>(e));
    }

    // prepare_disk_experts_or_fit MUST return false cleanly (NO reserve-floor throw!) when >=1 slot exists.
    bool threw_or_fit = false;
    bool all_fit      = true;
    try {
        all_fit = pool.prepare_disk_experts_or_fit(ops, launch, gid, disk_ids.data(), disk_ids.size());
    } catch (const std::exception &) {
        threw_or_fit = true;
    }
    CHECK(!threw_or_fit && !all_fit,
          "prepare_disk_experts_or_fit returns false cleanly without throwing when >=1 ring slot exists");

    // Test device_ledger_remaining_fn_ enforcement (0 remaining bytes -> cannot grow, still falls back cleanly).
    pool.set_device_ledger_remaining_hook([]() -> uint64_t { return 0ull; });
    ops.total_vram = ops.live_dev_bytes + ext.user_reserve_bytes + 512ull * 1024ull;
    CHECK(!pool.prepare_disk_experts_or_fit(ops, launch, gid, disk_ids.data(), disk_ids.size()),
          "prepare_disk_experts_or_fit respects device_ledger_remaining_fn_ == 0 and falls back to bounded waves");
    pool.set_device_ledger_remaining_hook({});

    // Re-tighten VRAM so ring cannot grow, leave enough room for small selection mask buffer (64 B).
    ops.total_vram = ops.live_dev_bytes + ext.user_reserve_bytes + 4096u;

    // Build T=2, K=5 selection mixing VRAM, RAM (CPU-masked), Disk (multiple waves!), and -1 masked slots.
    const int32_t T = 2, K = 5;
    std::vector<int32_t> h_sel = {
        vram_ids[0], ram_ids[0], disk_ids[0], disk_ids[1], disk_ids[2],
        -1,          disk_ids[2], ram_ids[0], disk_ids[3 % disk_ids.size()], vram_ids[0],
    };
    std::vector<float> h_wts = {0.25f, 0.15f, 0.20f, 0.25f, 0.15f, 0.0f, 0.30f, 0.25f, 0.25f, 0.20f};
    std::vector<uint8_t> cpu_mask(h_sel.size(), 0u);
    for (size_t i = 0; i < h_sel.size(); ++i) {
        if (h_sel[i] >= 0 && pool.is_ram_resident(gid, static_cast<uint32_t>(h_sel[i]))) {
            cpu_mask[i] = 1u;
        }
    }

    std::vector<float> h_x(static_cast<size_t>(T * model.E));
    std::vector<float> h_shared(static_cast<size_t>(T * model.E));
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i]      = std::sin(static_cast<float>(i + 1) * 0.17f);
        h_shared[i] = std::cos(static_cast<float>(i + 1) * 0.13f) * 0.5f;
    }

    // Compute single-pass reference (shared_add + all unmasked experts).
    std::vector<float> ref_out = h_shared;
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t k = 0; k < K; ++k) {
            const size_t idx = static_cast<size_t>(t * K + k);
            if (h_sel[idx] < 0) continue;
            model.eval_ref_expert(static_cast<uint32_t>(h_sel[idx]),
                                  h_x.data() + static_cast<size_t>(t * model.E),
                                  h_wts[idx],
                                  ref_out.data() + static_cast<size_t>(t * model.E));
        }
    }

    // Run bounded multi-wave run_gpu_disk_staged_masked on GPU + eval_cpu_experts_host on CPU!
    std::vector<float> gpu_out(static_cast<size_t>(T * model.E), 0.0f);
    std::vector<bool>  acc_flags;
    bool               saw_cpu_masked_pick = false;
    const uint32_t     ring_slots_before   = pool.disk_ring_slots(gid);
    const bool ran = pool.run_gpu_disk_staged_masked(
        ops, launch, gid, h_sel.data(), h_sel.size(), static_cast<uint32_t>(T), cpu_mask.data(),
        [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate) {
            acc_flags.push_back(accumulate);
            for (size_t i = 0; i < h_sel.size(); ++i) {
                if (cpu_mask[i] != 0u && d_sel_use[i] >= 0) saw_cpu_masked_pick = true;
            }
            model.run_wdesc_batch(d_sel_use, wdescs, h_x.data(), h_wts.data(), h_shared.data(),
                                  T, K, accumulate, gpu_out.data());
        });

    CHECK(ran, "run_gpu_disk_staged_masked succeeded under tight VRAM reserve floor");
    CHECK(!saw_cpu_masked_pick, "CPU-owned RAM picks were strictly masked out of GPU waves");
    CHECK(acc_flags.size() >= 2u, "bounded multi-wave executed multiple waves without growing ring");
    CHECK(!acc_flags.empty() && acc_flags[0] == false, "wave 0 receives accumulate=false (adds shared once)");
    bool all_rest_acc = true;
    for (size_t w = 1; w < acc_flags.size(); ++w) {
        if (!acc_flags[w]) all_rest_acc = false;
    }
    CHECK(all_rest_acc, "waves >= 1 receive accumulate=true (never double-counting shared_add)");
    CHECK(pool.disk_ring_slots(gid) == ring_slots_before, "disk ring never grew past its reserve-bounded cap");

    // Add CPU-owned RAM picks via CpuRamExpertLane::eval_cpu_experts_host.
    maya::exec::CpuRamExpertLane cpu_lane(2, /*numa_pin=*/false);
    maya::exec::HybridMoEArgs hargs{};
    hargs.group            = gid;
    hargs.gate_idx         = 0u;
    hargs.up_idx           = 1u;
    hargs.down_idx         = 2u;
    hargs.T                = T;
    hargs.E                = model.E;
    hargs.NFF              = model.NFF;
    hargs.k_used           = K;
    hargs.h_sel            = h_sel.data();
    hargs.h_wts            = h_wts.data();
    hargs.allow_masked_sel = true;
    hargs.cpu_only_mask    = cpu_mask.data();
    const uint64_t cpu_n   = cpu_lane.eval_cpu_experts_host(pool, hargs, h_x.data(), gpu_out.data());
    CHECK(cpu_n == 2u, "CPU lane evaluated exactly the 2 masked RAM picks");
    CHECK(max_abs_diff(gpu_out, ref_out) < 1e-5f,
          "combined bounded multi-wave GPU + CPU RAM output matches single-pass reference");

    // Also test full CpuRamExpertLane::execute on this exact tight 1-slot disk ring (zero reserve throw!).
    std::vector<float> exec_out(static_cast<size_t>(T * model.E), 0.0f);
    hargs.d_x           = h_x.data();
    hargs.h_x_pre       = h_x.data();
    hargs.d_shared_add  = h_shared.data();
    hargs.d_out         = exec_out.data();
    hargs.d_sel         = h_sel.data();
    hargs.allow_rebalance = false;
    hargs.gpu_staged_batch_fn = [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate) {
        model.run_wdesc_batch(d_sel_use, wdescs, h_x.data(), h_wts.data(), h_shared.data(),
                              T, K, accumulate, exec_out.data());
    };
    bool exec_threw = false;
    try {
        cpu_lane.execute(ops, launch, pool, hargs);
        ops.sync(launch);
    } catch (const std::exception &) {
        exec_threw = true;
    }
    CHECK(!exec_threw, "CpuRamExpertLane::execute succeeds via bounded disk waves under tight reserve");
    CHECK(max_abs_diff(exec_out, ref_out) < 1e-5f,
          "CpuRamExpertLane::execute bounded multi-wave output matches reference");

    cpu_lane.release_device(ops, 0);
    pool.release();
    CHECK(ops.live_allocs == 0u && ops.double_frees == 0u,
          "zero leaks and zero double-frees after bounded disk staging tests");

    // Verify throw ONLY when 0 slots can fit above the reserve floor (gr.disk_ring_slots == 0).
    {
        MockBlitzDevOps ops0;
        ops0.backend_name = "cuda";
        ops0.total_vram   = 1ull << 20;
        maya::exec::ExpertPool pool0;
        const uint32_t g0 = pool0.register_group(0u, model.n_expert, {&model.t_gate, &model.t_up, &model.t_down});
        pool0.set_ram_budget_cap(0u);
        maya::exec::ExternalVramReserve ext0{};
        ext0.user_reserve_bytes     = 1ull << 20;  // 0 bytes free above reserve
        ext0.explicit_driver_margin = true;
        ext0.driver_margin_bytes    = 0u;
        ext0.use_env_covers_flag    = false;
        pool0.set_external_reserve(ext0);
        pool0.finalize(ops0, 0, launch, 0u, "", 0u, 0u);
        CHECK(pool0.disk_ring_slots(g0) == 0u, "0-headroom finalize leaves 0 disk ring slots");
        bool threw0 = false;
        const int32_t s0[1] = {0};
        try {
            (void) pool0.prepare_disk_experts_or_fit(ops0, launch, g0, s0, 1u);
        } catch (const std::runtime_error &) {
            threw0 = true;
        }
        CHECK(threw0, "prepare_disk_experts_or_fit throws ONLY when 0 slots can fit above reserve floor");
        pool0.release();
        CHECK(ops0.live_allocs == 0u && ops0.double_frees == 0u, "zero leaks after 0-slot refusal test");
    }
}

// ----------------------------------------------------------------------------
// Test 4: Two-Bank Async PCIe run_gpu_dma_split + calibrate_pcie_split +
//         plan_cpu_vs_pcie_split + Overlapping CpuRamExpertLane::execute
// ----------------------------------------------------------------------------
void test_two_bank_async_pcie_dma_split() {
    SyntheticMoEModel model(/*ne=*/12u, /*E=*/32, /*NFF=*/32);
    const uint64_t eb = 3ull * 32ull * 32ull * sizeof(float);

    MockBlitzDevOps ops;
    ops.backend_name   = "hip";
    ops.integrated_gpu = false;
    ops.total_vram     = 128ull << 20;

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    maya::exec::ExpertPool pool;
    const uint32_t gid = pool.register_group(0u, model.n_expert, {&model.t_gate, &model.t_up, &model.t_down});
    // Place 2 experts in VRAM, all 10 remaining in pinned/mapped RAM (0 on Disk).
    pool.finalize(ops, 0, launch, /*reserve_bytes=*/1ull << 20, "", /*vram_override=*/2ull * eb,
                  /*ram_override=*/16ull * eb);

    const auto st = pool.stats_snapshot();
    CHECK(st.vram_experts == 2u && st.ram_experts == 10u && st.disk_experts == 0u,
          "DMA split test pool has 2 VRAM + 10 RAM + 0 Disk experts");

    maya::exec::CpuRamExpertLane cpu_lane(4, /*numa_pin=*/false);

    // (a) Live calibration on discrete mock ops.
    pool.calibrate_pcie_split(ops, launch, cpu_lane);
    const auto cal = pool.pcie_split_costs();
    CHECK(cal.calibrated && cal.pcie_expert_ms > 0.0 && cal.cpu_expert_ms > 0.0 && cal.gpu_expert_ms > 0.0,
          "calibrate_pcie_split produces positive calibrated costs on discrete GPU");

    // Set deterministic synthetic costs that trigger an exact partial split (some RAM on PCIe, some on CPU).
    maya::policy::CpuVsPcieSplitCosts det_costs{};
    det_costs.cpu_expert_ms    = 1.00;
    det_costs.cpu_overhead_ms  = 0.10;
    det_costs.pcie_expert_ms   = 0.80;
    det_costs.pcie_overhead_ms = 0.05;
    det_costs.gpu_expert_ms    = 0.10;
    det_costs.calibrated       = true;
    pool.set_pcie_split_costs_for_test(det_costs);

    const int32_t T = 2, K = 4;
    std::vector<int32_t> h_sel = {
        0, 2, 3, 4,   // 1 VRAM (0) + 3 RAM (2, 3, 4)
        1, 5, 6, 7,   // 1 VRAM (1) + 3 RAM (5, 6, 7)
    };
    std::vector<float> h_wts = {0.25f, 0.25f, 0.25f, 0.25f, 0.30f, 0.20f, 0.25f, 0.25f};

    std::vector<uint8_t> split_mask;
    const bool has_split = pool.plan_cpu_vs_pcie_split(gid, h_sel.data(), h_sel.size(), static_cast<uint32_t>(T), split_mask);
    CHECK(has_split, "plan_cpu_vs_pcie_split assigns a profitable subset of RAM picks to GPU PCIe staging");
    size_t n_cpu_ram = 0u, n_gpu_ram = 0u;
    for (size_t i = 0; i < h_sel.size(); ++i) {
        if (pool.is_ram_resident(gid, static_cast<uint32_t>(h_sel[i]))) {
            if (split_mask[i] != 0u) ++n_cpu_ram;
            else ++n_gpu_ram;
        }
    }
    CHECK(n_cpu_ram > 0u && n_gpu_ram > 0u,
          "decode split partitions RAM picks across BOTH CPU SIMD and GPU PCIe staging");

    // Verify repeatable override forces 0 PCIe copies.
    {
        q4::cpu::ScopedCpuRepeatableMode rep_guard(true);
        std::vector<uint8_t> rep_mask;
        const bool rep_split = pool.plan_cpu_vs_pcie_split(gid, h_sel.data(), h_sel.size(), static_cast<uint32_t>(T), rep_mask);
        CHECK(!rep_split, "plan_cpu_vs_pcie_split returns false (0 PCIe copies) under repeatable mode");
    }

    // Verify T_rows=32 prefill plan routes all RAM picks to GPU 2-bank H2D.
    {
        std::vector<uint8_t> pf_mask;
        const bool pf_split = pool.plan_cpu_vs_pcie_split(gid, h_sel.data(), h_sel.size(), 32u, pf_mask);
        CHECK(pf_split, "plan_cpu_vs_pcie_split enables GPU 2-bank H2D for profitable T_rows=32 prefill");
        bool all_zero = true;
        for (uint8_t m : pf_mask) if (m != 0u) all_zero = false;
        CHECK(all_zero, "GPU prefill plan clears cpu_only_mask so GPU runs all picks");
    }

    // Verify contended T=1 / low-reuse decode keeps cold RAM experts on CPU while prefill stays on GPU.
    {
        maya::policy::CpuVsPcieSplitCosts cont_det = det_costs;
        cont_det.cpu_expert_ms     = 0.30;
        cont_det.pcie_expert_ms    = 0.61;
        cont_det.t1_pcie_contended = true;
        pool.set_pcie_split_costs_for_test(cont_det);

        std::vector<uint8_t> low_reuse_mask;
        const bool lr_split = pool.plan_cpu_vs_pcie_split(gid, h_sel.data(), h_sel.size(), static_cast<uint32_t>(T),
                                                          low_reuse_mask);
        CHECK(!lr_split, "contended low-reuse decode (avg_rows <= 1) stays on CpuRamExpertLane");

        // Repeating the same RAM experts across 2 tokens gives avg_rows > 1 -> allows hybrid split.
        std::vector<int32_t> h_sel_reuse = {0, 2, 3, 4, 1, 2, 3, 4};
        std::vector<uint8_t> reuse_mask;
        cont_det.cpu_expert_ms = 1.00;
        pool.set_pcie_split_costs_for_test(cont_det);
        const bool r_split = pool.plan_cpu_vs_pcie_split(gid, h_sel_reuse.data(), h_sel_reuse.size(),
                                                         static_cast<uint32_t>(T), reuse_mask);
        CHECK(r_split, "multi-row reuse (avg_rows > 1) still allows hybrid PCIe+CPU split");

        std::vector<uint8_t> pf_mask;
        const bool pf_split = pool.plan_cpu_vs_pcie_split(gid, h_sel.data(), h_sel.size(), 32u, pf_mask);
        CHECK(pf_split, "contended T=1 calibration preserves GPU 2-bank H2D for T_rows=32 prefill");

        // Restore det_costs for subsequent execution parity checks.
        pool.set_pcie_split_costs_for_test(det_costs);
    }

    // Compute exact reference output.
    std::vector<float> h_x(static_cast<size_t>(T * model.E));
    std::vector<float> h_shared(static_cast<size_t>(T * model.E));
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i]      = std::cos(static_cast<float>(i + 3) * 0.19f);
        h_shared[i] = std::sin(static_cast<float>(i + 5) * 0.11f) * 0.25f;
    }
    std::vector<float> ref_out = h_shared;
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t k = 0; k < K; ++k) {
            const size_t idx = static_cast<size_t>(t * K + k);
            model.eval_ref_expert(static_cast<uint32_t>(h_sel[idx]),
                                  h_x.data() + static_cast<size_t>(t * model.E),
                                  h_wts[idx],
                                  ref_out.data() + static_cast<size_t>(t * model.E));
        }
    }

    // Run full CpuRamExpertLane::execute with use_gpu_dma_split=true + split_mask!
    const uint64_t ev_rec_before  = ops.event_records;
    const uint64_t ev_wait_before = ops.event_waits;
    const uint64_t copy_q_before  = ops.copy_queue_ops;
    std::vector<float> split_out(static_cast<size_t>(T * model.E), 0.0f);
    maya::exec::HybridMoEArgs args{};
    args.group             = gid;
    args.gate_idx          = 0u;
    args.up_idx            = 1u;
    args.down_idx          = 2u;
    args.T                 = T;
    args.E                 = model.E;
    args.NFF               = model.NFF;
    args.k_used            = K;
    args.d_x               = h_x.data();
    args.h_x_pre           = h_x.data();
    args.h_sel             = h_sel.data();
    args.h_wts             = h_wts.data();
    args.d_shared_add      = h_shared.data();
    args.d_out             = split_out.data();
    args.d_sel             = h_sel.data();
    args.cpu_only_mask     = split_mask.data();
    args.use_gpu_dma_split = true;
    args.allow_rebalance   = false;
    args.gpu_staged_batch_fn = [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate) {
        model.run_wdesc_batch(d_sel_use, wdescs, h_x.data(), h_wts.data(), h_shared.data(),
                              T, K, accumulate, split_out.data());
    };
    cpu_lane.execute(ops, launch, pool, args);
    ops.sync(launch);

    CHECK(ops.copy_queue_ops > copy_q_before, "run_gpu_dma_split issued async H2D copies on q4_queue_copy");
    CHECK(ops.event_records > ev_rec_before && ops.event_waits > ev_wait_before,
          "run_gpu_dma_split synchronized copy->compute via ops.event_record / ops.event_wait");
    CHECK(max_abs_diff(split_out, ref_out) < 1e-5f,
          "2-bank async PCIe split + CpuRamExpertLane matches single-pass reference");

    // Also force multi-bank 2-bank H2D (bank_cap = 2 slots, 6 RAM experts on GPU -> 3 banks!) and verify bit-exact!
    {
        MockBlitzDevOps ops_mb;
        ops_mb.backend_name   = "hip";
        ops_mb.integrated_gpu = false;
        // Keep free above the 32 MiB local_reserve floor with ~5*eb of bank headroom (2 slots/bank).
        ops_mb.total_vram     = (64ull << 20);

        maya::exec::ExpertPool pool_mb;
        const uint32_t gmb = pool_mb.register_group(0u, model.n_expert, {&model.t_gate, &model.t_up, &model.t_down});
        maya::exec::ExternalVramReserve ext_mb{};
        ext_mb.user_reserve_bytes     = (32ull << 20);
        ext_mb.explicit_driver_margin = true;
        ext_mb.driver_margin_bytes    = 0u;
        ext_mb.use_env_covers_flag    = false;
        pool_mb.set_external_reserve(ext_mb);
        pool_mb.finalize(ops_mb, 0, launch, 0u, "", 2ull * eb, 16ull * eb);
        // Set free - reserve = 5*eb + 8 KiB -> want = 2*eb (bank_cap = 2 slots/bank), so 5 GPU RAM picks use 3 waves across 2 banks!
        ops_mb.total_vram = ops_mb.live_dev_bytes + ext_mb.user_reserve_bytes + 5ull * eb + 8192u;

        const uint64_t copy_syncs_before = ops_mb.copy_syncs;
        std::vector<uint8_t> mb_mask = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u};  // 1 VRAM + 5 RAM on GPU, 1 RAM on CPU
        bool used_multi_bank = false;
        std::vector<float> mb_out(static_cast<size_t>(T * model.E), 0.0f);
        const bool ran_mb = pool_mb.run_gpu_dma_split(
            ops_mb, launch, gmb, h_sel.data(), h_sel.size(), /*T_rows=*/20u, mb_mask.data(),
            [&](const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate) {
                model.run_wdesc_batch(d_sel_use, wdescs, h_x.data(), h_wts.data(), h_shared.data(),
                                      T, K, accumulate, mb_out.data());
            },
            &used_multi_bank, /*allow_rebalance=*/false, h_sel.data());
        CHECK(ran_mb && used_multi_bank, "run_gpu_dma_split executed 2-bank multi-wave async H2D");
        // Finish the 1 remaining CPU-assigned pick on host.
        maya::exec::HybridMoEArgs mb_args = args;
        mb_args.group         = gmb;
        mb_args.cpu_only_mask = mb_mask.data();
        (void) cpu_lane.eval_cpu_experts_host(pool_mb, mb_args, h_x.data(), mb_out.data());
        CHECK(max_abs_diff(mb_out, ref_out) < 1e-5f,
              "2-bank multi-wave run_gpu_dma_split + CPU partial matches single-pass reference");
        (void) copy_syncs_before;
        pool_mb.release();
        CHECK(ops_mb.live_allocs == 0u && ops_mb.double_frees == 0u, "zero leaks in multi-bank DMA split test");
    }

    cpu_lane.release_device(ops, 0);
    pool.release();
    CHECK(ops.live_allocs == 0u && ops.double_frees == 0u, "zero leaks in DMA split test");
}

// ----------------------------------------------------------------------------
// Test 5: Dynamic chunk=1 Descending-M Group Scheduling, Row-Parallel (<2*nw),
//         & Adaptive q4_serve.cpp Prefill Sub-Chunking
// ----------------------------------------------------------------------------
void test_dynamic_group_sched_and_adaptive_prefill() {
    // (a) Adaptive prefill chunking helper (used by q4_serve.cpp).
    {
        CHECK(maya::policy::resolve_adaptive_prefill_chunk(512, 512, 5000.0) == 512,
              "<=10 s chunk keeps 512 prefill chunk");
        CHECK(maya::policy::resolve_adaptive_prefill_chunk(512, 512, 10000.0) == 512,
              "exact 10 s boundary keeps 512 prefill chunk");
        CHECK(maya::policy::resolve_adaptive_prefill_chunk(512, 512, 12500.0) == 128,
              ">10 s chunk scales 512 down to 128 tokens");
        CHECK(maya::policy::resolve_adaptive_prefill_chunk(512, 128, 22000.0) == 64,
              ">20 s chunk scales 128 down to 64 tokens");
        CHECK(maya::policy::resolve_adaptive_prefill_chunk(512, 512, 25000.0) == 64,
              ">20 s chunk scales 512 directly down to 64 tokens");
        CHECK(maya::policy::resolve_adaptive_prefill_chunk(32, 32, 25000.0) == 32,
              "small base_chunk=32 is never enlarged above base_chunk");
        CHECK(maya::policy::resolve_adaptive_prefill_chunk(512, 128, std::numeric_limits<double>::quiet_NaN()) == 128,
              "non-finite chunk duration preserves current chunk safely");
    }

    // (b) Skewed prefill routing: verify group_parallel_steps_ (n_groups >= 2*nw) and
    //     row_parallel_steps_ (n_groups < 2*nw) both match 1-thread reference bit-for-bit!
    SyntheticMoEModel model(/*ne=*/20u, /*E=*/32, /*NFF=*/32);
    const uint64_t eb = 3ull * 32ull * 32ull * sizeof(float);

    MockBlitzDevOps ops;
    ops.backend_name   = "cuda";
    ops.integrated_gpu = false;
    ops.total_vram     = 64ull << 20;
    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    maya::exec::ExpertPool pool;
    const uint32_t gid = pool.register_group(0u, model.n_expert, {&model.t_gate, &model.t_up, &model.t_down});
    // Put 0 in VRAM, all 20 in RAM.
    pool.finalize(ops, 0, launch, /*reserve_bytes=*/1ull << 20, "", /*vram_override=*/0u, /*ram_override=*/24ull * eb);

    // Build skewed T=16, K=2 routing: expert 0 is hot (M=16), experts 1..15 have M=1 -> 16 groups total.
    const int32_t T = 16, K = 2;
    std::vector<int32_t> h_sel(static_cast<size_t>(T * K));
    std::vector<float>   h_wts(static_cast<size_t>(T * K));
    for (int32_t t = 0; t < T; ++t) {
        h_sel[static_cast<size_t>(t * K + 0)] = 0;
        h_sel[static_cast<size_t>(t * K + 1)] = 1 + (t % 15);
        h_wts[static_cast<size_t>(t * K + 0)] = 0.6f;
        h_wts[static_cast<size_t>(t * K + 1)] = 0.4f;
    }
    std::vector<float> h_x(static_cast<size_t>(T * model.E));
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i + 1) * 0.23f);

    maya::exec::CpuRamExpertLane lane1(1, /*numa_pin=*/false);
    maya::exec::CpuRamExpertLane lane4(4, /*numa_pin=*/false);

    std::vector<float> out1(static_cast<size_t>(T * model.E), 0.0f);
    std::vector<float> out4(static_cast<size_t>(T * model.E), 0.0f);

    maya::exec::HybridMoEArgs args{};
    args.group           = gid;
    args.gate_idx        = 0u;
    args.up_idx          = 1u;
    args.down_idx        = 2u;
    args.T               = T;
    args.E               = model.E;
    args.NFF             = model.NFF;
    args.k_used          = K;
    args.d_x             = h_x.data();
    args.h_x_pre         = h_x.data();
    args.h_sel           = h_sel.data();
    args.h_wts           = h_wts.data();
    args.allow_rebalance = false;

    args.d_out = out1.data();
    lane1.execute(ops, launch, pool, args);
    ops.sync(launch);

    // 16 groups >= 2 * 4 (8) -> group_parallel_steps_ with descending-M chunk=1 work stealing!
    const auto st4_pre = lane4.stats();
    args.d_out = out4.data();
    lane4.execute(ops, launch, pool, args);
    ops.sync(launch);
    const auto st4_post = lane4.stats();
    CHECK(st4_post.group_parallel_steps == st4_pre.group_parallel_steps + 1u,
          "n_groups=16 >= 2*nw=8 dispatches group_parallel_steps_");
    CHECK(max_abs_diff(out1, out4) == 0.0f,
          "descending-M chunk=1 group_parallel_steps_ is bit-exact against 1-thread reference");

    // Now test n_groups=6 < 2*nw=8 -> MUST dispatch row_parallel_steps_ (not group_parallel_steps_)!
    std::vector<int32_t> h_sel_rp = {0, 1, 2, 3, 4, 5};
    std::vector<float>   h_wts_rp = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    std::vector<float>   out1_rp(static_cast<size_t>(3 * model.E), 0.0f);
    std::vector<float>   out4_rp(static_cast<size_t>(3 * model.E), 0.0f);
    args.T     = 3;
    args.k_used = 2;
    args.h_sel = h_sel_rp.data();
    args.h_wts = h_wts_rp.data();
    args.d_out = out1_rp.data();
    lane1.execute(ops, launch, pool, args);
    ops.sync(launch);

    const auto rp_pre = lane4.stats();
    args.d_out = out4_rp.data();
    lane4.execute(ops, launch, pool, args);
    ops.sync(launch);
    const auto rp_post = lane4.stats();
    CHECK(rp_post.row_parallel_steps == rp_pre.row_parallel_steps + 1u,
          "n_groups=6 < 2*nw=8 dispatches row_parallel_steps_");
    CHECK(max_abs_diff(out1_rp, out4_rp) < 1e-6f,
          "row_parallel_steps_ for n_groups < 2*nw matches 1-thread reference");

    // Verify eval_cpu_experts_host 2-wave row-parallel path (n_slots < 2*nw) matches 1-thread reference.
    {
        std::vector<float> host1(static_cast<size_t>(3 * model.E), 0.0f);
        std::vector<float> host4(static_cast<size_t>(3 * model.E), 0.0f);
        const uint64_t n1 = lane1.eval_cpu_experts_host(pool, args, h_x.data(), host1.data());
        const uint64_t n4 = lane4.eval_cpu_experts_host(pool, args, h_x.data(), host4.data());
        CHECK(n1 == 6u && n4 == 6u, "eval_cpu_experts_host evaluates all 6 RAM slots");
        CHECK(max_abs_diff(host1, host4) < 1e-5f,
              "eval_cpu_experts_host 2-wave row-parallel matches 1-thread reference");
        CHECK(max_abs_diff(out1_rp, host4) < 1e-5f,
              "eval_cpu_experts_host 2-wave row-parallel matches execute() reference");
    }

    lane1.release_device(ops, 0);
    lane4.release_device(ops, 0);
    pool.release();
    CHECK(ops.live_allocs == 0u && ops.double_frees == 0u, "zero leaks in dynamic scheduling test");
}

}  // namespace

int main() {
    test_multigroup_physical_core_topology();
    test_hip_dma_and_pcie_split_policy();
    test_bounded_disk_staged_masked_and_reserve();
    test_two_bank_async_pcie_dma_split();
    test_dynamic_group_sched_and_adaptive_prefill();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_v205_blitz_cpu_pool: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_v205_blitz_cpu_pool: ALL PASSED\n");
    return 0;
}
