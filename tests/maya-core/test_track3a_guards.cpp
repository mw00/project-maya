// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// test_track3a_guards.cpp - Unit tests for v1.2.43 Hy4.1-Flash & DeepSeek-V4.1-Flash
// standalone guards and policies (Track 3A).

#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_dev_hcfast.h"
#include "q4_dev_mm_multi.h"
#include "gpu/q4a_attn.h"
#include "gpu/q4a_gdn.h"
#include "gpu/q4a_hc.h"
#include "gpu/q4a_head.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_norm.h"
#include "gpu/q4a_ple.h"
#include "gpu/q4a_selftest.h"
#include "src/backend/backend_abi.h"
#include "src/backend/mixed.h"
#include "src/backend/provider.h"
#include "src/exec/ds4_v1243_policy.h"
#include "src/exec/gpu_model.h"
#include "src/exec/hy4_v1243_guards.h"
#include "sycl/q4s_release_state.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
#if defined(_WIN32)
#    include <process.h>
#else
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace {

static int g_fail = 0;

static void check(bool ok, const char *msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg);
    } else {
        std::printf("  PASS  %s\n", msg);
    }
}

static std::atomic<int> g_sp_sync_fail_budget{0};
static std::atomic<int> g_sp_freed{0};
static std::atomic<int> g_sp_cb{0};

struct SplitMockOps final : public q4_dev_ops {
    std::atomic<uintptr_t> next_ptr{0x500000u};

    int n_devices() const override { return 1; }
    q4_dev_info info(int) const override {
        q4_dev_info d{};
        d.index   = 0;
        d.backend = "mock";
        d.name    = "mock0";
        d.arch    = "mock";
        return d;
    }
    void *alloc(int, size_t, q4_mem) override {
        return reinterpret_cast<void *>(next_ptr.fetch_add(64u, std::memory_order_relaxed));
    }
    void release(int, void *p, q4_mem) override {
        if (p != nullptr) g_sp_freed.fetch_add(1, std::memory_order_relaxed);
    }
    q4_release_outcome release_checked(int, void *p, q4_mem, std::string *) noexcept override {
        if (p != nullptr) g_sp_freed.fetch_add(1, std::memory_order_relaxed);
        return {true, false, false};
    }
    bool adopt_deferred_release(int, void *, q4_mem, maya_reclaim_cb_v1, void *) noexcept override {
        return false;  // force Split::retry_retained_releases to fail adopt and forward to children!
    }
    void copy(const q4_launch &, void *, const void *, size_t) override {}
    void copy_peer(int, void *, int, const void *, size_t) override {}
    void fill(const q4_launch &, void *, int, size_t) override {}
    int event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {
        if (g_sp_sync_fail_budget.fetch_sub(1, std::memory_order_relaxed) > 0) {
            throw q4::error("mock split sync fail");
        }
    }
    void graph_begin(const q4_launch &) override {}
    int graph_end(const q4_launch &) override { return 1; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}
    void fb(const q4_launch &, const q4a_fb &) override {}
#define MOCK_SPLIT_OP(name, type) void name(const q4_launch &, const type &) override {}
    Q4_DEV_FAMILIES(MOCK_SPLIT_OP)
#undef MOCK_SPLIT_OP
};

static std::vector<q4_dev_info> split_mock_probe() { return {SplitMockOps().info(0)}; }
static SplitMockOps *split_mock_open(const std::vector<int> &, bool) { return new SplitMockOps(); }

}  // namespace

int main() {
    std::printf("=== Track 3A: v1.2.43 Hy4 & DS4 Guards / Policies Unit Tests ===\n");

    // -------------------------------------------------------------------------
    // 1. Hy4 #1328 persistent route/memo guards
    // -------------------------------------------------------------------------
    {
        using namespace maya::hy4;
        check(!prompt_route_chunk_eligible(64, 4096), "Hy4 #1328: reject tiny 64-tok chunk when Tc=4096");
        check(prompt_route_chunk_eligible(256, 4096), "Hy4 #1328: accept 256-tok chunk when Tc=4096");
        check(prompt_route_chunk_eligible(128, 128), "Hy4 #1328: accept full chunk T==Tc==128");
        check(!route_persist_ctx_safe(131072, false), "Hy4 #1328: refuse persisting at >=128K context");
        check(!route_persist_ctx_safe(65536, true), "Hy4 #1328: refuse persisting when KV streaming active");
        check(route_persist_ctx_safe(65536, false), "Hy4 #1328: allow persisting at 64K non-streaming");

        const double nan = std::numeric_limits<double>::quiet_NaN();
        check(prompt_route_rates_sane(12.0, {55.0, 0.0}, {32, 0}, {24.0, 24.0}, 10.0),
              "Hy4 #1328: accept sane CPU lane + H2D streaming rates");
        check(!prompt_route_rates_sane(nan, {55.0}, {32}, {24.0}, 10.0),
              "Hy4 #1328: reject NaN lane_us");
        check(!prompt_route_rates_sane(120.0, {55.0}, {32}, {24.0}, 10.0),
              "Hy4 #1328: reject >8x probe thrashing outlier");
        check(!prompt_route_rates_sane(12.0, {500.0}, {32}, {24.0}, 10.0),
              "Hy4 #1328: reject >10x ideal H2D streaming outlier");
        check(q4x_memo_sane(18.0, 22.0, 15.0) && !q4x_memo_sane(200.0, 22.0, 15.0),
              "Hy4 #1328: q4x_memo_sane accepts normal timings and rejects 10x outlier");
        check(fetch_memo_sane(16, 16, 120.0, 80.0, 75.0) && !fetch_memo_sane(12, 16, 120.0, 80.0, 75.0),
              "Hy4 #1328: fetch_memo_sane rejects partial-RAM-layer runs");

        // Atomic write + unique per-call temp path
        const auto tmp_dir = std::filesystem::temp_directory_path();
        const std::string route_file = (tmp_dir / "maya_track3a_route_guard_test.txt").string();
        const std::string t1 = route_temp_path(route_file);
        const std::string t2 = route_temp_path(route_file);
        check(t1 != t2, "Hy4 #1328: route_temp_path produces unique paths per call");
        check(atomic_write_route_file(route_file, "lane_us=12.5\n"), "Hy4 #1328: atomic_write_route_file succeeds");
        std::ifstream ifs(route_file);
        std::string got;
        std::getline(ifs, got);
        ifs.close();
        std::filesystem::remove(route_file);
        check(got == "lane_us=12.5", "Hy4 #1328: atomic_write_route_file content verified");
    }

    // -------------------------------------------------------------------------
    // 2. Hy4 be0779b1 skip_xf32 / skip_xa32 & batched --parallel graph guards
    // -------------------------------------------------------------------------
    {
        using namespace maya::hy4;
        SkipXf32Input ok_in{};
        ok_in.hs_on             = false;
        ok_in.hs_peer           = false;
        ok_in.router_is_bf16    = true;
        ok_in.rdown_quantized   = true;
        ok_in.sh_gate_quantized = true;
        ok_in.sh_up_quantized   = true;
        check(allow_skip_xf32(ok_in), "Hy4 be0779b1: skip_xf32 allowed on solo GPU with BF16 router + quantized FFN");

        SkipXf32Input hs = ok_in;
        hs.hs_on = true;
        check(!allow_skip_xf32(hs), "Hy4 be0779b1: skip_xf32 blocked on 2-GPU helper split (hs_on)");

        SkipXf32Input peer = ok_in;
        peer.hs_peer = true;
        check(!allow_skip_xf32(peer), "Hy4 be0779b1: skip_xf32 blocked on 2-GPU helper peer (hs_peer)");

        SkipXf32Input f32_router = ok_in;
        f32_router.router_is_bf16 = false;
        check(!allow_skip_xf32(f32_router), "Hy4 be0779b1: skip_xf32 blocked when router is not BF16");

        SkipXa32Input xa_ok{true, true, true};
        SkipXa32Input xa_bad{true, false, true};
        check(allow_skip_xa32(xa_ok) && !allow_skip_xa32(xa_bad),
              "Hy4 be0779b1: skip_xa32 requires all attention inputs quantized");

        check(allow_parallel_batch_graph(4, 2, true, false) && !allow_parallel_batch_graph(1, 2, true, false) &&
                  !allow_parallel_batch_graph(4, 2, true, true),
              "Hy4 parallel batch graph guard checks slots, GPUs, and CPU-lane fallback");
    }

    // -------------------------------------------------------------------------
    // 3. DS4 #2229/#2239 HC vec8 T > 16 guards, #2233 NE=2, #2237 sdot4
    // -------------------------------------------------------------------------
    {
        using namespace maya::ds4;
        check(!allow_hc_pre_norm4_vec8(4, 4096, 16, 64, 64, 64, 32),
              "DS4 #2229: hc_pre_norm4_vec8 disabled for T <= 16");
        check(allow_hc_pre_norm4_vec8(4, 4096, 17, 64, 64, 64, 32),
              "DS4 #2229: hc_pre_norm4_vec8 enabled for T > 16 with 32B/16B alignment");
        check(!allow_hc_post_inplace4_inv_vec8(4, 4096, 8, 32, 64, true, 64, 64, 32),
              "DS4 #2239: hc_post_inplace4_inv_vec8 disabled for T <= 16");
        check(allow_hc_post_inplace4_inv_vec8(4, 4096, 32, 32, 64, true, 64, 64, 32),
              "DS4 #2239: hc_post_inplace4_inv_vec8 enabled for T > 16");

        check(select_moe_group_ne(1) == 1 && select_moe_group_ne(2) == 2 && select_moe_group_ne(3) == 4 &&
                  select_moe_group_ne(7) == 8 && select_moe_group_ne(12) == 16,
              "DS4 #2233: select_moe_group_ne includes NE=2 bucket");
        check(allow_mx_down_rows2(2, 4096, 128u) && !allow_mx_down_rows2(4, 4096, 128u) &&
                  !allow_mx_down_rows2(2, 4095, 128u),
              "DS4 #2233: mx_down_rows2 allowed for NE={1,2,8} with even n_embd & grid_x");

        check(arch_supports_sdot4_indexer("gfx906", 0) && arch_supports_sdot4_indexer("gfx1030", 0) &&
                  !arch_supports_sdot4_indexer("gfx1100", 0) && arch_supports_sdot4_indexer("sm_120", 120),
              "DS4 #2237: sdot4 indexer gate enables gfx906, gfx1030 (RDNA2), and CUDA cc >= 61");
    }

    // -------------------------------------------------------------------------
    // 4. DS4 #2199 ParLookupGate (unbiased continuation tracking & pure extension)
    // -------------------------------------------------------------------------
    {
        using namespace maya::ds4;
        ParLookupGate gate;
        const float conf[3] = {0.95f, 0.90f, 0.85f};
        double q_ds[3] = {};
        ParLookupGate::conf_chain(conf, 3, q_ds);
        check(std::fabs(q_ds[2] - 0.95 * 0.90 * 0.85) < 1e-6, "DS4 #2199: conf_chain computes cumulative probabilities");

        std::vector<double> ext;
        const int n_ext = gate.extend(q_ds, 3, 8, /*match=*/24, /*tau_eff=*/0.30, ext);
        check(n_ext > 3 && (int) ext.size() == n_ext && ext[3] < ext[2],
              "DS4 #2199: ParLookupGate extends DSpark prefix with monotonic probabilities on high-prior match");

        // Poison bucket 3 with repeated misses -> must stop extending and fade gently when skipped
        for (int i = 0; i < 12; ++i) gate.observe(24, 4, 0);
        bool faded = false;
        const int n_blocked = gate.extend(q_ds, 3, 8, 24, 0.30, ext, &faded);
        check(n_blocked == 0 && faded, "DS4 #2199: ParLookupGate blocks poor bucket and fades gently toward prior");
    }

    // -------------------------------------------------------------------------
    // 5. DS4 #2162 discrete HIP low-reserve guard + v1.2.42 P2 TP trim & DSpark auto-yield
    // -------------------------------------------------------------------------
    {
        using namespace maya::ds4;
        const size_t mb = (size_t) 1u << 20;
        check(hip_cold_late_floor_bytes(256 * mb, true, false, false) == 256 * mb,
              "DS4 #2162: discrete HIP --reserve-mib 256 holds 256 MiB cold late floor up to 512 MiB");
        check(hip_cold_late_floor_bytes(256 * mb, false, false, false) == 0u &&
                  hip_cold_late_floor_bytes(256 * mb, true, true, false) == 0u &&
                  hip_cold_late_floor_bytes(512 * mb, true, false, false) == 0u,
              "DS4 #2162: zero impact on CUDA, integrated APUs, or --reserve-mib >= 512");
        check(hip_post_load_headroom_risk(150 * mb, 256 * mb, true, false) == 2 &&
                  hip_post_load_headroom_risk(300 * mb, 256 * mb, true, false) == 1 &&
                  hip_post_load_headroom_risk(450 * mb, 256 * mb, true, false) == 0,
              "DS4 #2162: headroom risk classifies critical (<192 MiB), warn (<384 MiB), ok (>=384 MiB)");
        check(vram_late_shortfall_tolerance(256 * mb) == 16 * mb &&
                  vram_late_shortfall_tolerance(1024 * mb) == 64 * mb,
              "DS4 #2162: shortfall tolerance tightened to reserve/16 for small explicit reserves");

        // Exact per-member TP slot trimming
        std::vector<TpTrimLayer> layers = {
            {10, true, {100.0, 120.0}},
            {8,  true, {100.0, 100.0}},
            {4,  false, {50.0, 0.0}},
        };
        std::vector<int> trimmed;
        int fail_m = -1;
        const bool ok = trim_tp_member_slots(layers, {2000.0, 1800.0}, &trimmed, &fail_m);
        check(ok && fail_m == -1 && layers[0].n_vram < 10 && layers[2].n_vram == 4,
              "DS4 TP trim: trims split trunk slots first while preserving single-device MTP until needed");

        // DSpark auto-yield
        DsparkAutoYieldInput ay{};
        ay.enabled      = true;
        ay.explicit_cap = false;
        ay.main_budget  = 50.0;
        ay.main_want    = 100.0;
        ay.threshold    = 0.60;
        check(dspark_auto_yield(ay), "DS4 DSpark auto-yield triggers when main_fit < 0.60");
        ay.explicit_cap = true;
        check(!dspark_auto_yield(ay), "DS4 DSpark auto-yield yields to explicit MAYA_DS4_DRAFT_VRAM");
        check(dspark_auto_yield_keep(8, 64, 300.0, 100.0) == 3,
              "DS4 DSpark auto-yield keep caps slots by room / ucount");
    }

    // -------------------------------------------------------------------------
    // 6. P2.3: Engram cgroup v2 mountinfo/namespace parser & per-source buffered tracker
    // -------------------------------------------------------------------------
    {
        using namespace maya::e2e;
        const uint64_t gib = 1ull << 30;
        const uint64_t mib = 1ull << 20;

        // 6a. Subtree bind mount (/tenant -> /sys/fs/cgroup) with multiple cgroup2 mounts of same hierarchy.
        {
            const std::string cg = "0::/tenant/job/worker\n";
            const std::string mi =
                "29 1 0:26 / /mnt/host-cg rw,nosuid - cgroup2 cgroup2 rw\n"
                "30 1 0:26 /tenant /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw\n"
                "31 1 0:26 /tenant/job /sys/fs/cgroup/job rw,nosuid - cgroup2 cgroup2 rw\n";
            std::map<std::string, std::string> files = {
                {"/mnt/host-cg/cgroup.controllers", "cpu memory\n"},
                {"/mnt/host-cg/tenant/memory.max", "max\n"},
                {"/mnt/host-cg/tenant/job/memory.max", std::to_string(2ull * gib) + "\n"},
                {"/mnt/host-cg/tenant/job/memory.current", std::to_string(512ull * mib) + "\n"},
                {"/mnt/host-cg/tenant/job/worker/memory.max", std::to_string(4ull * gib) + "\n"},
                {"/mnt/host-cg/tenant/job/worker/memory.current", std::to_string(1ull * gib) + "\n"},
                {"/sys/fs/cgroup/memory.max", "max\n"},
                {"/sys/fs/cgroup/job/worker/memory.max", std::to_string(4ull * gib) + "\n"},
                {"/sys/fs/cgroup/job/worker/memory.current", std::to_string(1ull * gib) + "\n"},
                {"/sys/fs/cgroup/job/memory.max", std::to_string(2ull * gib) + "\n"},
                {"/sys/fs/cgroup/job/memory.current", std::to_string(512ull * mib) + "\n"},
            };
            auto reader = [&](const std::string &p, std::string &out) -> EngramCgroupReadStatus {
                auto it = files.find(p);
                if (it == files.end()) return EngramCgroupReadStatus::NotFound;
                out = it->second;
                return EngramCgroupReadStatus::Ok;
            };
            // Min slack across all verified ancestor mounts is 2 GiB - 512 MiB = 1536 MiB.
            const uint64_t hr = compute_engram_host_headroom_from_proc(16ull * gib, cg, mi, reader, 256ull * mib);
            check(hr == (1536ull - 256ull) * mib,
                  "P2.3 cgroup2 multi-mount hierarchy walks verified ancestors and takes tightest slack");
        }

        // 6a-2. Broader mount (/all, root /) exposes tighter /tenant ancestor above /local (root /tenant/job).
        {
            const std::string cg = "0::/tenant/job/worker\n";
            const std::string mi =
                "29 1 0:26 / /all rw,nosuid - cgroup2 cgroup2 rw\n"
                "31 1 0:26 /tenant/job /local rw,nosuid - cgroup2 cgroup2 rw\n";
            std::map<std::string, std::string> files = {
                {"/all/cgroup.controllers", "cpu memory\n"},
                {"/all/tenant/memory.max", std::to_string(1ull * gib) + "\n"},
                {"/all/tenant/memory.current", std::to_string(1ull * gib) + "\n"},
                {"/all/tenant/job/memory.max", "max\n"},
                {"/all/tenant/job/worker/memory.max", "max\n"},
                {"/local/memory.max", "max\n"},
                {"/local/worker/memory.max", "max\n"},
            };
            auto reader = [&](const std::string &p, std::string &out) -> EngramCgroupReadStatus {
                auto it = files.find(p);
                if (it == files.end()) return EngramCgroupReadStatus::NotFound;
                out = it->second;
                return EngramCgroupReadStatus::Ok;
            };
            const uint64_t hr_zero = compute_engram_host_headroom_from_proc(16ull * gib, cg, mi, reader, 0ull);
            files["/all/tenant/memory.current"] = std::to_string(768ull * mib) + "\n";
            const uint64_t hr_tight = compute_engram_host_headroom_from_proc(16ull * gib, cg, mi, reader, 0ull);
            // Missing /all/tenant/memory.max on broader mount cannot resolve ancestor -> conservative 0!
            files.erase("/all/tenant/memory.max");
            const uint64_t hr_unres = compute_engram_host_headroom_from_proc(16ull * gib, cg, mi, reader, 0ull);
            check(hr_zero == 0ull && hr_tight == 256ull * mib && hr_unres == 0ull,
                  "P2.3 broader cgroup2 mount enforces tighter ancestor (zero & 256 MiB) and fails closed if unresolvable");
        }

        // 6b. Global root cgroup (/) with absent memory.max + readable cgroup.controllers uses host MemAvailable.
        {
            const std::string cg = "0::/\n";
            const std::string mi = "30 1 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
            auto reader = [&](const std::string &p, std::string &out) -> EngramCgroupReadStatus {
                if (p == "/sys/fs/cgroup/cgroup.controllers") {
                    out = "cpu memory pids\n";
                    return EngramCgroupReadStatus::Ok;
                }
                return EngramCgroupReadStatus::NotFound;
            };
            const uint64_t hr = compute_engram_host_headroom_from_proc(8ull * gib, cg, mi, reader, 0ull);
            check(hr == 8ull * gib, "P2.3 genuine global root with readable cgroup.controllers retains MemAvailable");
        }

        // 6c. Subtree root (/tenant) with missing memory.max MUST fail conservative to 0 (never assume unlimited!).
        {
            const std::string cg = "0::/tenant\n";
            const std::string mi = "30 1 0:26 /tenant /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
            auto reader = [&](const std::string &p, std::string &out) -> EngramCgroupReadStatus {
                if (p == "/sys/fs/cgroup/cgroup.controllers") {
                    out = "cpu memory\n";
                    return EngramCgroupReadStatus::Ok;
                }
                return EngramCgroupReadStatus::NotFound;
            };
            const uint64_t hr = compute_engram_host_headroom_from_proc(8ull * gib, cg, mi, reader, 0ull);
            check(hr == 0ull, "P2.3 subtree root missing memory.max fails conservative to 0");
        }

        // 6d. Unreadable memory.max (e.g. EACCES) at global root MUST fail conservative to 0.
        {
            const std::string cg = "0::/\n";
            const std::string mi = "30 1 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
            auto reader = [&](const std::string &p, std::string &) -> EngramCgroupReadStatus {
                if (p == "/sys/fs/cgroup/memory.max") return EngramCgroupReadStatus::Unreadable;
                return EngramCgroupReadStatus::NotFound;
            };
            const uint64_t hr = compute_engram_host_headroom_from_proc(8ull * gib, cg, mi, reader, 0ull);
            check(hr == 0ull, "P2.3 unreadable memory.max at global root fails conservative to 0");
        }

        // 6e. Deep hierarchy (depth 80 > old 64 cap) + zero slack + malformed line fail safely.
        {
            std::string cg = "0::";
            std::string deep = "/sys/fs/cgroup";
            for (int i = 0; i < 80; ++i) {
                cg += "/d" + std::to_string(i);
                deep += "/d" + std::to_string(i);
            }
            cg += "\n";
            const std::string mi = "30 1 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
            auto reader = [&](const std::string &p, std::string &out) -> EngramCgroupReadStatus {
                if (p == "/sys/fs/cgroup/d0/memory.max") { out = std::to_string(1ull * gib) + "\n"; return EngramCgroupReadStatus::Ok; }
                if (p == "/sys/fs/cgroup/d0/memory.current") { out = std::to_string(256ull * mib) + "\n"; return EngramCgroupReadStatus::Ok; }
                if (p == "/sys/fs/cgroup/cgroup.controllers") { out = "memory\n"; return EngramCgroupReadStatus::Ok; }
                if (p.size() > 11 && p.substr(p.size() - 10) == "memory.max") { out = "max\n"; return EngramCgroupReadStatus::Ok; }
                return EngramCgroupReadStatus::NotFound;
            };
            const uint64_t hr = compute_engram_host_headroom_from_proc(16ull * gib, cg, mi, reader, 0ull);
            check(hr == 768ull * mib, "P2.3 depth-80 cgroup2 walk discovers ancestor limit beyond old 64 cap");

            auto zero_reader = [&](const std::string &p, std::string &out) -> EngramCgroupReadStatus {
                if (p == "/sys/fs/cgroup/a/memory.max") { out = "1000\n"; return EngramCgroupReadStatus::Ok; }
                if (p == "/sys/fs/cgroup/a/memory.current") { out = "1500\n"; return EngramCgroupReadStatus::Ok; }
                if (p == "/sys/fs/cgroup/cgroup.controllers") { out = "memory\n"; return EngramCgroupReadStatus::Ok; }
                return EngramCgroupReadStatus::NotFound;
            };
            const uint64_t hr0 = compute_engram_host_headroom_from_proc(16ull * gib, "0::/a\n", mi, zero_reader, 0ull);
            check(hr0 == 0ull, "P2.3 memory.current >= memory.max clamps headroom to 0");
        }

        // 6f. Per-source EngramBufferedTracker: direct table does NOT cancel buffered scale; shared mmap deduplicates; rollback erases.
        {
            EngramBufferedTracker tr;
            tr.record({"shard0.gguf", 0ull, 2ull * gib, /*buffered=*/false, "table_0"});
            tr.record({"shard0.gguf", 2ull * gib, 512ull * mib, /*buffered=*/true, "scale_0"});
            check(tr.total_buffered_bytes() == 512ull * mib,
                  "P2.3 direct table + buffered scale counts only actual buffered scale (512 MiB)");
            // Opening a separate buffered scale_1 must NOT subtract direct table_0!
            check(tr.other_buffered_bytes_for("shard1.gguf", 0ull, 256ull * mib) == 512ull * mib,
                  "P2.3 distinct buffered source sees existing buffered scale without direct-table mis-subtraction");
            // Overlapping mmap lease on shard0 [0, 3 GiB) shares the [2 GiB, 2.5 GiB) buffered scale bytes:
            // union is 3 GiB, candidate is 3 GiB, so OTHER buffered bytes outside candidate is 0!
            check(tr.other_buffered_bytes_for("shard0.gguf", 0ull, 3ull * gib) == 0ull,
                  "P2.3 overlapping mmap lease on same source deduplicates buffered scale bytes");
            // Rollback on failed open removes role cleanly.
            tr.record({"shard1.gguf", 0ull, 256ull * mib, /*buffered=*/true, "scale_1"});
            check(tr.total_buffered_bytes() == 768ull * mib && tr.erase_role("scale_1") &&
                      tr.total_buffered_bytes() == 512ull * mib,
                  "P2.3 failed-open rollback erases uncommitted buffered role cleanly");

            // 6g. Failed Reader construction via open_and_record preserves existing role and publishes nothing on throw;
            //     live direct-to-buffered transition (is_direct 1 -> 0 on first read) updates accounting via sync_reader_role.
            struct MockDirectCtx {
                std::vector<uint8_t> data;
                std::atomic<int>     direct{1};
                bool                 fallback_on_read = true;
            };
            MockDirectCtx mctx;
            mctx.data.assign(4u * 16u * sizeof(float), 0u);
            maya::side::table_desc td{};
            td.struct_size = sizeof(td);
            td.type        = maya::side::row_f32;
            td.rows        = 4;
            td.values      = 16;
            td.encoded     = static_cast<uint32_t>(maya::side::row_bytes(maya::side::row_f32, 16));
            td.scale       = 1.0f;

            maya::side::source_v1 src{};
            src.struct_size = sizeof(src);
            src.context     = &mctx;
            src.read = [](void * ctx, const maya::side::table_desc & t, const uint32_t * ids, uint32_t cnt,
                          uint8_t * dst, size_t dst_b, char *, size_t) -> int {
                auto * mc = static_cast<MockDirectCtx *>(ctx);
                if (mc->fallback_on_read) {
                    mc->direct.store(0, std::memory_order_release);
                }
                for (uint32_t i = 0; i < cnt; ++i) {
                    const size_t off = static_cast<size_t>(ids[i]) * t.encoded;
                    if (off + t.encoded > mc->data.size() || static_cast<size_t>(i + 1) * t.encoded > dst_b) return -1;
                    std::memcpy(dst + static_cast<size_t>(i) * t.encoded, mc->data.data() + off, t.encoded);
                }
                return 0;
            };
            src.is_direct = [](void * ctx) -> int {
                return static_cast<MockDirectCtx *>(ctx)->direct.load(std::memory_order_acquire);
            };
            src.destroy = [](void *) {};

            bool fail_new_threw = false, fail_replace_threw = false;
            try {
                (void) tr.open_and_record({"shard2.gguf", 0ull, 128ull * mib, true, "scale_bad"},
                                          [&]() -> std::unique_ptr<maya::side::Reader> {
                                              throw std::runtime_error("simulated Reader ctor failure");
                                          });
            } catch (...) {
                fail_new_threw = true;
            }
            const bool new_not_published = (tr.total_buffered_bytes() == 512ull * mib);
            try {
                (void) tr.open_and_record({"shard0.gguf", 2ull * gib, 128ull * mib, false, "scale_0"},
                                          [&]() -> std::unique_ptr<maya::side::Reader> {
                                              throw std::runtime_error("simulated replace ctor failure");
                                          });
            } catch (...) {
                fail_replace_threw = true;
            }
            const bool prior_preserved = (tr.total_buffered_bytes() == 512ull * mib);

            auto rdr = tr.open_and_record({"shard3.gguf", 0ull, 64ull * mib, false, "scale_live"},
                                          [&]() { return std::make_unique<maya::side::Reader>(td, src, 0ull); });
            const bool open_direct_ok = rdr && rdr->direct_io() && (tr.total_buffered_bytes() == 512ull * mib);
            std::vector<float> row_out(16, 0.0f);
            const uint32_t rid0 = 0u;
            rdr->gather(&rid0, 1u, row_out.data(), 16u);
            const bool flipped_direct = !rdr->direct_io();
            const bool synced_ok = tr.sync_reader_role("scale_live", rdr.get()) &&
                                   (tr.total_buffered_bytes() == (512ull + 64ull) * mib);

            // Also verify already-buffered Reader open (direct_io()==false after internal fallback) is recorded buffered!
            mctx.direct.store(0, std::memory_order_release);
            auto rdr2 = tr.open_and_record({"shard4.gguf", 0ull, 32ull * mib, false, "scale_fb_open"},
                                           [&]() { return std::make_unique<maya::side::Reader>(td, src, 0ull); });
            const bool open_fb_buffered =
                rdr2 && !rdr2->direct_io() && (tr.total_buffered_bytes() == (512ull + 64ull + 32ull) * mib);

            // P2.3 / N1.5: Post-construction role-copy failure MUST preserve existing role string,
            // existing tracked range, and byte total intact for BOTH new-key insertion AND same-key replacement!
            std::string active_role = "scale_0";
            bool role_copy_threw = false;
            const uint64_t bytes_before_rc = tr.total_buffered_bytes();
            try {
                (void) tr.open_and_record(
                    {"shard0.gguf", 2ull * gib, 16ull * mib, true, "scale_0_new"},
                    [&]() { return std::make_unique<maya::side::Reader>(td, src, 0ull); },
                    &active_role,
                    [](const std::string &) -> std::string {
                        throw std::runtime_error("simulated role string copy OOM");
                    });
            } catch (...) {
                role_copy_threw = true;
            }
            EngramBufferedTracker::Range kept_r{};
            const bool role_rollback_new_ok =
                role_copy_threw && (active_role == "scale_0") &&
                (tr.total_buffered_bytes() == bytes_before_rc) &&
                tr.find_role("scale_0", kept_r) && kept_r.bytes == 512ull * mib && kept_r.buffered &&
                !tr.find_role("scale_0_new", kept_r);

            // N1.5: Repeat with SAME-KEY replacement ("scale_0" replacing "scale_0" with different size/mode)!
            bool same_key_threw = false;
            try {
                (void) tr.open_and_record(
                    {"shard0.gguf", 4ull * gib, 16ull * mib, false, "scale_0"},
                    [&]() { return std::make_unique<maya::side::Reader>(td, src, 0ull); },
                    &active_role,
                    [](const std::string &) -> std::string {
                        throw std::runtime_error("simulated same-key role string copy OOM");
                    });
            } catch (...) {
                same_key_threw = true;
            }
            EngramBufferedTracker::Range kept_same{};
            const bool role_rollback_same_ok =
                same_key_threw && (active_role == "scale_0") &&
                (tr.total_buffered_bytes() == bytes_before_rc) &&
                tr.find_role("scale_0", kept_same) && kept_same.bytes == 512ull * mib &&
                kept_same.offset == 2ull * gib && kept_same.buffered;
            const bool role_rollback_ok = role_rollback_new_ok && role_rollback_same_ok;

            // Successful open_and_record with role_id_out commits BOTH tracker range and output role atomically.
            auto rdr_role = tr.open_and_record(
                {"shard5.gguf", 0ull, 16ull * mib, true, "scale_committed"},
                [&]() { return std::make_unique<maya::side::Reader>(td, src, 0ull); },
                &active_role);
            const bool role_commit_ok =
                rdr_role && (active_role == "scale_committed") &&
                (tr.total_buffered_bytes() == bytes_before_rc + 16ull * mib);

            // N1.5: Forced live direct-to-buffered transition observing production headroom repricing
            // (changing an admission decision from allowed -> denied) AND real temp-file open_file
            // using a unique per-process/per-call temp path!
            bool live_reprice_ok = false;
            {
                auto calc_hr = [](uint64_t pending_b) {
                    return compute_engram_host_headroom_from_proc(
                        2ull * gib, "0::/\n", "30 1 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
                        [](const std::string &p, std::string &out) {
                            if (p == "/sys/fs/cgroup/cgroup.controllers") {
                                out = "memory\n";
                                return EngramCgroupReadStatus::Ok;
                            }
                            return EngramCgroupReadStatus::NotFound;
                        },
                        pending_b);
                };
                mctx.direct.store(1, std::memory_order_release);
                mctx.fallback_on_read = true;
                const uint64_t buf_before = tr.total_buffered_bytes();
                const uint64_t hr_before  = calc_hr(buf_before);
                std::string live_role;
                const uint64_t live_sz = 96ull * mib;
                auto lrdr = tr.open_and_record(
                    {"shard_reprice.gguf", 0ull, live_sz, false, "live_reprice"},
                    [&]() { return std::make_unique<maya::side::Reader>(td, src, 0ull); },
                    &live_role);
                const bool started_direct = lrdr && lrdr->direct_io() && (tr.total_buffered_bytes() == buf_before);
                // Candidate budget fits within (hr_before / 2) before fallback, exceeds (hr_after / 2) after
                // live_sz (96 MiB) becomes buffered (reducing half-headroom by 48 MiB > 16 MiB margin)!
                const uint64_t cand_budget = (hr_before / 2ull) - (16ull * mib);
                const std::vector<std::pair<std::string, const maya::side::Reader *>> active_r = {
                    {live_role, lrdr.get()}
                };
                uint64_t pend_before = 0ull, avail_before = 0ull;
                const bool direct_before = tr.sync_and_select_direct_io(
                    active_r, "cand_next.gguf", 0ull, cand_budget, cand_budget, 0ull, calc_hr,
                    &pend_before, &avail_before);
                std::vector<float> lrow(16, 0.0f);
                const uint32_t r0 = 0u;
                lrdr->gather(&r0, 1u, lrow.data(), 16u);  // forces live direct -> buffered fallback!
                const bool flipped_to_buf = !lrdr->direct_io();
                // Production sync_and_select_direct_io automatically observes lrdr->direct_io()==false,
                // updates tracker buffered bytes without manual sync_reader_role, and flips next open to O_DIRECT!
                uint64_t pend_after = 0ull, avail_after = 0ull;
                const bool direct_after = tr.sync_and_select_direct_io(
                    active_r, "cand_next.gguf", 0ull, cand_budget, cand_budget, 0ull, calc_hr,
                    &pend_after, &avail_after);
                const uint64_t buf_after = tr.total_buffered_bytes();
                live_reprice_ok = started_direct && !direct_before &&
                                  (pend_before == buf_before) && (avail_before == hr_before) &&
                                  flipped_to_buf && direct_after &&
                                  (buf_after == buf_before + live_sz) &&
                                  (pend_after == buf_after) &&
                                  (avail_after == hr_before - live_sz) &&
                                  (tr.other_buffered_bytes_for("unrelated", 0ull, 1ull) == buf_after);
            }

            const uint64_t tmp_pid =
#if defined(_WIN32)
                static_cast<uint64_t>(_getpid());
#else
                static_cast<uint64_t>(getpid());
#endif
            const uint64_t tmp_salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(&live_reprice_ok));
            const auto tmp_path = std::filesystem::temp_directory_path() /
                                  ("maya_track3a_engram_fb_" + std::to_string(tmp_pid) + "_" +
                                   std::to_string(tmp_salt) + ".bin");
            struct ScopedFileCleanup {
                std::filesystem::path p;
                ~ScopedFileCleanup() {
                    std::error_code ec;
                    std::filesystem::remove(p, ec);
                }
            } tmp_guard{tmp_path};
            bool real_file_fb_ok = false;
            {
                std::vector<float> rows(4u * 16u, 1.5f);
                std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char *>(rows.data()),
                          static_cast<std::streamsize>(rows.size() * sizeof(float)));
                ofs.close();
                // Probe exact OS filesystem O_DIRECT capability on tmp_path so the assertion requires the
                // exact expected direct_io() mode instead of accepting either true or false.
                bool expect_direct_on_fs = false;
#if !defined(_WIN32) && defined(O_DIRECT)
                {
                    const int pfd = ::open(tmp_path.string().c_str(), O_RDONLY | O_DIRECT);
                    if (pfd >= 0) {
                        expect_direct_on_fs = true;
                        ::close(pfd);
                    }
                }
#endif
                const uint64_t buf_pre_file = tr.total_buffered_bytes();
                maya::side::table_desc ftd = td;
                ftd.flags = 1u;  // request direct I/O first
                std::string ferr;
                std::string file_role;
                const uint64_t fbytes = static_cast<uint64_t>(rows.size() * sizeof(float));
                auto frdr = tr.open_and_record(
                    {"file:" + tmp_path.string(), 0ull, fbytes, true, "real_file_fb"},
                    [&]() {
                        auto opened = maya::side::open_file(tmp_path.string().c_str(), ftd, 0u, true, &ferr);
                        if (!opened) {
                            ftd.flags = 0u;
                            opened = maya::side::open_file(tmp_path.string().c_str(), ftd, 0u, false, &ferr);
                        }
                        return opened;
                    },
                    &file_role);
                if (frdr) {
                    const uint64_t expect_pending_init =
                        expect_direct_on_fs ? buf_pre_file : (buf_pre_file + fbytes);
                    const bool mode_and_init_ok =
                        (frdr->direct_io() == expect_direct_on_fs) &&
                        (tr.total_buffered_bytes() == expect_pending_init);
                    std::vector<float> got_row(16, 0.0f);
                    const uint32_t r0 = 0u;
                    frdr->gather(&r0, 1u, got_row.data(), 16u);
                    // Observe any runtime read fallback via production sync_and_select_direct_io (no manual sync).
                    auto calc_hr_file = [&](uint64_t pending_b) {
                        return compute_engram_host_headroom_from_proc(
                            2ull * gib, "0::/\n", "30 1 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
                            [](const std::string &p, std::string &out) {
                                if (p == "/sys/fs/cgroup/cgroup.controllers") {
                                    out = "memory\n";
                                    return EngramCgroupReadStatus::Ok;
                                }
                                return EngramCgroupReadStatus::NotFound;
                            },
                            pending_b);
                    };
                    uint64_t pending_b = 0ull, hr_after = 0ull;
                    (void) tr.sync_and_select_direct_io(
                        {{file_role, frdr.get()}}, {}, 0ull, 0ull, 16ull * mib, 0ull,
                        calc_hr_file, &pending_b, &hr_after);
                    const bool val_ok = (std::fabs(got_row[0] - 1.5f) < 1e-6f);
                    const uint64_t expect_pending_post =
                        frdr->direct_io() ? buf_pre_file : (buf_pre_file + fbytes);
                    real_file_fb_ok = mode_and_init_ok && val_ok && (file_role == "real_file_fb") &&
                                      (pending_b == expect_pending_post) &&
                                      (hr_after == (2ull * gib - pending_b));
                }
            }

            check(fail_new_threw && new_not_published && fail_replace_threw && prior_preserved &&
                      open_direct_ok && flipped_direct && synced_ok && open_fb_buffered &&
                      role_rollback_ok && role_commit_ok && live_reprice_ok && real_file_fb_ok,
                  "P2.3/N1.5 transactional same-key rollback, live direct-to-buffered repricing & unique temp-file fallback");
        }
    }

    // -------------------------------------------------------------------------
    // 7. P1.9: Hy4 helper incremental fit pricing (exact byte totals & +/-1 B boundary)
    // -------------------------------------------------------------------------
    {
        using maya::e2e::gpu_model;
        uint64_t req_init = 0, req_reuse = 0, req_grow = 0, req_ovf = 0;
        const uint64_t slabs = 512ull << 20;
        const uint64_t margin = 64ull << 20;
        auto exact_scratch = [](uint64_t ct, uint64_t nlat, uint64_t kc, uint64_t ffe) -> uint64_t {
            const uint64_t tx_b  = (ct * nlat + 2ull * ct * kc) * sizeof(float);
            const uint64_t he_b  = (ct * kc * ffe) * sizeof(float);
            const uint64_t de_b  = (ct * kc * nlat) * sizeof(float);
            const uint64_t lat_b = (ct * nlat) * sizeof(float);
            return tx_b + he_b + de_b + 2ull * lat_b;
        };
        const uint64_t exp_sc32 = exact_scratch(32u, 256u, 8u, 2048u);
        const uint64_t exp_sc64 = exact_scratch(64u, 256u, 8u, 2048u);
        const uint64_t exp_fast = 16384ull * sizeof(float);
        const bool ok_init  = gpu_model::hy4_helper_incremental_fit_bytes(slabs, 0u, 32u, 256u, 8u, 2048u, 16384u, 0u, margin, req_init);
        const bool ok_reuse = gpu_model::hy4_helper_incremental_fit_bytes(slabs, 32u, 32u, 256u, 8u, 2048u, 16384u, 16384u, margin, req_reuse);
        const bool ok_grow  = gpu_model::hy4_helper_incremental_fit_bytes(0ull, 32u, 64u, 256u, 8u, 2048u, 0u, 0u, margin, req_grow);
        const bool ok_ovf   = gpu_model::hy4_helper_incremental_fit_bytes(UINT64_MAX - 16ull, 0u, 32u, 256u, 8u, 2048u, 0u, 0u, margin, req_ovf);
        const uint64_t exp_init  = slabs + exp_sc32 + exp_fast + margin;
        const uint64_t exp_reuse = slabs + margin;
        const uint64_t exp_grow  = exp_sc64 + margin;
        // Exercise the REAL production admission predicate hy4_helper_fits_live_vram at -1 / 0 / +1 B,
        // mem_total == 0, and overflow!
        uint64_t prod_req = 0ull;
        const bool prod_minus1 = gpu_model::hy4_helper_fits_live_vram(
            4ull << 30, exp_grow - 1ull, 0ull, 32u, 64u, 256u, 8u, 2048u, 0u, 0u, margin, true, &prod_req);
        const bool prod_exact = gpu_model::hy4_helper_fits_live_vram(
            4ull << 30, exp_grow, 0ull, 32u, 64u, 256u, 8u, 2048u, 0u, 0u, margin, true, &prod_req);
        const bool prod_plus1 = gpu_model::hy4_helper_fits_live_vram(
            4ull << 30, exp_grow + 1ull, 0ull, 32u, 64u, 256u, 8u, 2048u, 0u, 0u, margin, true, &prod_req);
        const bool prod_zero_tot = gpu_model::hy4_helper_fits_live_vram(
            0ull, exp_grow + 1ull, 0ull, 32u, 64u, 256u, 8u, 2048u, 0u, 0u, margin, true, &prod_req);
        const bool prod_init_m1 = gpu_model::hy4_helper_fits_live_vram(
            4ull << 30, exp_init - 1ull, slabs, 0u, 32u, 256u, 8u, 2048u, 16384u, 0u, margin, false, &prod_req);
        const bool prod_init_eq = gpu_model::hy4_helper_fits_live_vram(
            4ull << 30, exp_init, slabs, 0u, 32u, 256u, 8u, 2048u, 16384u, 0u, margin, false, &prod_req);
        const bool prod_ovf = gpu_model::hy4_helper_fits_live_vram(
            4ull << 30, UINT64_MAX, UINT64_MAX - 16ull, 0u, 32u, 256u, 8u, 2048u, 0u, 0u, margin, false, &prod_req);
        check(ok_init && ok_reuse && ok_grow && !ok_ovf &&
                  req_init == exp_init && req_reuse == exp_reuse && req_grow == exp_grow &&
                  !prod_minus1 && prod_exact && prod_plus1 && !prod_zero_tot &&
                  !prod_init_m1 && prod_init_eq && !prod_ovf,
              "P1.9 Hy4 helper production hy4_helper_fits_live_vram exact bytes & -1/0/+1 B threshold");
    }

    // -------------------------------------------------------------------------
    // 8. F5.1.2: Production SYCL UsmReleaseTable: retry no-double-free, kind validation,
    //    address reuse, async diagnostic std::bad_alloc isolation, and final deferred drain
    // -------------------------------------------------------------------------
    {
        using namespace maya::sycl_detail;
        UsmReleaseTable tbl;
        uint64_t live_bytes = 0;
        auto on_untrack = [&](const UsmRange & r) noexcept {
            const uint64_t sz = (uint64_t) (r.end - r.start);
            live_bytes = live_bytes > sz ? (live_bytes - sz) : 0ull;
        };

        // (a) Retry no-double-free & address reuse: wait error + completed native free -> freed==true, had_error==true;
        //     retrying the already-freed pointer returns {true, false, false} with ZERO second native free;
        //     reusing exact same address on dev 0 is never touched by stale retry on dev 1!
        void * addr_a = reinterpret_cast<void *>(uintptr_t(0x100000));
        tbl.reserve_for_track();
        tbl.track(addr_a, 4096u, 0, 0, q4_mem::device);
        live_bytes += 4096u;
        int free_calls = 0;
        const q4_release_outcome r_reuse = tbl.try_release_tracked(
            0, addr_a, nullptr,
            [](std::string *) noexcept { return false; },  // queue wait error
            [&](void * p, int, std::string *) noexcept {
                ++free_calls;
                return p == addr_a;
            },
            on_untrack,
            [](std::string *) noexcept { return false; });
        const q4_release_outcome r_retry_freed = tbl.try_release_tracked(
            0, addr_a, nullptr,
            [](std::string *) noexcept { return true; },
            [&](void *, int, std::string *) noexcept {
                ++free_calls;
                return true;
            },
            on_untrack,
            [](std::string *) noexcept { return false; });
        const bool a_freed_untracked = r_reuse.freed && r_reuse.had_error && !r_reuse.callback_invoked &&
                                       r_retry_freed.freed && !r_retry_freed.had_error && !r_retry_freed.callback_invoked &&
                                       (free_calls == 1) && (live_bytes == 0u) && tbl.ranges.empty();
        // Reuse the EXACT same virtual address on dev 0 AND verify stale retry on another dev does not touch it:
        tbl.reserve_for_track();
        tbl.track(addr_a, 8192u, 0, 0, q4_mem::device);
        live_bytes += 8192u;
        const q4_release_outcome r_other_dev = tbl.try_release_tracked(
            1, addr_a, nullptr,
            [](std::string *) noexcept { return true; },
            [&](void *, int, std::string *) noexcept {
                ++free_calls;
                return true;
            },
            on_untrack,
            [](std::string *) noexcept { return false; });
        int cidx_chk = -1;
        const bool reuse_preserved =
            a_freed_untracked && r_other_dev.freed && !r_other_dev.had_error &&
            (free_calls == 1) && tbl.find_entry(addr_a, 0, cidx_chk) && (live_bytes == 8192u);

        // (b) Strict q4_mem kind validation in adopt_deferred + async message std::bad_alloc isolation!
        void * addr_b = reinterpret_cast<void *>(uintptr_t(0x200000));
        static std::atomic<int> g_reclaim_hits{0};
        g_reclaim_hits.store(0, std::memory_order_relaxed);
        tbl.reserve_for_track();
        tbl.track(addr_b, 2048u, 0, 0, q4_mem::device);
        live_bytes += 2048u;
        const bool wrong_kind_rej = !tbl.adopt_deferred(
            0, addr_b, q4_mem::host_pinned,
            [](void *) noexcept { g_reclaim_hits.fetch_add(100, std::memory_order_relaxed); }, nullptr);
        const bool right_kind_ok = tbl.adopt_deferred(
            0, addr_b, q4_mem::device,
            [](void *) noexcept { g_reclaim_hits.fetch_add(1, std::memory_order_relaxed); }, nullptr);
        // Duplicate adopt with a different callback must keep the existing callback intact (never overwrite).
        const bool dup_adopt_keeps = tbl.adopt_deferred(
            0, addr_b, q4_mem::device,
            [](void *) noexcept { g_reclaim_hits.fetch_add(50, std::memory_order_relaxed); }, nullptr);
        std::string err_buf;
        const q4_release_outcome r_badalloc = tbl.try_release_tracked(
            0, addr_b, &err_buf,
            [](std::string *) noexcept { return true; },
            [&](void * p, int, std::string *) noexcept {
                ++free_calls;
                return p == addr_b;
            },
            on_untrack,
            [](std::string * eo) noexcept -> bool {
                if (eo != nullptr) {
                    try {
                        throw std::bad_alloc();
                    } catch (...) {
                    }
                }
                return true;  // async error existed, diagnostic allocation threw bad_alloc
            });
        const bool badalloc_ok =
            wrong_kind_rej && right_kind_ok && dup_adopt_keeps &&
            r_badalloc.freed && r_badalloc.had_error && r_badalloc.callback_invoked && (free_calls == 2) &&
            !tbl.find_entry(addr_b, 0, cidx_chk) && (g_reclaim_hits.load(std::memory_order_relaxed) == 1);

        // (c) Final successful context drain retires BOTH original fd.buf (addr_a) AND pending replacement (addr_c)
        //     when local teardown wait fails and marks both deferred!
        void * addr_c = reinterpret_cast<void *>(uintptr_t(0x300000));
        tbl.reserve_for_track();
        tbl.track(addr_c, 16384u, 0, 0, q4_mem::device);
        live_bytes += 16384u;
        const bool adopt_old = tbl.adopt_deferred(
            0, addr_a, q4_mem::device, [](void *) noexcept { g_reclaim_hits.fetch_add(1, std::memory_order_relaxed); }, nullptr);
        const bool adopt_new = tbl.adopt_deferred(
            0, addr_c, q4_mem::device, [](void *) noexcept { g_reclaim_hits.fetch_add(1, std::memory_order_relaxed); }, nullptr);
        std::vector<void *> drained_ptrs;
        const size_t drained_n = tbl.drain_deferred(
            [&](void * p, int) noexcept {
                drained_ptrs.push_back(p);
                return true;
            },
            on_untrack);
        const bool final_drain_ok =
            adopt_old && adopt_new && (drained_n == 2u) && (drained_ptrs.size() == 2u) &&
            tbl.ranges.empty() && (live_bytes == 0u) && (g_reclaim_hits.load(std::memory_order_relaxed) == 3);

        check(reuse_preserved && badalloc_ok && final_drain_ok,
              "F5.1.2 SYCL UsmReleaseTable: no-double-free retry, kind check, bad_alloc isolation & deferred drain");
    }

    // -------------------------------------------------------------------------
    // 9. F5.1.3 & P1.9: q4_dev_ops N-slot retained_releases_ reservation, in-place
    //    retry capacity retention, single-owner callback_invoked dedup & Split forwarding
    // -------------------------------------------------------------------------
    {
        struct TestRetainedOps final : public q4_dev_ops {
            bool fail_sync        = true;
            bool fail_adopt       = true;
            bool native_fires_cb  = false;
            std::atomic<int> native_cb_hits{0};
            std::atomic<int> freed_cnt{0};

            int n_devices() const override { return 1; }
            q4_dev_info info(int) const override { q4_dev_info i{}; i.name = "mock"; return i; }
            void *alloc(int, size_t, q4_mem) override { return nullptr; }
            void release(int, void *, q4_mem) override {}
            q4_release_outcome release_checked(int, void *p, q4_mem, std::string *) noexcept override {
                if (p == nullptr) return {true, false, false};
                freed_cnt.fetch_add(1, std::memory_order_relaxed);
                if (native_fires_cb) {
                    native_cb_hits.fetch_add(1, std::memory_order_relaxed);
                    return {true, false, true};
                }
                return {true, false, false};
            }
            bool adopt_deferred_release(int, void *, q4_mem, maya_reclaim_cb_v1, void *) noexcept override {
                return !fail_adopt;
            }
            void copy(const q4_launch &, void *, const void *, size_t) override {}
            void copy_peer(int, void *, int, const void *, size_t) override {}
            void fill(const q4_launch &, void *, int, size_t) override {}
            int event_record(const q4_launch &) override { return 0; }
            void event_wait(const q4_launch &, int) override {}
            bool event_done(int) override { return true; }
            void event_free(int) override {}
            void sync(const q4_launch &) override {
                if (fail_sync) throw q4::error("mock sync failed");
            }
            void graph_begin(const q4_launch &) override {}
            int graph_end(const q4_launch &) override { return 0; }
            void graph_launch(const q4_launch &, int) override {}
            void graph_free(int) override {}
#define MOCK_OP(name, type) void name(const q4_launch &, const type &) override {}
            Q4_DEV_FAMILIES(MOCK_OP)
#undef MOCK_OP
        };

        TestRetainedOps tro;
        constexpr size_t N_SLOTS = 80u;
        for (size_t i = 0; i < N_SLOTS; ++i) {
            tro.reserve_retained_release_slots(1u);
        }
        const bool cap_reserved = (tro.retained_unadopted_capacity() >= N_SLOTS);
        static std::atomic<int> g_ret_cb_hits{0};
        g_ret_cb_hits.store(0, std::memory_order_relaxed);
        auto ret_cb = [](void *) noexcept { g_ret_cb_hits.fetch_add(1, std::memory_order_relaxed); };
        bool all_retained = true;
        for (size_t i = 0; i < N_SLOTS; ++i) {
            void * p = reinterpret_cast<void *>(uintptr_t(0x10000u + i * 64u));
            if (!tro.retain_unadopted_release(0, p, q4_mem::device, ret_cb, nullptr)) {
                all_retained = false;
            }
        }
        // Failed retry must keep all 80 entries AND keep reserved capacity >= 80.
        const size_t rem_fail = tro.retry_retained_releases();
        const bool fail_retry_ok =
            (rem_fail == N_SLOTS) && (tro.retained_unadopted_count() == N_SLOTS) &&
            (tro.retained_unadopted_capacity() >= N_SLOTS) && (g_ret_cb_hits.load() == 0);
        // Native free with callback_invoked == true must NOT double-invoke ret_cb, AND must preserve capacity!
        tro.fail_sync       = false;
        tro.native_fires_cb = true;
        const size_t rem_nat = tro.retry_retained_releases();
        const bool single_owner_ok =
            (rem_nat == 0u) && (tro.retained_unadopted_count() == 0u) &&
            (tro.retained_unadopted_capacity() >= N_SLOTS) &&
            (tro.native_cb_hits.load() == static_cast<int>(N_SLOTS)) &&
            (g_ret_cb_hits.load() == 0);
        // When native does NOT invoke callback (callback_invoked == false), retained owner invokes ret_cb once!
        tro.native_fires_cb = false;
        for (size_t i = 0; i < 10u; ++i) {
            void * p = reinterpret_cast<void *>(uintptr_t(0x20000u + i * 64u));
            (void) tro.retain_unadopted_release(0, p, q4_mem::device, ret_cb, nullptr);
        }
        const size_t rem_ret = tro.retry_retained_releases();
        const bool retained_owner_ok = (rem_ret == 0u) && (g_ret_cb_hits.load() == 10);

        // (9b) P1.9: Split::~Split() forwards unresolved retained records to child devices[d] so child
        //      Client::~Client() drains and frees them once devices drain!
        g_sp_sync_fail_budget.store(0, std::memory_order_relaxed);
        g_sp_freed.store(0, std::memory_order_relaxed);
        g_sp_cb.store(0, std::memory_order_relaxed);
        const maya_backend_ops_v1 sp_tbl =
            maya::backend::describe<SplitMockOps, split_mock_probe, split_mock_open>();

        constexpr int SP_N_PER_DEV = 20;
        {
            q4::gpu_backend_options sp_opts{};
            auto sp = q4::open_mixed(&sp_tbl, &sp_tbl, sp_opts);
            for (int d = 0; d < 2; ++d) {
                for (int i = 0; i < SP_N_PER_DEV; ++i) {
                    void * p = sp->alloc(d, 256u, q4_mem::device);
                    (void) sp->retain_unadopted_release(
                        d, p, q4_mem::device,
                        [](void *) noexcept { g_sp_cb.fetch_add(1, std::memory_order_relaxed); }, nullptr);
                }
            }
            g_sp_sync_fail_budget.store(2 * SP_N_PER_DEV, std::memory_order_relaxed);
            sp.reset();  // ~Split fails all 40 syncs -> forwards all 40 to children -> child ~Client drains all 40!
        }
        const bool split_forward_ok =
            (g_sp_freed.load() == 2 * SP_N_PER_DEV) && (g_sp_cb.load() == 2 * SP_N_PER_DEV);

        check(cap_reserved && all_retained && fail_retry_ok && single_owner_ok && retained_owner_ok && split_forward_ok,
              "F5.1.3/P1.9 q4_dev_ops N-slot retained reservation, in-place retry, single-owner callback & Split forwarding");
    }

    std::printf("=== Result: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
