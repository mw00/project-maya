// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// Regression test for GitHub Issue #2524 Item 1:
// Mixed-quant DS4 UD-Q2_K_XL (w0.type != w1.type) with need_unique > disk_ring_slots
// at mem_free == reserve must never abort on "disk staging ring growth exceeds VRAM reserve floor",
// and bounded multi-wave run_gpu_disk_staged_masked (including transient dma_stage_vram_[0] borrow)
// must execute every wave cleanly with zero ring growth.

#include "q4_dev.h"
#include "q4_gguf.h"
#include "src/exec/expert_pool.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <set>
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

class MockTightVramDevOps final : public q4_dev_ops {
public:
    uint64_t total_vram       = 64ull << 20;
    uint64_t live_dev_bytes   = 0;
    uint64_t forced_free_cap  = UINT64_MAX;
    uint64_t live_allocs      = 0;
    int      next_ev          = 1;

    std::unordered_map<void *, std::pair<size_t, q4_mem>> allocs;
    std::unordered_map<int, int>                          events;

    int n_devices() const override { return 1; }

    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index      = dev;
        di.backend    = "cuda";
        di.name       = "Mock RTX 3090 Tight Reserve";
        di.integrated = false;
        di.mem_total  = total_vram;
        const uint64_t raw_free = (total_vram > live_dev_bytes) ? (total_vram - live_dev_bytes) : 0ull;
        di.mem_free   = std::min(raw_free, forced_free_cap);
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

    void release(int, void *p, q4_mem) override {
        if (!p) return;
        auto it = allocs.find(p);
        if (it == allocs.end()) return;
        if (it->second.second == q4_mem::device) {
            live_dev_bytes = (live_dev_bytes >= it->second.first) ? (live_dev_bytes - it->second.first) : 0ull;
        }
        allocs.erase(it);
        --live_allocs;
        ::operator delete(p, std::align_val_t{256});
    }

    void *device_ptr(void *host_mapped) const override { return host_mapped; }

    void copy(const q4_launch &, void *dst, const void *src, size_t bytes) override {
        if (bytes > 0u) std::memcpy(dst, src, bytes);
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0u) std::memcpy(dst, src, n);
    }
    void fill(const q4_launch &, void *dst, int byte, size_t bytes) override {
        if (bytes > 0u) std::memset(dst, byte, bytes);
    }
    void sync(const q4_launch &) override {}
    int  event_record(const q4_launch &l) override {
        const int id = next_ev++;
        events[id]   = l.queue;
        return id;
    }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int ev) override { return events.find(ev) != events.end(); }
    void event_free(int ev) override { events.erase(ev); }
    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 0; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    void mm(const q4_launch &, const q4a_mm &) override {}
    void elem(const q4_launch &, const q4a_elem &) override {}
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

void test_mixed_quant_disk_ring_at_reserve_floor() {
    // Model Unsloth UD-Q2_K_XL mixed-quant expert group: w0 (gate) = T_Q4_K, w1 (up) = T_Q6_K,
    // w2 (down) = T_Q4_K, so w0.type != w1.type!
    const uint32_t NE  = 24;
    const int32_t  E   = 256;
    const int32_t  NFF = 256;

    const uint64_t rb_g = q4::row_bytes(q4::T_Q4_K, E);
    const uint64_t rb_u = q4::row_bytes(q4::T_Q6_K, E);
    const uint64_t rb_d = q4::row_bytes(q4::T_Q4_K, NFF);
    std::vector<uint8_t> buf_g(static_cast<size_t>(NE) * static_cast<size_t>(NFF) * rb_g);
    std::vector<uint8_t> buf_u(static_cast<size_t>(NE) * static_cast<size_t>(NFF) * rb_u);
    std::vector<uint8_t> buf_d(static_cast<size_t>(NE) * static_cast<size_t>(E) * rb_d);

    for (uint32_t e = 0; e < NE; ++e) {
        const size_t eg = static_cast<size_t>(NFF) * rb_g;
        const size_t eu = static_cast<size_t>(NFF) * rb_u;
        const size_t ed = static_cast<size_t>(E) * rb_d;
        std::memset(buf_g.data() + e * eg, static_cast<int>((e + 1u) & 0x7Fu), eg);
        std::memset(buf_u.data() + e * eu, static_cast<int>((e + 33u) & 0x7Fu), eu);
        std::memset(buf_d.data() + e * ed, static_cast<int>((e + 65u) & 0x7Fu), ed);
    }

    q4::gguf_tensor t_gate{}, t_up{}, t_down{};
    t_gate.name = "blk.0.ffn_gate_exps.weight";
    t_gate.type = q4::T_Q4_K;
    t_gate.n_dims = 3;
    t_gate.ne[0] = E; t_gate.ne[1] = NFF; t_gate.ne[2] = NE;
    t_gate.nbytes = buf_g.size();
    t_gate.data   = buf_g.data();

    t_up.name = "blk.0.ffn_up_exps.weight";
    t_up.type = q4::T_Q6_K;
    t_up.n_dims = 3;
    t_up.ne[0] = E; t_up.ne[1] = NFF; t_up.ne[2] = NE;
    t_up.nbytes = buf_u.size();
    t_up.data   = buf_u.data();

    t_down.name = "blk.0.ffn_down_exps.weight";
    t_down.type = q4::T_Q4_K;
    t_down.n_dims = 3;
    t_down.ne[0] = NFF; t_down.ne[1] = E; t_down.ne[2] = NE;
    t_down.nbytes = buf_d.size();
    t_down.data   = buf_d.data();

    MockTightVramDevOps ops;
    ops.total_vram = 64ull << 20;

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    maya::exec::ExpertPool pool;
    const uint32_t gid = pool.register_group(0u, NE, {&t_gate, &t_up, &t_down});
    const uint64_t reserve_bytes = 2ull << 20;
    // Allow tiny VRAM budget (~4 experts total including small disk ring) and disable RAM tier so remaining experts live on Disk.
    const uint64_t one_exp_bytes = (static_cast<uint64_t>(NFF) * rb_g + static_cast<uint64_t>(NFF) * rb_u +
                                    static_cast<uint64_t>(E) * rb_d + 4096ull);
    pool.set_ram_budget_cap(0ull);
    pool.finalize(ops, /*dev=*/0, launch, /*reserve_bytes=*/reserve_bytes, /*profile_path=*/"",
                  /*vram_budget_override=*/one_exp_bytes * 4ull, /*ram_budget_override=*/0ull,
                  {}, {}, nullptr, false, /*disable_ram_tier=*/true);

    const q4_wdesc &w0 = pool.wdesc_gpu_visible(gid, 0);
    const q4_wdesc &w1 = pool.wdesc_gpu_visible(gid, 1);
    CHECK(w0.type != w1.type, "mixed-quant group must preserve distinct w0.type != w1.type");
    CHECK(!pool.all_gpu_accessible(gid), "tight VRAM+RAM cap must place experts in Disk tier");
    const uint32_t ring_before = pool.disk_ring_slots(gid);
    CHECK(ring_before >= 1u, "Disk-tier group must guarantee >= 1 disk staging ring slot");

    // Clamp live mem_free right down to reserve floor (mem_free == reserve)!
    ops.forced_free_cap = reserve_bytes;

    // Select ALL 24 experts across a prefill batch so need_unique > disk_ring_slots.
    std::vector<int32_t> h_sel(NE);
    for (uint32_t i = 0; i < NE; ++i) h_sel[i] = static_cast<int32_t>(i);
    CHECK(NE > ring_before, "test selection must exceed disk_ring_slots");

    // 1) prepare_disk_experts_or_fit must return false (bounded fallback) rather than aborting!
    bool fit_ok = true;
    try {
        fit_ok = pool.prepare_disk_experts_or_fit(ops, launch, gid, h_sel.data(), h_sel.size());
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "FAIL: prepare_disk_experts_or_fit threw at reserve floor: %s\n", ex.what());
        ++g_failures;
    }
    CHECK(!fit_ok, "prepare_disk_experts_or_fit must request bounded multi-wave when need_unique > ring at reserve floor");
    CHECK(pool.disk_ring_slots(gid) == ring_before, "disk staging ring must not grow past reserve floor");

    // 2) Bounded multi-wave run_gpu_disk_staged_masked must cover ALL 24 experts cleanly at mem_free == reserve!
    int32_t *d_sel = static_cast<int32_t *>(ops.alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device));
    ops.copy(launch, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));

    std::set<int32_t> seen_experts;
    uint32_t          waves = 0;
    bool              staged_ok = false;
    try {
        staged_ok = pool.run_gpu_disk_staged_masked(
            ops, launch, gid, d_sel, h_sel.size(), /*T_rows=*/NE / 4u, /*cpu_only_mask=*/nullptr,
            [&](const int32_t *sel_wave, const std::vector<q4_wdesc> &ws, bool accumulate) {
                ++waves;
                CHECK(ws.size() == 3u, "wave must provide all 3 mixed-quant weight descriptors");
                CHECK(ws[0].type == q4::T_Q4_K && ws[1].type == q4::T_Q6_K && ws[2].type == q4::T_Q4_K,
                      "wave weight descriptors must preserve mixed quant types");
                if (waves == 1u) {
                    CHECK(!accumulate, "first wave must initialize output (accumulate == false)");
                }
                for (size_t i = 0; i < h_sel.size(); ++i) {
                    const int32_t e = sel_wave[i];
                    if (e < 0) continue;
                    CHECK(ws[0].experts != nullptr && ws[0].experts[e] != nullptr,
                          "staged wave expert w0 pointer must be live on GPU");
                    CHECK(ws[1].experts != nullptr && ws[1].experts[e] != nullptr,
                          "staged wave expert w1 pointer must be live on GPU");
                    CHECK(ws[2].experts != nullptr && ws[2].experts[e] != nullptr,
                          "staged wave expert w2 pointer must be live on GPU");
                    if (ws[0].experts[e] && ws[1].experts[e] && ws[2].experts[e]) {
                        CHECK(ws[0].experts[e][0] == static_cast<uint8_t>((e + 1u) & 0x7Fu),
                              "staged w0 expert payload must match source");
                        CHECK(ws[1].experts[e][0] == static_cast<uint8_t>((e + 33u) & 0x7Fu),
                              "staged w1 expert payload must match source");
                        CHECK(ws[2].experts[e][0] == static_cast<uint8_t>((e + 65u) & 0x7Fu),
                              "staged w2 expert payload must match source");
                    }
                    seen_experts.insert(e);
                }
            });
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "FAIL: run_gpu_disk_staged_masked threw at reserve floor: %s\n", ex.what());
        ++g_failures;
    }

    CHECK(staged_ok, "run_gpu_disk_staged_masked must succeed at mem_free == reserve");
    CHECK(waves >= 2u, "selection larger than disk_ring_slots must execute in multiple bounded waves");
    CHECK(seen_experts.size() == NE, "bounded multi-wave execution must cover every selected expert");
    CHECK(pool.disk_ring_slots(gid) == ring_before, "bounded multi-wave execution must not grow disk staging ring");

    ops.release(0, d_sel, q4_mem::device);
}

}  // namespace

int main() {
    test_mixed_quant_disk_ring_at_reserve_floor();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_v205_2524_ds4_disk_ring: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_v205_2524_ds4_disk_ring: ALL TESTS PASSED\n");
    return 0;
}
