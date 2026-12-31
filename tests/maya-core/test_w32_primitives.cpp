// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// Unit tests for Wave 3.2 shared primitives:
//   1. O_DIRECT side-table offset reader + q4g_ple_stager raw staging (side_ram == 0, dedup, leaks == 0)
//   2. Heterogeneous & homogeneous multi-GPU layer-split planner + StepGraph::run_void async stage graphs
//   3. GpuStore --kv-resident host_mapped spill migration + file spill/restore round-trip (bit-exact, leaks == 0)
#include "gpu/q4g_ple_stage.h"
#include "include/maya/side_table.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/step_graph.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

class MockDevOps final : public q4_dev_ops {
public:
    explicit MockDevOps(int n_dev = 2) : n_dev_(n_dev) {}
    ~MockDevOps() override = default;

    int n_devices() const override { return n_dev_; }
    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index     = dev;
        di.backend   = "mock";
        di.name      = "MockGPU";
        di.arch      = "mock";
        di.mem_total = 24ull << 30;
        di.mem_free  = 22ull << 30;
        di.max_alloc = 4ull << 30;
        di.graphs    = true;
        return di;
    }

    void *alloc(int, size_t bytes, q4_mem kind) override {
        void *p = std::calloc(1, bytes == 0 ? 1 : bytes);
        if (!p) throw std::bad_alloc();
        allocs_[p] = kind;
        ++live_allocs;
        return p;
    }
    void release(int, void *p, q4_mem kind) override {
        if (!p) return;
        auto it = allocs_.find(p);
        require(it != allocs_.end(), "MockDevOps: double-free or unknown pointer");
        require(it->second == kind, "MockDevOps: release q4_mem kind mismatch");
        allocs_.erase(it);
        std::free(p);
        --live_allocs;
    }
    void copy(const q4_launch &, void *dst, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
        ++copy_calls;
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
        ++peer_calls;
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }
    int event_record(const q4_launch &) override {
        const int id = next_ev_++;
        live_events_[id] = true;
        return id;
    }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int ev) override { live_events_.erase(ev); }
    void sync(const q4_launch &) override { ++sync_calls; }

    void graph_begin(const q4_launch &) override {
        require(!in_cap_, "nested graph_begin");
        in_cap_ = true;
    }
    int graph_end(const q4_launch &) override {
        require(in_cap_, "graph_end without begin");
        in_cap_ = false;
        const int id = next_graph_++;
        live_graphs_[id] = true;
        return id;
    }
    void graph_launch(const q4_launch &, int g) override {
        require(live_graphs_.count(g) > 0, "launching unknown graph");
        ++graph_launches;
    }
    void graph_free(int g) override { live_graphs_.erase(g); }

    void mm(const q4_launch &, const q4a_mm &) override {}
    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void norm(const q4_launch &, const q4a_norm &) override {}
    void rope(const q4_launch &, const q4a_rope &) override {}
    void elem(const q4_launch &, const q4a_elem &) override {}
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

    int64_t live_allocs    = 0;
    int64_t copy_calls     = 0;
    int64_t peer_calls     = 0;
    int64_t sync_calls     = 0;
    int64_t graph_launches = 0;
    size_t  live_graphs() const { return live_graphs_.size(); }
    size_t  live_events() const { return live_events_.size(); }

private:
    int n_dev_ = 2;
    bool in_cap_ = false;
    int next_graph_ = 1;
    int next_ev_ = 1;
    std::unordered_map<void *, q4_mem> allocs_;
    std::unordered_map<int, bool> live_graphs_;
    std::unordered_map<int, bool> live_events_;
};

void test_odirect_offset_reader_and_stager() {
    using namespace maya::side;
    const std::string path = "/tmp/maya_w32_odirect_test.bin";
    constexpr uint64_t kBaseOff = 4128u;  // intentionally unaligned GGUF data offset
    constexpr uint32_t kRows    = 128u;
    constexpr uint32_t kRowB    = 210u;   // Q6_K-like non-power-of-two row size (256 elems)

    std::vector<uint8_t> file_bytes(kBaseOff + static_cast<size_t>(kRows) * kRowB, 0x5au);
    for (uint32_t r = 0; r < kRows; ++r) {
        uint8_t *dst = file_bytes.data() + kBaseOff + static_cast<size_t>(r) * kRowB;
        for (uint32_t j = 0; j < kRowB; ++j) {
            dst[j] = static_cast<uint8_t>((r * 37u + j * 13u + 7u) & 0xffu);
        }
    }
    {
        FILE *f = std::fopen(path.c_str(), "wb");
        require(f != nullptr, "cannot create temp side-table file");
        require(std::fwrite(file_bytes.data(), 1, file_bytes.size(), f) == file_bytes.size(), "short write");
        std::fclose(f);
    }

    table_desc td{};
    td.struct_size = sizeof(td);
    td.kind        = 1u;
    td.type        = static_cast<uint32_t>(row_int8);
    td.rows        = kRows;
    td.values      = kRowB;
    td.encoded     = kRowB;
    td.scale       = 1.0f;
    td.flags       = 1u;

    std::string err;
    auto reader = open_file_at(path.c_str(), kBaseOff, td, /*cache_bytes=*/0u, /*direct=*/true, &err);
    require(reader != nullptr, "open_file_at failed: " + err);
    require(reader->resident_bytes() == 0u, "zero-budget reader must keep resident_bytes == 0");

    // Batch with duplicate row ids (testing deduplication + unaligned 4K boundary spanning).
    const uint32_t rids[6] = {0u, 19u, 19u, 63u, 127u, 19u};
    MockDevOps ops(1);
    q4_launch launch{};
    {
        void *d_raw = ops.alloc(0, 6u * kRowB, q4_mem::device);
        {
            q4g_ple_stager stager(ops, 0, 16u, kRowB, 2u);
            stager.stage_raw_async(*reader, rids, 6u, static_cast<uint8_t *>(d_raw), launch, /*prefetch=*/true);
            stager.flush();
            require(stager.stats().batches_staged == 1u && stager.stats().rows_staged == 6u, "stager stats");
            require(stager.stats().bytes_h2d == 6u * kRowB, "stager H2D bytes");
        }
        // Only 4 unique rows should have been read from the source (19 appeared 3 times).
        require(reader->stats().rows_read == 4u, "batch dedup should read 4 unique rows, got " +
                                                     std::to_string(reader->stats().rows_read));
        require(reader->resident_bytes() == 0u, "resident_bytes must stay 0 after staging");
        const uint8_t *got = static_cast<const uint8_t *>(d_raw);
        for (size_t i = 0; i < 6u; ++i) {
            const uint8_t *exp = file_bytes.data() + kBaseOff + static_cast<size_t>(rids[i]) * kRowB;
            require(std::memcmp(got + i * kRowB, exp, kRowB) == 0, "staged row bytes mismatch");
        }
        ops.release(0, d_raw, q4_mem::device);
    }
    reader.reset();
    std::remove(path.c_str());
    require(ops.live_allocs == 0 && ops.live_events() == 0, "odirect stager leaked allocs/events");
    std::cout << "  PASS  odirect_engram  base_offset + O_DIRECT + dedup(4/6) + side_ram=0 + leaks=0\n";
}

void test_multigpu_layer_split_and_void_graph() {
    using namespace maya::exec;

    // 1. Heterogeneous Sun (Halo 135 GiB @ 200 GB/s + XTX 21 GiB @ 900 GB/s) on 72L nemochonk (56 GiB).
    {
        std::vector<DeviceBudget> sun = {
            DeviceBudget{0, 135ull << 30, 200.0 * std::pow(20.0 * 2.5e6, 0.25), 200.0, true},
            DeviceBudget{1, 21ull << 30,  900.0 * std::pow(48.0 * 2.5e6, 0.25), 900.0, false},
        };
        LayerSplitInput in{};
        in.n_layer     = 72u;
        in.embed_bytes = 1ull << 30;
        in.head_bytes  = 1ull << 30;
        in.layer_bytes.assign(72u, 750ull << 20);  // ~54 GiB across 72 layers
        in.atomic_with_prev.assign(72u, 0u);
        for (uint32_t il = 1; il < 72u; il += 2u) in.atomic_with_prev[il] = 1u;  // paired MoE slots

        const LayerSplitPlan plan = plan_layer_split(sun, in);
        require(plan.tp.check().empty(), "Sun split tp_plan invalid");
        require(plan.fits_vram[0] && plan.fits_vram[1], "both Sun GPUs must fit 100% in VRAM");
        require(plan.tp.shards[1].count() >= 20u && plan.tp.shards[1].count() <= 30u,
                "XTX should hold max VRAM-resident tail layers, got " + std::to_string(plan.tp.shards[1].count()));
        // Boundary must not cut an atomic paired slot.
        const uint64_t cut = plan.tp.shards[1].begin;
        require(cut < 72u && in.atomic_with_prev[cut] == 0u, "boundary split an atomic paired layer");
    }

    // 2. Homogeneous Jupiter 3x V100 (30 GiB each, 900 GB/s) on 42L hy4 (43 GiB).
    {
        std::vector<DeviceBudget> jup = {
            DeviceBudget{0, 30ull << 30, 900.0, 900.0, false},
            DeviceBudget{1, 30ull << 30, 900.0, 900.0, false},
            DeviceBudget{2, 30ull << 30, 900.0, 900.0, false},
        };
        LayerSplitInput in{};
        in.n_layer     = 42u;
        in.embed_bytes = 512ull << 20;
        in.head_bytes  = 512ull << 20;
        in.layer_bytes.assign(42u, 1024ull << 20);  // 42 GiB
        const LayerSplitPlan plan = plan_layer_split(jup, in);
        require(plan.tp.check().empty(), "Jupiter 3x V100 split invalid");
        require(plan.tp.shards[0].count() == 14u && plan.tp.shards[1].count() == 14u &&
                    plan.tp.shards[2].count() == 14u,
                "homogeneous 3x V100 should split 42L evenly 14/14/14");
        require(plan.fits_vram[0] && plan.fits_vram[1] && plan.fits_vram[2], "all 3 V100s fit 100% VRAM");
    }

    // 3. Manual --layer-split boundary & counts.
    {
        std::vector<DeviceBudget> devs = {
            DeviceBudget{0, 100ull << 30, 200.0, 200.0, true},
            DeviceBudget{1, 24ull << 30,  900.0, 900.0, false},
        };
        LayerSplitInput in{};
        in.n_layer = 40u;
        in.layer_bytes.assign(40u, 512ull << 20);
        in.manual_counts = {32};  // single boundary -> 32, 8
        const LayerSplitPlan plan = plan_layer_split(devs, in);
        require(plan.tp.shards[0].count() == 32u && plan.tp.shards[1].count() == 8u, "manual single boundary");
    }

    // 4. StepGraph::run_void async stage graph capture, replay, invalidation, and zero leaks.
    {
        MockDevOps ops(2);
        q4_launch launch{};
        StepGraph sg;
        sg.init(ops, 0, 1u, /*enabled=*/true);
        int emits = 0;
        auto emit = [&](const int32_t *, const int32_t *, bool with_argmax) {
            require(!with_argmax, "run_void must pass with_argmax=false");
            ++emits;
        };
        const StepGraphKey k1{256, 0, 0, 0};
        sg.run_void(launch, 1, 0, k1, true, emit);
        sg.run_void(launch, 2, 1, k1, true, emit);
        require(sg.stats().captures == 1u && sg.stats().replays == 2u && emits == 1, "run_void capture+replay");
        require(ops.sync_calls == 0, "run_void must stay async with zero host syncs");
        const StepGraphKey k2{512, 0, 0, 0};
        sg.run_void(launch, 3, 2, k2, true, emit);
        require(sg.stats().captures == 2u && sg.stats().invalidations == 1u && emits == 2, "run_void invalidation");
        sg.release();
        require(ops.live_allocs == 0 && ops.live_graphs() == 0, "StepGraph::run_void leaked allocs/graphs");
    }
    std::cout << "  PASS  multigpu_split  Sun Halo+XTX + Jupiter 3xV100 + atomic pairing + run_void + leaks=0\n";
}

void test_gpu_kv_store_spill_and_file_hook() {
    using namespace maya::kv;
    MockDevOps ops(1);
    q4_launch launch{};
    const std::string spill_path = "/tmp/maya_w32_kv_spill_test.bin";
    {
        GpuStore kv;
        kv.configure(MAYA_KV_F32, 32u, /*min_cap=*/16u);
        kv.set_resident_limit(2048u);

        // Within resident limit -> stays in VRAM.
        require(kv.ensure_capacity(ops, 0, launch, 512u, 0u), "alloc 512 in VRAM");
        require(!kv.is_spilled() && kv.vram_bytes() > 0u && kv.spill_bytes() == 0u, "512 rows in VRAM");
        float *p0 = kv.f32_ptr();
        for (size_t i = 0; i < 512u * 32u; ++i) p0[i] = static_cast<float>(i) * 0.25f - 10.0f;

        // Still within limit at 2048 -> stays in VRAM and caps growth to resident_limit (2048).
        require(kv.ensure_capacity(ops, 0, launch, 2048u, 512u), "grow to 2048 in VRAM");
        require(!kv.is_spilled() && kv.capacity() == 2048u && kv.vram_bytes() > 0u, "2048 rows resident in VRAM");

        // Exceeding resident_limit (8192 > 2048) -> migrates to host_mapped spill, preserving all 512 rows bit-exact.
        require(kv.ensure_capacity(ops, 0, launch, 8192u, 512u), "spill to 8192 in host_mapped");
        require(kv.is_spilled() && kv.vram_bytes() == 0u && kv.spill_bytes() >= 8192u * 32u * 4u,
                "8192 rows spilled out of VRAM");
        const float *p1 = kv.f32_ptr();
        for (size_t i = 0; i < 512u * 32u; ++i) {
            require(p1[i] == static_cast<float>(i) * 0.25f - 10.0f, "bit-exact row preservation across spill");
        }

        // File spill / restore ring hook round-trip bit-exactness.
        kv.spill_rows_to_file(ops, launch, spill_path, 0u, 512u);
        kv.clear(ops, launch);
        require(kv.f32_ptr()[0] == 0.0f && kv.f32_ptr()[100] == 0.0f, "clear zeroed spilled buffer");
        kv.restore_rows_from_file(ops, launch, spill_path, 0u, 512u);
        const float *p2 = kv.f32_ptr();
        for (size_t i = 0; i < 512u * 32u; ++i) {
            require(p2[i] == static_cast<float>(i) * 0.25f - 10.0f, "bit-exact restore from spill file");
        }

        kv.release(ops, 0);
    }
    std::remove(spill_path.c_str());
    require(ops.live_allocs == 0, "GpuStore spill leaked allocations");
    std::cout << "  PASS  kv_store_spill  resident<=2048 VRAM + 8192 host_mapped spill + file hook + leaks=0\n";
}

}  // namespace

int main() {
    try {
        std::cout << "Wave 3.2 O_DIRECT + multi-GPU + KV spill unit tests:\n";
        test_odirect_offset_reader_and_stager();
        test_multigpu_layer_split_and_void_graph();
        test_gpu_kv_store_spill_and_file_hook();
        std::cout << "ALL 3 W3.2 PRIMITIVE SUITES PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
