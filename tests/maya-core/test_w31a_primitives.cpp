// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// Unit tests for Wave 3.1a shared speed & residency primitives:
//   1. maya::exec::ExpertPoolPolicy & ExpertPool (tiering, eviction, hit rate,
//      profile persistence, deterministic cold reset, zero leaks)
//   2. maya::exec::StepGraph (capture, replay, shape-change invalidation,
//      uncaptured fallback, zero leaks)
//   3. maya::kv::GpuStore (F32/F16/FP8 sizing, growth preservation, F16/FP8 parity)
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_kv_store.h"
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

// Lightweight host-backed mock q4_dev_ops for unit-testing StepGraph, GpuStore, and ExpertPool.
class MockDevOps final : public q4_dev_ops {
public:
    explicit MockDevOps(bool graphs_supported) : graphs_supported_(graphs_supported) {}

    ~MockDevOps() override = default;

    int n_devices() const override { return 1; }
    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index      = dev;
        di.backend    = "mock";
        di.name       = "MockGPU";
        di.arch       = "mock";
        di.mem_total  = 16ull << 30;
        di.mem_free   = 14ull << 30;
        di.max_alloc  = 4ull << 30;
        di.integrated = false;
        di.graphs     = graphs_supported_;
        return di;
    }

    void *alloc(int, size_t bytes, q4_mem) override {
        void *p = std::calloc(1, bytes == 0 ? 1 : bytes);
        if (!p) throw std::bad_alloc();
        allocs_[p] = bytes;
        ++live_allocs;
        return p;
    }
    void release(int, void *p, q4_mem) override {
        if (!p) return;
        auto it = allocs_.find(p);
        require(it != allocs_.end(), "MockDevOps: double-free or unknown pointer");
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
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }
    int event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override { ++sync_calls; }

    void graph_begin(const q4_launch &) override {
        require(!in_capture_, "MockDevOps: nested graph_begin");
        in_capture_ = true;
        captured_argmax_in_ = nullptr;
        captured_argmax_out_ = nullptr;
        captured_argmax_vocab_ = 0;
    }
    int graph_end(const q4_launch &) override {
        require(in_capture_, "MockDevOps: graph_end without graph_begin");
        in_capture_ = false;
        const int id = next_graph_id_++;
        live_graphs_[id] = CapturedGraph{captured_argmax_in_, captured_argmax_out_, captured_argmax_vocab_};
        ++graph_captures;
        return id;
    }
    void graph_launch(const q4_launch &, int graph) override {
        auto it = live_graphs_.find(graph);
        require(it != live_graphs_.end(), "MockDevOps: launching freed/unknown graph");
        ++graph_launches;
        // Replay captured argmax op over current buffer contents.
        if (it->second.argmax_in && it->second.argmax_out && it->second.vocab > 0) {
            run_argmax_impl(it->second.argmax_in, it->second.vocab, it->second.argmax_out);
        }
    }
    void graph_free(int graph) override {
        auto it = live_graphs_.find(graph);
        if (it != live_graphs_.end()) {
            live_graphs_.erase(it);
            ++graph_frees;
        }
    }

    bool argmax_rows(const q4_launch &, const float *logits, int32_t n_rows, int32_t n_vocab,
                     void *, int32_t *out_dev) override {
        if (n_rows != 1 || !logits || !out_dev || n_vocab <= 0) return false;
        if (in_capture_) {
            captured_argmax_in_    = logits;
            captured_argmax_out_   = out_dev;
            captured_argmax_vocab_ = n_vocab;
        } else {
            run_argmax_impl(logits, n_vocab, out_dev);
        }
        return true;
    }

    // Unused pure virtual kernel stubs.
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
    int64_t sync_calls     = 0;
    int64_t graph_captures = 0;
    int64_t graph_launches = 0;
    int64_t graph_frees    = 0;
    size_t  live_graph_count() const { return live_graphs_.size(); }

private:
    struct CapturedGraph {
        const float *argmax_in  = nullptr;
        int32_t     *argmax_out = nullptr;
        int32_t      vocab      = 0;
    };

    static void run_argmax_impl(const float *logits, int32_t vocab, int32_t *out_dev) {
        int32_t best = 0;
        float   bv   = logits[0];
        for (int32_t i = 0; i < vocab; ++i) {
            if (!std::isfinite(logits[i])) {
                *out_dev = -1;
                return;
            }
            if (logits[i] > bv) {
                bv   = logits[i];
                best = i;
            }
        }
        *out_dev = best;
    }

    bool graphs_supported_ = true;
    bool in_capture_       = false;
    int  next_graph_id_    = 1;
    const float *captured_argmax_in_  = nullptr;
    int32_t     *captured_argmax_out_ = nullptr;
    int32_t      captured_argmax_vocab_ = 0;
    std::unordered_map<void *, size_t> allocs_;
    std::unordered_map<int, CapturedGraph> live_graphs_;
};

void test_expert_pool_policy_and_runtime() {
    using namespace maya::exec;

    // 1. Policy placement, eviction, hit rate, cooling, profile save/load, and cold reset.
    ExpertPoolPolicy pol;
    const uint32_t g0 = pol.add_group(ExpertPoolPolicy::GroupSpec{0, 8, 1024});
    const uint32_t g1 = pol.add_group(ExpertPoolPolicy::GroupSpec{1, 8, 1024});
    // VRAM fits 6 experts (3 per layer), RAM fits 6 experts (3 per layer), 4 on Disk.
    pol.plan(6u * 1024u, 6u * 1024u);
    require(pol.stats().vram_experts == 6, "expected 6 VRAM experts");
    require(pol.stats().ram_experts == 6, "expected 6 RAM experts");
    require(pol.stats().disk_experts == 4, "expected 4 Disk experts");
    require(pol.tier(g0, 0) == ExpertTier::Vram && pol.tier(g0, 2) == ExpertTier::Vram, "cold round-robin VRAM");
    require(pol.tier(g0, 3) == ExpertTier::Ram && pol.tier(g0, 5) == ExpertTier::Ram, "cold round-robin RAM");
    require(pol.tier(g0, 6) == ExpertTier::Disk && pol.tier(g1, 7) == ExpertTier::Disk, "cold round-robin Disk");

    // Repeatedly pick RAM expert 4 in group 0 -> should trigger promotion and evict a cold VRAM expert.
    const int32_t picks_hot[2] = {4, 4};
    for (int s = 0; s < 3; ++s) pol.record_picks(g0, picks_hot, 2);
    require(pol.stats().ram_hits == 6 && pol.stats().vram_hits == 0, "hit/miss accounting");
    const auto swaps = pol.propose_swaps(g0, picks_hot, 2, /*max_swaps=*/2, /*min_lead=*/2);
    require(swaps.size() == 1 && swaps[0].hot_expert == 4, "expected promotion of hot RAM expert 4");
    require(pol.tier(g0, swaps[0].cold_expert) == ExpertTier::Vram, "victim must be in VRAM");
    require(pol.apply_swap(swaps[0]), "apply_swap should succeed");
    require(pol.tier(g0, 4) == ExpertTier::Vram, "expert 4 promoted to VRAM");
    require(pol.tier(g0, swaps[0].cold_expert) == ExpertTier::Ram, "victim evicted to RAM");
    require(pol.stats().promotions == 1 && pol.stats().evictions == 1, "promotion/eviction counters");

    // Next pick of expert 4 must be a VRAM hit!
    const int32_t pick4[1] = {4};
    pol.record_picks(g0, pick4, 1);
    require(pol.stats().vram_hits == 1 && pol.stats().vram_hit_rate() > 0.1, "promoted expert hits VRAM");

    // Cooling halves recent picks.
    const uint64_t before_cool = pol.recent_picks(g0, 4);
    pol.cool();
    require(pol.recent_picks(g0, 4) == (before_cool >> 1u), "cool halves recent picks");

    // Profile save & reload places expert 4 in VRAM even on a fresh cold plan.
    const std::string prof_path = "/tmp/maya_w31a_test_profile.txt";
    pol.save_profile(prof_path);
    const auto loaded = pol.load_profile(prof_path);
    std::remove(prof_path.c_str());
    ExpertPoolPolicy pol2;
    pol2.add_group(ExpertPoolPolicy::GroupSpec{0, 8, 1024});
    pol2.add_group(ExpertPoolPolicy::GroupSpec{1, 8, 1024});
    pol2.plan(6u * 1024u, 6u * 1024u, loaded);
    require(pol2.tier(0, 4) == ExpertTier::Vram, "profile reload places hot expert 4 in VRAM");

    // Deterministic cold reset restores initial placement and zeroes counters.
    pol.reset_cold();
    require(pol.tier(g0, 4) == ExpertTier::Ram && pol.tier(g0, 0) == ExpertTier::Vram, "reset_cold restores tiers");
    require(pol.stats().lookups == 0 && pol.stats().promotions == 0 && pol.recent_picks(g0, 4) == 0,
            "reset_cold zeroes counters");

    // 2. GPU ExpertPool runtime over MockDevOps (verifies swap byte integrity + 0 leaks).
    MockDevOps ops(/*graphs_supported=*/true);
    q4_launch launch{};
    constexpr uint32_t NE = 6, NIN = 16, NOUT = 4;
    std::vector<float> raw_w(static_cast<size_t>(NE) * NOUT * NIN);
    for (uint32_t e = 0; e < NE; ++e) {
        for (size_t i = 0; i < NOUT * NIN; ++i) {
            raw_w[e * NOUT * NIN + i] = static_cast<float>(e * 100 + i);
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

    {
        ExpertPool pool;
        const uint32_t gid = pool.register_group(0, NE, {&gt});
        // Each aligned expert slice is 256 B: 2 in VRAM (512 B), 4 in RAM (1024 B).
        pool.finalize(ops, 0, launch, 0, {}, 512u, 1024u);
        require(pool.stats().vram_experts == 2 && pool.stats().ram_experts == 4 && pool.stats().disk_experts == 0,
                "GPU pool split 2 VRAM + 4 RAM");
        require(pool.all_gpu_accessible(gid), "all experts accessible via VRAM + host_mapped RAM");

        const q4_wdesc &wd = pool.wdesc(gid, 0);
        require(wd.experts != nullptr, "tiered pool uses device pointer table");
        const auto *tbl = wd.experts;
        // Verify expert 4 bytes before swap.
        const float *e4_before = reinterpret_cast<const float *>(tbl[4]);
        require(e4_before != nullptr && e4_before[0] == 400.0f && e4_before[1] == 401.0f, "expert 4 bytes intact");

        const int32_t sel_hot[3] = {4, 4, 4};
        const uint32_t swapped = pool.note_and_rebalance(ops, launch, gid, sel_hot, 3, 1, 2);
        require(swapped == 1, "expected 1 GPU VRAM<->RAM swap");
        require(pool.policy().tier(gid, 4) == ExpertTier::Vram, "expert 4 now in VRAM");
        // Verify bytes of BOTH swapped experts remained bit-exact after swap!
        const float *e4_after = reinterpret_cast<const float *>(tbl[4]);
        const float *e0_after = reinterpret_cast<const float *>(tbl[0]);
        require(e4_after[0] == 400.0f && e4_after[NOUT * NIN - 1] == 400.0f + (NOUT * NIN - 1),
                "swapped hot expert bytes corrupted");
        require(e0_after[0] == 0.0f && e0_after[NOUT * NIN - 1] == static_cast<float>(NOUT * NIN - 1),
                "swapped victim expert bytes corrupted");

        pool.reset_cold(ops, launch);
        require(pool.policy().tier(gid, 4) == ExpertTier::Ram && pool.policy().tier(gid, 0) == ExpertTier::Vram,
                "GPU pool reset_cold restores placement");
    }
    require(ops.live_allocs == 0, "ExpertPool leaked device/pinned allocations");
    std::cout << "  PASS  expert_pool     policy + swap byte-exact + profile + reset_cold + leaks=0\n";
}

void test_step_graph_capture_and_fallback() {
    using namespace maya::exec;

    // 1. Capture, replay, and automatic invalidation on ShapeKey change.
    {
        MockDevOps ops(/*graphs_supported=*/true);
        q4_launch launch{};
        constexpr uint32_t V = 16;
        std::vector<float> logits(V, 0.0f);
        logits[7] = 5.0f;

        StepGraph sg;
        sg.init(ops, 0, V, /*enabled=*/true);
        int emit_count = 0;
        auto emit = [&](const int32_t *, const int32_t *, bool with_argmax) {
            ++emit_count;
            if (with_argmax) require(sg.emit_argmax(launch, logits.data()), "mock argmax");
        };

        const StepGraphKey k1{256, 64, 0, 0};
        const uint32_t t0 = sg.run_argmax(launch, 1, 0, k1, true, emit);
        require(t0 == 7 && sg.stats().captures == 1 && sg.stats().replays == 1 && emit_count == 1,
                "first step captures & replays");

        logits[7] = 1.0f;
        logits[12] = 9.0f;
        const uint32_t t1 = sg.run_argmax(launch, 7, 1, k1, true, emit);
        require(t1 == 12 && sg.stats().captures == 1 && sg.stats().replays == 2 && emit_count == 1,
                "second step replays without re-emitting");

        // KV grow changes ShapeKey -> automatic invalidation + recapture.
        const StepGraphKey k2{512, 64, 0, 0};
        const uint32_t t2 = sg.run_argmax(launch, 12, 2, k2, true, emit);
        require(t2 == 12 && sg.stats().captures == 2 && sg.stats().invalidations == 1 && emit_count == 2,
                "shape change invalidates and recaptures");

        // Dynamic fallback when can_capture=false (e.g., disk tier active).
        const uint32_t t3 = sg.run_argmax(launch, 12, 3, k2, /*can_capture=*/false, emit);
        require(t3 == 12 && sg.stats().fallbacks == 1 && emit_count == 3, "can_capture=false falls back cleanly");

        // Full logits path capture & replay.
        const auto row = sg.run_logits(launch, 12, 4, k2, true, logits.data(), emit);
        require(row.size() == V && row[12] == 9.0f && sg.stats().captures == 3, "logits graph capture");

        sg.release();
        require(ops.live_allocs == 0 && ops.live_graph_count() == 0, "StepGraph leaked allocs or graphs");
    }

    // 2. Clean fallback when backend reports graphs == false.
    {
        MockDevOps ops(/*graphs_supported=*/false);
        q4_launch launch{};
        std::vector<float> logits(8, 0.0f);
        logits[3] = 4.5f;

        StepGraph sg;
        sg.init(ops, 0, 8, /*enabled=*/true);
        require(!sg.enabled(), "StepGraph disabled when device lacks graph support");
        const StepGraphKey k{256, 0, 0, 0};
        const uint32_t tok = sg.run_argmax(launch, 0, 0, k, true,
                                           [&](const int32_t *, const int32_t *, bool) {
                                               sg.emit_argmax(launch, logits.data());
                                           });
        require(tok == 3 && sg.stats().captures == 0 && sg.stats().fallbacks == 1, "unsupported backend fallback");
        sg.release();
        require(ops.live_allocs == 0, "fallback StepGraph leaked allocs");
    }
    std::cout << "  PASS  step_graph      capture + replay + shape invalidation + fallback + leaks=0\n";
}

void test_gpu_kv_store_f16_parity() {
    using namespace maya::kv;

    // 1. Format parsing and byte savings (F16 = 2x smaller than F32, FP8 <= ~1.06x of 1B/elem).
    require(GpuStore::parse_format("", /*repeatable=*/false) == MAYA_KV_F16, "default non-repeatable KV is F16");
    require(GpuStore::parse_format("", /*repeatable=*/true) == MAYA_KV_F32, "default repeatable KV is F32");
    require(GpuStore::parse_format("f16", true) == MAYA_KV_F16, "explicit f16 override");
    require(GpuStore::parse_format("f32", false) == MAYA_KV_F32, "explicit f32 override");
    require(GpuStore::elem_bytes_for(MAYA_KV_F32, 576) == 576u * 4u, "F32 row bytes");
    require(GpuStore::elem_bytes_for(MAYA_KV_F16, 576) == 576u * 2u, "F16 row bytes (2x savings)");

    // 2. Growth preservation and leak-free teardown over MockDevOps.
    MockDevOps ops(/*graphs_supported=*/true);
    q4_launch launch{};
    {
        GpuStore kv;
        kv.configure(MAYA_KV_F16, 64, /*min_cap=*/16);
        require(kv.kernel_fmt_code() == 1 && kv.is_f16(), "F16 kernel format code");
        require(kv.ensure_capacity(ops, 0, launch, 8, 0), "initial alloc grows");
        require(kv.capacity() == 16 && kv.allocated_bytes() >= 16u * 128u, "initial capacity");
        // Write sentinel pattern to first 8 rows.
        uint16_t *p = kv.f16_ptr();
        for (size_t i = 0; i < 8u * 64u; ++i) p[i] = static_cast<uint16_t>(0x3c00u + (i & 0x1fu));
        // No growth needed for 16 rows.
        require(!kv.ensure_capacity(ops, 0, launch, 16, 8), "no realloc within capacity");
        // Growth to 24 rows preserves first 8 rows bit-for-bit.
        require(kv.ensure_capacity(ops, 0, launch, 24, 8), "growth reallocates");
        require(kv.capacity() == 32, "doubled capacity");
        const uint16_t *p2 = kv.f16_ptr();
        for (size_t i = 0; i < 8u * 64u; ++i) {
            require(p2[i] == static_cast<uint16_t>(0x3c00u + (i & 0x1fu)), "preserved row mismatch after grow");
        }
        kv.clear(ops, launch);
        require(kv.f16_ptr()[0] == 0u, "clear zeroes KV buffer");
        kv.release(ops, 0);
    }
    require(ops.live_allocs == 0, "GpuStore leaked device allocs");

    // 3. F16 & FP8 round-trip cosine similarity parity check.
    constexpr uint32_t N = 512;
    std::vector<float> src(N), dec_f16(N), dec_fp8(N);
    for (uint32_t i = 0; i < N; ++i) {
        src[i] = std::sin(static_cast<float>(i) * 0.13f) * 3.5f + std::cos(static_cast<float>(i) * 0.07f) * 0.7f;
    }
    std::vector<uint8_t> buf_f16(GpuStore::elem_bytes_for(MAYA_KV_F16, N));
    std::vector<uint8_t> buf_fp8(GpuStore::elem_bytes_for(MAYA_KV_FP8, N));
    require(GpuStore::encode_row_host(MAYA_KV_F16, N, src.data(), buf_f16.data()) == 0, "F16 encode");
    require(GpuStore::decode_row_host(MAYA_KV_F16, N, buf_f16.data(), dec_f16.data()) == 0, "F16 decode");
    require(GpuStore::encode_row_host(MAYA_KV_FP8, N, src.data(), buf_fp8.data()) == 0, "FP8 encode");
    require(GpuStore::decode_row_host(MAYA_KV_FP8, N, buf_fp8.data(), dec_fp8.data()) == 0, "FP8 decode");

    auto cosine = [](const std::vector<float> &a, const std::vector<float> &b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return dot / std::sqrt(na * nb);
    };
    const double cos_f16 = cosine(src, dec_f16);
    const double cos_fp8 = cosine(src, dec_fp8);
    require(cos_f16 >= 0.99999, "F16 KV cosine too low: " + std::to_string(cos_f16));
    require(cos_fp8 >= 0.995, "FP8 KV cosine too low: " + std::to_string(cos_fp8));
    std::cout << "  PASS  gpu_kv_store    F16 2x savings cos=" << cos_f16 << " FP8 cos=" << cos_fp8
              << " grow-preserve + leaks=0\n";
}

}  // namespace

int main() {
    try {
        std::cout << "Wave 3.1a shared primitives unit tests:\n";
        test_expert_pool_policy_and_runtime();
        test_step_graph_capture_and_fallback();
        test_gpu_kv_store_f16_parity();
        std::cout << "ALL 3 W3.1a PRIMITIVE SUITES PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
