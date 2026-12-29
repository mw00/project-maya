// Host CPU-only unit tests for HY4_TP_PSTREAM coalesced pinned-pool DMA planner
// and HY4_TP_PSTREAM_ASYNC overlap/synchronization planner
// (src/hy4/hy4_tp_pstream.hpp; no GPU).
#include "../src/hy4/hy4_tp_pstream.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(expr)                                                                     \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                    \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

namespace {

int verify_coalesced_transfer(const std::vector<int>& req, const std::vector<int>& owned,
                              int stage_base, int capacity, size_t blob, size_t expected_runs) {
    constexpr int kExperts = 32;
    std::array<int, kExperts> ps_of{};
    ps_of.fill(-1);
    const int ps_m = static_cast<int>(owned.size());
    std::vector<std::uint8_t> ps_mem(static_cast<size_t>(ps_m) * blob);
    std::vector<std::uint8_t> reference(static_cast<size_t>(kExperts) * blob);
    for (size_t i = 0; i < reference.size(); ++i) {
        const auto e = i / blob, off = i % blob;
        reference[i] = static_cast<std::uint8_t>((e * 31 + off * 17) ^ (off >> 5));
    }
    for (int q = 0; q < ps_m; ++q) {
        ps_of[owned[q]] = q;
        std::memcpy(ps_mem.data() + static_cast<size_t>(q) * blob,
                    reference.data() + static_cast<size_t>(owned[q]) * blob, blob);
    }

    CHECK(static_cast<size_t>(stage_base) + req.size() <= static_cast<size_t>(capacity));
    std::vector<std::uint8_t> gpu_stage(static_cast<size_t>(capacity) * blob, 0);
    std::vector<hy4::PinnedCopyRun> runs;
    CHECK(hy4::coalesce_pinned_runs(req.data(), static_cast<int>(req.size()), ps_of.data(), ps_m, stage_base, runs));
    if (expected_runs > 0) CHECK(runs.size() == expected_runs);

    int copied = 0;
    for (const hy4::PinnedCopyRun& r : runs) {
        CHECK(r.dst_slot == stage_base + copied);
        CHECK(r.src_slot >= 0 && r.src_slot + r.count <= ps_m);
        std::memcpy(gpu_stage.data() + static_cast<size_t>(r.dst_slot) * blob,
                    ps_mem.data() + static_cast<size_t>(r.src_slot) * blob,
                    static_cast<size_t>(r.count) * blob);
        copied += r.count;
    }
    CHECK(copied == static_cast<int>(req.size()));

    for (size_t i = 0; i < req.size(); ++i) {
        const int e = req[i];
        CHECK(std::memcmp(gpu_stage.data() + static_cast<size_t>(stage_base + static_cast<int>(i)) * blob,
                          reference.data() + static_cast<size_t>(e) * blob, blob) == 0);
    }
    return 0;
}

int test_async_parser_and_eligibility() {
    // Strict opt-in parser: only exact "1" enables HY4_TP_PSTREAM_ASYNC.
    CHECK(!hy4::parse_tp_pstream_async(nullptr));
    CHECK(!hy4::parse_tp_pstream_async(""));
    CHECK(!hy4::parse_tp_pstream_async("0"));
    CHECK(!hy4::parse_tp_pstream_async("2"));
    CHECK(!hy4::parse_tp_pstream_async("true"));
    CHECK(!hy4::parse_tp_pstream_async("1 "));
    CHECK(hy4::parse_tp_pstream_async("1"));

    // Exhaustive 32-case truth table for tp_pstream_async_eligible.
    for (int mask = 0; mask < 32; ++mask) {
        const bool async_opt = (mask & 1) != 0;
        const bool share = (mask & 2) != 0;
        const bool tp_ps_on = (mask & 4) != 0;
        const bool has_ps_mem = (mask & 8) != 0;
        const bool is_prompt = (mask & 16) != 0;
        const bool got = hy4::tp_pstream_async_eligible(async_opt, share, tp_ps_on, has_ps_mem, is_prompt);
        CHECK(got == (mask == 31));
    }

    // Pass synchronization planner: sync mode always uses main stream & syncs after every pass.
    for (size_t total : {size_t{1}, size_t{8}, size_t{20}}) {
        const auto p = hy4::plan_tp_pstream_async_pass(false, 0, 8, total);
        CHECK(!p.use_async_stream);
        CHECK(!p.signal_compute_wait);
        CHECK(p.sync_compute_after);
        CHECK(!p.leave_pending);
    }

    // Single-pass async: async stream, event handoff, skip blocking sync on s, leave pending guard.
    {
        const auto p = hy4::plan_tp_pstream_async_pass(true, 0, 12, 12);
        CHECK(p.use_async_stream);
        CHECK(p.signal_compute_wait);
        CHECK(!p.sync_compute_after);
        CHECK(p.leave_pending);
    }

    // Multi-pass async: earlier passes sync s before reusing gp.stage/gp.pmap; final pass leaves pending.
    {
        const auto p0 = hy4::plan_tp_pstream_async_pass(true, 0, 16, 25);
        CHECK(p0.use_async_stream);
        CHECK(p0.signal_compute_wait);
        CHECK(p0.sync_compute_after);
        CHECK(!p0.leave_pending);

        const auto p1 = hy4::plan_tp_pstream_async_pass(true, 16, 9, 25);
        CHECK(p1.use_async_stream);
        CHECK(p1.signal_compute_wait);
        CHECK(!p1.sync_compute_after);
        CHECK(p1.leave_pending);
    }

    return 0;
}

// Simulates multi-layer TP execution with alternating single-pass, multi-pass, empty,
// and sync-fallback layers to verify stream/event dependency invariants and bit-identical
// staged payloads between synchronous HY4_TP_PSTREAM=1 and HY4_TP_PSTREAM_ASYNC=1.
int test_async_multilayer_stream_model() {
    constexpr int kExperts = 32;
    constexpr size_t kBlob = 79;
    std::mt19937 rng(0x20261214);

    // Logical stream/event tracker for one GPU rank across layers.
    bool ps_pending = false;
    bool pmap_h_in_flight = false;
    bool stage_in_use_by_compute = false;
    int synced_passes_async = 0;
    int skipped_sync_passes_async = 0;

    for (int layer = 0; layer < 2048; ++layer) {
        const bool has_ps_mem = (rng() % 11) != 0;   // occasionally simulate non-pinned fallback layer
        const bool is_prompt = (rng() % 9) != 0;
        const bool share = (rng() % 7) != 0;
        const bool own_ids = (layer & 1) != 0;
        const bool ps_async = hy4::tp_pstream_async_eligible(true, share, true, has_ps_mem, is_prompt);
        const int sc = 4 + static_cast<int>(rng() % 13);

        if (!is_prompt || !share) {
            // Token step or non-share layer retires prior compute stream before returning.
            stage_in_use_by_compute = false;
            continue;
        }

        // Pre-resident-experts_sets routing event + wait on gp.ps_s.
        if (ps_async) {
            // ps_ev_route recorded on s AFTER prior layer's experts_sets and current router;
            // gp.ps_s waits on ps_ev_route before touching gp.stage/gp.pmap.
            stage_in_use_by_compute = false;
        }

        // Entry into experts_streamed(): drain prior pending pmap_h H2D before touching pmap_h.
        if (ps_pending) {
            pmap_h_in_flight = false;
            ps_pending = false;
        }
        if (own_ids && ps_async) {
            // cudaStreamSynchronize(gp.ps_s) completes gp.ids D2H without waiting for resident experts_sets.
            pmap_h_in_flight = false;
        }

        // Build random owned set & routed missing set for this layer.
        std::vector<int> pool(kExperts);
        for (int i = 0; i < kExperts; ++i) pool[i] = i;
        std::shuffle(pool.begin(), pool.end(), rng);
        const int n_own = 1 + static_cast<int>(rng() % 20);
        std::vector<int> owned(pool.begin(), pool.begin() + n_own);
        std::sort(owned.begin(), owned.end());

        std::array<int, kExperts> ps_of{};
        ps_of.fill(-1);
        std::vector<std::uint8_t> ps_mem(static_cast<size_t>(n_own) * kBlob);
        std::vector<std::uint8_t> reference(static_cast<size_t>(kExperts) * kBlob);
        for (size_t i = 0; i < reference.size(); ++i) {
            reference[i] = static_cast<std::uint8_t>(((layer * 13 + i * 7) ^ (i >> 3)) & 0xFF);
        }
        for (int q = 0; q < n_own; ++q) {
            ps_of[owned[q]] = q;
            std::memcpy(ps_mem.data() + static_cast<size_t>(q) * kBlob,
                        reference.data() + static_cast<size_t>(owned[q]) * kBlob, kBlob);
        }

        std::vector<int> u;
        if ((rng() % 13) != 0) {
            for (int e : owned)
                if (rng() & 1) u.push_back(e);
        }

        std::vector<std::uint8_t> stage_sync(static_cast<size_t>(sc) * kBlob, 0);
        std::vector<std::uint8_t> stage_async(static_cast<size_t>(sc) * kBlob, 0);
        std::array<int, kExperts> pmap_sync{}, pmap_async{};

        for (size_t p0 = 0; p0 < u.size(); p0 += static_cast<size_t>(sc)) {
            const int np = static_cast<int>(std::min(u.size() - p0, static_cast<size_t>(sc)));
            const auto ap = hy4::plan_tp_pstream_async_pass(ps_async && has_ps_mem, p0, np, u.size());

            // Must NEVER overwrite pmap_h while prior async H2D still reads it,
            // nor overwrite gp.stage from async stream gp.ps_s while compute stream s still reads it
            // (sync fallback copies run on compute stream s itself and are FIFO-ordered after prior compute).
            CHECK(!pmap_h_in_flight);
            if (ap.use_async_stream) {
                CHECK(!stage_in_use_by_compute);
            } else {
                stage_in_use_by_compute = false;
            }

            // Sync reference path
            for (int i = 0; i < np; ++i) {
                const int e = u[p0 + static_cast<size_t>(i)];
                std::memcpy(stage_sync.data() + static_cast<size_t>(i) * kBlob,
                            reference.data() + static_cast<size_t>(e) * kBlob, kBlob);
            }
            pmap_sync.fill(-1);
            for (int i = 0; i < np; ++i) pmap_sync[u[p0 + static_cast<size_t>(i)]] = i;

            // Async / pinned coalesced path
            if (has_ps_mem) {
                std::vector<hy4::PinnedCopyRun> runs;
                CHECK(hy4::coalesce_pinned_runs(u.data() + p0, np, ps_of.data(), n_own, 0, runs));
                for (const hy4::PinnedCopyRun& r : runs) {
                    std::memcpy(stage_async.data() + static_cast<size_t>(r.dst_slot) * kBlob,
                                ps_mem.data() + static_cast<size_t>(r.src_slot) * kBlob,
                                static_cast<size_t>(r.count) * kBlob);
                }
            } else {
                for (int i = 0; i < np; ++i) {
                    const int e = u[p0 + static_cast<size_t>(i)];
                    std::memcpy(stage_async.data() + static_cast<size_t>(i) * kBlob,
                                reference.data() + static_cast<size_t>(e) * kBlob, kBlob);
                }
            }
            pmap_async.fill(-1);
            for (int i = 0; i < np; ++i) pmap_async[u[p0 + static_cast<size_t>(i)]] = i;

            if (ap.use_async_stream) {
                CHECK(ap.signal_compute_wait);
                pmap_h_in_flight = true;
            }
            // experts_sets on s waits on ps_ev_done, then reads gp.stage & gp.pmap bit-identically.
            CHECK(std::memcmp(stage_async.data(), stage_sync.data(), static_cast<size_t>(np) * kBlob) == 0);
            CHECK(pmap_async == pmap_sync);
            stage_in_use_by_compute = true;

            if (ap.sync_compute_after) {
                stage_in_use_by_compute = false;
                pmap_h_in_flight = false;
                ps_pending = false;
                if (ap.use_async_stream) ++synced_passes_async;
            } else {
                CHECK(ap.leave_pending);
                ps_pending = true;
                ++skipped_sync_passes_async;
            }
        }
    }

    CHECK(synced_passes_async > 0);
    CHECK(skipped_sync_passes_async > 0);
    return 0;
}

int test_view_shared_async_state_lifecycle() {
    struct HandlePool {
        int next_id = 1, total_streams_created = 0, total_events_created = 0;
        std::vector<int> live_streams, live_events;
        int* create_stream() {
            int* h = new int(next_id++);
            live_streams.push_back(*h);
            ++total_streams_created;
            return h;
        }
        int* create_event() {
            int* h = new int(next_id++);
            live_events.push_back(*h);
            ++total_events_created;
            return h;
        }
        bool is_live_stream(const int* h) const {
            return h && std::find(live_streams.begin(), live_streams.end(), *h) != live_streams.end();
        }
        bool is_live_event(const int* h) const {
            return h && std::find(live_events.begin(), live_events.end(), *h) != live_events.end();
        }
        bool destroy(std::vector<int>& live, int*& h) {
            if (!h) return false;
            auto it = std::find(live.begin(), live.end(), *h);
            if (it == live.end()) return false;
            live.erase(it);
            delete h;
            h = nullptr;
            return true;
        }
    };
    struct MockGpu {
        hy4::TpPstreamAsyncState<int*, int*> ps_own{};
        hy4::TpPstreamAsyncState<int*, int*>* ps_ref = nullptr;
        hy4::TpPstreamAsyncState<int*, int*>& ps_async_state() { return hy4::tp_pstream_async_state(ps_own, ps_ref); }
    };
    auto make_view = [](const MockGpu& gp) {
        MockGpu v = gp;
        hy4::bind_tp_pstream_view(gp.ps_own, gp.ps_ref, v.ps_own, v.ps_ref);
        return v;
    };

    // 1. Default mode (async_ps == false): zero handles allocated across staggered views.
    {
        HandlePool pool;
        std::vector<MockGpu> G(4);
        for (int chunk = 0; chunk < 8; ++chunk)
            for (size_t r = 0; r < 4; ++r) {
                MockGpu gA = make_view(G[r]), gB = make_view(G[r]);
                CHECK(!gA.ps_async_state().s && !gB.ps_async_state().s);
                CHECK(!gA.ps_async_state().pending && !gB.ps_async_state().pending);
            }
        CHECK(pool.total_streams_created == 0 && pool.total_events_created == 0);
    }

    // 2. Async mode across staggered gA/gB prompt chunks, helper per-layer views, nested views,
    //    between-request HY4_TP_HOT sync, and ~Impl() destruction.
    {
        HandlePool pool;
        constexpr int kRanks = 4;
        std::vector<MockGpu> G(kRanks);
        std::array<bool, kRanks> pmap_in_flight{};
        pmap_in_flight.fill(false);
        int fence_waits = 0;

        auto run_half_layer = [&](MockGpu& view_gp, size_t rank, size_t total_misses, int stage_cap) -> int {
            auto& ps = view_gp.ps_async_state();
            if (!ps.s) {
                ps.s = pool.create_stream();
                ps.ev_route = pool.create_event();
                ps.ev_done = pool.create_event();
            }
            CHECK(pool.is_live_stream(ps.s));
            CHECK(pool.is_live_event(ps.ev_route));
            CHECK(pool.is_live_event(ps.ev_done));

            // Before overwriting hs_pmap on the host, a pending async DMA from the prior half/chunk MUST be awaited.
            if (ps.pending) {
                CHECK(pmap_in_flight[rank]);
                CHECK(pool.is_live_event(ps.ev_done));
                ps.pending = false;
                pmap_in_flight[rank] = false;
                ++fence_waits;
            }
            CHECK(!pmap_in_flight[rank]);

            for (size_t p0 = 0; p0 < total_misses; p0 += static_cast<size_t>(stage_cap)) {
                const int np = static_cast<int>(std::min(total_misses - p0, static_cast<size_t>(stage_cap)));
                const auto ap = hy4::plan_tp_pstream_async_pass(true, p0, np, total_misses);
                CHECK(ap.use_async_stream);
                pmap_in_flight[rank] = true;
                if (ap.sync_compute_after) {
                    ps.pending = false;
                    pmap_in_flight[rank] = false;
                } else {
                    CHECK(ap.leave_pending);
                    ps.pending = true;
                }
            }
            return 0;
        };

        std::mt19937 rng(0x17272026);
        for (int chunk = 0; chunk < 24; ++chunk) {
            for (size_t r = 0; r < kRanks; ++r) {
                // window_tp creates gA and gB BEFORE layer 0 lazily creates ps_s.
                MockGpu gA = make_view(G[r]);
                MockGpu gB = make_view(G[r]);
                MockGpu gNested = make_view(gA);
                CHECK(gA.ps_own.s == nullptr && gB.ps_own.s == nullptr && gNested.ps_own.s == nullptr);
                CHECK(&gA.ps_async_state() == &G[r].ps_own);
                CHECK(&gB.ps_async_state() == &G[r].ps_own);
                CHECK(&gNested.ps_async_state() == &G[r].ps_own);

                for (int il = 0; il < 8; ++il) {
                    const size_t misses_a = 1 + (rng() % 48);
                    const size_t misses_b = 1 + (rng() % 48);
                    CHECK(run_half_layer(gA, r, misses_a, 16) == 0);
                    // Half B immediately observes Half A's pending state on the shared G[r].ps_own.
                    CHECK(G[r].ps_own.pending);
                    CHECK(gB.ps_async_state().pending);
                    CHECK(run_half_layer(gB, r, misses_b, 16) == 0);

                    // Helper path creates a fresh view per (layer, half) inside the loop.
                    MockGpu gv = make_view(G[r]);
                    CHECK(gv.ps_own.s == nullptr);
                    CHECK(&gv.ps_async_state() == &G[r].ps_own);
                    CHECK(run_half_layer(gv, r, 4, 16) == 0);
                }
            }

            // Simulate between-request HY4_TP_HOT sync every 6 chunks on canonical G[r].
            if (chunk % 6 == 5) {
                for (size_t r = 0; r < kRanks; ++r) {
                    CHECK(pool.is_live_stream(G[r].ps_async_state().s));
                    G[r].ps_async_state().pending = false;
                    pmap_in_flight[r] = false;
                }
            }
        }

        // Exactly 1 stream and 2 events per rank were ever created across 24 staggered chunks.
        CHECK(pool.total_streams_created == kRanks);
        CHECK(pool.total_events_created == 2 * kRanks);
        CHECK(static_cast<int>(pool.live_streams.size()) == kRanks);
        CHECK(static_cast<int>(pool.live_events.size()) == 2 * kRanks);
        CHECK(fence_waits > 0);

        // ~Impl() destroys handles on G[r].ps_own cleanly with 0 leaks.
        for (auto& gp : G) {
            CHECK(pool.destroy(pool.live_events, gp.ps_own.ev_route));
            CHECK(pool.destroy(pool.live_events, gp.ps_own.ev_done));
            CHECK(pool.destroy(pool.live_streams, gp.ps_own.s));
        }
        CHECK(pool.live_streams.empty());
        CHECK(pool.live_events.empty());
    }
    return 0;
}

}  // namespace

int main() {
    for (size_t block : {136, 176}) {
        constexpr size_t cols = 1536;
        const size_t expert_bytes = 3 * cols * cols / 256 * block;
        const std::vector<int> owned = {1, 3, 4, 5, 7, 8, 9, 11};
        // In ps_mem (owned slots 0..7): [1,3,4,5]->slots 0..3 and [8,9]->slots 5..6 => 2 coalesced DMA runs.
        CHECK(verify_coalesced_transfer({1, 3, 4, 5, 8, 9}, owned, 0, 8, expert_bytes, 2) == 0);
        // Skipping owned slot 1 (expert 3) and slot 4 (expert 7): [1], [4,5], [8] => 3 coalesced DMA runs.
        CHECK(verify_coalesced_transfer({1, 4, 5, 8}, owned, 0, 8, expert_bytes, 3) == 0);
        // Non-zero stage_base offset and single merged run: [4,5,7,8]->slots 2..5 => 1 DMA run.
        CHECK(verify_coalesced_transfer({4, 5, 7, 8}, owned, 3, 8, expert_bytes, 1) == 0);
    }

    // Negative / guard checks.
    {
        std::array<int, 8> ps_of{};
        ps_of.fill(-1);
        ps_of[2] = 0;
        ps_of[3] = 2;   // out of range for ps_m == 1
        std::vector<hy4::PinnedCopyRun> runs;
        std::vector<int> missing = {2, 5};
        CHECK(!hy4::coalesce_pinned_runs(missing.data(), 2, ps_of.data(), 1, 0, runs));
        std::vector<int> oob = {3};
        CHECK(!hy4::coalesce_pinned_runs(oob.data(), 1, ps_of.data(), 1, 0, runs));
        std::vector<int> ok = {2};
        CHECK(!hy4::coalesce_pinned_runs(ok.data(), -1, ps_of.data(), 1, 0, runs));
        CHECK(!hy4::coalesce_pinned_runs(ok.data(), 1, ps_of.data(), 1, -1, runs));
    }

    std::mt19937 rng(0x11842026);
    for (int iter = 0; iter < 2048; ++iter) {
        std::vector<int> pool(32);
        for (int i = 0; i < 32; ++i) pool[i] = i;
        std::shuffle(pool.begin(), pool.end(), rng);
        const int n_own = 1 + static_cast<int>(rng() % 16);
        std::vector<int> owned(pool.begin(), pool.begin() + n_own);
        std::sort(owned.begin(), owned.end());
        std::vector<int> req;
        for (int e : owned)
            if (rng() & 1) req.push_back(e);
        if (req.empty()) req.push_back(owned[0]);
        const int stage_base = static_cast<int>(rng() % 5);
        const int capacity = stage_base + static_cast<int>(req.size()) + static_cast<int>(rng() % 4);
        CHECK(verify_coalesced_transfer(req, owned, stage_base, capacity, 113, 0) == 0);
    }

    CHECK(test_async_parser_and_eligibility() == 0);
    CHECK(test_async_multilayer_stream_model() == 0);
    CHECK(test_view_shared_async_state_lifecycle() == 0);

    std::printf("hy4_tp_pstream_test: 4 full payloads + negative + 2048 coalesced + 32 eligibility + 2048 async + staggered view ownership checks passed\n");
    return 0;
}
