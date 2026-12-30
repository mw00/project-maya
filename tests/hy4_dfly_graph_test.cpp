// CPU-only unit tests for hy4::DflyGraphKey and hy4::DflyGraphCache (src/hy4/hy4_dfly_graph.hpp).
#include "../src/hy4/hy4_dfly_graph.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

#define CHECK(expr)                                                                                                    \
    do {                                                                                                               \
        if (!(expr)) {                                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                                       \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

struct FakeExec {
    int id = 0;
    int seq = -1;
    int n = 0;
};

struct FakeSession {
    int snap = 0;
    int snap_nk = 0;
    int hring = 0;
    std::array<int, 5> kv{};
    std::array<int, 5> tag{};
    std::array<int, 5> hrows{};
};

hy4::DflyGraphKey make_session_key(int seq, int n, const FakeSession& s, bool streaming) {
    hy4::DflyGraphKey key{};
    const bool ok = hy4::make_dfly_graph_key(
        seq, n, 5, &s.snap, &s.snap_nk, &s.hring,
        [&](int li) {
            return hy4::DflyGraphLayerPtrs{
                &s.kv[(size_t) li],
                streaming ? (const void*) &s.tag[(size_t) li] : nullptr,
                streaming ? (const void*) &s.hrows[(size_t) li] : nullptr,
            };
        },
        key);
    CHECK(ok);
    return key;
}

void test_key_validation_and_bounds() {
    FakeSession s{};
    hy4::DflyGraphKey key{};

    auto getter = [&](int li) {
        return hy4::DflyGraphLayerPtrs{&s.kv[(size_t) (li % 5)], &s.tag[(size_t) (li % 5)], &s.hrows[(size_t) (li % 5)]};
    };

    CHECK(!hy4::make_dfly_graph_key(-1, 5, 5, &s.snap, &s.snap_nk, &s.hring, getter, key));
    CHECK(!hy4::make_dfly_graph_key(0, 0, 5, &s.snap, &s.snap_nk, &s.hring, getter, key));
    CHECK(!hy4::make_dfly_graph_key(0, hy4::kMaxDflyGraphN + 1, 5, &s.snap, &s.snap_nk, &s.hring, getter, key));
    CHECK(!hy4::make_dfly_graph_key(0, 5, -1, &s.snap, &s.snap_nk, &s.hring, getter, key));
    CHECK(!hy4::make_dfly_graph_key(0, 5, hy4::kMaxDflyGraphLayers + 1, &s.snap, &s.snap_nk, &s.hring, getter, key));
    CHECK(!hy4::make_dfly_graph_key(0, 5, 5, nullptr, &s.snap_nk, &s.hring, getter, key));
    CHECK(!hy4::make_dfly_graph_key(0, 5, 5, &s.snap, nullptr, &s.hring, getter, key));
    CHECK(!hy4::make_dfly_graph_key(0, 5, 5, &s.snap, &s.snap_nk, nullptr, getter, key));

    // Null kv on any layer disqualifies graph caching.
    CHECK(!hy4::make_dfly_graph_key(
        0, 5, 5, &s.snap, &s.snap_nk, &s.hring,
        [&](int li) { return hy4::DflyGraphLayerPtrs{li == 3 ? nullptr : (const void*) &s.kv[(size_t) li], nullptr, nullptr}; },
        key));

    // Non-streaming / tp_shadow (null tag/hrows) and boundary n / n_layers are accepted.
    CHECK(hy4::make_dfly_graph_key(0, 1, 0, &s.snap, &s.snap_nk, &s.hring, getter, key));
    CHECK(hy4::make_dfly_graph_key(7, hy4::kMaxDflyGraphN, hy4::kMaxDflyGraphLayers, &s.snap, &s.snap_nk, &s.hring, getter, key));
}

void test_single_slot_parity() {
    FakeSession s0{};
    hy4::DflyGraphCache<FakeExec*> cache;
    std::set<FakeExec*> live;
    int next_id = 1;
    auto alloc_exec = [&](int seq, int n) {
        FakeExec* ex = new FakeExec{next_id++, seq, n};
        live.insert(ex);
        return ex;
    };
    auto destroy_exec = [&](FakeExec* ex) {
        CHECK(ex != nullptr);
        CHECK(live.erase(ex) == 1);
        delete ex;
    };

    const hy4::DflyGraphKey k5 = make_session_key(0, 5, s0, true);
    CHECK(cache.lookup(k5) == nullptr);
    CHECK(!cache.seen(k5));
    CHECK(!cache.failed(k5));

    // Round 1: eager pass marks seen.
    cache.mark_seen(k5);
    CHECK(cache.seen(k5));
    CHECK(cache.lookup(k5) == nullptr);

    // Round 2: capture & store.
    FakeExec* ex0 = alloc_exec(0, 5);
    cache.store(k5, ex0, destroy_exec);
    CHECK(cache.lookup(k5) == ex0);
    CHECK(cache.active_count() == 1);
    CHECK(cache.slot_count() == 1);

    // Different draft count n=7 on same slot is independent.
    const hy4::DflyGraphKey k7 = make_session_key(0, 7, s0, true);
    CHECK(cache.lookup(k7) == nullptr);
    CHECK(!cache.seen(k7));

    cache.clear(destroy_exec);
    CHECK(cache.active_count() == 0);
    CHECK(live.empty());
}

void test_multislot_isolation_and_pointer_invalidation() {
    std::array<FakeSession, 4> sessions{};
    hy4::DflyGraphCache<FakeExec*> cache;
    std::set<FakeExec*> live;
    int next_id = 1;
    auto alloc_exec = [&](int seq, int n) {
        FakeExec* ex = new FakeExec{next_id++, seq, n};
        live.insert(ex);
        return ex;
    };
    auto destroy_exec = [&](FakeExec* ex) {
        CHECK(ex != nullptr);
        CHECK(live.erase(ex) == 1);
        delete ex;
    };

    // Capture independent graphs for all 4 slots at the same draft width n=5.
    std::array<FakeExec*, 4> execs{};
    for (int seq = 0; seq < 4; ++seq) {
        const hy4::DflyGraphKey k = make_session_key(seq, 5, sessions[(size_t) seq], true);
        cache.reconcile(k, destroy_exec);
        CHECK(cache.lookup(k) == nullptr);
        CHECK(!cache.seen(k));
        cache.mark_seen(k);
        CHECK(cache.seen(k));
        execs[(size_t) seq] = alloc_exec(seq, 5);
        cache.store(k, execs[(size_t) seq], destroy_exec);
    }
    CHECK(cache.active_count() == 4);

    // Every slot replays ONLY its own graph; no cross-slot leakage even when interleaved.
    for (int round = 0; round < 3; ++round) {
        for (int seq = 0; seq < 4; ++seq) {
            const hy4::DflyGraphKey k = make_session_key(seq, 5, sessions[(size_t) seq], true);
            FakeExec* got = cache.lookup(k);
            CHECK(got == execs[(size_t) seq]);
            CHECK(got->seq == seq);
            CHECK(got->n == 5);
        }
    }

    // Mutating ANY single baked pointer on slot 1 must invalidate slot 1's graph and destroy the old handle
    // without disturbing slots 0, 2, 3.
    int alt_buf = 0;
    const hy4::DflyGraphKey base1 = make_session_key(1, 5, sessions[1], true);
    for (int field = 0; field < 6; ++field) {
        hy4::DflyGraphKey mutated = base1;
        if (field == 0) mutated.snap = &alt_buf;
        else if (field == 1) mutated.snap_nk = &alt_buf;
        else if (field == 2) mutated.hring = &alt_buf;
        else if (field == 3) mutated.layers[2].kv = &alt_buf;
        else if (field == 4) mutated.layers[4].tag = &alt_buf;
        else mutated.layers[0].hrows = &alt_buf;

        CHECK(cache.lookup(mutated) == nullptr);
        const size_t before_live = live.size();
        cache.reconcile(mutated, destroy_exec);
        CHECK(live.size() == before_live - 1);
        CHECK(!cache.seen(mutated));
        CHECK(!cache.failed(mutated));

        // Slots 0, 2, 3 remain untouched.
        CHECK(cache.lookup(make_session_key(0, 5, sessions[0], true)) == execs[0]);
        CHECK(cache.lookup(make_session_key(2, 5, sessions[2], true)) == execs[2]);
        CHECK(cache.lookup(make_session_key(3, 5, sessions[3], true)) == execs[3]);

        // Re-populate slot 1 with a fresh graph for the next field mutation check.
        FakeExec* fresh = alloc_exec(1, 5);
        cache.store(base1, fresh, destroy_exec);
        execs[1] = fresh;
        CHECK(cache.lookup(base1) == fresh);
    }

    // Failure on slot 2 for n=7 must not affect slot 2 n=5 or slot 0 n=7.
    const hy4::DflyGraphKey s2_n7 = make_session_key(2, 7, sessions[2], false);
    const hy4::DflyGraphKey s0_n7 = make_session_key(0, 7, sessions[0], false);
    cache.mark_failed(s2_n7);
    CHECK(cache.failed(s2_n7));
    CHECK(!cache.failed(s0_n7));
    CHECK(cache.lookup(make_session_key(2, 5, sessions[2], true)) == execs[2]);

    // Out-of-bounds store still destroys the passed exec (zero leak).
    hy4::DflyGraphKey bad{};
    bad.seq = -1;
    bad.n = 5;
    FakeExec* leak_probe = alloc_exec(-1, 5);
    cache.store(bad, leak_probe, destroy_exec);
    CHECK(live.find(leak_probe) == live.end());

    cache.clear(destroy_exec);
    CHECK(cache.active_count() == 0);
    CHECK(live.empty());
}

void test_randomized_multislot_stress() {
    constexpr int kSlots = 8;
    std::array<FakeSession, kSlots> primary{};
    std::array<FakeSession, kSlots> alt{};
    std::array<bool, kSlots> use_alt{};

    hy4::DflyGraphCache<FakeExec*> cache;
    std::set<FakeExec*> live;
    int next_id = 1;
    auto alloc_exec = [&](int seq, int n) {
        FakeExec* ex = new FakeExec{next_id++, seq, n};
        live.insert(ex);
        return ex;
    };
    auto destroy_exec = [&](FakeExec* ex) {
        CHECK(ex != nullptr);
        CHECK(live.erase(ex) == 1);
        delete ex;
    };

    uint64_t rng = 0x51a7c0de12345678ull;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return (uint32_t) ((rng * 0x2545f4914f6cdd1dull) >> 32);
    };

    const int widths[4] = {1, 3, 5, 7};
    for (int step = 0; step < 4000; ++step) {
        const int seq = (int) (next_u32() % kSlots);
        const int n = widths[next_u32() % 4];
        const bool streaming = (seq & 1) == 0;
        if ((next_u32() % 37) == 0) use_alt[(size_t) seq] = !use_alt[(size_t) seq];

        const FakeSession& cur = use_alt[(size_t) seq] ? alt[(size_t) seq] : primary[(size_t) seq];
        const hy4::DflyGraphKey key = make_session_key(seq, n, cur, streaming);
        cache.reconcile(key, destroy_exec);

        if (FakeExec* ex = cache.lookup(key)) {
            CHECK(ex->seq == seq);
            CHECK(ex->n == n);
            CHECK(live.find(ex) != live.end());
        } else if (!cache.failed(key) && cache.seen(key)) {
            if ((next_u32() % 19) == 0) {
                cache.mark_failed(key);
                CHECK(cache.failed(key));
            } else {
                FakeExec* fresh_ex = alloc_exec(seq, n);
                cache.store(key, fresh_ex, destroy_exec);
                CHECK(cache.lookup(key) == fresh_ex);
            }
        } else {
            cache.mark_seen(key);
        }
    }

    CHECK(cache.active_count() == live.size());
    cache.clear(destroy_exec);
    CHECK(cache.active_count() == 0);
    CHECK(live.empty());
}

}   // namespace

int main() {
    test_key_validation_and_bounds();
    test_single_slot_parity();
    test_multislot_isolation_and_pointer_invalidation();
    test_randomized_multislot_stress();
    std::printf("hy4_dfly_graph_test: all checks passed\n");
    return 0;
}
