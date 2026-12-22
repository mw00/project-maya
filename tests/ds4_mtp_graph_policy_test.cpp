// tests/ds4_mtp_graph_policy_test.cpp - Host unit test for DS4_MTP_GRAPH per-sequence cache and eligibility policy.
#include "ds4_mtp_graph_policy.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unordered_set>

#define CHECK(expr)                                                                                    \
    do {                                                                                               \
        if (!(expr)) {                                                                                 \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            std::abort();                                                                              \
        }                                                                                              \
    } while (0)

namespace {

struct FakeGraphExec {
    int id = 0;
    int seq = -1;
    std::array<const void*, maya::ds4::kMaxMtpGraphLayers> win{};
};

maya::ds4::MtpGraphGateInput make_valid_gate(const void* w0, const void* w1, const void* w2) {
    maya::ds4::MtpGraphGateInput in{};
    in.enabled = true;
    in.failed = false;
    in.p0 = 512;
    in.win = 512;
    in.T = 5;
    in.n_mtp = 3;
    in.d_dev = 2;
    in.mtp_chain_prefix = 0;
    in.has_dump = false;
    in.prof_window = false;
    in.graphs_on = false;
    in.ablate_loaded = false;
    in.prior_zero = true;
    in.layers[0] = {2, 1, -1, 6, true, w0};
    in.layers[1] = {2, 1, -1, 6, true, w1};
    in.layers[2] = {2, 1, -1, 6, true, w2};
    return in;
}

void test_eligibility_gates() {
    uint8_t r0 = 0, r1 = 0, r2 = 0;
    const auto base = make_valid_gate(&r0, &r1, &r2);
    CHECK(maya::ds4::mtp_graph_eligible(base));

    {
        auto g = base;
        g.enabled = false;
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.failed = true;
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.p0 = 511;   // p0 < win must stay eager
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.mtp_chain_prefix = 5;   // DS4_DSPARK_CHAIN causal second pass must not replay block graph
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.has_dump = true;   // dump_d / dump_l / acc_dump synchronize streams and cannot be captured
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.prof_window = true;
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.graphs_on = true;
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.ablate_loaded = true;
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.prior_zero = false;
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.layers[1].dev = 3;   // cross-device MTP block requires inter-GPU handoff
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.layers[0].nm = 2;   // TP MTP block not single-stream host-free
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.layers[0].eg = 0;   // host Engram H2D staging cannot be captured statically
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.layers[2].host_free = false;
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
    {
        auto g = base;
        g.layers[2].win = nullptr;
        CHECK(!maya::ds4::mtp_graph_eligible(g));
    }
}

// Reproduces --parallel 4 seq_bind(s) switching l.win across 4 SeqState ring buffers: each conversation slot must
// capture and replay a graph bound to its own ring pointers, never another conversation's ring.
void test_parallel_slot_isolation_and_reuse() {
    constexpr int kSeqs = 4;
    constexpr int kMtp = 3;
    uint8_t rings[kSeqs][kMtp]{};
    float h_buf = 0.0f, h2_buf = 0.0f;

    maya::ds4::MtpGraphCache<FakeGraphExec*> cache;
    std::unordered_set<FakeGraphExec*> live;
    int next_id = 1;
    int captures = 0;
    int destroys = 0;

    auto destroy_fn = [&](FakeGraphExec* e) {
        CHECK(e != nullptr);
        CHECK(live.erase(e) == 1);
        delete e;
        ++destroys;
    };

    for (int round = 0; round < 16; ++round) {
        const int s = (round * 3 + 1) % kSeqs;
        auto gate = make_valid_gate(&rings[s][0], &rings[s][1], &rings[s][2]);
        gate.p0 = 512 + round * 5;
        CHECK(maya::ds4::mtp_graph_eligible(gate));
        const auto key = maya::ds4::make_mtp_graph_key(s, gate.T, true, &h_buf, &h2_buf, gate);
        FakeGraphExec* exec = cache.lookup(key);
        bool captured_now = false;
        if (exec == nullptr) {
            exec = new FakeGraphExec{next_id++, s, {&rings[s][0], &rings[s][1], &rings[s][2]}};
            CHECK(live.insert(exec).second);
            cache.store(key, exec, destroy_fn);
            captured_now = true;
            ++captures;
        }
        CHECK(exec != nullptr);
        CHECK(exec->seq == s);
        for (int i = 0; i < kMtp; ++i) CHECK(exec->win[(size_t) i] == &rings[s][i]);

        const int64_t replay_exp = maya::ds4::mtp_graph_replay_experts(captured_now, gate.T, gate);
        if (captured_now) {
            CHECK(replay_exp == 0);
        } else {
            CHECK(replay_exp == (int64_t) gate.T * (6 + 6 + 6));
        }
    }

    CHECK(captures == kSeqs);
    CHECK(destroys == 0);
    CHECK(cache.active_count() == (size_t) kSeqs);

    cache.clear(destroy_fn);
    CHECK(cache.active_count() == 0);
    CHECK(destroys == kSeqs);
    CHECK(live.empty());
}

void test_invalidation_and_leak_free_replacement() {
    uint8_t w0 = 0, w1 = 0, w2 = 0, w2_alt = 0;
    float h_a = 0.0f, h2_a = 0.0f, h_b = 0.0f;

    maya::ds4::MtpGraphCache<FakeGraphExec*> cache;
    std::unordered_set<FakeGraphExec*> live;
    int destroys = 0;

    auto destroy_fn = [&](FakeGraphExec* e) {
        CHECK(e != nullptr);
        CHECK(live.erase(e) == 1);
        delete e;
        ++destroys;
    };
    auto alloc_exec = [&](int id) {
        auto* e = new FakeGraphExec{id, 1, {&w0, &w1, &w2}};
        CHECK(live.insert(e).second);
        return e;
    };

    const auto gate0 = make_valid_gate(&w0, &w1, &w2);
    const auto key0 = maya::ds4::make_mtp_graph_key(1, 5, true, &h_a, &h2_a, gate0);
    FakeGraphExec* e1 = alloc_exec(1);
    cache.store(key0, e1, destroy_fn);
    CHECK(cache.lookup(key0) == e1);

    // Changing an l.win ring pointer on the same sequence slot must miss and destroy the stale handle on replacement.
    const auto gate_alt_win = make_valid_gate(&w0, &w1, &w2_alt);
    const auto key_alt_win = maya::ds4::make_mtp_graph_key(1, 5, true, &h_a, &h2_a, gate_alt_win);
    CHECK(cache.lookup(key_alt_win) == nullptr);

    FakeGraphExec* e2 = alloc_exec(2);
    cache.store(key_alt_win, e2, destroy_fn);
    CHECK(destroys == 1);
    CHECK(cache.lookup(key_alt_win) == e2);
    CHECK(cache.lookup(key0) == nullptr);

    // Changing d.h / T / async_win must also miss cleanly and destroy the replaced handle.
    const auto key_alt_h = maya::ds4::make_mtp_graph_key(1, 5, true, &h_b, &h2_a, gate_alt_win);
    CHECK(cache.lookup(key_alt_h) == nullptr);
    const auto key_alt_t = maya::ds4::make_mtp_graph_key(1, 6, true, &h_a, &h2_a, gate_alt_win);
    CHECK(cache.lookup(key_alt_t) == nullptr);
    const auto key_alt_async = maya::ds4::make_mtp_graph_key(1, 5, false, &h_a, &h2_a, gate_alt_win);
    CHECK(cache.lookup(key_alt_async) == nullptr);

    FakeGraphExec* e3 = alloc_exec(3);
    cache.store(key_alt_h, e3, destroy_fn);
    CHECK(destroys == 2);
    CHECK(cache.active_count() == 1);

    cache.clear(destroy_fn);
    CHECK(destroys == 3);
    CHECK(live.empty());
}

void test_randomized_multislot_fuzz() {
    constexpr int kMaxSlots = 12;
    uint8_t ring_pool[kMaxSlots][2][3]{};
    float h_pool[2]{};
    float h2_pool[2]{};

    maya::ds4::MtpGraphCache<FakeGraphExec*> cache;
    std::unordered_set<FakeGraphExec*> live;
    std::mt19937 rng(0xD5446u);
    int next_id = 100;

    auto destroy_fn = [&](FakeGraphExec* e) {
        CHECK(e != nullptr);
        CHECK(live.erase(e) == 1);
        delete e;
    };

    for (int step = 0; step < 1000; ++step) {
        const int s = (int) (rng() % kMaxSlots);
        const int gen = (int) ((rng() >> 4) & 1u);
        const int h_ix = (int) ((rng() >> 5) & 1u);
        const int T = (rng() & 7u) == 0 ? 4 : 5;
        const bool async_win = (rng() & 15u) != 0;
        const auto gate = make_valid_gate(&ring_pool[s][gen][0], &ring_pool[s][gen][1], &ring_pool[s][gen][2]);
        const auto key = maya::ds4::make_mtp_graph_key(s, T, async_win, &h_pool[h_ix], &h2_pool[h_ix], gate);

        FakeGraphExec* exec = cache.lookup(key);
        if (exec == nullptr) {
            exec = new FakeGraphExec{next_id++, s, {&ring_pool[s][gen][0], &ring_pool[s][gen][1], &ring_pool[s][gen][2]}};
            CHECK(live.insert(exec).second);
            cache.store(key, exec, destroy_fn);
        } else {
            CHECK(exec->seq == s);
            CHECK(exec->win[0] == &ring_pool[s][gen][0]);
            CHECK(exec->win[1] == &ring_pool[s][gen][1]);
            CHECK(exec->win[2] == &ring_pool[s][gen][2]);
        }
        CHECK(cache.active_count() == live.size());
        if (step == 500) {
            cache.clear(destroy_fn);
            CHECK(live.empty());
            CHECK(cache.active_count() == 0);
        }
    }

    cache.clear(destroy_fn);
    CHECK(live.empty());
    CHECK(cache.active_count() == 0);
}

}  // namespace

int main() {
    test_eligibility_gates();
    test_parallel_slot_isolation_and_reuse();
    test_invalidation_and_leak_free_replacement();
    test_randomized_multislot_fuzz();
    std::printf("ds4_mtp_graph_policy_test: PASS\n");
    return 0;
}
