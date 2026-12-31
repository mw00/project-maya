// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// Phase C.2 verification suite (v1.2.41 DS4 / EXL3 / NemoChonk catch-up):
// 1. #1948: ChunkSignalSync cross-group host wait, immediate abort_and_wake(),
//    deadline timeout detection + abort_reason(), and reset_run().
// 2. #2008: Prompt-chunk embedding deduplication (exact reconstruction & ratio).
// 3. #2014: DSpark 2-block chaining gate, block-2 trim count, per-sequence
//    MtpGraphCache (--parallel N isolation + invalidation), and bit-exact
//    coarse pre-filter top-k sampler equivalence against full sort.

#include "include/maya/multi_gpu.h"
#include "src/draft/dspark_chain.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_phase_c2 FAILED: " + msg);
}

void test_1948_chunk_signal_sync() {
    maya::multigpu::ChunkSignalSync sync;

    // 1. Normal host-observed handoff
    {
        sync.reset_run(/*host_timeout_ms=*/2000);
        uint32_t flags[4] = {0, 0, 0, 0};
        std::thread producer([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            for (int i = 0; i < 4; ++i) {
                std::atomic_ref<uint32_t>(flags[i]).store(7u, std::memory_order_release);
            }
        });
        const bool ok = sync.register_wait(flags, 4, 1, 7u);
        producer.join();
        require(ok && !sync.is_aborted() && !sync.is_timed_out(), "normal host-observed handoff succeeded");
    }

    // 2. Timeout detection & abort_reason()
    {
        sync.reset_run(/*host_timeout_ms=*/25);
        uint32_t stuck_flag = 1u;
        const bool ok = sync.register_wait(&stuck_flag, 1, 1, 9u);
        require(!ok, "stuck flag timed out");
        require(sync.is_aborted() && sync.is_timed_out(), "timed_out and aborted flags set");
        require(std::string(sync.abort_reason()) == "chunk hand-off timed out", "timeout abort_reason exact");
    }

    // 3. Registered-wait abort_and_wake() wakes flags immediately
    {
        sync.reset_run(/*host_timeout_ms=*/0);
        uint32_t flags[2] = {0u, 0u};
        require(sync.register_wait(flags, 2, 1, 42u), "registered wait in GPU-wait mode");
        sync.abort_and_wake();
        require(sync.is_aborted() && !sync.is_timed_out(), "aborted without timeout");
        require(std::string(sync.abort_reason()) == "chunk run aborted", "abort_reason exact");
        require(flags[0] == 42u && flags[1] == 42u, "abort_and_wake released registered flags to seq 42");
        require(!sync.register_wait(flags, 2, 1, 43u), "subsequent wait rejected after abort");
    }

    std::cout << "[PASS] #1948 ChunkSignalSync (handoff, timeout, abort_and_wake, abort_reason)\n";
}

void test_2008_embed_dedup() {
    const std::vector<uint32_t> toks = {10, 20, 10, 30, 20, 10, 40, 20, 10, 30};
    const auto d = maya::draft::dedup_chunk_tokens(toks.data(), toks.size());
    require(d.unique_tokens.size() == 4, "4 unique tokens from 10 inputs");
    require(d.tok_map.size() == toks.size(), "tok_map length matches input");
    for (size_t i = 0; i < toks.size(); ++i) {
        require(d.unique_tokens[static_cast<size_t>(d.tok_map[i])] == toks[i], "exact token reconstruction");
    }
    std::cout << "[PASS] #2008 Prompt-chunk embedding dedup (10 -> 4 unique tokens, exact)\n";
}

void test_2014_dspark_chain_and_graph_cache() {
    // 1. 2-block chaining gate + block-2 trim count
    maya::draft::DSparkChainConfig cfg;
    cfg.chain_enabled = true;
    cfg.chain_cum_min = 0.55f;
    cfg.chain_last_min = 0.65f;

    const float strong[5] = {0.95f, 0.92f, 0.90f, 0.88f, 0.85f};  // cum ~ 0.588 >= 0.55, c4 = 0.85 >= 0.65
    const float weak_cum[5] = {0.70f, 0.70f, 0.70f, 0.90f, 0.90f};  // cum ~ 0.278 < 0.55
    const float weak_last[5] = {0.99f, 0.99f, 0.99f, 0.99f, 0.60f};  // c4 = 0.60 < 0.65

    require(maya::draft::should_chain_dspark_block2(cfg, strong, 5, 5, 10, 16), "strong block 1 chains block 2");
    require(!maya::draft::should_chain_dspark_block2(cfg, weak_cum, 5, 5, 10, 16), "weak cumulative rejects block 2");
    require(!maya::draft::should_chain_dspark_block2(cfg, weak_last, 5, 5, 10, 16), "weak last token rejects block 2");
    require(maya::draft::dspark_block2_trim_rows(5, 8, 16) == 3, "T2_out = min(10, 8, 16) - 5 = 3");
    require(maya::draft::dspark_block2_trim_rows(5, 10, 7) == 2, "T2_out = min(10, 10, 7) - 5 = 2");
    require(maya::draft::dspark_block2_trim_rows(5, 5, 16) == 0, "T2_out == 0 when max_drafts == T");

    // 2. Per-sequence MtpGraphCache (--parallel N isolation & invalidation)
    std::vector<int32_t> destroyed;
    {
        maya::draft::MtpGraphCache cache([&](int32_t h) { destroyed.push_back(h); });
        cache.put({0, 6, false}, 100);
        cache.put({0, 6, true}, 101);
        cache.put({1, 6, false}, 200);
        require(cache.find({0, 6, false}) == 100, "slot 0 block 1 hit");
        require(cache.find({0, 6, true}) == 101, "slot 0 block 2 hit");
        require(cache.find({1, 6, false}) == 200, "slot 1 block 1 hit");
        require(cache.find({2, 6, false}) == -1, "slot 2 miss");

        cache.invalidate_seq(0);
        require(cache.find({0, 6, false}) == -1 && cache.find({0, 6, true}) == -1, "slot 0 invalidated");
        require(cache.find({1, 6, false}) == 200, "slot 1 unaffected by slot 0 invalidation");
        require(destroyed.size() == 2, "2 graphs destroyed on slot 0 invalidation");
    }
    require(destroyed.size() == 3, "remaining graph destroyed on cache teardown");

    // 3. Bit-exact coarse pre-filter top-k equivalence against full sort (random + heavy ties)
    std::mt19937 rng(2014);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (int mode = 0; mode < 2; ++mode) {
        const int32_t V = 16384;
        std::vector<float> logits(V);
        for (int32_t i = 0; i < V; ++i) {
            logits[static_cast<size_t>(i)] = (mode == 0) ? nd(rng) : ((i % 7 == 0) ? 5.0f : -1.0f);
        }
        for (int32_t k : {1, 8, 32, 64}) {
            const auto fast = maya::draft::topk_coarse_prefilter(logits.data(), V, k);
            std::vector<std::pair<int32_t, float>> ref(V);
            for (int32_t i = 0; i < V; ++i) ref[static_cast<size_t>(i)] = {i, logits[static_cast<size_t>(i)]};
            std::partial_sort(ref.begin(), ref.begin() + k, ref.end(),
                              [](const auto &a, const auto &b) {
                                  if (a.second != b.second) return a.second > b.second;
                                  return a.first < b.first;
                              });
            ref.resize(static_cast<size_t>(k));
            require(fast == ref, "topk_coarse_prefilter bit-exact match vs full sort");
        }
    }

    std::cout << "[PASS] #2014 DSpark 2-block chain, per-seq MtpGraphCache, and coarse pre-filter top-k\n";
}

}  // namespace

int main() {
    try {
        test_1948_chunk_signal_sync();
        test_2008_embed_dedup();
        test_2014_dspark_chain_and_graph_cache();
        std::cout << "ALL PHASE C.2 TESTS PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
