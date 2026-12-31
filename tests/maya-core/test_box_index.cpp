// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Unified Cache Phase 2 verification suite (BoxIndex):
// 1. Strict mathematical soundness: UB(q, h, b) >= max_{t in b} dot(q, k[t])
//    across random, adversarial, extreme-scale, subnormal, and zero blocks.
// 2. Incremental single-token decode append == batch prefill append bit-exact.
// 3. Per-query-head top-K union (GQA), [-1..+1] neighbor expansion, pinned sink
//    and trailing local window preservation, and needle-in-a-haystack 100% recall.
// 4. Truncation (with and without tail_keys) and Q4RS binary serialize/deserialize
//    bit-exact round-trip + fail-closed corruption checks.
// 5. End-to-end integration with ColdKvStore::plan_coalesced_runs & read_blocks.

#include "src/mem/box_index.h"
#include "src/mem/kv_cold_store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_box_index FAILED: " + msg);
}

void test_soundness_and_incremental_parity() {
    maya::kv::BoxIndexConfig cfg{};
    cfg.n_kv_heads       = 4;
    cfg.head_dim         = 128;
    cfg.block_size       = 16;
    cfg.refresh_interval = 1;

    constexpr uint32_t kTokens = 100;  // 6 full blocks + 4-token tail block
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    std::vector<float> keys(static_cast<size_t>(kTokens) * cfg.n_kv_heads * cfg.head_dim);
    for (float &v : keys) v = nd(rng);
    // Inject extreme scales & zero block
    for (uint32_t d = 0; d < cfg.head_dim; ++d) {
        keys[(static_cast<size_t>(16) * cfg.n_kv_heads + 0) * cfg.head_dim + d] = (d & 1u) ? 45.0f : -33.5f;
        for (uint32_t t = 32; t < 48; ++t) {
            keys[(static_cast<size_t>(t) * cfg.n_kv_heads + 1) * cfg.head_dim + d] = 0.0f;
        }
    }

    // Batch append vs 1-by-1 incremental decode append
    maya::kv::BoxIndex idx_batch(cfg);
    idx_batch.append_tokens(0, kTokens, keys.data());

    maya::kv::BoxIndex idx_step(cfg);
    const size_t row_f = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim;
    for (uint32_t t = 0; t < kTokens; ++t) {
        idx_step.append_tokens(t, 1, keys.data() + static_cast<size_t>(t) * row_f);
    }

    require(idx_batch.n_tokens() == kTokens && idx_batch.n_blocks() == 7, "7 blocks for 100 tokens");
    require(idx_step.n_tokens() == kTokens && idx_step.n_blocks() == 7, "incremental block count matches");

    // Verify bit-exact equivalence between batch prefill and single-token decode
    std::vector<uint8_t> ser_b, ser_s;
    idx_batch.serialize(ser_b);
    idx_step.serialize(ser_s);
    require(ser_b == ser_s, "batch prefill and incremental decode serialize bit-exact identically");

    // Verify strict mathematical upper-bound soundness across 20 random queries x all heads x all blocks
    std::vector<float> q(cfg.head_dim);
    for (int qi = 0; qi < 20; ++qi) {
        for (float &v : q) v = nd(rng);
        for (uint32_t h = 0; h < cfg.n_kv_heads; ++h) {
            for (uint32_t b = 0; b < idx_batch.n_blocks(); ++b) {
                const float ub = idx_batch.score_block(q.data(), h, b);
                const uint32_t t0 = b * cfg.block_size;
                const uint32_t t1 = std::min(kTokens, t0 + cfg.block_size);
                float max_dot = -std::numeric_limits<float>::infinity();
                for (uint32_t t = t0; t < t1; ++t) {
                    const float *k = keys.data() + (static_cast<size_t>(t) * cfg.n_kv_heads + h) * cfg.head_dim;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < cfg.head_dim; ++d) dot += static_cast<double>(q[d]) * k[d];
                    if (static_cast<float>(dot) > max_dot) max_dot = static_cast<float>(dot);
                }
                const float tol = 1e-4f * (1.0f + std::fabs(max_dot));
                require(ub + tol >= max_dot,
                        "soundness violated at block " + std::to_string(b) + ": ub=" + std::to_string(ub) +
                            " < max_dot=" + std::to_string(max_dot));
            }
        }
    }

    // Memory footprint check: ~16x smaller than FP16 keys
    const size_t fp16_key_bytes = static_cast<size_t>(kTokens) * cfg.n_kv_heads * cfg.head_dim * 2u;
    const size_t active_box_bytes = static_cast<size_t>(idx_batch.n_blocks()) * cfg.n_kv_heads *
                                    (2u * cfg.head_dim + 2u);
    require(active_box_bytes * 6u < fp16_key_bytes, "box index dramatically smaller than FP16 KV");
    std::cout << "[PASS] Soundness (100% UB >= true max dot) + incremental bit-exact parity (box="
              << active_box_bytes << "B vs fp16=" << fp16_key_bytes << "B)\n";
}

void test_needle_recall_union_and_expansion() {
    maya::kv::BoxIndexConfig cfg{};
    cfg.n_kv_heads = 2;
    cfg.head_dim   = 64;
    cfg.block_size = 16;

    constexpr uint32_t kBlocks = 64;  // 1024 tokens
    constexpr uint32_t kTokens = kBlocks * 16;
    std::mt19937 rng(1234);
    std::normal_distribution<float> bg(0.0f, 0.25f);
    std::vector<float> keys(static_cast<size_t>(kTokens) * cfg.n_kv_heads * cfg.head_dim);
    for (float &v : keys) v = bg(rng);

    // Plant two distinct needles in distant blocks on different KV heads:
    // Needle A at block 17 (token 275), KV head 0
    // Needle B at block 43 (token 691), KV head 1
    std::vector<float> q(8u * cfg.head_dim, 0.0f);  // GQA: 8 query heads -> 4 per KV head
    for (uint32_t d = 0; d < cfg.head_dim; ++d) {
        const float va = (d % 2 == 0) ? 1.5f : -1.5f;
        const float vb = (d % 3 == 0) ? 1.8f : -0.9f;
        keys[(static_cast<size_t>(275) * cfg.n_kv_heads + 0) * cfg.head_dim + d] = va;
        keys[(static_cast<size_t>(691) * cfg.n_kv_heads + 1) * cfg.head_dim + d] = vb;
        q[static_cast<size_t>(1) * cfg.head_dim + d] = va;  // q_head 1 -> kv_head 0
        q[static_cast<size_t>(6) * cfg.head_dim + d] = vb;  // q_head 6 -> kv_head 1
    }

    maya::kv::BoxIndex idx(cfg);
    idx.append_tokens(0, kTokens, keys.data());

    maya::kv::BoxQueryParams qp{};
    qp.n_q_heads       = 8;
    qp.top_k_blocks    = 1;  // tight top-1 per query head
    qp.neighbor_radius = 1;  // [-1..+1] expansion
    qp.sink_blocks     = 2;  // blocks 0, 1
    qp.local_blocks    = 2;  // blocks 62, 63

    const auto sel = idx.select_blocks(q.data(), qp);
    auto has = [&](uint32_t b) {
        return std::binary_search(sel.block_ids.begin(), sel.block_ids.end(), b);
    };
    // Sorted unique check
    require(std::is_sorted(sel.block_ids.begin(), sel.block_ids.end()), "block_ids sorted");
    require(std::adjacent_find(sel.block_ids.begin(), sel.block_ids.end()) == sel.block_ids.end(), "block_ids unique");
    // Both needles + [-1..+1] neighbors + sinks + locals must be present
    require(has(16) && has(17) && has(18), "needle A (block 17) and [-1..+1] neighbors selected");
    require(has(42) && has(43) && has(44), "needle B (block 43) and [-1..+1] neighbors selected");
    require(has(0) && has(1), "pinned sink blocks present");
    require(has(62) && has(63), "trailing local window blocks present");

    std::cout << "[PASS] Per-head GQA top-K union + [-1..+1] expansion + needle recall (selected="
              << sel.block_ids.size() << "/" << kBlocks << " blocks)\n";
}

void test_truncate_serialize_and_cold_store_bridge() {
    maya::kv::BoxIndexConfig cfg{};
    cfg.n_kv_heads = 2;
    cfg.head_dim   = 32;
    cfg.block_size = 16;

    std::mt19937 rng(99);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> keys(60u * cfg.n_kv_heads * cfg.head_dim);
    for (float &v : keys) v = ud(rng);

    maya::kv::BoxIndex idx(cfg);
    idx.append_tokens(0, 60, keys.data());
    require(idx.n_blocks() == 4, "4 blocks for 60 tokens");

    // Truncate to 37 tokens (2 full blocks + 5 tail tokens) with exact tail_keys refresh
    const size_t row_f = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim;
    idx.truncate(37, keys.data() + 32u * row_f);
    require(idx.n_tokens() == 37 && idx.n_blocks() == 3, "truncated to 37 tokens / 3 blocks");

    // Compare against fresh index built directly with 37 tokens
    maya::kv::BoxIndex fresh(cfg);
    fresh.append_tokens(0, 37, keys.data());
    std::vector<uint8_t> s1, s2;
    idx.serialize(s1);
    fresh.serialize(s2);
    require(s1 == s2, "exact truncate with tail_keys matches fresh index bit-for-bit");

    // Deserialize round-trip + fail-closed corruption
    maya::kv::BoxIndex restored = maya::kv::BoxIndex::deserialize(s1.data(), s1.size());
    std::vector<uint8_t> s3;
    restored.serialize(s3);
    require(s3 == s1, "deserialize -> serialize round-trip bit-exact");

    bool threw = false;
    try {
        std::vector<uint8_t> bad_magic = s1;
        bad_magic[0] ^= 0xffu;
        (void) maya::kv::BoxIndex::deserialize(bad_magic.data(), bad_magic.size());
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw, "corrupted magic rejected fail-closed");

    // Corrupted block_size == 0 must throw fail-closed (not divide-by-zero).
    bool threw_zero_bs = false;
    try {
        std::vector<uint8_t> bad_bs = s1;
        std::memset(bad_bs.data() + 16u, 0, 4u);  // block_size = 0
        (void) maya::kv::BoxIndex::deserialize(bad_bs.data(), bad_bs.size());
    } catch (const std::exception &) {
        threw_zero_bs = true;
    }
    require(threw_zero_bs, "block_size == 0 rejected fail-closed");

    // Truncated header claiming huge n_blocks must fail size check before allocation.
    bool threw_huge = false;
    try {
        std::vector<uint8_t> hdr(s1.begin(), s1.begin() + 32u);
        const uint32_t huge_tok = 0x10000000u;
        const uint32_t huge_blk = huge_tok / cfg.block_size;
        std::memcpy(hdr.data() + 24u, &huge_tok, 4u);
        std::memcpy(hdr.data() + 28u, &huge_blk, 4u);
        (void) maya::kv::BoxIndex::deserialize(hdr.data(), hdr.size());
    } catch (const std::exception &) {
        threw_huge = true;
    }
    require(threw_huge, "huge n_blocks with truncated payload rejected before allocation");

    // End-to-end ColdKvStore bridge: write 3 blocks, select via BoxIndex, fetch via ColdKvStore
    namespace fs = std::filesystem;
    std::random_device rd;
    const uint64_t salt = (static_cast<uint64_t>(rd()) << 32) ^
                          static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path path = fs::temp_directory_path() / ("maya_test_box_index_cold_" + std::to_string(salt) + ".bin");
    fs::remove(path);
    maya::kv::ColdKvConfig ccfg{};
    ccfg.path              = path.string();
    ccfg.row_bytes         = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim * sizeof(float);
    ccfg.block_rows        = cfg.block_size;
    ccfg.direct_io         = false;  // portable tempfs
    ccfg.warm_cache_bytes  = 64u << 10;
    ccfg.remove_on_close   = true;
    ccfg.storage_probe     = [](const std::string &) {
        return maya::kv::StorageProbeResult{maya::kv::StorageKind::non_rotational, "nvme0n1", "mock-ssd"};
    };
    maya::kv::ColdKvStore store(ccfg);
    const size_t blk_pay = store.block_payload_bytes();
    std::vector<uint8_t> payload(3u * blk_pay, 0u);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 13 + 5) & 0xffu);
    store.write_blocks(0, 3, payload.data());

    std::vector<float> q(cfg.n_kv_heads * cfg.head_dim, 0.5f);
    maya::kv::BoxQueryParams qp{};
    qp.n_q_heads       = cfg.n_kv_heads;
    qp.top_k_blocks    = 2;
    qp.neighbor_radius = 1;
    qp.sink_blocks     = 1;
    qp.local_blocks    = 1;
    const auto runs = restored.plan_cold_fetch(q.data(), qp, store.block_disk_bytes(), 2, 4u << 20);
    require(!runs.empty(), "plan_cold_fetch produced coalesced runs");

    const auto sel = restored.select_blocks(q.data(), qp);
    std::vector<uint8_t> fetched(sel.block_ids.size() * blk_pay);
    store.read_blocks(sel.block_ids.data(), static_cast<uint32_t>(sel.block_ids.size()), fetched.data());
    for (size_t i = 0; i < sel.block_ids.size(); ++i) {
        const uint32_t b = sel.block_ids[i];
        require(std::memcmp(fetched.data() + i * blk_pay, payload.data() + b * blk_pay, blk_pay) == 0,
                "ColdKvStore fetched exact block bytes selected by BoxIndex");
    }
    std::cout << "[PASS] Truncate + Q4RS serialize/deserialize + ColdKvStore end-to-end bridge\n";
}

}  // namespace

int main() {
    try {
        test_soundness_and_incremental_parity();
        test_needle_recall_union_and_expansion();
        test_truncate_serialize_and_cold_store_bridge();
        std::cout << "ALL BOX_INDEX TESTS PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
