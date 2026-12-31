// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Unit tests for Unified Cache Phase 1:
//   1. 4 KiB sector-aligned Direct-I/O L4 ColdKvStore round-trip (F32/F16/FP8)
//   2. Gap-coalesced sparse multi-range fetch accounting & bit-exact scatter
//   3. Bounded Warm Pinned-RAM LRU block cache hits, evictions, write-through coherence & zero leaks
//   4. Rotational HDD strict refusal (injected probe + Linux sysfs partition/DM/LVM tree)
//   5. Symmetric int8 + FP16-scale quantized indexer key codec, scoring, top-K recall parity & QuantIndexStore Q4RS round-trip
#include "src/exec/gpu_kv_store.h"
#include "src/exec/state_codec.h"
#include "src/mem/kv_cold_store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_cache_phase1 FAIL: " + msg);
}

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

std::string pick_scratch_dir(bool prefer_nvme) {
    if (const char *env = std::getenv("MAYA_TEST_ODIRECT_DIR")) {
        if (*env && std::filesystem::is_directory(env)) return env;
    }
    if (prefer_nvme && std::filesystem::is_directory("/var/tmp")) {
        return "/var/tmp";
    }
    return std::filesystem::temp_directory_path().string();
}

class MockDevOps final : public q4_dev_ops {
public:
    int n_devices() const override { return 1; }
    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index     = dev;
        di.backend   = "mock";
        di.name      = "MockGPU";
        di.arch      = "mock";
        di.mem_total = 24ull << 30;
        di.mem_free  = 22ull << 30;
        di.max_alloc = 4ull << 30;
        di.graphs    = false;
        return di;
    }
    void *alloc(int, size_t bytes, q4_mem kind) override {
        void *p = std::calloc(1, bytes == 0 ? 1 : bytes);
        if (!p) throw std::bad_alloc();
        allocs_[p] = kind;
        ++live_allocs;
        if (kind == q4_mem::host_mapped) ++pinned_allocs;
        return p;
    }
    void release(int, void *p, q4_mem kind) override {
        if (!p) return;
        auto it = allocs_.find(p);
        require(it != allocs_.end(), "MockDevOps: double-free or unknown pointer");
        require(it->second == kind, "MockDevOps: q4_mem kind mismatch on release");
        allocs_.erase(it);
        std::free(p);
        --live_allocs;
    }
    void copy(const q4_launch &, void *dst, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }
    int  event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 0; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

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

    int64_t live_allocs   = 0;
    int64_t pinned_allocs = 0;

private:
    std::unordered_map<void *, q4_mem> allocs_;
};

void test_cold_kv_roundtrip_all_formats() {
    using namespace maya::kv;
    const std::string dir = pick_scratch_dir(/*prefer_nvme=*/true);
    const maya_kv_format fmts[3] = {MAYA_KV_F32, MAYA_KV_F16, MAYA_KV_FP8};
    const uint32_t row_elems = 512u;
    const uint32_t blk_rows  = 4u;
    const uint32_t n_blks    = 24u;
    const uint32_t n_rows    = n_blks * blk_rows;

    MockDevOps ops;
    q4_launch launch{};
    bool saw_direct_io = false;

    for (size_t fi = 0; fi < 3u; ++fi) {
        const maya_kv_format fmt = fmts[fi];
        const std::string path = dir + "/maya_p1_cold_rt_" + std::to_string(fi) + "_" +
                                 std::to_string(reinterpret_cast<uintptr_t>(&fmt)) + ".kv";
        const std::string oneshot_path = dir + "/maya_p1_oneshot_" + std::to_string(fi) + ".kv";
        std::remove(path.c_str());
        std::remove(oneshot_path.c_str());

        GpuStore gs;
        gs.configure(fmt, row_elems, /*min_cap=*/128u);
        gs.ensure_capacity(ops, 0, launch, n_rows, 0u);

        GpuStore::ColdSpillConfig ccfg{};
        ccfg.path            = path;
        ccfg.block_rows      = blk_rows;
        ccfg.warm_cache_bytes = 0u;  // zero host RAM
        ccfg.direct_io       = true;
        ccfg.remove_on_close = true;
        gs.configure_cold_spill(ccfg, &ops, 0);

        require(gs.has_cold_spill(), "cold spill must be attached");
        require(gs.cold_store()->block_disk_bytes() % kColdSectorBytes == 0u,
                "block_disk_bytes must be 4096-byte aligned");
        require(gs.cold_stats().warm_bytes_cap == 0u && gs.cold_stats().warm_bytes_used == 0u,
                "warm_cache_bytes=0 must allocate 0 MiB warm RAM");

        Rng rng(1000u + fi * 17u);
        const size_t rb = gs.row_bytes();
        std::vector<uint8_t> expected(n_rows * rb);
        std::vector<float> tmp(row_elems);
        for (uint32_t r = 0; r < n_rows; ++r) {
            for (uint32_t c = 0; c < row_elems; ++c) tmp[c] = rng.normal() * 0.75f;
            require(GpuStore::encode_row_host(fmt, row_elems, tmp.data(), expected.data() + r * rb) == 0,
                    "encode_row_host failed");
        }
        ops.copy(launch, gs.raw_ptr(), expected.data(), expected.size());

        // Spill all 24 blocks to L4 cold archive.
        gs.spill_blocks_to_cold(ops, launch, /*src_row_begin=*/0u, /*cold_block_begin=*/0u, n_blks);
        if (gs.cold_store()->is_direct_io()) saw_direct_io = true;

        const uintmax_t fsz = std::filesystem::file_size(path);
        require(fsz == static_cast<uintmax_t>(n_blks) * gs.cold_store()->block_disk_bytes(),
                "on-disk file size must match exact 4 KiB sector-aligned block count");
        require(fsz % kColdSectorBytes == 0u, "file size must be 4 KiB aligned");

        // Zero GPU buffer, then fetch all blocks in reverse order and compare bit-exact.
        ops.fill(launch, gs.raw_ptr(), 0, gs.allocated_bytes());
        std::vector<uint32_t> rev_ids(n_blks);
        for (uint32_t b = 0; b < n_blks; ++b) rev_ids[b] = n_blks - 1u - b;
        gs.fetch_blocks_from_cold(ops, launch, rev_ids.data(), n_blks, /*dst_row_begin=*/0u);

        const size_t pb = gs.cold_store()->block_payload_bytes();
        const uint8_t *got = gs.u8_ptr();
        for (uint32_t b = 0; b < n_blks; ++b) {
            const uint32_t orig_b = rev_ids[b];
            require(std::memcmp(got + b * pb, expected.data() + orig_b * pb, pb) == 0,
                    std::string("bit-exact L4 cold round-trip mismatch for ") + GpuStore::format_name(fmt));
        }

        // Test truncate_cold_blocks.
        gs.truncate_cold_blocks(8u);
        require(gs.cold_store()->block_count() == 8u, "truncate_cold_blocks count");
        require(std::filesystem::file_size(path) == 8u * gs.cold_store()->block_disk_bytes(),
                "truncate_cold_blocks file size");
        bool threw = false;
        try {
            const uint32_t oob = 8u;
            gs.fetch_blocks_from_cold(ops, launch, &oob, 1u, 0u);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, "reading truncated block must throw");

        // Also test one-shot spill_rows_to_file / restore_rows_from_file sector-aligned direct I/O.
        ops.copy(launch, gs.raw_ptr(), expected.data(), expected.size());
        gs.spill_rows_to_file(ops, launch, oneshot_path, 3u, 19u);  // intentionally unaligned row count
        ops.fill(launch, gs.raw_ptr(), 0, gs.allocated_bytes());
        gs.restore_rows_from_file(ops, launch, oneshot_path, 3u, 19u);
        require(std::memcmp(gs.u8_ptr() + 3u * rb, expected.data() + 3u * rb, 19u * rb) == 0,
                "one-shot direct-I/O spill_rows_to_file/restore_rows_from_file bit-exact");
        std::remove(oneshot_path.c_str());

        gs.release(ops, 0);
        require(!std::filesystem::exists(path), "remove_on_close must delete cold spill file");
    }

    require(ops.live_allocs == 0, "cold roundtrip leaked allocations");
    std::cout << "  PASS  cold_kv_roundtrip  F32/F16/FP8 4KiB sector-aligned bit-exact (direct_io="
              << (saw_direct_io ? "true" : "fallback") << ", dir=" << dir << ")\n";
}

void test_gap_coalesced_sparse_fetch() {
    using namespace maya::kv;

    // 1. Pure planner verification.
    {
        const std::vector<uint32_t> ids = {2u, 3u, 5u, 7u, 15u, 16u, 18u, 40u};
        const auto runs = plan_coalesced_runs(ids, /*block_disk_bytes=*/8192u, /*max_gap=*/2u, /*max_span=*/4u << 20);
        require(runs.size() == 3u, "expected 3 coalesced runs, got " + std::to_string(runs.size()));
        require(runs[0].first_block == 2u && runs[0].last_block == 7u && runs[0].gap_blocks == 2u, "run 0 [2..7]");
        require(runs[1].first_block == 15u && runs[1].last_block == 18u && runs[1].gap_blocks == 1u, "run 1 [15..18]");
        require(runs[2].first_block == 40u && runs[2].last_block == 40u && runs[2].gap_blocks == 0u, "run 2 [40..40]");
    }

    // 2. Live ColdKvStore unsorted + duplicate sparse top-K fetch.
    const std::string dir  = pick_scratch_dir(/*prefer_nvme=*/true);
    const std::string path = dir + "/maya_p1_coalesce_test.kv";
    std::remove(path.c_str());

    ColdKvConfig cfg{};
    cfg.path                    = path;
    cfg.row_bytes               = 1024u;
    cfg.block_rows              = 4u;  // 4096 B payload == 4096 B disk sector
    cfg.warm_cache_bytes        = 0u;
    cfg.direct_io               = true;
    cfg.max_coalesce_gap_blocks = 2u;
    cfg.remove_on_close         = true;

    ColdKvStore cold(cfg);
    const uint32_t total_blks = 48u;
    const size_t pb = cold.block_payload_bytes();
    std::vector<uint8_t> data(total_blks * pb);
    for (uint32_t b = 0; b < total_blks; ++b) {
        for (size_t j = 0; j < pb; ++j) {
            data[b * pb + j] = static_cast<uint8_t>((b * 41u + j * 7u + 3u) & 0xffu);
        }
    }
    cold.write_blocks(0u, total_blks, data.data());

    // Unsorted + duplicate request spanning the exact 3 coalesced runs above.
    const uint32_t req[] = {18u, 5u, 2u, 16u, 7u, 5u, 40u, 15u, 3u, 18u};
    const uint32_t nreq  = static_cast<uint32_t>(sizeof(req) / sizeof(req[0]));
    std::vector<uint8_t> out(nreq * pb, 0xee);
    cold.read_blocks(req, nreq, out.data());

    for (uint32_t i = 0; i < nreq; ++i) {
        require(std::memcmp(out.data() + i * pb, data.data() + req[i] * pb, pb) == 0,
                "coalesced sparse scatter mismatch at output slot " + std::to_string(i));
    }
    const ColdKvStats st = cold.stats();
    require(st.disk_read_ops == 3u, "expected 3 coalesced disk_read_ops, got " + std::to_string(st.disk_read_ops));
    require(st.coalesced_runs == 3u, "expected 3 coalesced_runs");
    require(st.coalesced_gap_blocks == 3u, "expected 3 bridged gap blocks (4, 6, 17)");
    require(st.blocks_read == nreq, "blocks_read should count all 10 requested blocks");
    std::cout << "  PASS  gap_coalesced_fetch  10 sparse/dup blocks -> 3 aligned disk reads (gap_bridged=3)\n";
}

void test_warm_pinned_lru_cache() {
    using namespace maya::kv;
    const std::string dir  = pick_scratch_dir(/*prefer_nvme=*/true);
    const std::string path = dir + "/maya_p1_warm_lru_test.kv";
    std::remove(path.c_str());

    MockDevOps ops;
    q4_launch launch{};
    {
        GpuStore gs;
        gs.configure(MAYA_KV_F16, 256u, /*min_cap=*/64u);  // 512 B/row
        gs.ensure_capacity(ops, 0, launch, 64u, 0u);

        const uint32_t blk_rows = 4u;  // 2048 B payload/block
        const size_t   pb       = blk_rows * gs.row_bytes();
        GpuStore::ColdSpillConfig ccfg{};
        ccfg.path                    = path;
        ccfg.block_rows              = blk_rows;
        ccfg.warm_cache_bytes        = 4u * pb;  // exactly 4 warm blocks
        ccfg.direct_io               = true;
        ccfg.max_coalesce_gap_blocks = 0u;
        ccfg.remove_on_close         = true;
        gs.configure_cold_spill(ccfg, &ops, 0);

        require(ops.pinned_allocs == 1, "Warm LRU slab must allocate 1 pinned host_mapped buffer");
        require(gs.cold_stats().warm_bytes_cap == 4u * pb, "warm_bytes_cap == 4 blocks");

        // Write 12 distinct blocks.
        std::vector<uint8_t> ref(12u * pb);
        for (size_t b = 0; b < 12u; ++b) {
            std::memset(ref.data() + b * pb, static_cast<int>(0x10u + b), pb);
        }
        ops.copy(launch, gs.raw_ptr(), ref.data(), ref.size());
        gs.spill_blocks_to_cold(ops, launch, 0u, 0u, 12u);

        // Fetch {0, 1, 2, 3} -> 4 misses, 0 hits, 0 evictions, 1 contiguous read.
        const uint32_t b0123[4] = {0u, 1u, 2u, 3u};
        gs.fetch_blocks_from_cold(ops, launch, b0123, 4u, 0u);
        auto st = gs.cold_stats();
        require(st.warm_misses == 4u && st.warm_hits == 0u && st.warm_evictions == 0u, "initial 4 misses");
        require(st.warm_bytes_used == 4u * pb, "warm cache full (4 blocks)");
        const uint64_t reads_after_fill = st.disk_read_ops;

        // Touch {1, 3} -> 2 warm hits, 0 new disk reads, promotes 1 & 3 ahead of 0 & 2.
        const uint32_t b13[2] = {1u, 3u};
        gs.fetch_blocks_from_cold(ops, launch, b13, 2u, 0u);
        st = gs.cold_stats();
        require(st.warm_hits == 2u && st.warm_misses == 4u && st.disk_read_ops == reads_after_fill,
                "warm cache hits must perform zero disk reads");

        // Fetch {4, 5} -> 2 misses, evicts LRU blocks 0 and 2 (keeping 1 and 3!).
        const uint32_t b45[2] = {4u, 5u};
        gs.fetch_blocks_from_cold(ops, launch, b45, 2u, 0u);
        st = gs.cold_stats();
        require(st.warm_evictions == 2u && st.warm_bytes_used == 4u * pb, "expected 2 LRU evictions");
        const uint64_t reads_after_evict = st.disk_read_ops;

        // Re-fetch {1, 3} -> still warm hits (zero disk I/O)!
        gs.fetch_blocks_from_cold(ops, launch, b13, 2u, 0u);
        st = gs.cold_stats();
        require(st.warm_hits == 4u && st.disk_read_ops == reads_after_evict, "MRU blocks 1,3 must remain cached");

        // Re-fetch {0} -> miss (proves LRU block 0 was evicted) + 1 more eviction.
        const uint32_t b0 = 0u;
        gs.fetch_blocks_from_cold(ops, launch, &b0, 1u, 0u);
        st = gs.cold_stats();
        require(st.warm_evictions == 3u && st.disk_read_ops == reads_after_evict + 1u,
                "evicted LRU block 0 must miss and trigger disk read");

        // Coherence: overwrite cached block 1 and verify warm hit sees new bytes.
        std::vector<uint8_t> new_b1(pb, 0x99u);
        ops.copy(launch, gs.raw_ptr(), new_b1.data(), pb);
        gs.spill_blocks_to_cold(ops, launch, 0u, 1u, 1u);
        ops.fill(launch, gs.raw_ptr(), 0, pb);
        const uint32_t b1 = 1u;
        const uint64_t reads_before_coh = gs.cold_stats().disk_read_ops;
        gs.fetch_blocks_from_cold(ops, launch, &b1, 1u, 0u);
        require(gs.cold_stats().disk_read_ops == reads_before_coh, "updated block 1 still warm hit");
        require(std::memcmp(gs.u8_ptr(), new_b1.data(), pb) == 0, "warm cache must stay coherent on overwrite");

        gs.release(ops, 0);
    }
    require(ops.live_allocs == 0, "Warm LRU pinned slab leaked allocations");
    std::cout << "  PASS  warm_pinned_lru  hits=5 evictions=3 zero-disk-hit + write-coherence + leaks=0\n";
}

void test_rotational_hdd_refusal() {
    using namespace maya::kv;
    const std::string fake_path = pick_scratch_dir(false) + "/maya_p1_hdd_refuse.kv";
    auto hdd_probe = [](const std::string &) -> StorageProbeResult {
        return StorageProbeResult{StorageKind::rotational, "sda", "/sys/block/sda/queue/rotational == 1"};
    };

    // 1. ColdKvStore constructor refuses rotational HDD.
    {
        ColdKvConfig cfg{};
        cfg.path          = fake_path;
        cfg.row_bytes     = 512u;
        cfg.block_rows    = 4u;
        cfg.storage_probe = hdd_probe;
        bool refused      = false;
        std::string msg;
        try {
            ColdKvStore store(cfg);
        } catch (const std::runtime_error &e) {
            refused = true;
            msg     = e.what();
        }
        require(refused, "ColdKvStore must refuse rotational HDD");
        require(msg.find("rotational") != std::string::npos && msg.find("sda") != std::string::npos,
                "HDD refusal message must clearly name rotational device, got: " + msg);
        require(!std::filesystem::exists(fake_path), "refused HDD open must not create spill file");
    }

    // 2. GpuStore::configure_cold_spill & spill_rows_to_file / restore_rows_from_file refuse rotational HDD.
    {
        MockDevOps ops;
        q4_launch launch{};
        GpuStore gs;
        gs.configure(MAYA_KV_F32, 32u, 16u);
        gs.ensure_capacity(ops, 0, launch, 16u, 0u);

        GpuStore::ColdSpillConfig ccfg{};
        ccfg.path          = fake_path;
        ccfg.block_rows    = 4u;
        ccfg.storage_probe = hdd_probe;
        bool refused_cfg = false, refused_spill = false, refused_restore = false;
        try { gs.configure_cold_spill(ccfg); } catch (const std::runtime_error &) { refused_cfg = true; }
        try { gs.spill_rows_to_file(ops, launch, fake_path, 0u, 4u, hdd_probe); } catch (const std::runtime_error &) { refused_spill = true; }
        try { gs.restore_rows_from_file(ops, launch, fake_path, 0u, 4u, hdd_probe); } catch (const std::runtime_error &) { refused_restore = true; }
        require(refused_cfg && refused_spill && refused_restore,
                "GpuStore must refuse rotational HDD in configure_cold_spill, spill_rows_to_file, and restore_rows_from_file");
        gs.release(ops, 0);
        require(ops.live_allocs == 0, "HDD refusal path leaked allocs");
    }

    // 3. Synthetic Linux sysfs hierarchy resolution (NVMe SSD, HDD, partition, DM/LVM over HDD, DM/LVM over NVMe).
    {
        const std::filesystem::path root = std::filesystem::path(pick_scratch_dir(false)) / "maya_p1_fake_sysfs";
        std::error_code ec;
        std::filesystem::remove_all(root, ec);

        auto write_text = [](const std::filesystem::path &p, const std::string &txt) {
            std::filesystem::create_directories(p.parent_path());
            std::ofstream f(p);
            f << txt;
        };

        // NVMe SSD: rotational == 0
        write_text(root / "block" / "nvme0n1" / "queue" / "rotational", "0\n");
        std::filesystem::create_directories(root / "class" / "block");
        std::filesystem::create_directory_symlink(root / "block" / "nvme0n1", root / "class" / "block" / "nvme0n1", ec);
        if (ec) {
            std::filesystem::remove_all(root, ec);
            std::cout << "  PASS  rotational_hdd_guard  ColdKvStore/GpuStore refusal (sysfs symlink subtest skipped: "
                      << ec.message() << ")\n";
            return;
        }

        // Spinning HDD + partition sda1: rotational == 1
        write_text(root / "block" / "sda" / "queue" / "rotational", "1\n");
        std::filesystem::create_directories(root / "block" / "sda" / "sda1");
        std::filesystem::create_directory_symlink(root / "block" / "sda", root / "class" / "block" / "sda");
        std::filesystem::create_directory_symlink(root / "block" / "sda" / "sda1", root / "class" / "block" / "sda1");

        // DM/LVM dm-0 backed by spinning HDD slave sda1 (even if dm-0's own queue/rotational says 0!)
        write_text(root / "block" / "dm-0" / "queue" / "rotational", "0\n");
        std::filesystem::create_directories(root / "block" / "dm-0" / "slaves");
        std::filesystem::create_directory_symlink(root / "block" / "sda" / "sda1", root / "block" / "dm-0" / "slaves" / "sda1");
        std::filesystem::create_directory_symlink(root / "block" / "dm-0", root / "class" / "block" / "dm-0");

        // DM/LVM dm-1 backed solely by NVMe SSD
        write_text(root / "block" / "dm-1" / "queue" / "rotational", "0\n");
        std::filesystem::create_directories(root / "block" / "dm-1" / "slaves");
        std::filesystem::create_directory_symlink(root / "block" / "nvme0n1", root / "block" / "dm-1" / "slaves" / "nvme0n1");
        std::filesystem::create_directory_symlink(root / "block" / "dm-1", root / "class" / "block" / "dm-1");

        const auto r_nvme = probe_sysfs_block_tree(root.string(), "nvme0n1");
        const auto r_hdd  = probe_sysfs_block_tree(root.string(), "sda");
        const auto r_part = probe_sysfs_block_tree(root.string(), "sda1");
        const auto r_dmh  = probe_sysfs_block_tree(root.string(), "dm-0");
        const auto r_dmn  = probe_sysfs_block_tree(root.string(), "dm-1");

        require(r_nvme.kind == StorageKind::non_rotational, "nvme0n1 must be non_rotational");
        require(r_hdd.kind == StorageKind::rotational, "sda must be rotational");
        require(r_part.kind == StorageKind::rotational, "sda1 partition must resolve to rotational parent sda");
        require(r_dmh.kind == StorageKind::rotational, "dm-0 over sda1 slave must resolve to rotational");
        require(r_dmn.kind == StorageKind::non_rotational, "dm-1 over nvme0n1 slave must resolve to non_rotational");

        std::filesystem::remove_all(root, ec);
    }
    std::cout << "  PASS  rotational_hdd_guard  ColdKvStore/GpuStore refusal + sysfs NVMe/HDD/partition/DM-LVM\n";
}

void test_quant_index_store_and_topk_parity() {
    using namespace maya::kv;

    // 1. Memory reduction check: ID=128 -> 132 B vs 512 B FP32 (3.88x reduction).
    const uint32_t ID     = 128u;
    const uint32_t IH     = 32u;
    const uint32_t n_keys = 512u;
    const uint32_t top_k  = 32u;
    require(idx_i8_row_bytes(ID) == 132u, "idx_i8_row_bytes(128) must be 132 bytes");
    const size_t stride = idx_i8_row_bytes(ID);

    Rng rng(20261226ull);
    std::vector<float> k_f32(static_cast<size_t>(n_keys) * ID);
    std::vector<uint8_t> k_i8(static_cast<size_t>(n_keys) * stride);

    for (uint32_t r = 0; r < n_keys; ++r) {
        float *row = k_f32.data() + static_cast<size_t>(r) * ID;
        if (r == 0u) {
            // All-zero edge case.
            std::fill(row, row + ID, 0.0f);
        } else {
            const float mag = (r % 17u == 0u) ? 5.0f : 0.6f;
            for (uint32_t d = 0; d < ID; ++d) row[d] = rng.normal() * mag;
        }
        uint8_t *dst = k_i8.data() + static_cast<size_t>(r) * stride;
        require(idx_i8_encode_row_host(ID, row, dst) == 0, "idx_i8_encode_row_host failed");

        std::vector<float> dec(ID);
        require(idx_i8_decode_row_host(ID, dst, dec.data()) == 0, "idx_i8_decode_row_host failed");
        if (r == 0u) {
            for (float v : dec) require(v == 0.0f, "zero row must decode to exact 0");
        } else {
            const std::vector<float> ref_row(row, row + ID);
            require(cosine_sim(ref_row, dec) >= 0.9995, "int8 indexer row cosine < 0.9995");
        }

        // Idempotence: encode(decode(encode(x))) == encode(x) bit-exact!
        std::vector<uint8_t> re_enc(stride);
        require(idx_i8_encode_row_host(ID, dec.data(), re_enc.data()) == 0, "re-encode failed");
        require(std::memcmp(dst, re_enc.data(), stride) == 0,
                "int8 encode(decode(encode(x))) must be bit-exact for Q4RS round-trip");
    }

    // 2. Multi-head ReLU indexer scoring & top-K recall parity vs FP32 exact reference.
    std::vector<float> iq(static_cast<size_t>(IH) * ID);
    std::vector<float> iw(IH);
    for (float &v : iq) v = rng.normal() * 0.5f;
    for (float &v : iw) v = 0.2f + rng.uniform();
    const float scale = 1.0f / std::sqrt(static_cast<float>(ID * IH));

    std::vector<float> sc_f32(n_keys, 0.0f), sc_i8(n_keys, 0.0f);
    for (uint32_t k = 0; k < n_keys; ++k) {
        const float *kp = k_f32.data() + static_cast<size_t>(k) * ID;
        float tot = 0.0f;
        for (uint32_t h = 0; h < IH; ++h) {
            const float *qh = iq.data() + static_cast<size_t>(h) * ID;
            float dot = 0.0f;
            for (uint32_t d = 0; d < ID; ++d) dot += qh[d] * kp[d];
            if (dot > 0.0f) tot += dot * (iw[h] * scale);
        }
        sc_f32[k] = tot;
    }
    idx_i8_score_relu_host(n_keys, IH, ID, iq.data(), iw.data(), scale, k_i8.data(), sc_i8.data());

    const double sc_cos = cosine_sim(sc_f32, sc_i8);
    require(sc_cos >= 0.9995, "indexer score cosine < 0.9995, got " + std::to_string(sc_cos));

    auto topk_set = [&](const std::vector<float> &sc) {
        std::vector<uint32_t> ord(n_keys);
        std::iota(ord.begin(), ord.end(), 0u);
        std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return sc[a] > sc[b]; });
        return std::unordered_set<uint32_t>(ord.begin(), ord.begin() + top_k);
    };
    const auto tk_ref = topk_set(sc_f32);
    const auto tk_i8  = topk_set(sc_i8);
    uint32_t hits = 0;
    for (uint32_t id : tk_i8) {
        if (tk_ref.count(id)) ++hits;
    }
    const double recall = static_cast<double>(hits) / static_cast<double>(top_k);
    require(recall >= 0.96, "top-K recall parity < 0.96, got " + std::to_string(recall));

    // 3. QuantIndexStore growth, resident cap, and canonical FP32 Q4RS round-trip (bit-exact!).
    MockDevOps ops;
    q4_launch launch{};
    {
        QuantIndexStore qs;
        qs.configure(ID, /*quantized=*/true, /*min_cap=*/64u);
        require(qs.is_quantized() && qs.row_bytes() == 132u, "QuantIndexStore row_bytes == 132");
        require(qs.ds4_kv_fmt_code() == kDs4KvFmtIdxI8 && qs.glm53_idx_fmt_code() == kGlm53IdxFmtI8,
                "QuantIndexStore format codes");
        qs.ensure_capacity(ops, 0, launch, n_keys, 0u);
        qs.upload_rows_from_f32(ops, launch, k_f32.data(), n_keys);

        // Snapshot raw int8 bytes before Q4RS save/load.
        std::vector<uint8_t> raw_before(static_cast<size_t>(n_keys) * stride);
        ops.copy(launch, raw_before.data(), qs.raw_ptr(), raw_before.size());
        require(raw_before == k_i8, "upload_rows_from_f32 must match idx_i8_encode_row_host");

        // Canonical Q4RS StateWriter -> StateReader round-trip.
        std::vector<float> f32_wire;
        qs.download_rows_as_f32(ops, launch, n_keys, f32_wire);
        std::vector<uint8_t> blob;
        {
            maya::exec::StateWriter w(blob);
            w.bytes(f32_wire.data(), f32_wire.size() * sizeof(float));
        }
        qs.clear(ops, launch);
        {
            maya::exec::StateReader r(blob.data(), blob.size());
            size_t len = 0;
            const uint8_t *p = r.slice(len);
            require(len == static_cast<size_t>(n_keys) * ID * sizeof(float), "Q4RS canonical slice size");
            std::vector<float> restored(static_cast<size_t>(n_keys) * ID);
            std::memcpy(restored.data(), p, len);
            qs.upload_rows_from_f32(ops, launch, restored.data(), n_keys);
            r.require_eof();
        }
        std::vector<uint8_t> raw_after(static_cast<size_t>(n_keys) * stride);
        ops.copy(launch, raw_after.data(), qs.raw_ptr(), raw_after.size());
        require(raw_after == raw_before, "Q4RS canonical FP32 save/load round-trip must be bit-exact for QuantIndexStore");

        qs.release(ops, 0);
    }
    require(ops.live_allocs == 0, "QuantIndexStore leaked allocations");

    std::cout << "  PASS  quant_index_store  132B vs 512B (3.88x) score_cos=" << sc_cos
              << " top32_recall=" << recall << " Q4RS_roundtrip=bit-exact\n";
}

void test_write_back_and_async_writer() {
    using namespace maya::kv;
    const std::string dir = pick_scratch_dir(/*prefer_nvme=*/true);
    const size_t row_bytes = 1024u;
    const uint32_t blk_rows = 4u;
    const size_t pb = row_bytes * blk_rows;  // 4096 B

    auto fill_block = [&](std::vector<uint8_t> &buf, uint32_t block_idx, uint32_t generation) {
        buf.resize(pb);
        for (size_t j = 0; j < pb; ++j) {
            buf[j] = static_cast<uint8_t>((block_idx * 53u + generation * 19u + j * 7u + 11u) & 0xffu);
        }
    };

    // 1. Synchronous write-back: DRAM-first absorb, overwrite coalescing, dirty eviction on write & read miss.
    {
        const std::string path = dir + "/maya_p1_writeback_sync.kv";
        std::remove(path.c_str());

        ColdKvConfig cfg{};
        cfg.path             = path;
        cfg.row_bytes        = row_bytes;
        cfg.block_rows       = blk_rows;
        cfg.warm_cache_bytes = 8u * pb;
        cfg.direct_io        = true;
        cfg.write_back       = true;
        cfg.async_writer     = false;
        cfg.remove_on_close  = true;

        ColdKvStore cold(cfg);
        std::vector<std::vector<uint8_t>> truth(16u);
        std::vector<uint8_t> batch(8u * pb);

        // Write blocks 0..7 three times (generations 1..3): 0 disk writes while working set fits in Warm RAM!
        for (uint32_t gen = 1u; gen <= 3u; ++gen) {
            for (uint32_t b = 0; b < 8u; ++b) {
                fill_block(truth[b], b, gen);
                std::memcpy(batch.data() + b * pb, truth[b].data(), pb);
            }
            cold.write_blocks(0u, 8u, batch.data());
        }
        ColdKvStats st = cold.stats();
        require(st.disk_write_ops == 0u && st.disk_write_bytes == 0u,
                "write-back must absorb in-capacity writes and overwrites with 0 disk writes");
        require(st.write_back_absorbs == 24u, "expected 24 write-back absorbs");

        // Overflow Warm cache with blocks 8..15 -> dirty blocks 0..7 evict and coalesce to disk.
        for (uint32_t b = 8u; b < 16u; ++b) {
            fill_block(truth[b], b, 1u);
            std::memcpy(batch.data() + (b - 8u) * pb, truth[b].data(), pb);
        }
        cold.write_blocks(8u, 8u, batch.data());
        st = cold.stats();
        require(st.write_back_flushes == 8u && st.disk_write_ops == 1u,
                "evicting 8 contiguous dirty blocks must coalesce into 1 disk write");

        // Reading 0..3 misses Warm, fetches from disk, and evicts dirty blocks 8..11 to disk.
        const uint32_t req03[4] = {0u, 1u, 2u, 3u};
        std::vector<uint8_t> out(16u * pb, 0);
        cold.read_blocks(req03, 4u, out.data());
        for (uint32_t b = 0; b < 4u; ++b) {
            require(std::memcmp(out.data() + b * pb, truth[b].data(), pb) == 0,
                    "read-back of evicted dirty block must match latest generation");
        }
        st = cold.stats();
        require(st.write_back_flushes == 12u, "read miss inserting into Warm must flush evicted dirty blocks");

        // clear_warm_cache() must flush remaining dirty blocks 12..15 before dropping Warm entries.
        cold.clear_warm_cache();
        st = cold.stats();
        require(st.write_back_flushes == 16u && st.warm_bytes_used == 0u,
                "clear_warm_cache must flush all remaining dirty blocks");

        // Verify all 16 blocks from cold disk bit-exact.
        std::vector<uint32_t> all_ids(16u);
        std::iota(all_ids.begin(), all_ids.end(), 0u);
        cold.read_blocks(all_ids.data(), 16u, out.data());
        for (uint32_t b = 0; b < 16u; ++b) {
            require(std::memcmp(out.data() + b * pb, truth[b].data(), pb) == 0,
                    "post-clear cold disk read mismatch at block " + std::to_string(b));
        }
    }

    // 2. Async background writer + write-back: read-after-write coherency, overwrite, truncate barrier, flush persistence.
    const std::string persist_path = dir + "/maya_p1_writeback_async.kv";
    std::remove(persist_path.c_str());
    const uint32_t total_blks = 32u;
    std::vector<std::vector<uint8_t>> truth(total_blks);
    uint64_t async_queued = 0u, async_done = 0u, inflight_hits = 0u;
    {
        ColdKvConfig cfg{};
        cfg.path                  = persist_path;
        cfg.row_bytes             = row_bytes;
        cfg.block_rows            = blk_rows;
        cfg.warm_cache_bytes      = 4u * pb;
        cfg.direct_io             = true;
        cfg.write_back            = true;
        cfg.async_writer          = true;
        cfg.async_queue_max_bytes = 64u * pb;
        cfg.remove_on_close       = false;

        ColdKvStore cold(cfg);
        std::vector<uint8_t> chunk(4u * pb);
        for (uint32_t b0 = 0; b0 < total_blks; b0 += 4u) {
            for (uint32_t k = 0; k < 4u; ++k) {
                fill_block(truth[b0 + k], b0 + k, 1u);
                std::memcpy(chunk.data() + k * pb, truth[b0 + k].data(), pb);
            }
            cold.write_blocks(b0, 4u, chunk.data());
        }

        // Immediately read all 32 blocks in shuffled order while background writer is draining.
        std::vector<uint32_t> order(total_blks);
        for (uint32_t i = 0; i < total_blks; ++i) order[i] = (i * 13u + 5u) % total_blks;
        std::vector<uint8_t> got(total_blks * pb, 0);
        cold.read_blocks(order.data(), total_blks, got.data());
        for (uint32_t i = 0; i < total_blks; ++i) {
            require(std::memcmp(got.data() + i * pb, truth[order[i]].data(), pb) == 0,
                    "async read-after-write coherency mismatch at block " + std::to_string(order[i]));
        }

        // Flush before truncation and verify every queued async write completed.
        cold.flush();
        ColdKvStats st = cold.stats();
        require(st.async_writes_queued > 0u && st.async_writes_completed == st.async_writes_queued,
                "flush() must drain every queued async write");

        // Overwrite blocks 10..13 with gen=2, write blocks 24..27 dirty, then truncate to 24 blocks.
        for (uint32_t k = 0; k < 4u; ++k) {
            fill_block(truth[10u + k], 10u + k, 2u);
            std::memcpy(chunk.data() + k * pb, truth[10u + k].data(), pb);
        }
        cold.write_blocks(10u, 4u, chunk.data());
        cold.truncate_blocks(24u);
        require(cold.block_count() == 24u, "truncate_blocks with async writer must update block_count");

        cold.flush();
        st = cold.stats();
        async_queued  = st.async_writes_queued;
        async_done    = st.async_writes_completed;
        inflight_hits = st.inflight_read_hits;
        require(async_done > 0u && async_done <= async_queued,
                "post-truncate flush() must finish cleanly");
    }

    // Verify flushed file persists bit-exact bytes for blocks 0..23 on disk.
    {
        const uintmax_t fsz = std::filesystem::file_size(persist_path);
        require(fsz == 24u * pb, "flushed truncated file size must equal 24 blocks");
        std::vector<uint8_t> raw(24u * pb, 0);
        direct_read_file_bytes(persist_path, raw.data(), raw.size(), /*direct_io=*/true);
        for (uint32_t b = 0; b < 24u; ++b) {
            require(std::memcmp(raw.data() + b * pb, truth[b].data(), pb) == 0,
                    "persisted post-flush disk content mismatch at block " + std::to_string(b));
        }
        std::remove(persist_path.c_str());
    }

    // 3. GpuStore write-back + async forwarding & flush_cold_blocks().
    {
        MockDevOps ops;
        q4_launch launch{};
        const std::string gpath = dir + "/maya_p1_gpustore_wb.kv";
        std::remove(gpath.c_str());

        GpuStore gs;
        gs.configure(MAYA_KV_F16, /*row_elems=*/512u, /*min_cap=*/64u);
        gs.ensure_capacity(ops, 0, launch, 32u, 0u);
        GpuStore::ColdSpillConfig gcfg{};
        gcfg.path             = gpath;
        gcfg.block_rows       = 4u;
        gcfg.warm_cache_bytes = 8u * 4u * gs.row_bytes();
        gcfg.direct_io        = true;
        gcfg.write_back       = true;
        gcfg.async_writer     = true;
        gcfg.remove_on_close  = true;
        gs.configure_cold_spill(gcfg, &ops, 0);

        std::vector<uint8_t> expected(32u * gs.row_bytes());
        for (size_t i = 0; i < expected.size(); ++i) expected[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xffu);
        ops.copy(launch, gs.raw_ptr(), expected.data(), expected.size());
        gs.spill_blocks_to_cold(ops, launch, 0u, 0u, 8u);
        require(gs.cold_stats().disk_write_ops == 0u, "GpuStore write-back must keep 8 blocks in Warm RAM");
        gs.flush_cold_blocks();
        require(gs.cold_stats().disk_write_ops > 0u, "GpuStore::flush_cold_blocks must commit dirty blocks to disk");
        gs.release(ops, 0);
        require(ops.live_allocs == 0, "GpuStore write-back leaked allocations");
    }

    std::cout << "  PASS  write_back_and_async  absorbs=0-disk-in-cap async_queued=" << async_queued
              << " async_done=" << async_done << " inflight_hits=" << inflight_hits
              << " truncate+flush+reopen=bit-exact\n";
}

}  // namespace

int main() {
    try {
        std::cout << "q4_cache_phase1 (Unified Cache Phase 1 CPU unit tests):\n";
        test_cold_kv_roundtrip_all_formats();
        test_gap_coalesced_sparse_fetch();
        test_warm_pinned_lru_cache();
        test_rotational_hdd_refusal();
        test_quant_index_store_and_topk_parity();
        test_write_back_and_async_writer();
        std::cout << "q4_cache_phase1: ALL 6 SUITES PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
