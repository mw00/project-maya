// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Unified Cache Phase 3 CPU & Multi-Slot Test Suite:
//   1. Hash-chain 128-bit model / kv_format / layer / parent / token isolation (16 & 64 tokens)
//   2. Reference-counted pin/unpin/evict under concurrent threads + zero-copy pointer sharing
//   3. Multi-tier Warm RAM + Cold 4 KiB O_DIRECT NVMe reload (direct_io=true) + HDD refusal
//   4. Q4RF checkpoint pinning/eviction + 4-slot memory accounting (~1x vs Nx prefix storage)
//   5. End-to-end 4-slot shared-prefix bit-exact parity, 0 cross-slot bleed on mid-stream
//      cancellation, and q4::serve_session --parallel 4 reuse across all 5 plug-in model families.

#include "include/maya/model_recipe.h"
#include "q4_convo.h"
#include "q4_gguf.h"
#include "q4_modes.h"
#include "q4_serve.h"
#include "q4_fake_backend.h"
#include "src/exec/cpu_model.h"
#include "src/exec/module_backend.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/mem/prefix_block_pool.h"
#include "test_prod_gguf_helper.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_cache_phase3 FAIL: " + msg);
}

std::string pick_nvme_dir() {
    if (const char *env = std::getenv("MAYA_TEST_ODIRECT_DIR")) {
        if (*env && std::filesystem::is_directory(env)) return env;
    }
    if (std::filesystem::is_directory("/var/tmp")) return "/var/tmp";
    return std::filesystem::temp_directory_path().string();
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &base, const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x3a5e3001ull;
        dir = std::filesystem::path(base) / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

// -----------------------------------------------------------------------------
// Suite 1: 128-bit chained content hash isolation
// -----------------------------------------------------------------------------
void test_hash_chain_isolation() {
    using namespace maya::kv;
    std::vector<int32_t> blk16(16), blk16_alt(16), blk64(64);
    for (int i = 0; i < 16; ++i) blk16[static_cast<size_t>(i)] = 100 + i;
    blk16_alt = blk16;
    blk16_alt[15] += 1;
    for (int i = 0; i < 64; ++i) blk64[static_cast<size_t>(i)] = 200 + i;

    PrefixBlockKeyInput base{};
    base.model_key       = "glm53|glm5-next|L40";
    base.kv_format       = static_cast<uint32_t>(MAYA_KV_F16);
    base.layer_or_src_id = make_prefix_stream_id(3u, 0u);
    base.token_ids       = blk16.data();
    base.block_tokens    = 16u;

    const Hash128 h0 = hash_prefix_block(base);
    require(!h0.is_zero(), "hash must be non-zero");
    require(h0 == hash_prefix_block(base), "hash must be deterministic");
    require(h0.to_hex().size() == 32u, "128-bit hex length == 32");

    // Different model_key
    PrefixBlockKeyInput mdiff = base;
    mdiff.model_key = "hy4|hy4_flash|L42";
    require(hash_prefix_block(mdiff) != h0, "model_key isolation");

    // Different kv_format
    PrefixBlockKeyInput fdiff = base;
    fdiff.kv_format = static_cast<uint32_t>(MAYA_KV_FP8);
    require(hash_prefix_block(fdiff) != h0, "kv_format isolation");

    // Different layer_or_src_id & sub-stream
    PrefixBlockKeyInput ldiff = base;
    ldiff.layer_or_src_id = make_prefix_stream_id(4u, 0u);
    require(hash_prefix_block(ldiff) != h0, "layer_id isolation");
    PrefixBlockKeyInput sdiff = base;
    sdiff.layer_or_src_id = make_prefix_stream_id(3u, 1u);
    require(hash_prefix_block(sdiff) != h0, "sub-stream isolation");

    // Different parent_block_hash (chaining!)
    PrefixBlockKeyInput pdiff = base;
    pdiff.parent_block_hash = h0;
    require(hash_prefix_block(pdiff) != h0, "parent_block_hash chaining isolation");

    // Single token mutation at tail of block
    PrefixBlockKeyInput tdiff = base;
    tdiff.token_ids = blk16_alt.data();
    require(hash_prefix_block(tdiff) != h0, "token content isolation");

    // 64-token block support
    PrefixBlockKeyInput b64 = base;
    b64.token_ids    = blk64.data();
    b64.block_tokens = 64u;
    const Hash128 h64 = hash_prefix_block(b64);
    require(!h64.is_zero() && h64 != h0, "64-token block hash distinct");

    // Invalid block_tokens (not multiple of 4) must be rejected.
    bool rejected = false;
    try {
        PrefixBlockPoolConfig bad{};
        bad.block_tokens = 5u;
        PrefixBlockPool p(bad);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "non-multiple-of-4 block_tokens must be rejected");

    std::cout << "  PASS hash_chain_isolation (model/format/layer/stream/parent/token + B=16/64)\n";
}

// -----------------------------------------------------------------------------
// Suite 2: Concurrent ref-counting, pin/unpin, zero-copy sharing, LRU eviction
// -----------------------------------------------------------------------------
void test_refcount_and_eviction() {
    using namespace maya::kv;
    const size_t blk_bytes = 4096u;
    PrefixBlockPoolConfig cfg{};
    cfg.block_tokens  = 16u;
    cfg.hot_bytes_cap = 16u * blk_bytes;
    PrefixBlockPool pool(cfg);

    std::vector<Hash128> keys(6);
    for (uint32_t i = 0; i < 6u; ++i) {
        int32_t toks[16];
        for (int k = 0; k < 16; ++k) toks[k] = static_cast<int32_t>(i * 100u + static_cast<uint32_t>(k));
        PrefixBlockKeyInput ki{"m1", 1u, i, {}, toks, 16u};
        keys[i] = hash_prefix_block(ki);
        std::vector<uint8_t> payload(blk_bytes, static_cast<uint8_t>(0x30u + i));
        require(pool.insert_block(keys[i], payload.data(), payload.size(), i, /*pin=*/false), "insert new block");
    }

    // Deduplication check: inserting same hash again must NOT allocate duplicate bytes.
    {
        std::vector<uint8_t> dup(blk_bytes, 0x30u);
        require(!pool.insert_block(keys[0], dup.data(), dup.size(), 0u, /*pin=*/false), "duplicate hash deduplicated");
        require(pool.stats().total_blocks == 6u, "total_blocks stays 6");
    }

    // Pin keys[0] and keys[1] from 4 concurrent threads; verify zero-copy pointer identity!
    std::vector<const uint8_t *> ptrs(4, nullptr);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            PrefixBlockView v0{}, v1{};
            require(pool.acquire_block(keys[0], v0), "concurrent acquire keys[0]");
            require(pool.acquire_block(keys[1], v1), "concurrent acquire keys[1]");
            ptrs[static_cast<size_t>(t)] = v0.bytes();
            require(v0.bytes()[0] == 0x30u && v1.bytes()[0] == 0x31u, "payload intact");
        });
    }
    for (auto &th : threads) th.join();

    for (int t = 1; t < 4; ++t) {
        require(ptrs[static_cast<size_t>(t)] == ptrs[0], "zero-copy pointer identity across 4 slots");
    }
    const auto st_pinned = pool.stats();
    require(st_pinned.pinned_blocks == 2u && st_pinned.total_pins == 8u, "2 blocks pinned x4 = 8 pins");
    require(st_pinned.logical_pinned_bytes == 8u * blk_bytes, "logical_pinned_bytes == 8 * blk_bytes");
    require(st_pinned.shared_bytes_saved == 6u * blk_bytes, "shared_bytes_saved == 6 * blk_bytes (75% prefix saved)");
    require(st_pinned.unique_bytes_hot == 6u * blk_bytes, "unique_bytes_hot == 1x per unique block");

    // Evict aggressively: MUST evict ONLY the 4 unpinned blocks (keys[2..5]), NEVER pinned keys[0..1]!
    const size_t freed = pool.evict_lru_unpinned(100u * blk_bytes, /*allow_demote=*/false);
    require(freed == 4u * blk_bytes, "evict_lru_unpinned freed exactly 4 unpinned blocks");
    require(pool.has_block(keys[0]) && pool.has_block(keys[1]), "pinned blocks must survive eviction");
    require(!pool.has_block(keys[2]) && !pool.has_block(keys[5]), "unpinned blocks evicted");

    // Release 3 of 4 pins on keys[0] -> still pinned (ref_count=1), still protected!
    for (int t = 0; t < 3; ++t) require(pool.release_block(keys[0]), "release keys[0]");
    require(pool.evict_lru_unpinned(blk_bytes, false) == 0u, "ref_count=1 still protected");
    require(pool.release_block(keys[0]), "final release keys[0]");
    require(pool.evict_lru_unpinned(blk_bytes, false) == blk_bytes, "ref_count=0 now evictable");
    require(!pool.has_block(keys[0]) && pool.has_block(keys[1]), "only keys[0] evicted");

    for (int t = 0; t < 4; ++t) require(pool.release_block(keys[1]), "release keys[1]");
    std::cout << "  PASS refcount_pin_unpin_evict_concurrent (zero-copy 4x pins, 75% saved, LRU exact)\n";
}

// -----------------------------------------------------------------------------
// Suite 3: Multi-tier Hot -> Warm RAM -> Cold 4 KiB O_DIRECT NVMe + HDD refusal
// -----------------------------------------------------------------------------
void test_warm_cold_odirect_and_hdd_guard() {
    using namespace maya::kv;
    const std::string nvme_base = pick_nvme_dir();
    ScopedTempDir tmp(nvme_base, "maya_p3_cold");

    // 1. Strict rotational HDD refusal BEFORE any file creation.
    {
        PrefixBlockPoolConfig hdd_cfg{};
        hdd_cfg.block_tokens   = 64u;
        hdd_cfg.cold_spill_dir = tmp.file("hdd_refused");
        hdd_cfg.storage_probe  = [](const std::string &) {
            return StorageProbeResult{StorageKind::rotational, "sda", "queue/rotational == 1"};
        };
        bool refused = false;
        try {
            PrefixBlockPool bad_pool(hdd_cfg);
        } catch (const std::runtime_error &e) {
            refused = std::string(e.what()).find("rotational") != std::string::npos;
        }
        require(refused, "PrefixBlockPool must strictly refuse rotational spinning HDD");
        require(!std::filesystem::exists(hdd_cfg.cold_spill_dir), "refused HDD dir must not be created");
    }

    // 2. Full 3-tier Hot -> Warm RAM -> Cold 4 KiB O_DIRECT NVMe spill & reload!
    const size_t blk_bytes = 8192u;
    PrefixBlockPoolConfig cfg{};
    cfg.block_tokens          = 64u;
    cfg.hot_bytes_cap         = 2u * blk_bytes;   // holds 2 blocks in Hot
    cfg.warm_bytes_cap        = 2u * blk_bytes;   // holds 2 blocks in Warm RAM
    cfg.cold_spill_dir        = tmp.file("nvme_l4");
    cfg.cold_warm_cache_bytes = 2u * blk_bytes;   // ColdKvStore internal Warm LRU
    cfg.cold_direct_io        = true;
    cfg.cold_remove_on_close  = true;

    PrefixBlockPool pool(cfg);
    std::vector<Hash128> keys(6);
    std::vector<std::vector<uint8_t>> expected(6);

    for (uint32_t i = 0; i < 6u; ++i) {
        int32_t toks[64];
        for (int k = 0; k < 64; ++k) toks[k] = static_cast<int32_t>(i * 1000u + static_cast<uint32_t>(k));
        keys[i] = hash_prefix_block({"qwen4moe", 1u, i, {}, toks, 64u});
        expected[i].resize(blk_bytes);
        for (size_t b = 0; b < blk_bytes; ++b) {
            expected[i][b] = static_cast<uint8_t>((i * 53u + b * 17u) & 0xffu);
        }
        pool.insert_block(keys[i], expected[i].data(), blk_bytes, i, /*pin=*/false);
    }

    // After inserting 6 unpinned blocks with Hot cap=2, Warm cap=2:
    // 2 should be in Hot, 2 in Warm RAM, and 2 spilled to Cold O_DIRECT NVMe!
    auto st = pool.stats();
    require(st.hot_blocks == 2u && st.warm_blocks == 2u && st.cold_blocks == 2u,
            "expected 2 Hot + 2 Warm + 2 Cold blocks");
    require(st.warm_demotions >= 4u && st.cold_demotions >= 2u, "expected Warm and Cold demotions");
    require(st.cold_disk_write_ops >= 2u, "expected Cold O_DIRECT writes");

    // Explicitly demote ALL remaining unpinned blocks to Cold NVMe -> 0 Hot, 0 Warm, 6 Cold!
    const size_t moved = pool.demote_all_unpinned_to_cold();
    require(moved == 4u, "demote_all_unpinned_to_cold moved 4 remaining blocks");
    st = pool.stats();
    require(st.hot_blocks == 0u && st.warm_blocks == 0u && st.cold_blocks == 6u, "all 6 blocks in Cold L4");

    // Reload every block from Cold L4 NVMe and verify 100% bit-exact payload!
    for (uint32_t i = 0; i < 6u; ++i) {
        PrefixBlockView v{};
        require(pool.acquire_block(keys[i], v), "reload cold block " + std::to_string(i));
        require(v.size() == blk_bytes && std::memcmp(v.bytes(), expected[i].data(), blk_bytes) == 0,
                "cold block reload bit-exact mismatch");
        require(pool.release_block(keys[i]), "release reloaded block");
    }
    st = pool.stats();
    require(st.cold_promotions == 6u && st.cold_disk_read_ops > 0u, "Cold L4 promotions & disk reads recorded");

    // Test Q4RF checkpoint put/acquire/release/evict.
    const Hash128 cp0 = hash_checkpoint_key("qwen4moe", 1u, keys[0], 64u);
    const Hash128 cp1 = hash_checkpoint_key("qwen4moe", 1u, keys[1], 128u);
    std::vector<uint8_t> fake_q4rf0(2048, 0x5au);
    std::vector<uint8_t> fake_q4rf1(2048, 0xa5u);
    require(pool.put_checkpoint(cp0, 64u, fake_q4rf0.data(), fake_q4rf0.size(), true, /*pin=*/true), "put cp0");
    require(pool.put_checkpoint(cp1, 128u, fake_q4rf1.data(), fake_q4rf1.size(), true, /*pin=*/false), "put cp1");
    require(pool.evict_lru_checkpoints(4096u) == 2048u, "evict unpinned cp1 only");
    require(pool.has_checkpoint(cp0) && !pool.has_checkpoint(cp1), "pinned cp0 preserved, cp1 evicted");
    PrefixCheckpointView cpv{};
    require(pool.acquire_checkpoint(cp0, cpv) && cpv.token_pos == 64u && cpv.size() == 2048u, "acquire cp0");
    require(std::memcmp(cpv.bytes(), fake_q4rf0.data(), 2048u) == 0, "cp0 bytes bit-exact");
    require(pool.release_checkpoint(cp0) && pool.release_checkpoint(cp0), "release cp0 pins");

    std::cout << "  PASS warm_cold_odirect_and_hdd_guard (3-tier Hot/Warm/Cold, direct_io="
              << (st.cold_direct_io_active ? "true" : "fallback")
              << ", disk_reads=" << st.cold_disk_read_ops << ", hdd_refused=true)\n";
}

// -----------------------------------------------------------------------------
// Mini GGUF fixture builder (matching test_w33_primitives for all 5 plug-in families)
// -----------------------------------------------------------------------------
struct MiniTensor {
    std::string name;
    std::vector<int64_t> ne;
    std::vector<uint8_t> bytes;
};

MiniTensor make_f32_tensor(const std::string &name, const std::vector<int64_t> &ne) {
    MiniTensor t;
    t.name = name;
    t.ne   = ne;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : name) h = (h ^ c) * 1099511628211ull;
    const bool is_norm = name.find("norm") != std::string::npos;
    const double scale = ne.size() >= 2 && ne[0] > 0 ? (0.35 / std::sqrt(static_cast<double>(ne[0]))) : 0.05;
    for (int64_t i = 0; i < n; ++i) {
        uint64_t x = h ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 13u);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        const double u = static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
        const float v = is_norm ? static_cast<float>(1.0 + 0.02 * u) : static_cast<float>(scale * u);
        std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &v, 4u);
    }
    return t;
}

class MiniKv {
public:
    std::vector<uint8_t> buf;
    uint64_t count = 0;
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); }
    void put_str(const std::string &s) { put_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4u); put_u32(v); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8u); put_str(v); ++count; }
    void bool_arr(const std::string &k, const std::vector<uint8_t> &vals) {
        put_str(k); put_u32(9u); put_u32(7u); put_u64(vals.size());
        for (uint8_t v : vals) buf.push_back(v ? 1u : 0u);
        ++count;
    }
};

void write_mini_gguf(const std::string &path, MiniKv kv, const std::vector<MiniTensor> &tensors) {
    constexpr uint64_t kAlign = 32;
    kv.u32("general.alignment", static_cast<uint32_t>(kAlign));
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); };
    auto push_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); };
    push_u32(0x46554747u);
    push_u32(3u);
    push_u64(tensors.size());
    push_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());
    uint64_t offset = 0;
    for (const auto &t : tensors) {
        push_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        push_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(static_cast<uint64_t>(d));
        push_u32(q4::T_F32);
        push_u64(offset);
        offset += (t.bytes.size() + kAlign - 1) / kAlign * kAlign;
    }
    while (out.size() % kAlign) out.push_back(0u);
    for (const auto &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % kAlign) out.push_back(0u);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "write mini gguf");
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

constexpr uint32_t kE = 64, kH = 2, kKVH = 1, kHD = 32, kROT = 8, kWin = 8, kNE = 4, kNEU = 2, kNFF = 32, kNS = 16,
                   kVocab = 64;

struct RecipeCase {
    const char *id;
    const char *arch;
    const char *prefix;
    uint32_t caps;
    maya::recipe::layer_recipe layers[4];
};

const RecipeCase kCases[] = {
    {"ik2", "inkling2", "ik2",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)}}},
    {"nemochonk", "nemochonk", "nemochonk",
     maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
    {"glm53", "glm53", "glm53",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
    {"ds4", "deepseek4", "ds4",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)}}},
    {"hy4", "hy4_flash", "hy4",
     maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)}}},
};

void write_recipe_fixture(const std::string &path, const RecipeCase &rc) {
    uint32_t hc = 0;
    for (int i = 0; i < 4; ++i) {
        if ((rc.layers[i].flags & maya::recipe::flag_hc) != 0) hc = 4;
    }
    maya::recipe::model_config_view v{};
    v.n_layer = 4; v.n_embd = kE; v.n_head = kH; v.n_kv_head = kKVH; v.head_dim = kHD;
    v.n_expert = kNE; v.n_expert_used = kNEU; v.n_ff = kNFF; v.n_shared = kNS;
    v.hc_mult = hc; v.n_rot = kROT; v.n_vocab = kVocab; v.window = kWin;
    v.capabilities = rc.caps; v.layers = rc.layers;

    const std::string p = std::string(rc.prefix) + ".";
    MiniKv kv;
    kv.str("general.architecture", rc.arch);
    kv.str("general.name", std::string("tiny-p3-") + rc.id);
    kv.str("maya.meta_prefix", rc.prefix);
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "{{ prompt }}");
    kv.u32(p + "vocab_size", kVocab);
    kv.u32(p + "block_count", 4u);
    kv.u32(p + "context_length", 256u);
    kv.u32(p + "embedding_length", kE);
    kv.u32(p + "attention.head_count", kH);
    kv.u32(p + "attention.head_count_kv", kKVH);
    kv.u32(p + "attention.key_length", kHD);
    kv.u32(p + "expert_count", kNE);
    kv.u32(p + "expert_used_count", kNEU);
    kv.u32(p + "feed_forward_length", kNFF);
    kv.u32(p + "expert_shared_feed_forward_length", kNS);
    kv.u32(p + "hyper_connection.count", hc);
    kv.u32(p + "rope.dimension_count", kROT);
    kv.u32(p + "attention.sliding_window", kWin);
    kv.str(p + "kv_format", maya::recipe::kv_format_name(rc.layers[0].kv_format));
    std::vector<uint8_t> recr(4, 0), side(4, 0);
    for (int i = 0; i < 4; ++i) {
        recr[static_cast<size_t>(i)] = rc.layers[i].mixer == maya::recipe::mixer_kda ? 1u : 0u;
        side[static_cast<size_t>(i)] =
            (rc.layers[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0 ? 1u : 0u;
    }
    kv.bool_arr("maya.layer_is_recurrent", recr);
    kv.bool_arr("maya.layer_is_side", side);

    std::vector<MiniTensor> tensors;
    for (uint32_t il = 0; il < 4; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(v, il, list, 48);
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<int64_t> dims;
            for (uint32_t d = 0; d < list[i].rank; ++d) dims.push_back(list[i].dims[d]);
            tensors.push_back(make_f32_tensor(list[i].name, dims));
        }
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(v, globals, 3);
    for (uint32_t i = 0; i < g; ++i) {
        std::vector<int64_t> dims;
        for (uint32_t d = 0; d < globals[i].rank; ++d) dims.push_back(globals[i].dims[d]);
        tensors.push_back(make_f32_tensor(globals[i].name, dims));
    }
    write_mini_gguf(path, std::move(kv), tensors);
}

class SyncOutBuf final : public std::streambuf {
public:
    bool wait_lines(size_t count, const std::string &prefix) {
        std::unique_lock<std::mutex> lk(mu_);
        size_t seen = 0;
        for (;;) {
            while (!lines_.empty()) {
                std::string l = std::move(lines_.front());
                lines_.pop_front();
                all_ += l + "\n";
                if (l.rfind(prefix, 0) == 0 && ++seen >= count) return true;
            }
            if (closed_) return false;
            cv_.wait(lk);
        }
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }
    std::string full_text() {
        std::lock_guard<std::mutex> lk(mu_);
        while (!lines_.empty()) {
            all_ += lines_.front() + "\n";
            lines_.pop_front();
        }
        return all_;
    }
protected:
    int_type overflow(int_type c) override {
        if (c == traits_type::eof()) return traits_type::not_eof(c);
        const char ch = static_cast<char>(c);
        std::lock_guard<std::mutex> lk(mu_);
        if (ch == '\n') {
            lines_.push_back(std::move(cur_));
            cur_.clear();
            cv_.notify_all();
        } else {
            cur_.push_back(ch);
        }
        return c;
    }
private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::string cur_;
    std::deque<std::string> lines_;
    std::string all_;
    bool closed_ = false;
};

std::string join_ids(const std::vector<int32_t> &ids) {
    std::ostringstream os;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) os << ',';
        os << ids[i];
    }
    return os.str();
}

// -----------------------------------------------------------------------------
// Suite 4 & 5: 4-slot shared prefix parity, cancellation isolation, memory
// savings, and q4::serve_session --parallel 4 across all 5 plug-in model families
// -----------------------------------------------------------------------------
void test_multislot_cpu_and_serve(const ScopedTempDir &tmp) {
    // 48-token shared prefix (3 x 16-token blocks) + 4 distinct suffixes (each with unique needle tokens).
    std::vector<int32_t> prefix(48);
    for (int i = 0; i < 48; ++i) prefix[static_cast<size_t>(i)] = 1 + ((i * 7 + 3) % (static_cast<int>(kVocab) - 2));
    const std::vector<std::vector<int32_t>> suffixes = {
        {11, 22, 33, 44, 55, 12},
        {50, 41, 32, 23, 14, 5, 19},
        {7, 17, 27, 37, 47, 57, 3, 9},
        {60, 51, 42, 31, 20, 10},
    };
    std::vector<std::vector<int32_t>> prompts(4);
    for (size_t i = 0; i < 4u; ++i) {
        prompts[i] = prefix;
        prompts[i].insert(prompts[i].end(), suffixes[i].begin(), suffixes[i].end());
    }
    const int n_gen = 5;

    for (const RecipeCase &rc : kCases) {
        const std::string path = tmp.file(std::string("p3_") + rc.id + ".gguf");
        const auto pdims = maya_test_prod::write_compact_prod_model_gguf(path, rc.id, kVocab);
        (void) &write_recipe_fixture;

        // 1. Solo reference (--parallel 1, prefix_sharing=false).
        std::vector<std::vector<int32_t>> solo_toks(4);
        std::vector<std::vector<float>> solo_prompt_logits(4);
        {
            maya::exec::module_backend_options opt;
            opt.model_path     = path;
            opt.backend_name   = "cpu";
            opt.n_ctx          = 128;
            opt.n_seq_max      = 1;
            opt.prefix_sharing = false;
            auto be = maya::exec::make_module_backend(opt);
            for (size_t i = 0; i < 4u; ++i) {
                const int32_t s = be->seq_new();
                q4::seq_input in{static_cast<int64_t>(prompts[i].size()), prompts[i].data(), nullptr, nullptr};
                q4::append_options ao;
                ao.logits     = q4::logits_mode::last;
                ao.logits_out = &solo_prompt_logits[i];
                be->append(s, in, ao);
                solo_toks[i].push_back(q4::greedy_pick(solo_prompt_logits[i].data(), kVocab));
                for (int step = 1; step < n_gen; ++step) {
                    std::vector<float> lg;
                    int32_t tok = solo_toks[i].back();
                    q4::seq_input one{1, &tok, nullptr, nullptr};
                    ao.logits_out = &lg;
                    be->append(s, one, ao);
                    solo_toks[i].push_back(q4::greedy_pick(lg.data(), kVocab));
                }
                be->seq_free(s);
            }
        }

        // 2. Direct cpu_model 4-slot memory accounting & mid-stream cancellation isolation!
        uint64_t bytes_unshared = 0u, bytes_shared = 0u;
        uint64_t pool_saved = 0u, pool_unique = 0u;
        {
            const auto registry = maya::loader::builtin_registry({});
            auto src = maya::loader::gguf_source::open(path);
            auto files = maya::loader::make_model_files(*src);
            maya_file_view view{};
            view.struct_size = sizeof(view);
            view.format = "gguf";
            view.architecture = src->architecture().c_str();
            auto mod = registry.select(view);
            auto inst = maya::loader::create(mod, nullptr, &files->files);
            auto geom = maya::loader::read_geometry(*src);
            maya::loader::role_binder binder(*src, files->files.n_layer);
            require(binder.bind(mod, inst.get(), geom) == 0, "bind cpu_model");

            // Unshared baseline (prefix_sharing=false) across 4 slots:
            {
                maya::e2e::cpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom);
                for (uint32_t s = 0; s < 4u; ++s) {
                    m.select_slot(s);
                    std::vector<uint32_t> up(prompts[s].begin(), prompts[s].end());
                    (void) m.forward(up.data(), static_cast<uint32_t>(up.size()));
                }
                bytes_unshared = m.kv_resident_bytes();
            }

            // Shared Phase 3 (prefix_sharing=true, block_tokens=16) across 4 slots + mid-stream cancel of slot 1:
            {
                maya::e2e::cpu_model m(mod, inst.get(), *src, binder, files->files.n_layer, geom);
                m.set_prefix_sharing(true, 16u);
                std::vector<std::vector<int32_t>> par_toks(4);
                for (uint32_t s = 0; s < 4u; ++s) {
                    m.select_slot(s);
                    std::vector<uint32_t> up(prompts[s].begin(), prompts[s].end());
                    const auto lg = m.forward(up.data(), static_cast<uint32_t>(up.size()));
                    require(lg == solo_prompt_logits[s],
                            std::string(rc.id) + ": slot " + std::to_string(s) + " prompt logits bit-exact vs solo");
                    par_toks[s].push_back(q4::greedy_pick(lg.data(), kVocab));
                }
                require(m.prefix_tokens_reused() == 3u * 48u,
                        std::string(rc.id) + ": slots 1..3 must reuse 3*48=144 prefix tokens");
                bytes_shared = m.kv_resident_bytes();
                const auto ps = m.prefix_pool_stats();
                pool_unique = ps.unique_bytes_hot;
                pool_saved  = ps.shared_bytes_saved;
                require(ps.shared_bytes_saved == 3u * ps.unique_bytes_hot,
                        std::string(rc.id) + ": 4 slots share 1x pool blocks (saved == 3x unique)");
                require(bytes_shared < bytes_unshared,
                        std::string(rc.id) + ": shared 4-slot KV bytes must be strictly < unshared");

                // Interleave decode steps; cancel slot 1 mid-stream after step 1 and verify slots 0, 2, 3 remain bit-exact!
                for (int step = 1; step < n_gen; ++step) {
                    if (step == 2) {
                        m.free_slot(1u);
                    }
                    for (uint32_t s = 0; s < 4u; ++s) {
                        if (step >= 2 && s == 1u) continue;
                        m.select_slot(s);
                        const uint32_t tok = static_cast<uint32_t>(par_toks[s].back());
                        const auto lg = m.forward(&tok, 1u);
                        par_toks[s].push_back(q4::greedy_pick(lg.data(), kVocab));
                    }
                }
                for (uint32_t s : {0u, 2u, 3u}) {
                    require(par_toks[s] == solo_toks[s],
                            std::string(rc.id) + ": sibling slot " + std::to_string(s) +
                            " bit-exact after mid-stream slot 1 cancel");
                }
            }
        }

        // 3. Full q4::serve_session --parallel 4 with concurrent shared-prefix requests!
        {
            maya::exec::module_backend_options opt;
            opt.model_path          = path;
            opt.backend_name        = "cpu";
            opt.n_ctx               = 128;
            opt.n_seq_max           = 4;
            opt.repeatable          = true;
            opt.prefix_sharing      = true;
            opt.prefix_block_tokens = 16u;
            auto be = maya::exec::make_module_backend(opt);
            require(be->prefix_sharing_enabled(), std::string(rc.id) + ": backend prefix_sharing_enabled()");

            q4::serve_options so;
            so.engine_kind    = rc.id;
            so.arch           = pdims.arch;
            so.kv             = be->info().kv_type;
            so.spec           = "off";
            so.path           = "module";
            so.n_ctx          = 128;
            so.parallel       = 4;
            so.prefill_chunk  = 64;
            so.prefix_sharing = true;

            q4test::pipe_in in_buf;
            SyncOutBuf out_buf;
            std::istream in(&in_buf);
            std::ostream out(&out_buf);
            std::ostringstream log;
            int serve_rc = -1;
            std::thread worker([&] {
                q4::serve_session sess(*be, so, in, out, log);
                serve_rc = sess.run();
                out_buf.close();
            });

            require(out_buf.wait_lines(1, "READY "), std::string(rc.id) + ": READY multi=4");
            // Push all 4 concurrent requests simultaneously so slots 0..3 run in parallel!
            for (int r = 0; r < 4; ++r) {
                in_buf.write("GEN " + std::to_string(n_gen) + " rid=" + std::to_string(r + 1) +
                            " temperature=0 " + join_ids(prompts[static_cast<size_t>(r)]) + "\n");
            }
            require(out_buf.wait_lines(4, "DONE "), std::string(rc.id) + ": all 4 concurrent DONE");
            in_buf.write("QUIT\n");
            in_buf.close();
            worker.join();
            require(serve_rc == 0, std::string(rc.id) + ": serve exit 0");

            const std::string proto = out_buf.full_text();
            std::map<int, std::vector<int32_t>> rid_toks;
            std::map<int, int64_t> rid_reused;
            std::istringstream iss(proto);
            std::string line;
            while (std::getline(iss, line)) {
                if (line.rfind("T ", 0) == 0) {
                    std::istringstream ls(line);
                    std::string tag; int rid = 0; int32_t tok = -1;
                    ls >> tag >> rid >> tok;
                    rid_toks[rid].push_back(tok);
                } else if (line.rfind("DONE ", 0) == 0) {
                    std::istringstream ls(line);
                    std::string tag, fin;
                    int rid = 0;
                    int64_t gen = 0, pr = 0, z1 = 0, z2 = 0, reused = 0;
                    double pms = 0, dms = 0;
                    ls >> tag >> rid >> gen >> pr >> pms >> dms >> fin >> z1 >> z2 >> reused;
                    rid_reused[rid] = reused;
                }
            }
            for (int r = 0; r < 4; ++r) {
                require(rid_toks[r + 1] == solo_toks[static_cast<size_t>(r)],
                        std::string(rc.id) + ": serve --parallel 4 rid=" + std::to_string(r + 1) + " bit-exact vs solo");
            }
            // Slot 0 sealed the 48-token prefix; concurrent slots 1, 2, 3 must each report reused == 48!
            for (int r = 2; r <= 4; ++r) {
                require(rid_reused[r] == 48,
                        std::string(rc.id) + ": serve rid=" + std::to_string(r) +
                        " expected reused==48, got " + std::to_string(rid_reused[r]));
            }
        }

        const double ratio = bytes_shared > 0 ? (static_cast<double>(bytes_unshared) / static_cast<double>(bytes_shared)) : 0.0;
        std::cout << "  PASS 4-slot " << std::left << std::setw(10) << rc.id
                  << " bit-exact=true cancel_iso=true serve_reused=48x3"
                  << " kv_unshared=" << bytes_unshared << "B kv_shared=" << bytes_shared << "B ("
                  << std::fixed << std::setprecision(2) << ratio << "x)"
                  << " pool_unique=" << pool_unique << "B pool_saved=" << pool_saved << "B\n";
    }
}

}  // namespace

int main() {
    try {
        std::cout << "q4_cache_phase3 (Unified Cache Phase 3 CPU & Multi-Slot Test Suite):\n";
        test_hash_chain_isolation();
        test_refcount_and_eviction();
        test_warm_cold_odirect_and_hdd_guard();
        ScopedTempDir tmp(std::filesystem::temp_directory_path().string(), "maya_p3_models");
        test_multislot_cpu_and_serve(tmp);
        std::cout << "q4_cache_phase3: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
