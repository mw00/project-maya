// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// ds4_raw_profile_test.cpp - Regression tests for DS4 GGUF raw starter expert
// profile loading (data/expert-profile-ds4.bin, #2465/#2498) and IEEE-754 sqrtf
// semantics across the Linux glibc compatibility shim:
//   1. Real bundled data/expert-profile-ds4.bin (61,440 B, 40 x 384 uint32 LE)
//      loads cleanly into ExpertPoolPolicy and live ExpertPool with hot-expert
//      ranking active (not naive expert-ID order).
//   2. Global layer mapping (first_moe..last_moe and pipeline stage splits) maps
//      each group's layer_id to the exact row in the 40 x 384 profile.
//   3. Trailing MTP/drafter rows on DS4 40x384 ((40 + k) x 384 x 4 for k in 0..4:
//      61,440 / 62,976 / 64,512 / 66,048 / 67,584 B) are accepted and map the first
//      40 trunk rows, while non-DS4 raw profiles require explicit raw_u32_extra_layers.
//   4. NCEPROF1 (CRC32C) and text q4-expert-profile loading remain intact on DS4,
//      and corrupt NCEPROF1 / corrupt text headers are rejected even if size matches.
//   5. Wrong sizes (truncated, oversized, wrong layers, wrong width), corrupt files,
//      and non-DS4 raw profiles are rejected cleanly; auto-discovered invalid profiles
//      warn and fall back while explicit profiles throw.
//   6. IEEE-754 sqrtf semantics remain exact across normal, zero, inf, and NaN inputs.

#include "q4_dev.h"
#include "q4_gguf.h"
#include "src/exec/cold_start_policy.h"
#include "src/exec/expert_pool.h"
#include "src/exec/runtime_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) {
        throw std::runtime_error("ds4_raw_profile_test FAIL: " + msg);
    }
}

template <typename Fn>
void require_throws(Fn &&fn, const std::string &msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw, msg);
}

std::filesystem::path find_repo_ds4_profile() {
    std::vector<std::filesystem::path> candidates;
#ifdef Q4_REPO_ROOT_DIR
    candidates.emplace_back(std::filesystem::path(Q4_REPO_ROOT_DIR) / "data" / "expert-profile-ds4.bin");
#endif
    std::filesystem::path cur = std::filesystem::current_path();
    for (int depth = 0; depth < 6 && !cur.empty(); ++depth) {
        candidates.push_back(cur / "data" / "expert-profile-ds4.bin");
        const auto parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    for (const auto &p : candidates) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(p, ec) && !ec) {
            return p;
        }
    }
    throw std::runtime_error("could not locate bundled data/expert-profile-ds4.bin");
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        const auto base = std::filesystem::temp_directory_path();
        for (int i = 0; i < 1000; ++i) {
            auto cand = base / ("maya_ds4_raw_prof_test_" + std::to_string(i));
            std::error_code ec;
            if (std::filesystem::create_directory(cand, ec) && !ec) {
                path = cand;
                return;
            }
        }
        throw std::runtime_error("failed to create temp directory");
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void write_bytes(const std::filesystem::path &p, const void *data, size_t n) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(out), "failed to open temp file for writing: " + p.string());
    if (n > 0) {
        out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(n));
    }
    out.flush();
    require(static_cast<bool>(out), "failed writing temp file: " + p.string());
}

// Minimal host-backed mock q4_dev_ops for live ExpertPool::finalize verification.
class MinimalPoolDevOps final : public q4_dev_ops {
public:
    MinimalPoolDevOps(uint64_t mem_total, uint64_t mem_free)
        : mem_total_(mem_total), mem_free_(mem_free) {}

    int n_devices() const override { return 1; }

    q4_dev_info info(int dev) const override {
        std::lock_guard<std::mutex> lk(mtx_);
        q4_dev_info di{};
        di.index      = dev;
        di.backend    = "mock";
        di.name       = "MockDiscreteGPU";
        di.arch       = "mock";
        di.mem_total  = mem_total_;
        di.mem_free   = mem_free_;
        di.max_alloc  = mem_total_;
        di.integrated = false;
        di.graphs     = false;
        return di;
    }

    void *alloc(int, size_t bytes, q4_mem kind) override {
        std::lock_guard<std::mutex> lk(mtx_);
        const size_t n = (bytes == 0u) ? 64u : bytes;
        if (kind == q4_mem::device) {
            if (n > mem_free_) throw q4::error("mock OOM");
            mem_free_ -= n;
        }
        void *p = std::malloc(n);
        if (!p) throw std::bad_alloc();
        std::memset(p, 0, n);
        allocs_[p] = {n, kind};
        return p;
    }

    void release(int, void *p, q4_mem) override {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = allocs_.find(p);
        if (it != allocs_.end()) {
            if (it->second.second == q4_mem::device) {
                mem_free_ += it->second.first;
            }
            allocs_.erase(it);
        }
        std::free(p);
    }

    void copy(const q4_launch &, void *dst, const void *src, size_t bytes) override {
        if (bytes > 0) std::memcpy(dst, src, bytes);
    }

    void copy_peer(int, void *dst, int, const void *src, size_t bytes) override {
        if (bytes > 0) std::memcpy(dst, src, bytes);
    }

    void fill(const q4_launch &, void *dst, int byte, size_t bytes) override {
        if (bytes > 0) std::memset(dst, byte, bytes);
    }

    int  event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return -1; }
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

private:
    mutable std::mutex                                              mtx_;
    uint64_t                                                        mem_total_ = 0;
    uint64_t                                                        mem_free_  = 0;
    std::unordered_map<void *, std::pair<size_t, q4_mem>>           allocs_;
};

void test_bundled_ds4_profile_policy_and_live_pool(const std::filesystem::path &bundled) {
    constexpr uint32_t kLayers  = 40u;
    constexpr uint32_t kExperts = 384u;
    constexpr uint64_t kBytes   = static_cast<uint64_t>(kLayers) * kExperts * sizeof(uint32_t);
    require(kBytes == 61440ull, "expected DS4 raw profile size constant 61,440 B");
    require(std::filesystem::file_size(bundled) == kBytes,
            "bundled data/expert-profile-ds4.bin must be exactly 61,440 bytes");

    // 1a. Policy-level load and verification against known hot experts in the bundled seed.
    maya::exec::ExpertPoolPolicy pol;
    for (uint32_t l = 0; l < kLayers; ++l) {
        pol.add_group({l, kExperts, 1024ull});
    }
    // Without DS4 raw permission, non-DS4 models must still reject raw binary files.
    require_throws([&]() { (void) pol.load_profile(bundled.string()); },
                   "non-DS4 ExpertPoolPolicy must reject raw uint32 profile");

    maya::exec::ExpertPoolPolicy::ProfileLayerMap pmap{};
    pmap.physical_layers  = kLayers;
    pmap.allow_raw_u32    = true;
    pmap.raw_u32_layers   = kLayers;
    pmap.raw_u32_n_expert = kExperts;
    pol.set_profile_layer_map(pmap);

    const std::vector<uint64_t> scores = pol.load_profile(bundled.string());
    require(scores.size() == static_cast<size_t>(kLayers) * kExperts, "score vector length mismatch");

    // Cross-check directly against runtime_policy.h reader (EXL3 parity).
    maya::policy::Ds4ExpertProfile ref{};
    require(maya::policy::load_ds4_expert_profile_file(bundled.string(), kLayers, kExperts, ref),
            "reference load_ds4_expert_profile_file failed");
    uint64_t max_score = 0;
    uint32_t max_l = 0, max_e = 0;
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t e = 0; e < kExperts; ++e) {
            const uint64_t got = scores[static_cast<size_t>(l) * kExperts + e];
            const uint64_t exp = ref.count_at(l, e);
            require(got == exp, "score mismatch vs runtime_policy reader at layer " +
                                std::to_string(l) + " expert " + std::to_string(e));
            if (got > max_score) {
                max_score = got;
                max_l     = l;
                max_e     = e;
            }
        }
    }
    require(max_score > 0 && max_e > 0, "bundled DS4 profile must have non-zero hot expert with non-zero ID");
    // Verify known top experts from data/expert-profile-ds4.bin.
    require(scores[0u * kExperts + 35u] == 209ull, "layer 0 expert 35 expected count 209");
    require(scores[4u * kExperts + 122u] == 564ull, "layer 4 expert 122 expected count 564");
    require(scores[37u * kExperts + 380u] == 437ull, "layer 37 expert 380 expected count 437");
    require(scores[39u * kExperts + 91u] == 265ull, "layer 39 expert 91 expected count 265");

    // 1b. Live ExpertPool::finalize with real bundled data/expert-profile-ds4.bin and tight VRAM budget
    //     (enough for 80 experts out of 15,360): hottest experts must land in VRAM, while cold expert 0
    //     in layer 0 (count well below top-80 threshold) must NOT be placed in VRAM!
    constexpr uint32_t kCols = 32u;
    constexpr uint32_t kRows = 4u;
    const size_t expert_slice_bytes = static_cast<size_t>(kRows) * kCols * sizeof(float);  // 512 B (256-aligned)
    std::vector<uint8_t> weight_backing(static_cast<size_t>(kExperts) * expert_slice_bytes, 0u);
    std::vector<q4::gguf_tensor> tensors(kLayers);

    maya::exec::ExpertPool pool;
    pool.set_profile_layer_map(pmap);
    for (uint32_t l = 0; l < kLayers; ++l) {
        q4::gguf_tensor &t = tensors[l];
        t.name             = "blk." + std::to_string(l) + ".ffn_down_exps.weight";
        t.type             = q4::T_F32;
        t.n_dims           = 3;
        t.ne[0]            = kCols;
        t.ne[1]            = kRows;
        t.ne[2]            = kExperts;
        t.data             = weight_backing.data();
        t.nbytes           = weight_backing.size();
        (void) pool.register_group(l, kExperts, {&t});
    }

    MinimalPoolDevOps dev_ops(64ull << 20, 64ull << 20);
    q4_launch launch{};
    launch.dev = 0;
    const uint64_t vram_budget = 80ull * expert_slice_bytes;
    pool.finalize(dev_ops, 0, launch, 0ull, bundled.string(), vram_budget, /*ram_budget=*/0ull,
                  {}, {}, nullptr, /*profile_is_auto=*/true, /*disable_ram_tier=*/true);

    require(pool.is_vram_resident(max_l, max_e), "global hottest expert must be VRAM-resident");
    require(pool.is_vram_resident(4u, 122u), "layer 4 expert 122 (count 564) must be VRAM-resident");
    require(pool.is_vram_resident(37u, 380u), "layer 37 expert 380 (count 437) must be VRAM-resident");
    require(pool.is_vram_resident(3u, 153u), "layer 3 expert 153 (count 400) must be VRAM-resident");
    require(pool.is_vram_resident(36u, 313u), "layer 36 expert 313 (count 398) must be VRAM-resident");

    // Verify naive expert-ID order is NOT active (expert 0 on layers where it is cold must not occupy VRAM).
    const uint64_t l0_e0_score = scores[0u * kExperts + 0u];
    uint32_t higher_than_l0_e0 = 0;
    for (uint64_t s : scores) {
        if (s > l0_e0_score) ++higher_than_l0_e0;
    }
    require(higher_than_l0_e0 >= 80u, "sanity: layer 0 expert 0 is outside top-80 globally");
    require(!pool.is_vram_resident(0u, 0u),
            "cold expert (layer 0, expert 0) must NOT take VRAM ahead of hotter DS4 experts");
    pool.release();
}

void test_global_layer_mapping_subrange_and_stage_split(const std::filesystem::path &bundled) {
    constexpr uint32_t kLayers  = 40u;
    constexpr uint32_t kExperts = 384u;

    // Simulate pipeline stage 1 owning global layers [20, 40) (first_moe=20, last_moe=39).
    maya::exec::ExpertPoolPolicy stage1;
    for (uint32_t l = 20u; l < kLayers; ++l) {
        stage1.add_group({l, kExperts, 1024ull});
    }
    maya::exec::ExpertPoolPolicy::ProfileLayerMap pmap{};
    pmap.physical_layers  = kLayers;
    pmap.allow_raw_u32    = true;
    pmap.raw_u32_layers   = kLayers;
    pmap.raw_u32_n_expert = kExperts;
    stage1.set_profile_layer_map(pmap);

    const std::vector<uint64_t> scores = stage1.load_profile(bundled.string());
    require(scores.size() == 20u * kExperts, "stage1 score count mismatch");
    // Group index 17 corresponds to global layer 37; group index 19 corresponds to global layer 39.
    require(scores[17u * kExperts + 380u] == 437ull, "stage1 global layer 37 expert 380 must be 437");
    require(scores[19u * kExperts + 91u] == 265ull, "stage1 global layer 39 expert 91 must be 265");
    // Verify it did NOT mistakenly read row 17 / row 19 from layer 0..19.
    require(scores[0u * kExperts + 35u] != 209ull, "stage1 group 0 (global layer 20) must not read row 0");
}

void test_nceprof1_text_and_rejections(const std::filesystem::path &bundled) {
    TempDir tmp;
    constexpr uint32_t kLayers  = 40u;
    constexpr uint32_t kExperts = 384u;

    maya::exec::ExpertPoolPolicy pol;
    for (uint32_t l = 0; l < kLayers; ++l) {
        pol.add_group({l, kExperts, 1024ull});
    }
    maya::exec::ExpertPoolPolicy::ProfileLayerMap pmap{};
    pmap.physical_layers  = kLayers;
    pmap.allow_raw_u32    = true;
    pmap.raw_u32_layers   = kLayers;
    pmap.raw_u32_n_expert = kExperts;
    pol.set_profile_layer_map(pmap);

    // 3a. Valid NCEPROF1 profile still loads cleanly on DS4 policy.
    {
        maya::exec::NcExpertProfile np{};
        np.n_layer  = kLayers;
        np.n_expert = kExperts;
        np.counts.assign(static_cast<size_t>(kLayers) * kExperts, 0ull);
        np.counts[5u * kExperts + 77u] = 9999ull;
        const auto nce_path = tmp.path / "valid.nc_eprof";
        require(maya::exec::save_nceprof1_file(nce_path.string(), np), "save_nceprof1_file failed");
        const auto sc = pol.load_profile(nce_path.string());
        require(sc[5u * kExperts + 77u] == 9999ull, "NCEPROF1 score mismatch on DS4 policy");

        // Corrupt CRC byte in NCEPROF1 must still throw.
        std::ifstream in(nce_path, std::ios::binary);
        std::vector<uint8_t> bad_nce((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        bad_nce.back() ^= 0xffu;
        const auto bad_nce_path = tmp.path / "corrupt.nc_eprof";
        write_bytes(bad_nce_path, bad_nce.data(), bad_nce.size());
        require_throws([&]() { (void) pol.load_profile(bad_nce_path.string()); },
                       "corrupt NCEPROF1 must be rejected on DS4 policy");
    }

    // 3b. Valid text q4-expert-profile still loads cleanly on DS4 policy.
    {
        const auto txt_path = tmp.path / "valid.txt";
        std::string txt = "q4-expert-profile 40 384\n2 11 4321\n39 383 8765\n";
        write_bytes(txt_path, txt.data(), txt.size());
        const auto sc = pol.load_profile(txt_path.string());
        require(sc[2u * kExperts + 11u] == 4321ull, "text profile layer 2 expert 11 mismatch");
        require(sc[39u * kExperts + 383u] == 8765ull, "text profile layer 39 expert 383 mismatch");

        // Corrupt text header padded to exact 61,440 B must NOT be misread as raw uint32!
        std::string bad_txt = "q4-expert-profile BAD_HEADER\n";
        bad_txt.resize(61440u, ' ');
        const auto bad_txt_path = tmp.path / "corrupt_padded_text.txt";
        write_bytes(bad_txt_path, bad_txt.data(), bad_txt.size());
        require_throws([&]() { (void) pol.load_profile(bad_txt_path.string()); },
                       "corrupt text profile padded to 61,440 B must be rejected");
    }

    // 3c. DS4 40x384 raw profiles accept (40 + k) x 384 uint32 for k in {0, 1, 2, 3, 4}
    //     (61,440, 62,976, 64,512, 66,048, 67,584 B), mapping trunk rows 0..39 (#2465).
    for (uint32_t extra_k = 0u; extra_k <= 4u; ++extra_k) {
        const uint32_t n_rows = 40u + extra_k;
        std::vector<uint32_t> raw_k(static_cast<size_t>(n_rows) * kExperts, 1u);
        raw_k[7u * kExperts + 42u]  = 7700u + extra_k;
        raw_k[39u * kExperts + 383u] = 9900u + extra_k;
        const auto p_k = tmp.path / ("raw_" + std::to_string(n_rows) + "x384.bin");
        write_bytes(p_k, raw_k.data(), raw_k.size() * sizeof(uint32_t));

        const auto sc = pol.load_profile(p_k.string());
        require(sc[7u * kExperts + 42u] == 7700ull + extra_k,
                std::to_string(n_rows) + "x384 raw profile must map trunk row 7 expert 42");
        require(sc[39u * kExperts + 383u] == 9900ull + extra_k,
                std::to_string(n_rows) + "x384 raw profile must map trunk row 39 expert 383");

        maya::policy::Ds4ExpertProfile dp{};
        require(maya::policy::load_ds4_expert_profile_file(p_k.string(), 40u, kExperts, dp) && dp.valid(),
                "load_ds4_expert_profile_file must accept " + std::to_string(n_rows) + "x384");
        require(dp.count_at(7u, 42u) == 7700ull + extra_k && dp.count_at(39u, 383u) == 9900ull + extra_k,
                "load_ds4_expert_profile_file trunk row mapping mismatch for " + std::to_string(n_rows) + "x384");
    }

    // 3c-2. Non-DS4 raw geometry requires explicit raw_u32_extra_layers for trailing rows.
    {
        maya::exec::ExpertPoolPolicy non_ds4_pol;
        constexpr uint32_t kNonDs4L = 16u, kNonDs4E = 128u;
        for (uint32_t il = 0u; il < kNonDs4L; ++il) {
            non_ds4_pol.add_group({il, kNonDs4E, 1024u, 1u, 0u});
        }
        maya::exec::ExpertPoolPolicy::ProfileLayerMap npm{};
        npm.physical_layers  = kNonDs4L;
        npm.allow_raw_u32    = true;
        npm.raw_u32_layers   = kNonDs4L;
        npm.raw_u32_n_expert = kNonDs4E;
        non_ds4_pol.set_profile_layer_map(npm);

        std::vector<uint32_t> raw17(17u * kNonDs4E, 2u);
        raw17[3u * kNonDs4E + 5u] = 555u;
        const auto p17 = tmp.path / "raw_17x128.bin";
        write_bytes(p17, raw17.data(), raw17.size() * sizeof(uint32_t));
        require_throws([&]() { (void) non_ds4_pol.load_profile(p17.string()); },
                       "non-DS4 17x128 raw profile must be rejected when raw_u32_extra_layers == 0");

        npm.raw_u32_extra_layers = 2u;
        non_ds4_pol.set_profile_layer_map(npm);
        const auto sc17 = non_ds4_pol.load_profile(p17.string());
        require(sc17[3u * kNonDs4E + 5u] == 555ull, "non-DS4 17x128 raw profile accepted when extra=2");
    }

    // 3d. Wrong sizes and corrupt files must all be rejected cleanly (#2465).
    const std::vector<size_t> bad_sizes = {
        0u,
        16u,
        39u * kExperts * 4u,   // 39 layers (too few: 59,904 B)
        45u * kExperts * 4u,   // 45 layers (exceeds max extra=4: 69,120 B)
        40u * 256u * 4u,       // wrong expert width
        61439u,                // truncated by 1 byte
        61436u,                // truncated by 1 uint32
        61444u,                // oversized by 1 uint32
        66052u,                // 43x384 + 1 trailing uint32 (malformed)
    };
    for (size_t sz : bad_sizes) {
        std::vector<uint8_t> buf(sz, 0x2au);
        const auto p = tmp.path / ("bad_" + std::to_string(sz) + ".bin");
        write_bytes(p, buf.data(), buf.size());
        require_throws([&]() { (void) pol.load_profile(p.string()); },
                       "bad raw size " + std::to_string(sz) + " B must be rejected");
        maya::policy::Ds4ExpertProfile dp{};
        require(!maya::policy::load_ds4_expert_profile_file(p.string(), 40u, kExperts, dp),
                "load_ds4_expert_profile_file must reject bad raw size " + std::to_string(sz) + " B");
    }

    // 3e. Live ExpertPool::finalize: auto-discovered bad profile warns & falls back; explicit throws!
    {
        std::vector<uint8_t> bad(61439u, 0x11u);
        const auto bad_path = tmp.path / "truncated.bin";
        write_bytes(bad_path, bad.data(), bad.size());

        constexpr uint32_t kCols = 32u, kRows = 4u;
        const size_t slice_b = static_cast<size_t>(kRows) * kCols * sizeof(float);
        std::vector<uint8_t> wb(static_cast<size_t>(kExperts) * slice_b, 0u);
        q4::gguf_tensor t{};
        t.name   = "blk.0.ffn_down_exps.weight";
        t.type   = q4::T_F32;
        t.n_dims = 3;
        t.ne[0]  = kCols;
        t.ne[1]  = kRows;
        t.ne[2]  = kExperts;
        t.data   = wb.data();
        t.nbytes = wb.size();

        MinimalPoolDevOps dev_ops(64ull << 20, 64ull << 20);
        q4_launch launch{};
        launch.dev = 0;

        maya::exec::ExpertPool auto_pool;
        auto_pool.set_profile_layer_map(pmap);
        (void) auto_pool.register_group(0u, kExperts, {&t});
        auto_pool.finalize(dev_ops, 0, launch, 0ull, bad_path.string(), 4ull * slice_b, 0ull,
                           {}, {}, nullptr, /*profile_is_auto=*/true, /*disable_ram_tier=*/true);
        // Fallback uses deterministic expert-ID order (0..3 in VRAM).
        require(auto_pool.is_vram_resident(0u, 0u), "auto fallback should place expert 0 in VRAM");
        auto_pool.release();

        maya::exec::ExpertPool explicit_pool;
        explicit_pool.set_profile_layer_map(pmap);
        (void) explicit_pool.register_group(0u, kExperts, {&t});
        require_throws([&]() {
            explicit_pool.finalize(dev_ops, 0, launch, 0ull, bad_path.string(), 4ull * slice_b, 0ull,
                                   {}, {}, nullptr, /*profile_is_auto=*/false, /*disable_ram_tier=*/true);
        }, "explicit bad raw profile must throw from ExpertPool::finalize");
        explicit_pool.release();
    }

    (void) bundled;
}

void test_sqrtf_ieee754_semantics() {
    volatile float inputs[] = {0.0f, -0.0f, 1.0f, 2.0f, 9.0f, 1.0e-30f, 1.0e30f};
    const float expected[]  = {0.0f, -0.0f, 1.0f, 1.4142135623730950488f, 3.0f, 1.0e-15f, 1.0e15f};
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
        const float got = std::sqrt(static_cast<float>(inputs[i]));
        if (i == 1) {
            require(got == 0.0f && std::signbit(got), "sqrtf(-0.0f) must preserve -0.0f");
        } else {
            require(std::fabs(got - expected[i]) <= expected[i] * 1e-6f, "sqrtf numeric accuracy");
        }
    }
    volatile float neg = -1.0f;
    require(std::isnan(std::sqrt(static_cast<float>(neg))), "sqrtf(-1.0f) must be NaN");
    volatile float pinf = std::numeric_limits<float>::infinity();
    require(std::isinf(std::sqrt(static_cast<float>(pinf))) && !std::signbit(std::sqrt(static_cast<float>(pinf))),
            "sqrtf(+inf) must be +inf");
}

}  // namespace

int main() {
    try {
        const auto bundled = find_repo_ds4_profile();
        test_bundled_ds4_profile_policy_and_live_pool(bundled);
        test_global_layer_mapping_subrange_and_stage_split(bundled);
        test_nceprof1_text_and_rejections(bundled);
        test_sqrtf_ieee754_semantics();
        std::cout << "ds4_raw_profile_test: ALL PASS (bundled=" << bundled.string() << ")\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
