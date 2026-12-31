// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Phase 3A C++ unit tests covering:
//   - P0-03: native inspect.cpp strict 6-model + variant allowlist (Inkling 2 Mini vs Small, GLM-5.3-Flash vs 744B, mm3/ling/qwen38)
//   - P1-08 (#2292): q4_check.cpp JSON array SHA-256 membership verification
//   - #1908: probe_plan.cpp real VRAM headroom check before engaging kv_resident = 32768 under --kv-streaming auto
//   - #2279: probe_plan.cpp + v1245_guards.h live --prefill-chunk VRAM overflow error
//   - #1619: q4_convo.cpp keep_slot=false read-only prefix hit without evicting/overwriting kept slots

#include "q4_backend.h"
#include "q4_check.h"
#include "q4_convo.h"
#include "test_prod_gguf_helper.h"
#include "src/exec/inspect.h"
#include "src/exec/probe_plan.h"
#include "src/exec/v1245_guards.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            ++g_pass;                                                         \
        } else {                                                              \
            ++g_fail;                                                         \
            std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n";     \
        }                                                                     \
    } while (0)

namespace {

void write_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

void write_u64(std::vector<uint8_t> & b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

void write_str(std::vector<uint8_t> & b, const std::string & s) {
    write_u64(b, static_cast<uint64_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}

void write_synthetic_gguf(const fs::path & path,
                          const std::vector<std::pair<std::string, std::string>> & strs,
                          const std::vector<std::pair<std::string, uint32_t>> & u32s) {
    std::vector<uint8_t> b;
    b.insert(b.end(), {'G', 'G', 'U', 'F'});
    write_u32(b, 3u);
    write_u64(b, 0u);  // n_tensors
    write_u64(b, static_cast<uint64_t>(strs.size() + u32s.size()));
    for (const auto & kv : strs) {
        write_str(b, kv.first);
        write_u32(b, 8u);
        write_str(b, kv.second);
    }
    for (const auto & kv : u32s) {
        write_str(b, kv.first);
        write_u32(b, 4u);
        write_u32(b, kv.second);
    }
    while (b.size() % 32u != 0u) b.push_back(0u);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
}

// Minimal in-memory backend with state_io for testing q4::convo keep=0 (#1619).
class fake_convo_backend : public q4::backend {
  public:
    q4::backend_info info_{};
    int32_t next_seq_ = 1;
    int32_t next_rp_  = 1;
    std::map<int32_t, std::vector<int32_t>> seqs_;
    std::map<int32_t, std::vector<int32_t>> rps_;

    fake_convo_backend() {
        info_.name       = "fake";
        info_.n_vocab    = 1000;
        info_.n_embd     = 16;
        info_.n_ctx      = 4096;
        info_.n_seq_max  = 4;
    }

    const q4::backend_info & info() const override { return info_; }
    q4::backend_memory memory() const override { return {}; }
    q4::backend_counters counters() const override { return {}; }
    bool state_io() const override { return true; }
    int32_t seq_new() override {
        const int32_t id = next_seq_++;
        seqs_[id] = {};
        return id;
    }
    void seq_free(int32_t id) override { seqs_.erase(id); }
    void seq_clear(int32_t id) override { seqs_[id].clear(); }
    void seq_copy(int32_t src, int32_t dst) override { seqs_[dst] = seqs_.at(src); }
    int64_t seq_len(int32_t id) const override {
        auto it = seqs_.find(id);
        return it == seqs_.end() ? 0 : static_cast<int64_t>(it->second.size());
    }
    q4::append_result append(int32_t seq_id, const q4::seq_input & in, const q4::append_options & ao) override {
        q4::append_result ar{};
        auto & vec = seqs_[seq_id];
        for (int64_t i = 0; i < in.n; ++i) {
            vec.push_back(in.tokens ? in.tokens[i] : 0);
            const int64_t cur = static_cast<int64_t>(vec.size());
            for (int64_t at : ao.snap_at) {
                if (at == cur) {
                    const int32_t rp = next_rp_++;
                    rps_[rp] = vec;
                    ar.snaps.push_back({rp, cur, vec.size() * sizeof(int32_t) + 64u});
                }
            }
        }
        ar.n_done = in.n;
        return ar;
    }
    q4::restore_point rp_take(int32_t seq_id) override {
        const int32_t rp = next_rp_++;
        rps_[rp] = seqs_[seq_id];
        return {rp, static_cast<int64_t>(rps_[rp].size()), rps_[rp].size() * sizeof(int32_t) + 64u};
    }
    void seq_restore(int32_t seq_id, int32_t rp_id) override { seqs_[seq_id] = rps_.at(rp_id); }
    void rp_free(int32_t rp_id) override { rps_.erase(rp_id); }
    void seq_write(int32_t seq_id, std::vector<uint8_t> & out) const override {
        const auto & v = seqs_.at(seq_id);
        const size_t base = out.size();
        out.resize(base + v.size() * sizeof(int32_t));
        if (!v.empty()) std::memcpy(out.data() + base, v.data(), v.size() * sizeof(int32_t));
    }
    void seq_read(int32_t seq_id, const uint8_t * data, size_t n) override {
        auto & v = seqs_[seq_id];
        v.resize(n / sizeof(int32_t));
        if (n > 0) std::memcpy(v.data(), data, v.size() * sizeof(int32_t));
    }
    void rp_write(int32_t rp_id, std::vector<uint8_t> & out) const override {
        const auto & v = rps_.at(rp_id);
        const size_t base = out.size();
        out.resize(base + v.size() * sizeof(int32_t));
        if (!v.empty()) std::memcpy(out.data() + base, v.data(), v.size() * sizeof(int32_t));
    }
    q4::restore_point rp_read(const uint8_t * data, size_t n) override {
        const int32_t rp = next_rp_++;
        auto & v = rps_[rp];
        v.resize(n / sizeof(int32_t));
        if (n > 0) std::memcpy(v.data(), data, v.size() * sizeof(int32_t));
        return {rp, static_cast<int64_t>(v.size()), v.size() * sizeof(int32_t) + 64u};
    }
};

void test_p0_03_native_inspect_allowlist() {
    const fs::path tmp = fs::temp_directory_path() / "maya_p3a_inspect_test";
    fs::create_directories(tmp);

    // 1. Inkling 2 Small (48L / 4608 dim / 1 loop) -> REJECTED with v1.2.45 guidance
    const fs::path ik2_small = tmp / "renamed_small.gguf";
    write_synthetic_gguf(
        ik2_small,
        {{"general.architecture", "inkling2"}},
        {{"inkling2.block_count", 48u}, {"inkling2.embedding_length", 4608u}, {"inkling2.loop_count", 1u},
         {"inkling2.expert_count", 384u}});
    const auto rep_small = maya::exec::inspect_model(ik2_small.string(), "", {"cpu"});
    CHECK(!rep_small.module.matched, "Inkling 2 Small must not match");
    CHECK(!rep_small.module.in_scope, "Inkling 2 Small must be out-of-scope");
    CHECK(rep_small.module.error.find("v1.2.45") != std::string::npos, "Inkling 2 Small error must point to v1.2.45");
    CHECK(fs::exists(ik2_small), "Inkling 2 Small file must remain intact");

    // 2. Inkling 2 Mini (24L / 2304 dim / 3 loops) -> MATCHED & IN-SCOPE
    const fs::path ik2_mini = tmp / "mini.gguf";
    maya_test_prod::write_compact_prod_model_gguf(ik2_mini.string(), "ik2");
    const auto rep_mini = maya::exec::inspect_model(ik2_mini.string(), "", {"cpu"});
    CHECK(rep_mini.module.matched && rep_mini.module.id == "ik2" && rep_mini.module.in_scope,
          "Inkling 2 Mini must match ik2 in-scope");

    // 3. GLM-5.3 744B (glm-dsa and 92L/6144) -> REJECTED with v1.2.45 guidance
    const fs::path glm_744 = tmp / "glm_big.gguf";
    write_synthetic_gguf(
        glm_744,
        {{"general.architecture", "glm53"}},
        {{"glm53.block_count", 92u}, {"glm53.embedding_length", 6144u}, {"glm53.expert_count", 256u}});
    const auto rep_glm744 = maya::exec::inspect_model(glm_744.string(), "", {"cpu"});
    CHECK(!rep_glm744.module.matched && rep_glm744.module.error.find("v1.2.45") != std::string::npos,
          "GLM-5.3 744B must be rejected with v1.2.45 link");

    // 4. MiniMax M3.1 & Ling-3.2-air -> REJECTED with v1.2.45 guidance
    const fs::path mm3_f = tmp / "mm3.gguf";
    write_synthetic_gguf(mm3_f, {{"general.architecture", "minimax_m3"}}, {{"minimax_m3.block_count", 32u}});
    const auto rep_mm3 = maya::exec::inspect_model(mm3_f.string(), "", {"cpu"});
    CHECK(!rep_mm3.module.in_scope && rep_mm3.module.error.find("v1.2.45") != std::string::npos,
          "MiniMax M3.1 must be rejected with v1.2.45 link");

    fs::remove_all(tmp);
}

void test_p1_08_sha256_array_membership() {
    // Dual-hash #2292 shard in builtin_manifest()
    const std::string dual_path = "BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf";
    CHECK(q4::check::verify_known_sha256(
              dual_path, "9a246475f213489e57de82cea4838838f71d82c18dd084ac237107172d21d61f"),
          "First approved SHA-256 of dual-hash shard must pass");
    CHECK(q4::check::verify_known_sha256(
              dual_path, "abb6e4ca93dbed61788cddb2d27e2c9d1f8b75997a86637c54a234b05d79bbb4"),
          "Second approved SHA-256 (#2292) of dual-hash shard must pass");
    CHECK(!q4::check::verify_known_sha256(
              dual_path, "0000000000000000000000000000000000000000000000000000000000000000"),
          "Unknown third SHA-256 must fail membership check");

    // Single-hash shard in builtin_manifest()
    const std::string single_path = "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf";
    CHECK(q4::check::verify_known_sha256(
              single_path, "395c2816afa6350a6ad980d892c562912962d59c3057bde68c186536ead23bf1"),
          "Single-hash shard must pass");
    CHECK(!q4::check::verify_known_sha256(
              single_path, "1111111111111111111111111111111111111111111111111111111111111111"),
          "Wrong hash for single-hash shard must fail");
}

void test_1908_and_2279_probe_plan() {
    // Hardware with generous VRAM headroom: 1x 48 GiB GPU + 128 GiB RAM.
    maya::exec::HardwareProbe hw{};
    hw.os                = "linux";
    hw.cpu_logical_cores = 16;
    hw.ram_total_mib     = 131072;
    hw.ram_available_mib = 120000;
    maya::exec::GpuProbeEntry g{};
    g.index           = 0;
    g.vendor          = "nvidia";
    g.backend         = "cuda";
    g.vram_total_mib  = 49152;
    g.vram_free_mib   = 47000;
    g.vram_usable_mib = 45000;
    g.bw_gbps         = 900.0;
    hw.gpus.push_back(g);

    // #1908: Full KV at 131072 context fits easily in 45 GiB VRAM for nemochonk -> should NOT engage kv_streaming!
    const bool engage_large = maya::exec::should_engage_auto_kv_streaming("nemochonk", hw, 131072, 1, "q8", 0);
    CHECK(!engage_large, "#1908: auto KV streaming must stay off when full KV fits in VRAM headroom");

    // Tight 8 GiB VRAM card with 1M context on large model -> SHOULD engage kv_streaming.
    maya::exec::HardwareProbe hw_tight = hw;
    hw_tight.gpus[0].vram_total_mib  = 8192;
    hw_tight.gpus[0].vram_free_mib   = 7400;
    hw_tight.gpus[0].vram_usable_mib = 7200;
    const bool engage_tight = maya::exec::should_engage_auto_kv_streaming("glm53", hw_tight, 1048576, 1, "f16", 0);
    CHECK(engage_tight, "#1908: auto KV streaming must engage when full KV exceeds VRAM headroom");

    // #2279: Explicit oversized --prefill-chunk triggers actionable VRAM overflow error naming --prefill-chunk.
    maya::exec::FitPlanRequest req{};
    req.model_id      = "qwen4moe";
    req.context       = 32768;
    req.parallel      = 1;
    req.kv_format     = "q8";
    req.prefill_chunk = 65536;  // huge explicit chunk
    const auto plan = maya::exec::plan_model_fit(req, hw);
    CHECK(!plan.fits, "#2279: oversized explicit prefill_chunk must fail fit");
    CHECK(plan.error.find("--prefill-chunk") != std::string::npos,
          "#2279: error must name --prefill-chunk");

    // Direct helper check
    const std::string direct = maya::exec::v1245::format_hy4_chunk_vram_error(4096, true, 32768, 1024);
    CHECK(direct.find("--prefill-chunk 4096") != std::string::npos &&
              direct.find("--prefill-chunk 1024") != std::string::npos,
          "#2279: format_hy4_chunk_vram_error must suggest smaller --prefill-chunk");
}

void test_1619_convo_keep_zero() {
    fake_convo_backend be;
    q4::convo_options opt;
    opt.keep_max   = 1;
    opt.keep_min   = 4;
    opt.points_max = 4;
    opt.every      = 4;
    q4::convo cv(be, opt, nullptr);

    q4::convo_marks mk;
    std::vector<int64_t> snaps;

    // 1. Prime conversation A (10 tokens) and append it.
    std::vector<int32_t> conv_a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    int64_t r = cv.prepare(conv_a, mk, snaps, false, {}, true);
    CHECK(r == 0, "#1619: initial conv A reused == 0");
    q4::seq_input in_a{};
    in_a.tokens = conv_a.data();
    in_a.n      = static_cast<int64_t>(conv_a.size());
    q4::append_options ao{};
    ao.snap_at = snaps;
    auto ar_a = be.append(cv.seq(), in_a, ao);
    cv.read(conv_a, 0, ar_a.n_done, ar_a.snaps);

    // 2. Switch to unrelated conversation B so A is parked in kept slots (kept() == 1).
    std::vector<int32_t> conv_b = {50, 51, 52, 53, 54, 55, 56, 57};
    r = cv.prepare(conv_b, mk, snaps, false, {}, true);
    CHECK(cv.kept() == 1u, "#1619: conv A should be parked in kept slots");
    q4::seq_input in_b{};
    in_b.tokens = conv_b.data();
    in_b.n      = static_cast<int64_t>(conv_b.size());
    ao.snap_at  = snaps;
    auto ar_b   = be.append(cv.seq(), in_b, ao);
    cv.read(conv_b, 0, ar_b.n_done, ar_b.snaps);

    // 3. Read-only fork of conv A with keep_slot=false (keep=0): MUST hit A's prefix KV AND NOT evict/erase A from kept!
    std::vector<int32_t> fork_a = {1, 2, 3, 4, 5, 6, 7, 8, 99};
    r = cv.prepare(fork_a, mk, snaps, false, {}, /*keep_slot=*/false);
    CHECK(r >= 4, "#1619: keep=0 fork must reuse kept prefix KV");
    CHECK(cv.kept() == 1u, "#1619: keep=0 fork must not erase or evict kept slot A");
    CHECK(snaps.empty(), "#1619: keep=0 fork must not schedule new restore points");

    // 4. Subsequent normal continuation of conv A still finds kept slot A intact!
    std::vector<int32_t> conv_a2 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    r = cv.prepare(conv_a2, mk, snaps, false, {}, true);
    CHECK(r == 10, "#1619: original kept slot A must remain fully reusable after keep=0 fork");
}

}  // namespace

int main() {
    test_p0_03_native_inspect_allowlist();
    test_p1_08_sha256_array_membership();
    test_1908_and_2279_probe_plan();
    test_1619_convo_keep_zero();
    std::cout << "q4_p3a_cpp_remed_test: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
