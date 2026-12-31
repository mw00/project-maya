// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
//
// H31: v1.2.44 bugfixes & hardening test suite (CPU + live q4_os / q4_threads).
// Covers #2251, #2250, #2247, #2261, #2031, #2062, #1935, #2113.

#include "q4_os.h"
#include "q4_threads.h"
#include "src/exec/v1244_guards.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) {
        throw std::runtime_error("q4_h31_v1244_fixes FAIL: " + msg);
    }
}

void set_env_var(const char *k, const char *v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v != nullptr) {
        ::setenv(k, v, 1);
    } else {
        ::unsetenv(k);
    }
#endif
}

float cand_separate(float d, float g, float delta) {
    return (d * g) + (d * delta);
}

float cand_fused(float d, float g, float delta) {
    return std::fma(d, g + delta, 0.0f);
}

void test_2251_tp_sffe() {
    using namespace maya::exec::v1244;
    // Mixed layers: one split small, one wider, one unsplit.
    std::vector<TpFfeLayer> layers = {
        {false, 64, 4},
        {false, 128, 3},
    };
    const int w1 = tp_unit_max_ffe(2048, layers, /*w=*/2);
    // layer0: 4*2*64=512; layer1: 3*2*128=768 -> max=768, rounded to 64 -> 768.
    require(w1 == 768, "tp_unit_max_ffe expected 768, got " + std::to_string(w1));

    // Exact bn override on matching tp_ex_bv.
    const int w2 = tp_unit_max_ffe(2048, {{false, 64, 1}}, /*w=*/4, /*tp_ex_bv=*/64, /*bn=*/5);
    require(w2 == 320, "tp_unit_max_ffe exact bn expected 320");

    // Unsplit layer forces full n_ff_exp.
    layers.push_back({true, 64, 1});
    require(tp_unit_max_ffe(2048, layers, 1) == 2048, "unsplit layer must yield full n_ff_exp");
}

void test_2250_attn_flash_guard() {
    using namespace maya::exec::v1244;
    // FP32 prompt path with 32 heads enables all 3 flash flags.
    auto ok = attn_prompt_flash_flags(true, false, true, false, false, 32, 1, false, false);
    require(ok.fl_on && ok.fl_dense && ok.fl_swa, "FP32 32-head prompt must allow flash");

    // When attn_f16_ok is true, ALL flash flags MUST be gated off (qcat/o hold uint16_t halfs!).
    auto f16 = attn_prompt_flash_flags(true, false, true, false, true, 32, 1, true, true);
    require(!f16.fl_on && !f16.fl_dense && !f16.fl_swa, "attn_f16_ok must gate off all FP32 flash flags");

    // When attn_fp8_ok is true, ALL flash flags MUST be gated off.
    auto fp8 = attn_prompt_flash_flags(true, false, true, true, false, 32, 1, true, true);
    require(!fp8.fl_on && !fp8.fl_dense && !fp8.fl_swa, "attn_fp8_ok must gate off all FP32 flash flags");

    // Indexed-attention chunk straddling top pool boundary.
    require(attn_chunk_straddles_ix_top(500, 64, 32, 16), "chunk straddling top pool must return true");
    require(!attn_chunk_straddles_ix_top(0, 64, 32, 16), "chunk wholly inside top pools must return false");
    require(!attn_chunk_straddles_ix_top(600, 64, 32, 16), "chunk wholly past top pools must return false");
}

void test_2031_rdna4_pf() {
    using namespace maya::exec::v1244;
    require(parse_rdna_pf_env(nullptr) == 6, "unset -> auto(6)");
    require(parse_rdna_pf_env("auto") == 6, "auto -> 6");
    require(parse_rdna_pf_env("0") == 0, "0 -> disabled");
    require(parse_rdna_pf_env("3") == 3, "3 -> explicit 3");

    // RDNA 4 (gfx1200 / gfx1201): auto disabled, explicit opt-in honored.
    require(select_rdna_iq1_pf_mode(6, "gfx1201") == 0, "RDNA 4 auto must be disabled");
    require(select_rdna_iq1_pf_mode(6, "gfx1200") == 0, "RDNA 4 gfx1200 auto must be disabled");
    require(select_rdna_iq1_pf_mode(2, "gfx1201") == 2, "RDNA 4 explicit opt-in must be honored");
    // RDNA 3 (gfx1100): auto enabled.
    require(select_rdna_iq1_pf_mode(6, "gfx1100") == 6, "RDNA 3 auto must stay enabled");
    // Non-RDNA: disabled.
    require(select_rdna_iq1_pf_mode(6, "sm_120") == 0, "CUDA sm_120 must disable RDNA path");
}

void test_2062_topk_merge_lds() {
    using namespace maya::exec::v1244;
    // HIP 64 KiB LDS with 8 bytes/item (float score + int32 idx) -> ~8064 items (> 4096, NOT clamped!).
    const int32_t k_hip64 = topk_merge_max_k(65536u, 8u, 1024u);
    require(k_hip64 > 4096 && k_hip64 <= 8064, "HIP 64 KiB LDS must exceed 4096 clamp, got " + std::to_string(k_hip64));
    // 48 KiB LDS -> ~5952 items.
    const int32_t k_48 = topk_merge_max_k(49152u, 8u, 1024u);
    require(k_48 > 4096 && k_48 < k_hip64, "48 KiB LDS must scale proportionally");
}

void test_1935_mtp_lockout_probe() {
    using namespace maya::exec::v1244;
    MtpLockoutGuard g;
    g.floor_rate = 0.25f;
    require(g.lockout_probe == 16, "kMtpLockoutProbe must default to 16");
    // Repeated 0% acceptance drives EMA below floor -> lockout.
    for (int i = 0; i < 10; ++i) {
        g.record_outcome(0, 4);
    }
    require(g.locked_out, "0% acceptance must engage lockout");
    // Must skip exactly 16 steps, then issue a bounded probe on step 17.
    for (int s = 0; s < kMtpLockoutProbe; ++s) {
        require(!g.should_draft(), "expected skip during lockout cooldown at step " + std::to_string(s));
    }
    require(g.should_draft(), "must issue bounded probe after kMtpLockoutProbe=16 skipped steps");
    require(g.probes_issued == 1, "probes_issued should be 1");
    // Recovery on successful probe unlocks immediately.
    g.record_outcome(3, 4);
    require(!g.locked_out && g.should_draft(), "good probe outcome must clear lockout");
}

void test_2247_expert_direct_env() {
    const std::string tmp = "/tmp/maya_h31_direct_test.bin";
    {
        std::ofstream f(tmp, std::ios::binary);
        std::vector<char> buf(8192, 0x33);
        f.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }
    set_env_var("MAYA_EXPERT_DIRECT", "0");
    try {
        q4::os::direct_options opt{};
        opt.direct = true;
        q4::os::direct_file df(tmp, opt);
        require(!df.direct(), "MAYA_EXPERT_DIRECT=0 must disable O_DIRECT and open buffered");
        require(df.fallback_reason().find("MAYA_EXPERT_DIRECT=0") != std::string::npos,
                "fallback reason must cite MAYA_EXPERT_DIRECT=0");
        std::vector<uint8_t> out(4096, 0);
        df.read(out.data(), out.size(), 0);
        require(out[0] == 0x33 && out[4095] == 0x33, "buffered read data mismatch");
    } catch (...) {
        set_env_var("MAYA_EXPERT_DIRECT", nullptr);
        std::remove(tmp.c_str());
        throw;
    }
    set_env_var("MAYA_EXPERT_DIRECT", nullptr);
    std::remove(tmp.c_str());
}

void test_2113_concurrent_thread_pool() {
    q4::thread_pool pool(4);
    constexpr int kCallers = 8;
    constexpr int kIters   = 40;
    std::atomic<int64_t> total{0};
    std::vector<std::thread> callers;
    callers.reserve(kCallers);
    for (int c = 0; c < kCallers; ++c) {
        callers.emplace_back([&, c]() {
            for (int it = 0; it < kIters; ++it) {
                std::atomic<int64_t> local{0};
                pool.parallel_for(256, [&](int64_t b, int64_t e) {
                    int64_t s = 0;
                    for (int64_t i = b; i < e; ++i) s += (i + 1);
                    local.fetch_add(s, std::memory_order_relaxed);
                });
                require(local.load() == 256 * 257 / 2, "concurrent parallel_for sum corrupted");
                total.fetch_add(1, std::memory_order_relaxed);
                (void) c;
            }
        });
    }
    for (auto &t : callers) t.join();
    require(total.load() == kCallers * kIters, "concurrent parallel_for lost iterations");
}

void test_2261_iq1m_halfway() {
    using namespace maya::exec::v1244;
    require(iq1m_halfway_disambiguate(cand_separate, false), "separate rounding check");
    require(iq1m_halfway_disambiguate(cand_fused, true), "fused rounding check");
}

}  // namespace

int main() {
    try {
        test_2251_tp_sffe();
        test_2250_attn_flash_guard();
        test_2031_rdna4_pf();
        test_2062_topk_merge_lds();
        test_1935_mtp_lockout_probe();
        test_2247_expert_direct_env();
        test_2113_concurrent_thread_pool();
        test_2261_iq1m_halfway();
        std::cout << "q4_h31_v1244_fixes: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
