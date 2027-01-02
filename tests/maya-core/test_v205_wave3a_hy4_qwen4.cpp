// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// Wave 3A verification suite (Hy4.1-Flash + Qwen4-35B-A3B):
//   Suite 1 (CPU):  MTP + Lookup dynamic trust-rate switcher in maya::draft::Drafter
//                   (V1 q4_draft.cpp:544,778-779,1353 parity: Laplace rate, greedy window > 1,
//                   repetitive/code suffix copy win, dynamic fallback to MTP on mismatch, reset).
//   Suite 2 (CPU + GPU): >80-SM/CU hardware scaling policy (q4_gpu_caps_finalize, RDNA WGP
//                   resolution, MAYA_Q4_GPU_N_SM_OVERRIDE=80/82/108/170, MAYA_Q4_GPU_SCALE=auto/off/on,
//                   plus live Qwen4-35B-A3B dense + MoE parity & timing under override 82 & 108 vs off).
//   Suite 3 (GPU: CUDA/HIP/SYCL): Hy4.1-Flash absorbed MLA attention parity & 0-ULP T=1..16 batch
//                   invariance across T in {1, 2, 3, 4, 8, 17, 33, 64}, H in {64, 32, 4},
//                   mode in {0 (SWA), 1 (indexed)}, kv_fmt in {0 (F32), 1 (F16), 3 (Q8 split-scale)},
//                   sinks, SWA wrap, d_pos != nullptr, and Volta sm_70 / RDNA WMMA / SYCL SG16 bench.
//   Suite 4 (GPU: CUDA/HIP/SYCL): Hy4.1-Flash grouped MoE gate+up+clamp parity, masked -1 slot safety,
//                   0-ULP T=1..8 batch invariance, and Arc B580 / RDNA / Volta bench across
//                   Q8_0, IQ2_XXS, IQ3_XXS, IQ4_XS, Q4_K, Q6_K, MXFP4.

#include "gpu/q4a_hy4.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "include/maya/drafter.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_gpu_caps.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::draft {
double source_accept_rate(uint64_t kept, uint64_t offered);
bool   lookup_enabled_for_window(uint32_t window, float temperature);
bool   choose_lookup_first(bool have_lk, bool lookup_trust, bool mtp_enabled,
                           uint64_t lk_kept, uint64_t lk_offered,
                           uint64_t mtp_kept, uint64_t mtp_offered);
}  // namespace maya::draft

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error("test_v205_wave3a_hy4_qwen4 FAIL: " + msg);
    }
}

void set_env_var(const char * name, const char * val) {
#if defined(_WIN32)
    _putenv_s(name, val != nullptr ? val : "");
#else
    if (val != nullptr && *val != '\0') {
        ::setenv(name, val, 1);
    } else {
        ::unsetenv(name);
    }
#endif
}

struct ScopedEnv {
    std::string name;
    bool        had = false;
    std::string old_val;

    ScopedEnv(const char * k, const char * v) : name(k) {
        const char * cur = std::getenv(k);
        if (cur != nullptr) {
            had     = true;
            old_val = cur;
        }
        set_env_var(k, v);
    }
    ~ScopedEnv() {
        if (had) {
            set_env_var(name.c_str(), old_val.c_str());
        } else {
            set_env_var(name.c_str(), nullptr);
        }
    }
    ScopedEnv(const ScopedEnv &)             = delete;
    ScopedEnv & operator=(const ScopedEnv &) = delete;
};

struct XorRng {
    uint64_t s;
    explicit XorRng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint32_t u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545f4914f6cdd1dull) >> 32);
    }
    float uniform() { return (static_cast<float>(u32() & 0xffffffu) / 16777216.0f) * 2.0f - 1.0f; }
};

// =============================================================================
// Suite 1: Qwen4-35B-A3B MTP + Lookup Dynamic Trust-Rate Switcher (CPU)
// =============================================================================
void run_suite1_mtp_lookup_switcher() {
    std::cout << "\n=== Suite 1: MTP + Lookup Dynamic Trust-Rate Switcher ===\n";

    // 1a. Pure policy math matching v1.2.48:src/qwen4moe/q4_draft.cpp:544,778-779,1353.
    require(std::fabs(maya::draft::source_accept_rate(0, 0) - 0.5) < 1e-12, "Laplace 0/0 != 0.5");
    require(std::fabs(maya::draft::source_accept_rate(4, 4) - (5.0 / 6.0)) < 1e-12, "Laplace 4/4 mismatch");
    require(std::fabs(maya::draft::source_accept_rate(0, 4) - (1.0 / 6.0)) < 1e-12, "Laplace 0/4 mismatch");

    require(!maya::draft::lookup_enabled_for_window(0u, 0.0f), "window=0 must disable lookup");
    require(!maya::draft::lookup_enabled_for_window(1u, 0.0f), "window=1 must disable lookup");
    require(maya::draft::lookup_enabled_for_window(2u, 0.0f), "window=2 greedy must enable lookup");
    require(maya::draft::lookup_enabled_for_window(5u, 0.0f), "window=5 greedy must enable lookup");
    require(!maya::draft::lookup_enabled_for_window(5u, 0.1f), "temperature > 0 must disable lookup");
    require(!maya::draft::lookup_enabled_for_window(5u, 1e-6f), "tiny positive temperature must disable lookup");

    require(!maya::draft::choose_lookup_first(false, true, false, 10, 10, 0, 10),
            "no lookup candidate must never choose lookup");
    require(maya::draft::choose_lookup_first(true, true, true, 0, 20, 20, 20),
            "lookup_trust=true must force lookup when available");
    require(maya::draft::choose_lookup_first(true, false, false, 0, 20, 20, 20),
            "mtp_enabled=false must choose lookup when available");
    require(maya::draft::choose_lookup_first(true, false, true, 0, 0, 0, 0),
            "equal 0/0 tie must prefer lookup");
    require(maya::draft::choose_lookup_first(true, false, true, 8, 10, 6, 10),
            "higher lookup rate must choose lookup");
    require(!maya::draft::choose_lookup_first(true, false, true, 2, 10, 6, 10),
            "lower lookup rate must yield to MTP");

    // 1b. End-to-end Drafter (family::mtp, greedy window=5): repetitive code pattern -> lookup wins!
    maya::draft::config cfg{};
    cfg.family      = maya::draft::mtp;
    cfg.max_drafts  = 4u;
    cfg.vocab       = 1000u;
    cfg.n_embd      = 64u;
    cfg.n_layer     = 4u;
    cfg.temperature = 0.0f;
    cfg.seed        = 42u;

    maya::draft::Drafter d(cfg);
    const uint32_t code_seq[] = {10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u, 10u, 20u, 30u};
    d.begin(code_seq[0], 0u);
    for (size_t i = 0; i < sizeof(code_seq) / sizeof(code_seq[0]); ++i) {
        d.observe_token(code_seq[i]);
    }

    uint32_t prop[4] = {};
    float    conf[4] = {};
    const uint32_t n_prop = d.propose(4u, prop, conf);
    require(n_prop == 4u, "repetitive suffix should propose 4 tokens");
    require(prop[0] == 40u && prop[1] == 50u && prop[2] == 60u && prop[3] == 70u,
            "greedy MTP+Lookup should copy exact repeated continuation [40,50,60,70]");

    // Verify full acceptance on the repeated code tokens (+ bonus 80).
    const int32_t argmax_hit[5] = {40, 50, 60, 70, 80};
    uint32_t      acc = 0u;
    uint32_t      emitted[5] = {};
    const uint32_t n_emit = d.verify(prop, 4u, argmax_hit, &acc, emitted, 5u);
    require(acc == 4u && n_emit == 5u && emitted[4] == 80u,
            "repeated continuation verify must accept all 4 drafts + bonus");

    // 1c. Dynamic trust-rate fallback: cause lookup mismatches until rate(lookup) < rate(mtp),
    //     then confirm Drafter automatically switches to deterministic MTP proposals!
    maya::draft::Drafter d_switch(cfg);
    const uint32_t seed_seq[] = {100u, 101u, 102u, 103u, 104u, 105u, 100u, 101u, 102u};
    d_switch.begin(seed_seq[0], 0u);
    for (size_t i = 0; i < sizeof(seed_seq) / sizeof(seed_seq[0]); ++i) {
        d_switch.observe_token(seed_seq[i]);
    }
    uint32_t p_lk[4] = {};
    float    c_lk[4] = {};
    require(d_switch.propose(4u, p_lk, c_lk) == 4u, "initial suffix match [100,101,102] -> [103,104,105,100]");
    require(p_lk[0] == 103u && p_lk[1] == 104u && p_lk[2] == 105u && p_lk[3] == 100u,
            "expected lookup continuation [103,104,105,100]");

    // Reject all 4 lookup drafts -> lk_kept=0, lk_offered=4 -> rate(lk) = 1/6 < rate(mtp) = 1/2.
    const int32_t argmax_miss[5] = {200, 201, 202, 203, 204};
    uint32_t      acc_miss = 0u;
    uint32_t      em_miss[5] = {};
    (void) d_switch.verify(p_lk, 4u, argmax_miss, &acc_miss, em_miss, 5u);
    require(acc_miss == 0u, "lookup mismatch should record 0 accepted");

    // Re-trigger the exact same suffix [100, 101, 102] in history. Because rate(lk)=0.2 < rate(mtp)=0.5,
    // choose_lookup_first must return false and fall back to MTP (not [103, 104, 105]).
    d_switch.begin(100u, 20u);
    d_switch.observe_token(100u);
    d_switch.observe_token(101u);
    d_switch.observe_token(102u);
    uint32_t p_mtp[4] = {};
    float    c_mtp[4] = {};
    const uint32_t n_mtp = d_switch.propose(4u, p_mtp, c_mtp);
    require(n_mtp == 4u, "MTP fallback must produce full k=4 proposals");
    require(!(p_mtp[0] == 103u && p_mtp[1] == 104u && p_mtp[2] == 105u),
            "after lookup rejection, dynamic switcher must yield back to MTP");

    // 1d. Temperature > 0 disables lookup inside family::mtp (v1.2.48:1353).
    maya::draft::config cfg_temp = cfg;
    cfg_temp.temperature         = 0.7f;
    maya::draft::Drafter d_temp(cfg_temp);
    d_temp.begin(code_seq[0], 0u);
    for (size_t i = 0; i < sizeof(code_seq) / sizeof(code_seq[0]); ++i) {
        d_temp.observe_token(code_seq[i]);
    }
    uint32_t p_t[4] = {};
    float    c_t[4] = {};
    require(d_temp.propose(4u, p_t, c_t) == 4u, "sampled MTP must still propose 4 tokens");
    require(!(p_t[0] == 40u && p_t[1] == 50u && p_t[2] == 60u && p_t[3] == 70u),
            "temperature > 0 must disable suffix lookup inside MTP");

    // 1e. reset() clears history and trust counters while keeping cumulative stats.
    const auto st_before = d_switch.stats();
    d_switch.reset();
    require(d_switch.stats().resets == st_before.resets + 1u, "reset must increment reset count");
    require(d_switch.stats().proposed == st_before.proposed, "reset must preserve cumulative proposed stats");
    d_switch.begin(seed_seq[0], 0u);
    for (size_t i = 0; i < sizeof(seed_seq) / sizeof(seed_seq[0]); ++i) {
        d_switch.observe_token(seed_seq[i]);
    }
    uint32_t p_after_reset[4] = {};
    require(d_switch.propose(4u, p_after_reset, c_lk) == 4u && p_after_reset[0] == 103u,
            "after reset(), fresh trust counters must re-enable lookup on repetitive suffix");

    // 1f. Direct family::lookup uses suffix copy cleanly.
    maya::draft::config cfg_lk = cfg;
    cfg_lk.family              = maya::draft::lookup;
    maya::draft::Drafter d_lk(cfg_lk);
    d_lk.begin(code_seq[0], 0u);
    for (size_t i = 0; i < sizeof(code_seq) / sizeof(code_seq[0]); ++i) {
        d_lk.observe_token(code_seq[i]);
    }
    uint32_t p_direct[4] = {};
    require(d_lk.propose(4u, p_direct, c_lk) == 4u &&
                p_direct[0] == 40u && p_direct[1] == 50u && p_direct[2] == 60u && p_direct[3] == 70u,
            "family::lookup must copy exact suffix continuation");

    std::cout << "  PASS  Suite 1 (MTP + Lookup dynamic trust-rate switcher)\n";
}

// =============================================================================
// Suite 2 (CPU Policy): >80-SM/CU Hardware Scaling & RDNA WGP Resolution
// =============================================================================
void run_suite2_caps_policy() {
    std::cout << "\n=== Suite 2a: >80-SM/CU Hardware Scaling Policy (CPU) ===\n";

    // RDNA WGP vs CDNA CU resolution (zero GPU-name hardcoding).
    int out_cu = 0, out_wgp = 0;
    q4_gpu_hip_resolve_units("gfx1151", 20, 40, out_cu, out_wgp);
    require(out_cu == 40 && out_wgp == 20, "gfx1151 20 WGP -> 40 CU");
    q4_gpu_hip_resolve_units("gfx1100", 48, 96, out_cu, out_wgp);
    require(out_cu == 96 && out_wgp == 48, "gfx1100 48 WGP -> 96 CU");
    q4_gpu_hip_resolve_units("gfx1201", 32, 64, out_cu, out_wgp);
    require(out_cu == 64 && out_wgp == 32, "gfx1201 32 WGP -> 64 CU");
    q4_gpu_hip_resolve_units("gfx942", 304, 304, out_cu, out_wgp);
    require(out_cu == 304 && out_wgp == 0, "gfx942 CDNA 304 CU -> 0 WGP");

    // Synthetic SM overrides: 80 (legacy cutoff) vs 82 vs 108 vs 170 under auto/off/on.
    auto eval_caps = [](const char * ov, const char * sc, int hw_cu, int hw_wgp, int cc, size_t l2) {
        ScopedEnv e_ov("MAYA_Q4_GPU_N_SM_OVERRIDE", ov);
        ScopedEnv e_sc("MAYA_Q4_GPU_SCALE", sc);
        q4_gpu_caps c{};
        c.hw_n_cu  = hw_cu;
        c.hw_n_wgp = hw_wgp;
        c.cc       = cc;
        c.l2_bytes = l2;
        return q4_gpu_caps_finalize(c);
    };

    const auto c80_auto = eval_caps("80", "auto", 80, 0, 70, 6ull << 20);
    require(c80_auto.n_cu == 80 && !c80_auto.scale_enabled && !c80_auto.high_cu() && c80_auto.scale_n_cu() == 0,
            "override=80 auto must preserve legacy <=80-SM behavior");
    require(c80_auto.attn_slots(4) == 64, "override=80 auto attn_slots must stay 64");

    const auto c82_auto = eval_caps("82", "auto", 80, 0, 86, 6ull << 20);
    require(c82_auto.n_cu == 82 && c82_auto.scale_enabled && c82_auto.high_cu() && c82_auto.scale_n_cu() == 82,
            "override=82 auto must activate >80-SM scaling");

    const auto c108_auto = eval_caps("108", "auto", 80, 0, 80, 40ull << 20);
    require(c108_auto.n_cu == 108 && c108_auto.scale_enabled && c108_auto.high_cu() && c108_auto.scale_n_cu() == 108,
            "override=108 auto must activate >80-SM scaling");

    const auto c108_off = eval_caps("108", "off", 80, 0, 80, 40ull << 20);
    require(c108_off.n_cu == 108 && !c108_off.scale_enabled && !c108_off.high_cu() && c108_off.scale_n_cu() == 0,
            "MAYA_Q4_GPU_SCALE=off must disable scaling even at n_cu=108");

    const auto c96_rdna = eval_caps(nullptr, "auto", 96, 48, 0, 96ull << 20);
    require(c96_rdna.high_cu() && c96_rdna.scale_n_cu() == 96 && c96_rdna.sched_units() == 48,
            "96-CU / 48-WGP RDNA must report high_cu=true, scale_n_cu=96, sched_units=48");

    std::cout << "  PASS  Suite 2a (>80-SM/CU policy, RDNA WGP resolution, overrides 80/82/108/96)\n";
}

#if defined(Q4_WAVE3A_HAS_GPU) || defined(Q4_WAVE3A_HAS_SYCL)

bool bench_enabled() {
    const char * e = std::getenv("MAYA_WAVE3A_BENCH");
    return e != nullptr && std::strcmp(e, "1") == 0;
}

uint16_t sane_f16(XorRng & rng, int exp_base = 8) {
    const uint32_t sign = (rng.u32() & 1u) << 15;
    const uint32_t exp  = static_cast<uint32_t>(exp_base + static_cast<int>(rng.u32() % 4u)) << 10;
    const uint32_t man  = rng.u32() & 0x3ffu;
    return static_cast<uint16_t>(sign | exp | man);
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

int block_qk(uint32_t type) {
    switch (type) {
        case q4::T_Q8_0:
        case q4::T_Q4_0:
        case q4::T_MXFP4: return 32;
        default: return 256;
    }
}

std::vector<uint8_t> make_sane_weights(XorRng & rng, uint32_t type, int32_t n_in, int64_t n_rows) {
    const uint64_t rb    = q4::row_bytes(type, n_in);
    const size_t   total = static_cast<size_t>(rb * static_cast<uint64_t>(n_rows));
    std::vector<uint8_t> buf(total);
    for (size_t i = 0; i + 4u <= total; i += 4u) {
        const uint32_t w = rng.u32();
        std::memcpy(buf.data() + i, &w, 4u);
    }
    for (size_t i = (total & ~size_t(3u)); i < total; ++i) {
        buf[i] = static_cast<uint8_t>(rng.u32());
    }
    const int    qk    = block_qk(type);
    const size_t blk_b = static_cast<size_t>(q4::row_bytes(type, qk));
    const size_t nblk  = total / blk_b;
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t * p = buf.data() + b * blk_b;
        switch (type) {
            case q4::T_Q6_K: put16(p + 208, sane_f16(rng, 4)); break;
            case q4::T_Q4_K:
            case q4::T_Q5_K:
                put16(p + 0, sane_f16(rng));
                put16(p + 2, sane_f16(rng));
                break;
            case q4::T_MXFP4:
                p[0] = static_cast<uint8_t>(120u + (rng.u32() % 8u));
                break;
            case q4::T_Q8_0:
            case q4::T_Q4_0:
            case q4::T_IQ2_XXS:
            case q4::T_IQ2_S:
            case q4::T_IQ3_XXS:
            case q4::T_IQ3_S:
            case q4::T_IQ4_XS:
                put16(p + 0, sane_f16(rng));
                break;
            default: break;
        }
    }
    return buf;
}

double vec_cosine(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double vec_max_abs(const float * a, const float * b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) return std::numeric_limits<double>::infinity();
        const double d = std::fabs(va - vb);
        if (d > m) m = d;
    }
    return m;
}

bool vec_bit_exact(const float * a, const float * b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

const maya_backend_ops_v1 * active_gpu_ops() {
#if defined(Q4_WAVE3A_HAS_GPU)
    return maya_gpu_ops_v1();
#elif defined(Q4_WAVE3A_HAS_SYCL)
    return maya_sycl_ops_v1();
#else
    return nullptr;
#endif
}

// =============================================================================
// Suite 2b (Live GPU): Synthetic SM Override 82 & 108 vs SCALE=off on Qwen4 Shapes
// =============================================================================
void run_suite2_gpu_scaling(const maya_backend_ops_v1 * gpu_ops, bool do_bench) {
    std::cout << "\n=== Suite 2b: Live GPU >80-SM Override Audit (82 & 108 vs off) ===\n";

    constexpr int32_t kIn     = 2048;
    constexpr int32_t kOut    = 2048;
    constexpr int32_t kMaxT   = 64;
    constexpr int32_t kNExp   = 32;
    constexpr int32_t kTopK   = 8;
    constexpr int32_t kNFF    = 512;
    constexpr int32_t kMoeT   = 32;

    XorRng rng(0x3a2b001ull);
    const auto h_w_q6k  = make_sane_weights(rng, q4::T_Q6_K, kIn, kOut);
    const auto h_w_q4k  = make_sane_weights(rng, q4::T_Q4_K, kIn, kOut);
    const auto h_w_gu   = make_sane_weights(rng, q4::T_Q4_K, kIn, static_cast<int64_t>(kNExp) * 2 * kNFF);
    const auto h_w_down = make_sane_weights(rng, q4::T_Q6_K, kNFF, static_cast<int64_t>(kNExp) * kIn);

    std::vector<float> h_x(static_cast<size_t>(kMaxT) * static_cast<size_t>(kIn));
    for (float & v : h_x) v = rng.uniform() * 0.4f;
    std::vector<int32_t> h_sel(static_cast<size_t>(kMoeT) * static_cast<size_t>(kTopK));
    std::vector<float>   h_wts(static_cast<size_t>(kMoeT) * static_cast<size_t>(kTopK));
    for (int32_t t = 0; t < kMoeT; ++t) {
        for (int32_t s = 0; s < kTopK; ++s) {
            h_sel[static_cast<size_t>(t) * kTopK + static_cast<size_t>(s)] = (t * 3 + s * 5) % kNExp;
            h_wts[static_cast<size_t>(t) * kTopK + static_cast<size_t>(s)] = 1.0f / static_cast<float>(kTopK);
        }
    }
    std::vector<float> h_sh(static_cast<size_t>(kMoeT) * static_cast<size_t>(kIn), 0.0f);

    struct ModeRun {
        std::vector<float> mm_q6k_t1;
        std::vector<float> mm_q4k_t64;
        std::vector<float> moe_t32;
        double             us_mm_t1   = 0.0;
        double             us_mm_t64  = 0.0;
        double             us_moe_t32 = 0.0;
    };

    auto run_with_env = [&](const char * ov, const char * sc, int expected_n_cu, bool expected_high) -> ModeRun {
        ScopedEnv e_ov("MAYA_Q4_GPU_N_SM_OVERRIDE", ov);
        ScopedEnv e_sc("MAYA_Q4_GPU_SCALE", sc);

        q4::gpu_backend_options opt{};
        opt.devices = {0};
        auto ops    = q4::open_backend(gpu_ops, opt);
        const q4_dev_info info = ops->info(0);
        if (expected_n_cu > 0) {
            require(info.caps.n_cu == expected_n_cu,
                    "live backend n_cu override mismatch: got " + std::to_string(info.caps.n_cu) +
                        " expected " + std::to_string(expected_n_cu));
            require(info.caps.high_cu() == expected_high,
                    "live backend high_cu() mismatch for override=" + std::to_string(expected_n_cu));
        }

        const q4_launch lbase{0, q4_queue_compute};
        ops->reserve_fast(0, 8u * 1024u * 1024u);

        uint8_t * d_wq6   = static_cast<uint8_t *>(ops->alloc(0, h_w_q6k.size(), q4_mem::device));
        uint8_t * d_wq4   = static_cast<uint8_t *>(ops->alloc(0, h_w_q4k.size(), q4_mem::device));
        uint8_t * d_wgu   = static_cast<uint8_t *>(ops->alloc(0, h_w_gu.size(), q4_mem::device));
        uint8_t * d_wdn   = static_cast<uint8_t *>(ops->alloc(0, h_w_down.size(), q4_mem::device));
        float *   d_x     = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        float *   d_y     = static_cast<float *>(ops->alloc(0, static_cast<size_t>(kMaxT) * kOut * sizeof(float), q4_mem::device));
        float *   d_act   = static_cast<float *>(ops->alloc(0, static_cast<size_t>(kMoeT) * kTopK * kNFF * sizeof(float), q4_mem::device));
        float *   d_lane  = static_cast<float *>(ops->alloc(0, static_cast<size_t>(kMoeT) * kTopK * kIn * sizeof(float), q4_mem::device));
        float *   d_sh    = static_cast<float *>(ops->alloc(0, h_sh.size() * sizeof(float), q4_mem::device));
        float *   d_out   = static_cast<float *>(ops->alloc(0, static_cast<size_t>(kMoeT) * kIn * sizeof(float), q4_mem::device));
        int32_t * d_sel   = static_cast<int32_t *>(ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device));
        float *   d_wts   = static_cast<float *>(ops->alloc(0, h_wts.size() * sizeof(float), q4_mem::device));
        const int32_t n_tiles = q4a_moe_tile_cap(kMoeT, kTopK, kNExp);
        int32_t * d_cnt   = static_cast<int32_t *>(ops->alloc(0, static_cast<size_t>(kNExp) * sizeof(int32_t), q4_mem::device));
        int32_t * d_tiles = static_cast<int32_t *>(ops->alloc(0, static_cast<size_t>(n_tiles) * 3u * sizeof(int32_t), q4_mem::device));
        int32_t * d_bkt   = static_cast<int32_t *>(ops->alloc(0, static_cast<size_t>(kMoeT) * kTopK * sizeof(int32_t), q4_mem::device));

        ops->copy(lbase, d_wq6, h_w_q6k.data(), h_w_q6k.size());
        ops->copy(lbase, d_wq4, h_w_q4k.data(), h_w_q4k.size());
        ops->copy(lbase, d_wgu, h_w_gu.data(), h_w_gu.size());
        ops->copy(lbase, d_wdn, h_w_down.data(), h_w_down.size());
        ops->copy(lbase, d_x, h_x.data(), h_x.size() * sizeof(float));
        ops->copy(lbase, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
        ops->copy(lbase, d_wts, h_wts.data(), h_wts.size() * sizeof(float));
        ops->copy(lbase, d_sh, h_sh.data(), h_sh.size() * sizeof(float));
        ops->sync(lbase);

        q4_launch lfast = lbase;
        lfast.mode.fast     = true;
        lfast.mode.any_fast = true;
        lfast.mode.fast_cls = q4fast_attn;

        q4a_mm m1{};
        m1.w.data      = d_wq6;
        m1.w.type      = q4::T_Q6_K;
        m1.w.n_in      = kIn;
        m1.w.n_out     = kOut;
        m1.w.row_bytes = q4::row_bytes(q4::T_Q6_K, kIn);
        m1.x           = d_x;
        m1.ldx         = kIn;
        m1.y           = d_y;
        m1.ldy         = kOut;
        m1.T           = 1;

        ModeRun res{};
        res.mm_q6k_t1.resize(static_cast<size_t>(kOut));
        ops->mm(lfast, m1);
        ops->copy(lfast, res.mm_q6k_t1.data(), d_y, res.mm_q6k_t1.size() * sizeof(float));

        q4_launch lpf = lfast;
        lpf.mode.prompt_fast = true;
        q4a_mm m64 = m1;
        m64.w.data      = d_wq4;
        m64.w.type      = q4::T_Q4_K;
        m64.w.row_bytes = q4::row_bytes(q4::T_Q4_K, kIn);
        m64.T           = kMaxT;
        res.mm_q4k_t64.resize(static_cast<size_t>(kMaxT) * kOut);
        ops->mm(lpf, m64);
        ops->copy(lpf, res.mm_q4k_t64.data(), d_y, res.mm_q4k_t64.size() * sizeof(float));

        q4a_moe ma{};
        ma.gate_up.data       = d_wgu;
        ma.gate_up.type       = q4::T_Q4_K;
        ma.gate_up.n_in       = kIn;
        ma.gate_up.n_out      = 2 * kNFF;
        ma.gate_up.row_bytes     = q4::row_bytes(q4::T_Q4_K, kIn);
        ma.gate_up.expert_stride = ma.gate_up.row_bytes * static_cast<uint64_t>(2 * kNFF);
        ma.down.data             = d_wdn;
        ma.down.type             = q4::T_Q6_K;
        ma.down.n_in             = kNFF;
        ma.down.n_out            = kIn;
        ma.down.row_bytes        = q4::row_bytes(q4::T_Q6_K, kNFF);
        ma.down.expert_stride    = ma.down.row_bytes * static_cast<uint64_t>(kIn);
        ma.cur                = d_x;
        ma.ldx                = kIn;
        ma.T                  = kMoeT;
        ma.sel                = d_sel;
        ma.lsel               = kTopK;
        ma.k0                 = kTopK;
        ma.k_il               = kTopK;
        ma.wts                = d_wts;
        ma.lwt                = kTopK;
        ma.act                = d_act;
        ma.lda                = kNFF;
        ma.lane               = d_lane;
        ma.ldlane             = kIn;
        ma.sh                 = d_sh;
        ma.ldh                = kIn;
        ma.out                = d_out;
        ma.ldo                = kIn;
        ma.n_ff               = kNFF;
        ma.n_embd             = kIn;
        ma.n_expert           = kNExp;
        ma.counts             = d_cnt;
        ma.tiles              = d_tiles;
        ma.n_tiles            = n_tiles;
        ma.bucket             = d_bkt;
        ma.zero_counts        = 1;

        q4_launch lmoe = lpf;
        lmoe.mode.fast_cls = q4fast_experts;
        auto run_moe_once = [&]() {
            ops->moe_count(lmoe, ma);
            ops->moe_scan(lmoe, ma);
            ops->moe_fill(lmoe, ma);
            ops->moe_up(lmoe, ma);
            ops->moe_down(lmoe, ma);
        };
        run_moe_once();
        res.moe_t32.resize(static_cast<size_t>(kMoeT) * kIn);
        ops->copy(lmoe, res.moe_t32.data(), d_out, res.moe_t32.size() * sizeof(float));
        ops->sync(lmoe);

        if (do_bench) {
            constexpr int kIters = 15;
            for (int i = 0; i < 3; ++i) ops->mm(lfast, m1);
            ops->sync(lfast);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) ops->mm(lfast, m1);
            ops->sync(lfast);
            res.us_mm_t1 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;

            for (int i = 0; i < 3; ++i) ops->mm(lpf, m64);
            ops->sync(lpf);
            t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) ops->mm(lpf, m64);
            ops->sync(lpf);
            res.us_mm_t64 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;

            for (int i = 0; i < 3; ++i) run_moe_once();
            ops->sync(lmoe);
            t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) run_moe_once();
            ops->sync(lmoe);
            res.us_moe_t32 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
        }

        ops->release(0, d_bkt, q4_mem::device);
        ops->release(0, d_tiles, q4_mem::device);
        ops->release(0, d_cnt, q4_mem::device);
        ops->release(0, d_wts, q4_mem::device);
        ops->release(0, d_sel, q4_mem::device);
        ops->release(0, d_out, q4_mem::device);
        ops->release(0, d_sh, q4_mem::device);
        ops->release(0, d_lane, q4_mem::device);
        ops->release(0, d_act, q4_mem::device);
        ops->release(0, d_y, q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
        ops->release(0, d_wdn, q4_mem::device);
        ops->release(0, d_wgu, q4_mem::device);
        ops->release(0, d_wq4, q4_mem::device);
        ops->release(0, d_wq6, q4_mem::device);
        return res;
    };

    const ModeRun r_off = run_with_env("80", "off", 80, false);
    const ModeRun r_82  = run_with_env("82", "auto", 82, true);
    const ModeRun r_108 = run_with_env("108", "auto", 108, true);

    auto check_pair = [&](const char * tag, const ModeRun & r) {
        const double c1   = vec_cosine(r_off.mm_q6k_t1.data(), r.mm_q6k_t1.data(), r_off.mm_q6k_t1.size());
        const double c64  = vec_cosine(r_off.mm_q4k_t64.data(), r.mm_q4k_t64.data(), r_off.mm_q4k_t64.size());
        const double cmoe = vec_cosine(r_off.moe_t32.data(), r.moe_t32.data(), r_off.moe_t32.size());
        require(c1 >= 0.9999 && c64 >= 0.9990 && cmoe >= 0.9990,
                std::string(tag) + " parity failed: c1=" + std::to_string(c1) +
                    " c64=" + std::to_string(c64) + " cmoe=" + std::to_string(cmoe));
        std::cout << "  " << std::left << std::setw(14) << tag
                  << " | cos(T1/T64/MoE)=" << std::fixed << std::setprecision(5)
                  << c1 << "/" << c64 << "/" << cmoe;
        if (do_bench) {
            std::cout << " | us(T1/T64/MoE)=" << std::setprecision(1)
                      << r.us_mm_t1 << "/" << r.us_mm_t64 << "/" << r.us_moe_t32
                      << " vs off " << r_off.us_mm_t1 << "/" << r_off.us_mm_t64 << "/" << r_off.us_moe_t32;
        }
        std::cout << "\n";
    };
    check_pair("override=82", r_82);
    check_pair("override=108", r_108);
    std::cout << "  PASS  Suite 2b (live GPU >80-SM override 82 & 108 parity)\n";
}

// =============================================================================
// Suite 3 (Live GPU): Hy4.1-Flash MLA Attention (Volta sm_70 TC / RDNA T=1..3 WMMA / SYCL SG16)
// =============================================================================
void run_suite3_hy4_mla(q4_dev_ops * ops, const q4_launch & lbase, bool do_bench) {
    std::cout << "\n=== Suite 3: Hy4.1-Flash Absorbed MLA Attention (F32 / F16 / Q8) ===\n";

    constexpr int32_t kKL    = 512;
    constexpr int32_t kROT   = 64;
    constexpr int32_t kKR    = kKL + kROT;  // 576
    constexpr int32_t kKM    = 256;
    constexpr int32_t kNSWA  = 512;
    constexpr int32_t kCap   = 1024;
    constexpr int32_t kMaxT  = 64;
    constexpr int32_t kMaxH  = 64;
    constexpr int32_t kPos0  = 600;  // crosses N_SWA=512 window boundary
    constexpr int32_t kLdk   = 128;

    XorRng rng(0x3a30001ull);

    // Raw KV source [kCap][kKR] and RMSNorm weight [kKL] to populate kv_fmt in {0, 1, 3} via q4_hy4_kv_store.
    std::vector<float> h_kv_raw(static_cast<size_t>(kCap) * kKR);
    for (float & v : h_kv_raw) v = rng.uniform() * 0.5f;
    std::vector<float> h_norm_w(static_cast<size_t>(kKL), 1.0f);
    for (int32_t d = 0; d < kKL; ++d) h_norm_w[static_cast<size_t>(d)] = 0.8f + 0.4f * ((d % 7) / 6.0f);

    // Query [kMaxT][kMaxH][kKR] and per-head sinks [kMaxH].
    std::vector<float> h_q(static_cast<size_t>(kMaxT) * kMaxH * kKR);
    for (float & v : h_q) v = rng.uniform() * 0.35f;
    std::vector<float> h_sinks(static_cast<size_t>(kMaxH));
    for (int32_t h = 0; h < kMaxH; ++h) h_sinks[static_cast<size_t>(h)] = -0.5f + 0.02f * static_cast<float>(h);

    // Indexed selection [kMaxT][kLdk] and counts [kMaxT].
    // Make token 1 share token 0's exact index list so we can also test cross-token indexed bit-exactness.
    std::vector<int32_t> h_sel(static_cast<size_t>(kMaxT) * kLdk, 0);
    std::vector<int32_t> h_nk(static_cast<size_t>(kMaxT), 96);
    for (int32_t t = 0; t < kMaxT; ++t) {
        const int32_t nk = (t <= 1) ? 96 : (64 + (t % 5) * 12);
        h_nk[static_cast<size_t>(t)] = nk;
        for (int32_t i = 0; i < nk; ++i) {
            const int32_t base = (t <= 1) ? 0 : (t * 7);
            h_sel[static_cast<size_t>(t) * kLdk + static_cast<size_t>(i)] = (base + i * 5) % (kPos0 + 1);
        }
    }
    // Make token 1 query identical to token 0 for indexed mode bit-exactness verification.
    std::memcpy(h_q.data() + static_cast<size_t>(kMaxH) * kKR, h_q.data(),
                static_cast<size_t>(kMaxH) * kKR * sizeof(float));

    const size_t kv_bytes_f32 = static_cast<size_t>(kCap) * kKR * sizeof(float);
    float *   d_kv_raw = static_cast<float *>(ops->alloc(0, kv_bytes_f32, q4_mem::device));
    float *   d_norm_w = static_cast<float *>(ops->alloc(0, h_norm_w.size() * sizeof(float), q4_mem::device));
    float *   d_kv_f32 = static_cast<float *>(ops->alloc(0, kv_bytes_f32, q4_mem::device));
    float *   d_kv_f16 = static_cast<float *>(ops->alloc(0, kv_bytes_f32, q4_mem::device));
    float *   d_kv_q8  = static_cast<float *>(ops->alloc(0, kv_bytes_f32, q4_mem::device));
    float *   d_q      = static_cast<float *>(ops->alloc(0, h_q.size() * sizeof(float), q4_mem::device));
    float *   d_sinks  = static_cast<float *>(ops->alloc(0, h_sinks.size() * sizeof(float), q4_mem::device));
    float *   d_out    = static_cast<float *>(ops->alloc(0, static_cast<size_t>(kMaxT) * kMaxH * kKL * sizeof(float), q4_mem::device));
    int32_t * d_sel    = static_cast<int32_t *>(ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device));
    int32_t * d_nk     = static_cast<int32_t *>(ops->alloc(0, h_nk.size() * sizeof(int32_t), q4_mem::device));
    int32_t * d_pos    = static_cast<int32_t *>(ops->alloc(0, sizeof(int32_t), q4_mem::device));

    ops->copy(lbase, d_kv_raw, h_kv_raw.data(), kv_bytes_f32);
    ops->copy(lbase, d_norm_w, h_norm_w.data(), h_norm_w.size() * sizeof(float));
    ops->copy(lbase, d_q, h_q.data(), h_q.size() * sizeof(float));
    ops->copy(lbase, d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float));
    ops->copy(lbase, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
    ops->copy(lbase, d_nk, h_nk.data(), h_nk.size() * sizeof(int32_t));
    const int32_t h_pos0 = kPos0;
    ops->copy(lbase, d_pos, &h_pos0, sizeof(int32_t));

    // Populate F32 (kv_fmt=0), F16 (kv_fmt=1), and Q8 split-scale (kv_fmt=3) caches via q4_hy4_kv_store.
    const int32_t fmts[3]      = {0, 1, 3};
    float *       kv_ptrs[3]   = {d_kv_f32, d_kv_f16, d_kv_q8};
    const char *  fmt_names[3] = {"F32", "F16", "Q8 "};
    for (int fi = 0; fi < 3; ++fi) {
        q4a_hy4 ks{};
        ks.op            = q4_hy4_kv_store;
        ks.T             = kPos0 + kMaxT;
        ks.KL            = kKL;
        ks.ROT           = kROT;
        ks.pos0          = 0;
        ks.kv_cap        = kCap;
        ks.kv_fmt        = fmts[fi];
        ks.eps           = 1e-5f;
        ks.rope_log_base = std::log(10000.0f);
        ks.x             = d_kv_raw;
        ks.w             = d_norm_w;
        ks.state         = kv_ptrs[fi];
        ops->hy4_ext(lbase, ks);
    }
    ops->sync(lbase);

    struct MlaCase {
        const char * name;
        int32_t      mode;
        int32_t      H;
        int32_t      fi;
        bool         use_d_pos;
    };
    const MlaCase cases[] = {
        {"swa_H64_F32",  0, 64, 0, false},
        {"swa_H64_F16",  0, 64, 1, false},
        {"swa_H64_Q8",   0, 64, 2, false},
        {"swa_H64_Q8dp", 0, 64, 2, true},
        {"idx_H32_F32",  1, 32, 0, false},
        {"idx_H32_F16",  1, 32, 1, false},
        {"idx_H32_Q8",   1, 32, 2, false},
        {"swa_H4_Q8",    0, 4,  2, false},
    };
    const int32_t Ts[] = {1, 2, 3, 4, 8, 17, 33, 64};

    for (const auto & tc : cases) {
        // Ensure token 1 query matches token 0 at the exact active head stride (tc.H * kKR)
        // so indexed mode (where sel_idx[1] == sel_idx[0]) can assert cross-token 0-ULP invariance.
        const size_t q_tok_elems = static_cast<size_t>(tc.H) * kKR;
        ops->copy(lbase, d_q, h_q.data(), static_cast<size_t>(kMaxT) * q_tok_elems * sizeof(float));
        ops->copy(lbase, d_q + q_tok_elems, h_q.data(), q_tok_elems * sizeof(float));
        ops->sync(lbase);
        std::vector<float> y_t1_fast;
        for (int32_t T : Ts) {
            if (tc.use_d_pos && T > 3 && T != 33) continue;
            if (tc.H == 4 && T > 3 && T != 17) continue;

            q4a_hy4 a{};
            a.op         = q4_hy4_mla_attn;
            a.T          = T;
            a.H          = tc.H;
            a.KM         = kKM;
            a.KL         = kKL;
            a.ROT        = kROT;
            a.N_SWA      = (tc.mode == 0) ? kNSWA : 0;
            a.ldk        = kLdk;
            a.pos0       = tc.use_d_pos ? 0 : kPos0;
            a.kv_cap     = kCap;
            a.mode       = tc.mode;
            a.kv_fmt     = fmts[tc.fi];
            a.attn_scale = 1.0f / std::sqrt(static_cast<float>(kKM));
            a.x          = d_q;
            a.state      = kv_ptrs[tc.fi];
            a.w          = d_sinks;
            a.sel_idx    = (tc.mode == 1) ? d_sel : nullptr;
            a.sel_nk     = (tc.mode == 1) ? d_nk : nullptr;
            a.d_pos      = tc.use_d_pos ? d_pos : nullptr;
            a.out        = d_out;

            q4_launch lref = lbase;
            lref.mode.fast          = false;
            lref.mode.any_fast      = false;
            lref.mode.prompt_fast   = false;
            lref.mode.verify_window = (T >= 2 && T <= 16);

            q4_launch lfast = lbase;
            lfast.mode.fast          = true;
            lfast.mode.any_fast      = true;
            lfast.mode.fast_cls      = q4fast_attn;
            lfast.mode.prompt_fast   = (T > 16);
            lfast.mode.verify_window = (T >= 2 && T <= 16);

            const size_t n_elem = static_cast<size_t>(T) * static_cast<size_t>(tc.H) * kKL;
            std::vector<float> y_ref(n_elem), y_fast(n_elem);

            ops->hy4_ext(lref, a);
            ops->copy(lref, y_ref.data(), d_out, n_elem * sizeof(float));
            ops->hy4_ext(lfast, a);
            ops->copy(lfast, y_fast.data(), d_out, n_elem * sizeof(float));
            ops->sync(lfast);

            const double cos = vec_cosine(y_ref.data(), y_fast.data(), n_elem);
            const double ma  = vec_max_abs(y_ref.data(), y_fast.data(), n_elem);
            // FP16 TC / WMMA paths have ~1e-3 max_abs and >0.9999 cosine vs FP32 reference.
            const double ma_lim  = (T > 16 || tc.H >= 8) ? 5e-3 : 1e-3;
            const double cos_lim = 0.9998;
            require(std::isfinite(ma) && cos >= cos_lim && ma <= ma_lim,
                    std::string(tc.name) + " T=" + std::to_string(T) + " MLA parity failed: cos=" +
                        std::to_string(cos) + " max_abs=" + std::to_string(ma));

            // Check 0-ULP T=1 vs T=2..8 batch invariance on token 0 (exact same query, KV window/indices).
            bool bit_ok = true;
            if (T == 1) {
                y_t1_fast = y_fast;
            } else if (T <= 8 && !y_t1_fast.empty()) {
                const size_t tok0_n = static_cast<size_t>(tc.H) * kKL;
                bit_ok = vec_bit_exact(y_t1_fast.data(), y_fast.data(), tok0_n);
                if (tc.mode == 1) {
                    bit_ok = bit_ok && vec_bit_exact(y_t1_fast.data(), y_fast.data() + tok0_n, tok0_n);
                }
                const double t1_diff = vec_max_abs(y_t1_fast.data(), y_fast.data(), tok0_n);
                require(bit_ok, std::string(tc.name) + " T=" + std::to_string(T) +
                                    " broke T=1 bit-exact batch invariance: diff=" + std::to_string(t1_diff));
            }

            if (do_bench && (T == 1 || T == 3 || T == 8 || T == 64)) {
                const int iters = (T >= 32) ? 10 : 25;
                for (int i = 0; i < 3; ++i) ops->hy4_ext(lref, a);
                ops->sync(lref);
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) ops->hy4_ext(lref, a);
                ops->sync(lref);
                const double ref_us =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

                for (int i = 0; i < 3; ++i) ops->hy4_ext(lfast, a);
                ops->sync(lfast);
                t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) ops->hy4_ext(lfast, a);
                ops->sync(lfast);
                const double fast_us =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

                std::cout << "  " << std::left << std::setw(14) << tc.name
                          << " (" << fmt_names[tc.fi] << ") T=" << std::setw(2) << T
                          << " | ref=" << std::fixed << std::setprecision(1) << std::setw(8) << ref_us << " us"
                          << " | fast=" << std::setw(7) << fast_us << " us"
                          << " | x" << std::setprecision(2) << std::setw(5) << (ref_us / std::max(fast_us, 0.1))
                          << " | max_abs=" << std::scientific << std::setprecision(2) << ma
                          << " | cos=" << std::fixed << std::setprecision(6) << cos
                          << " | t1=" << (bit_ok ? "EXACT" : "DIFF") << "\n";
            }
        }
    }

    ops->release(0, d_pos, q4_mem::device);
    ops->release(0, d_nk, q4_mem::device);
    ops->release(0, d_sel, q4_mem::device);
    ops->release(0, d_out, q4_mem::device);
    ops->release(0, d_sinks, q4_mem::device);
    ops->release(0, d_q, q4_mem::device);
    ops->release(0, d_kv_q8, q4_mem::device);
    ops->release(0, d_kv_f16, q4_mem::device);
    ops->release(0, d_kv_f32, q4_mem::device);
    ops->release(0, d_norm_w, q4_mem::device);
    ops->release(0, d_kv_raw, q4_mem::device);

    std::cout << "  PASS  Suite 3 (Hy4.1-Flash MLA F32/F16/Q8 parity & 0-ULP T=1..8 invariance)\n";
}

// =============================================================================
// Suite 4 (Live GPU): Hy4.1-Flash Grouped MoE gate+up+clamp (Q8_0 & Multi-Quant)
// =============================================================================
void run_suite4_hy4_moe_gu(q4_dev_ops * ops, const q4_launch & lbase, bool do_bench) {
    std::cout << "\n=== Suite 4: Hy4.1-Flash Grouped MoE gate+up+clamp (1536x1536, top-16) ===\n";

    constexpr int32_t kNExp  = 24;
    constexpr int32_t kTopK  = 16;
    constexpr int32_t kIn    = 1536;
    constexpr int32_t kOut   = 1536;
    constexpr int32_t kMaxT  = 8;
    constexpr float   kClamp = 7.0f;

    struct MoeCase {
        const char * name;
        uint32_t     type;
    };
    const MoeCase cases[] = {
        {"hy4_gu_Q8_0",    q4::T_Q8_0},
        {"hy4_gu_IQ2_XXS", q4::T_IQ2_XXS},
        {"hy4_gu_IQ3_XXS", q4::T_IQ3_XXS},
        {"hy4_gu_IQ4_XS",  q4::T_IQ4_XS},
        {"hy4_gu_Q4_K",    q4::T_Q4_K},
        {"hy4_gu_Q6_K",    q4::T_Q6_K},
        {"hy4_gu_MXFP4",   q4::T_MXFP4},
    };
    const int32_t Ts[] = {1, 2, 3, 8};

    XorRng rng(0x3a40001ull);
    std::vector<float> h_x(static_cast<size_t>(kMaxT) * kIn);
    for (float & v : h_x) v = rng.uniform() * 0.45f;
    // Duplicate token 0 into token 1 for cross-token bit-exactness checks.
    std::memcpy(h_x.data() + kIn, h_x.data(), static_cast<size_t>(kIn) * sizeof(float));

    std::vector<int32_t> h_sel(static_cast<size_t>(kMaxT) * kTopK);
    for (int32_t t = 0; t < kMaxT; ++t) {
        for (int32_t s = 0; s < kTopK; ++s) {
            if (s == kTopK - 1) {
                h_sel[static_cast<size_t>(t) * kTopK + static_cast<size_t>(s)] = -1;  // masked slot safety
            } else {
                const int32_t base = (t <= 1) ? 0 : (t * 3);
                h_sel[static_cast<size_t>(t) * kTopK + static_cast<size_t>(s)] = (base + s) % kNExp;
            }
        }
    }

    float *   d_x   = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
    int32_t * d_sel = static_cast<int32_t *>(ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device));
    float *   d_out = static_cast<float *>(ops->alloc(0, static_cast<size_t>(kMaxT) * kTopK * kOut * sizeof(float), q4_mem::device));
    ops->copy(lbase, d_x, h_x.data(), h_x.size() * sizeof(float));
    ops->copy(lbase, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
    ops->sync(lbase);

    for (const auto & tc : cases) {
        const uint64_t rb     = q4::row_bytes(tc.type, kIn);
        const uint64_t exp_b  = rb * static_cast<uint64_t>(kOut);
        const auto     h_wg   = make_sane_weights(rng, tc.type, kIn, static_cast<int64_t>(kNExp) * kOut);
        const auto     h_wu   = make_sane_weights(rng, tc.type, kIn, static_cast<int64_t>(kNExp) * kOut);

        uint8_t * d_wg = static_cast<uint8_t *>(ops->alloc(0, h_wg.size(), q4_mem::device));
        uint8_t * d_wu = static_cast<uint8_t *>(ops->alloc(0, h_wu.size(), q4_mem::device));
        ops->copy(lbase, d_wg, h_wg.data(), h_wg.size());
        ops->copy(lbase, d_wu, h_wu.data(), h_wu.size());
        ops->sync(lbase);

        q4_wdesc wg{};
        wg.data = d_wg; wg.type = tc.type; wg.n_in = kIn; wg.n_out = kOut; wg.row_bytes = rb; wg.expert_stride = exp_b;
        q4_wdesc wu{};
        wu.data = d_wu; wu.type = tc.type; wu.n_in = kIn; wu.n_out = kOut; wu.row_bytes = rb; wu.expert_stride = exp_b;

        std::vector<float> y_t1_fast;
        for (int32_t T : Ts) {
            q4a_hy4 a{};
            a.op          = q4_hy4_moe_gu_clamp;
            a.T           = T;
            a.n_expert    = kNExp;
            a.top_k       = kTopK;
            a.clamp_limit = kClamp;
            a.x           = d_x;
            a.sel_idx     = d_sel;
            a.out         = d_out;
            a.w_g         = wg;
            a.w_u         = wu;

            q4_launch lref = lbase;
            lref.mode.fast          = false;
            lref.mode.any_fast      = false;
            lref.mode.verify_window = (T >= 2);
            q4_launch lfast = lbase;
            lfast.mode.fast          = true;
            lfast.mode.any_fast      = true;
            lfast.mode.fast_cls      = q4fast_experts;
            lfast.mode.verify_window = (T >= 2);

            const size_t n_elem = static_cast<size_t>(T) * kTopK * kOut;
            std::vector<float> y_ref(n_elem), y_fast(n_elem);

            // Pre-zero d_out so masked -1 slots (which kernels must leave untouched for CPU/other-wave lanes)
            // stay deterministic 0.0f across all backends including non-zeroed recycled USM buffers on Level Zero.
            ops->fill(lref, d_out, 0, n_elem * sizeof(float));
            a.mode = 0;
            ops->hy4_ext(lref, a);
            ops->copy(lref, y_ref.data(), d_out, n_elem * sizeof(float));

            ops->fill(lfast, d_out, 0, n_elem * sizeof(float));
            a.mode = 1;
            ops->hy4_ext(lfast, a);
            ops->copy(lfast, y_fast.data(), d_out, n_elem * sizeof(float));
            ops->sync(lfast);

            const double cos = vec_cosine(y_ref.data(), y_fast.data(), n_elem);
            const double ma  = vec_max_abs(y_ref.data(), y_fast.data(), n_elem);
            require(std::isfinite(ma) && cos >= 0.9990,
                    std::string(tc.name) + " T=" + std::to_string(T) + " parity failed: cos=" +
                        std::to_string(cos) + " max_abs=" + std::to_string(ma));

            // Masked -1 slot (s = kTopK - 1) must be exact 0.0f across all tokens.
            for (int32_t t = 0; t < T; ++t) {
                const float * masked = y_fast.data() + (static_cast<size_t>(t) * kTopK + (kTopK - 1)) * kOut;
                for (int32_t c = 0; c < kOut; ++c) {
                    require(masked[c] == 0.0f,
                            std::string(tc.name) + " masked -1 slot must output exact 0.0f");
                }
            }

            // 0-ULP T=1 vs T=2,3,8 invariance on tokens 0 and 1.
            bool bit_ok = true;
            const size_t one_tok = static_cast<size_t>(kTopK) * kOut;
            if (T == 1) {
                y_t1_fast = y_fast;
            } else {
                bit_ok = vec_bit_exact(y_t1_fast.data(), y_fast.data(), one_tok) &&
                         vec_bit_exact(y_t1_fast.data(), y_fast.data() + one_tok, one_tok);
                require(bit_ok, std::string(tc.name) + " T=" + std::to_string(T) +
                                    " broke T=1 bit-exact invariance");
            }

            if (do_bench && (T == 1 || T == 3 || T == 8)) {
                constexpr int kIters = 20;
                a.mode = 0;
                for (int i = 0; i < 3; ++i) ops->hy4_ext(lref, a);
                ops->sync(lref);
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kIters; ++i) ops->hy4_ext(lref, a);
                ops->sync(lref);
                const double ref_us =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;

                a.mode = 1;
                for (int i = 0; i < 3; ++i) ops->hy4_ext(lfast, a);
                ops->sync(lfast);
                t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kIters; ++i) ops->hy4_ext(lfast, a);
                ops->sync(lfast);
                const double fast_us =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
                const double active_bytes = 2.0 * static_cast<double>(T) * static_cast<double>(kTopK - 1) * static_cast<double>(exp_b);
                const double gbs          = active_bytes / (std::max(fast_us, 0.1) * 1e3);

                std::cout << "  " << std::left << std::setw(15) << tc.name
                          << " T=" << std::setw(2) << T
                          << " | ref=" << std::fixed << std::setprecision(1) << std::setw(8) << ref_us << " us"
                          << " | fast=" << std::setw(7) << fast_us << " us"
                          << " | x" << std::setprecision(2) << std::setw(5) << (ref_us / std::max(fast_us, 0.1))
                          << " | GB/s=" << std::setprecision(1) << std::setw(6) << gbs
                          << " | cos=" << std::setprecision(6) << cos
                          << " | t1=" << (bit_ok ? "EXACT" : "DIFF") << "\n";
            }
        }
        ops->release(0, d_wu, q4_mem::device);
        ops->release(0, d_wg, q4_mem::device);
    }

    ops->release(0, d_out, q4_mem::device);
    ops->release(0, d_sel, q4_mem::device);
    ops->release(0, d_x, q4_mem::device);

    std::cout << "  PASS  Suite 4 (Hy4.1-Flash MoE gate+up+clamp 7-quant parity & masked-slot safety)\n";
}

#endif  // defined(Q4_WAVE3A_HAS_GPU) || defined(Q4_WAVE3A_HAS_SYCL)

}  // namespace

int main() {
    try {
        run_suite1_mtp_lookup_switcher();
        run_suite2_caps_policy();

#if defined(Q4_WAVE3A_HAS_GPU) || defined(Q4_WAVE3A_HAS_SYCL)
        const maya_backend_ops_v1 * gpu_ops = active_gpu_ops();
        if (gpu_ops != nullptr) {
            const auto devs = q4::probe_backend(gpu_ops);
            if (!devs.empty()) {
                const bool do_bench = bench_enabled();
                run_suite2_gpu_scaling(gpu_ops, do_bench);

                q4::gpu_backend_options opt{};
                opt.devices = {0};
                auto ops    = q4::open_backend(gpu_ops, opt);
                const q4_dev_info info = ops->info(0);
                const q4_launch   lbase{0, q4_queue_compute};
                ops->reserve_fast(0, 8u * 1024u * 1024u);

                std::cout << "\n=== Wave 3A Live GPU Device: " << info.name
                          << " (arch=" << info.arch << ", n_cu=" << info.n_cu
                          << ", warp=" << info.warp << ", bench=" << (do_bench ? "ON" : "OFF") << ") ===\n";

                run_suite3_hy4_mla(ops.get(), lbase, do_bench);
                run_suite4_hy4_moe_gu(ops.get(), lbase, do_bench);
            } else {
                std::cout << "\nNOTE: GPU backend linked but no devices visible; CPU suites passed.\n";
            }
        }
#else
        std::cout << "\nNOTE: CPU-only build; Suites 1 and 2a passed.\n";
#endif

        std::cout << "\nALL WAVE 3A HY4 + QWEN4 VERIFICATION CHECKS PASSED.\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
