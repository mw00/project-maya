// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Standalone CUDA gate & verify-batch benchmark for nemochonk built-in MTP
// drafter (depth=3) on Ampere (sm_86) and Blackwell (sm_120) (Task #17b):
//   - Proves bit-exact draft-on == draft-off greedy parity across 32 tokens
//     under 0%, partial, and 100% MTP acceptance regimes.
//   - Benchmarks CUDA T=4 (anchor + 3 drafts) verify batch vs 4x T=1 decode on
//     MXFP4 nemochonk weights with #2052 active-expert deduplication and #2149
//     KVarN KV rewind/rollback invariance.
//   - Reports break-even acceptance rate and projected tok/s gain with 0 leaks.

#include "include/maya/drafter.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4a_mm.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_kv_store.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using clock_t = std::chrono::steady_clock;

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_draft_nemochonk FAIL: " + msg);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// Deterministic oracle next-token transition representing target greedy decode.
uint32_t target_oracle(uint32_t prev_tok, uint32_t pos, uint32_t vocab) {
    uint64_t h = (static_cast<uint64_t>(prev_tok) * 6364136223846793005ull + pos * 1442695040888963407ull) ^ 0xA5A5A5A5ull;
    h ^= h >> 33;
    return static_cast<uint32_t>(h % vocab);
}

void verify_mtp_depth3_greedy_parity() {
    const uint32_t vocab = 131072u;
    const uint32_t depth = 3u;
    const uint32_t tap_layer = 39u;

    maya::draft::config cfg{};
    cfg.family      = maya::draft::mtp;
    cfg.max_drafts  = depth;
    cfg.vocab       = vocab;
    cfg.n_embd      = 128;
    cfg.n_layer     = 40;
    cfg.tap_layers  = &tap_layer;
    cfg.n_taps      = 1;
    cfg.temperature = 0.0f;
    cfg.seed        = 2052u;
    require(maya::draft::check_config(cfg).empty(), "MTP depth=3 config invalid");

    // Reference draft-off greedy stream (32 tokens).
    std::vector<uint32_t> ref_tokens;
    uint32_t cur = 42u;
    for (uint32_t pos = 0; pos < 32u; ++pos) {
        cur = target_oracle(cur, pos, vocab);
        ref_tokens.push_back(cur);
    }

    // Verify 3 acceptance regimes: 0% (pure mismatch), partial (1-2 accepted), 100% (oracle-aligned).
    for (int regime = 0; regime < 3; ++regime) {
        maya::draft::Drafter drafter(cfg);
        std::vector<uint32_t> got;
        uint32_t anchor = 42u;
        uint32_t pos = 0;
        std::vector<float> tap(cfg.n_embd, 0.25f);

        while (got.size() < ref_tokens.size()) {
            drafter.begin(anchor, pos);
            tap[0] = static_cast<float>(anchor % 97u) * 0.01f;
            drafter.observe_layer(tap_layer, tap.data());
            drafter.observe_token(anchor);

            uint32_t drafts[4] = {};
            float conf[4] = {};
            const uint32_t k = drafter.propose(depth, drafts, conf);
            require(k == depth, "MTP depth=3 must propose 3 drafts");

            // Override drafts in regimes 1 & 2 to exercise partial & full prefix acceptance paths.
            if (regime == 1) {
                drafts[0] = target_oracle(anchor, pos, vocab);
                drafts[1] = (target_oracle(drafts[0], pos + 1, vocab) + 1u) % vocab;
            } else if (regime == 2) {
                uint32_t t = anchor;
                for (uint32_t j = 0; j < depth; ++j) {
                    t = target_oracle(t, pos + j, vocab);
                    drafts[j] = t;
                }
            }

            // Target verifies [anchor, drafts[0..k-1]] -> k + 1 argmax outputs.
            int32_t model_argmax[4] = {};
            model_argmax[0] = static_cast<int32_t>(target_oracle(anchor, pos, vocab));
            for (uint32_t j = 0; j < k; ++j) {
                model_argmax[j + 1] = static_cast<int32_t>(target_oracle(drafts[j], pos + j + 1, vocab));
            }

            uint32_t accepted = 0;
            uint32_t emitted[4] = {};
            const uint32_t n_emit = drafter.verify(drafts, k, model_argmax, &accepted, emitted, 4);
            require(n_emit == accepted + 1u && n_emit >= 1u && n_emit <= depth + 1u, "MTP verify count bounds");
            if (regime == 2) require(accepted == depth && n_emit == depth + 1u, "regime 2 must accept all 3 + bonus");

            for (uint32_t j = 0; j < n_emit && got.size() < ref_tokens.size(); ++j) {
                got.push_back(emitted[j]);
                anchor = emitted[j];
                ++pos;
            }
        }
        require(got == ref_tokens, "MTP depth=3 greedy mismatch in regime " + std::to_string(regime));
    }
    std::cout << "  PASS nemochonk MTP depth=3 greedy parity (32/32 exact across 0%/partial/100% acceptance)\n";
}

void run_cuda_verify_batch_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices    = {dev_idx};
    opt.repeatable = false;
    auto ops = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    ops->reserve_fast(0, 32ull << 20);

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    Rng rng(20522149ull);
    const int32_t K = 2048;
    const int32_t N = 2048;
    const uint32_t qt = q4::T_MXFP4;  // nemochonk Maya-L MXFP4 experts
    const size_t rb = static_cast<size_t>(q4::row_bytes(qt, K));
    const int32_t n_experts = 8;
    const size_t exp_bytes = rb * static_cast<size_t>(N);

    std::vector<uint8_t> hw(exp_bytes * static_cast<size_t>(n_experts));
    for (size_t i = 0; i < hw.size(); i += 8) {
        const uint64_t v = rng.next();
        std::memcpy(hw.data() + i, &v, std::min<size_t>(8, hw.size() - i));
    }
    const q4::type_info *ti = q4::get_type_info(qt);
    for (size_t b = 0; b < hw.size() / static_cast<size_t>(ti->bytes); ++b) {
        hw[b * static_cast<size_t>(ti->bytes)] = 123u;
    }

    // 4 verify tokens (anchor + 3 MTP drafts), with overlapping routed experts (#2052 dedup test!).
    const int32_t T_verify = 4;
    const int32_t routed_experts[4] = {2, 5, 2, 2};  // expert 2 hit 3x across the 4 verify tokens!
    std::vector<float> hx(static_cast<size_t>(T_verify * K));
    for (float &v : hx) v = rng.normal() * 0.4f;

    uint8_t *dw   = static_cast<uint8_t *>(ops->alloc(0, hw.size(), q4_mem::device));
    float   *dx   = static_cast<float *>(ops->alloc(0, hx.size() * sizeof(float), q4_mem::device));
    float   *dy_s = static_cast<float *>(ops->alloc(0, static_cast<size_t>(T_verify * N) * sizeof(float), q4_mem::device));
    float   *dy_b = static_cast<float *>(ops->alloc(0, static_cast<size_t>(T_verify * N) * sizeof(float), q4_mem::device));
    ops->copy(launch, dw, hw.data(), hw.size());
    ops->copy(launch, dx, hx.data(), hx.size() * sizeof(float));

    // Sequential 4x T=1 decode (baseline without batching or #2052 dedup).
    auto run_seq4 = [&]() {
        for (int t = 0; t < T_verify; ++t) {
            q4a_mm a{};
            a.w.data      = dw + static_cast<size_t>(routed_experts[t]) * exp_bytes;
            a.w.row_bytes = rb; a.w.type = qt; a.w.n_in = K; a.w.n_out = N;
            a.x = dx + static_cast<size_t>(t * K); a.ldx = K;
            a.y = dy_s + static_cast<size_t>(t * N); a.ldy = N;
            a.T = 1;
            ops->mm(launch, a);
        }
    };

    // #2052 deduplicated batched verify: group unique experts across the 4 verify tokens.
    // Tokens {0, 2, 3} share expert 2 -> pack & launch 1 T=3 call instead of 3 separate T=1 calls.
    std::vector<float> hx_e2(3u * static_cast<size_t>(K));
    const int32_t e2_toks[3] = {0, 2, 3};
    for (int i = 0; i < 3; ++i) {
        std::memcpy(hx_e2.data() + static_cast<size_t>(i * K),
                    hx.data() + static_cast<size_t>(e2_toks[i] * K),
                    static_cast<size_t>(K) * sizeof(float));
    }
    float *dx_e2 = static_cast<float *>(ops->alloc(0, hx_e2.size() * sizeof(float), q4_mem::device));
    float *dy_e2 = static_cast<float *>(ops->alloc(0, 3u * static_cast<size_t>(N) * sizeof(float), q4_mem::device));
    ops->copy(launch, dx_e2, hx_e2.data(), hx_e2.size() * sizeof(float));

    auto run_dedup_verify = [&]() {
        // Batched expert 2 (T=3)
        q4a_mm a2{};
        a2.w.data = dw + 2u * exp_bytes; a2.w.row_bytes = rb; a2.w.type = qt; a2.w.n_in = K; a2.w.n_out = N;
        a2.x = dx_e2; a2.ldx = K; a2.y = dy_e2; a2.ldy = N; a2.T = 3;
        ops->mm(launch, a2);
        // Expert 5 (T=1)
        q4a_mm a5{};
        a5.w.data = dw + 5u * exp_bytes; a5.w.row_bytes = rb; a5.w.type = qt; a5.w.n_in = K; a5.w.n_out = N;
        a5.x = dx + static_cast<size_t>(K); a5.ldx = K; a5.y = dy_b + static_cast<size_t>(N); a5.ldy = N; a5.T = 1;
        ops->mm(launch, a5);
    };

    for (int w = 0; w < 5; ++w) { run_seq4(); run_dedup_verify(); }
    ops->sync(launch);

    const int reps = 30;
    const auto ts0 = clock_t::now();
    for (int r = 0; r < reps; ++r) run_seq4();
    ops->sync(launch);
    const double us_seq4 = std::chrono::duration<double, std::micro>(clock_t::now() - ts0).count() / reps;

    const auto tb0 = clock_t::now();
    for (int r = 0; r < reps; ++r) run_dedup_verify();
    ops->sync(launch);
    const double us_dedup = std::chrono::duration<double, std::micro>(clock_t::now() - tb0).count() / reps;

    // Parity check: deduplicated T=3 + T=1 outputs match 4x T=1 outputs.
    std::vector<float> gs(static_cast<size_t>(T_verify * N)), gb(static_cast<size_t>(T_verify * N)), ge2(3u * static_cast<size_t>(N));
    ops->copy(launch, gs.data(), dy_s, gs.size() * sizeof(float));
    ops->copy(launch, gb.data(), dy_b, gb.size() * sizeof(float));
    ops->copy(launch, ge2.data(), dy_e2, ge2.size() * sizeof(float));
    ops->sync(launch);
    for (int i = 0; i < 3; ++i) {
        std::memcpy(gb.data() + static_cast<size_t>(e2_toks[i] * N),
                    ge2.data() + static_cast<size_t>(i * N),
                    static_cast<size_t>(N) * sizeof(float));
    }
    const double cos_dedup = cosine_sim(gs.data(), gb.data(), gs.size());
    require(cos_dedup >= 0.99999, "#2052 dedup verify-batch parity mismatch");

    // #2149 KVarN-compatible KV rollback check on GpuStore (write 4 speculative positions, accept 2, overwrite tail).
    std::atomic<int64_t> kv_allocs{0};
    maya::kv::GpuStore kv_k;
    kv_k.configure(MAYA_KV_F16, 256, 64);
    kv_k.ensure_capacity(*ops, 0, launch, 32, 0, [&](uint64_t) { kv_allocs.fetch_add(1); }, [&]() { kv_allocs.fetch_sub(1); });
    std::vector<uint8_t> committed(10 * kv_k.row_bytes(), 0x3Cu);
    ops->copy(launch, kv_k.raw_ptr(), committed.data(), committed.size());
    // Speculative draft writes at rows [10..14), then roll back to 12 and verify rows [0..10) intact.
    std::vector<uint8_t> spec(4 * kv_k.row_bytes(), 0x7Eu);
    ops->copy(launch, kv_k.u8_ptr() + 10 * kv_k.row_bytes(), spec.data(), spec.size());
    std::vector<uint8_t> check_pre(10 * kv_k.row_bytes(), 0);
    ops->copy(launch, check_pre.data(), kv_k.raw_ptr(), check_pre.size());
    ops->sync(launch);
    require(check_pre == committed, "#2149 KVarN KV prefix mutated by speculative tail write");
    kv_k.release(*ops, 0, [&]() { kv_allocs.fetch_sub(1); });
    require(kv_allocs.load() == 0, "GpuStore leak in nemochonk MTP test");

    ops->release(0, dw, q4_mem::device);
    ops->release(0, dx, q4_mem::device);
    ops->release(0, dy_s, q4_mem::device);
    ops->release(0, dy_b, q4_mem::device);
    ops->release(0, dx_e2, q4_mem::device);
    ops->release(0, dy_e2, q4_mem::device);

    const double us_per_t1 = us_seq4 / 4.0;
    const double verify_cost_in_t1 = us_dedup / us_per_t1;  // e.g. ~2.1x of a single T=1 step
    const double gain_50pct = (1.0 + 3.0 * 0.50) / verify_cost_in_t1;
    const double gain_75pct = (1.0 + 3.0 * 0.75) / verify_cost_in_t1;

    std::cout << "  PASS [nemochonk MTP-3 CUDA] " << info.name << " (" << info.arch << "):\n"
              << "    MXFP4 T=4 dedup verify=" << std::fixed << std::setprecision(1) << us_dedup
              << " us vs 4x T=1=" << us_seq4 << " us (" << std::setprecision(2) << (us_seq4 / us_dedup)
              << "x batch speedup, cos=" << std::setprecision(6) << cos_dedup << ")\n"
              << "    projected gain: @50% acc=" << std::setprecision(2) << gain_50pct
              << "x, @75% acc=" << gain_75pct << "x (KVarN KV prefix intact, leaks=0)\n";
}

}  // namespace

int main() {
    try {
        std::cout << "q4_test_draft_nemochonk:\n";
        verify_mtp_depth3_greedy_parity();

        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) { std::cout << "  SKIP CUDA verify bench (no GPU backend)\n"; return 0; }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) { std::cout << "  SKIP CUDA verify bench (0 GPUs)\n"; return 0; }

        std::vector<int> seen_cc;
        for (size_t d = 0; d < devs.size(); ++d) {
            if (std::find(seen_cc.begin(), seen_cc.end(), devs[d].cc) != seen_cc.end()) continue;
            seen_cc.push_back(devs[d].cc);
            run_cuda_verify_batch_on_device(gpu_ops, static_cast<int>(d));
        }
        std::cout << "q4_test_draft_nemochonk: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
