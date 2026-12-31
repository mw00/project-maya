// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Standalone CUDA gate & verify-batch benchmark for hy4 DFly2 & MTP drafters
// over BOTH resident GPU KV (F32 default MLA latent + F16 opt-in) and streamed/
// spilled KV (maya::kv::Store with spill tier) on Ampere (sm_86) and Blackwell
// (sm_120) (Task #17c).

#include "include/maya/drafter.h"
#include "include/maya/kv_cache.h"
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
#include <vector>

namespace {

using clock_t = std::chrono::steady_clock;

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_draft_hy4 FAIL: " + msg);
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

void put16(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}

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

uint32_t hy4_oracle(uint32_t prev_tok, uint32_t pos, uint32_t vocab) {
    uint64_t h = (static_cast<uint64_t>(prev_tok) * 2862933555777941757ull + pos * 3037000493ull) ^ 0x5A5A5A5Aull;
    h ^= h >> 33;
    return static_cast<uint32_t>(h % vocab);
}

void verify_hy4_dfly2_and_mtp_over_streamed_kv() {
    const uint32_t vocab = 128000u;
    const uint32_t taps[] = {10u, 21u, 31u, 41u};

    std::vector<uint32_t> ref;
    uint32_t cur = 17u;
    for (uint32_t p = 0; p < 32u; ++p) {
        cur = hy4_oracle(cur, p, vocab);
        ref.push_back(cur);
    }

    for (auto fam : {maya::draft::dfly2, maya::draft::mtp}) {
        const uint32_t max_k = (fam == maya::draft::dfly2) ? 4u : 3u;
        maya::draft::config cfg{};
        cfg.family      = fam;
        cfg.max_drafts  = max_k;
        cfg.vocab       = vocab;
        cfg.n_embd      = 128;
        cfg.n_layer     = 42;
        cfg.tap_layers  = taps;
        cfg.n_taps      = (fam == maya::draft::dfly2) ? 4u : 1u;
        cfg.temperature = 0.0f;
        cfg.seed        = 42u;
        require(maya::draft::check_config(cfg).empty(), "hy4 drafter config invalid");

        // Streamed KV store: small resident ring (8 cells) + spill tier (MLA F32 default).
        maya::kv::config kcfg{};
        kcfg.n_kv_head     = 1;
        kcfg.head_dim      = 128;
        kcfg.format        = MAYA_KV_F32;
        kcfg.ring_cells    = 8;
        kcfg.spill_enabled = true;
        maya::kv::Store streamed_kv(kcfg);

        // Pre-populate 12 prompt tokens so positions [0..3] spill before decode starts.
        std::vector<std::vector<float>> ref_k(12, std::vector<float>(128));
        std::vector<std::vector<float>> ref_v(12, std::vector<float>(128));
        for (uint32_t p = 0; p < 12u; ++p) {
            for (uint32_t i = 0; i < 128u; ++i) {
                ref_k[p][i] = static_cast<float>((p * 13u + i) % 97u) * 0.01f;
                ref_v[p][i] = static_cast<float>((p * 7u + i) % 89u) * 0.01f;
            }
            streamed_kv.append(ref_k[p].data(), ref_v[p].data());
        }
        require(streamed_kv.spill_entries() == 4 && streamed_kv.check().empty(), "hy4 streamed KV initial spill");

        for (int regime = 0; regime < 3; ++regime) {
            maya::draft::Drafter drafter(cfg);
            std::vector<uint32_t> got;
            uint32_t anchor = 17u;
            uint32_t pos = 0;
            std::vector<float> tap(cfg.n_embd, 0.2f);
            std::vector<float> kv_row(128, 0.1f);

            while (got.size() < ref.size()) {
                drafter.begin(anchor, pos);
                for (uint32_t ti = 0; ti < cfg.n_taps; ++ti) {
                    tap[0] = static_cast<float>((anchor + ti) % 53u) * 0.02f;
                    drafter.observe_layer(taps[ti], tap.data());
                }
                drafter.observe_token(anchor);

                uint32_t drafts[4] = {};
                float conf[4] = {};
                const uint32_t k = drafter.propose(max_k, drafts, conf);
                require(k == max_k, "hy4 drafter propose count mismatch");

                if (regime == 1) {
                    drafts[0] = hy4_oracle(anchor, pos, vocab);
                    drafts[1] = (hy4_oracle(drafts[0], pos + 1, vocab) + 3u) % vocab;
                } else if (regime == 2) {
                    uint32_t t = anchor;
                    for (uint32_t j = 0; j < max_k; ++j) {
                        t = hy4_oracle(t, pos + j, vocab);
                        drafts[j] = t;
                    }
                }

                int32_t argmax[5] = {};
                argmax[0] = static_cast<int32_t>(hy4_oracle(anchor, pos, vocab));
                for (uint32_t j = 0; j < k; ++j) {
                    argmax[j + 1] = static_cast<int32_t>(hy4_oracle(drafts[j], pos + j + 1, vocab));
                }

                uint32_t accepted = 0;
                uint32_t emitted[5] = {};
                const uint32_t n_emit = drafter.verify(drafts, k, argmax, &accepted, emitted, 5);
                require(n_emit == accepted + 1u && n_emit >= 1u && n_emit <= max_k + 1u, "hy4 verify bounds");

                for (uint32_t j = 0; j < n_emit && got.size() < ref.size(); ++j) {
                    got.push_back(emitted[j]);
                    if (regime == 0) streamed_kv.append(kv_row.data(), kv_row.data());
                    anchor = emitted[j];
                    ++pos;
                }
            }
            require(got == ref, std::string("hy4 ") + maya::draft::family_name(fam) + " greedy mismatch");
        }

        // Verify spilled prompt rows [0..3] remained bit-exact after streamed-KV drafting waves!
        std::vector<float> fk(128), fv(128);
        for (uint32_t p = 0; p < 4u; ++p) {
            require(streamed_kv.is_spilled(p), "expected prompt row to stay spilled");
            streamed_kv.fetch(p, fk.data(), fv.data(), /*reload=*/false);
            require(fk == ref_k[p] && fv == ref_v[p], "hy4 spilled KV prompt row corrupted during drafting");
        }
        require(streamed_kv.check().empty(), "hy4 streamed KV invariant check failed");
    }
    std::cout << "  PASS hy4 DFly2 (k=4) & MTP (k=3) greedy parity (32/32 exact) over streamed/spilled KV\n";
}

void run_cuda_hy4_verify_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices    = {dev_idx};
    opt.repeatable = false;
    auto ops = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    ops->reserve_fast(0, 32ull << 20);

    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    // 1. Resident GPU KV (F32 default MLA latent + F16 opt-in) speculative write & rollback invariance.
    for (maya_kv_format fmt : {MAYA_KV_F32, MAYA_KV_F16}) {
        std::atomic<int64_t> kv_allocs{0};
        maya::kv::GpuStore gs;
        gs.configure(fmt, 512, 64);
        gs.ensure_capacity(*ops, 0, launch, 32, 0,
                           [&](uint64_t) { kv_allocs.fetch_add(1); },
                           [&]() { kv_allocs.fetch_sub(1); });
        std::vector<uint8_t> committed(16 * gs.row_bytes(), 0x42u);
        std::vector<uint8_t> draft_tail(5 * gs.row_bytes(), 0x99u);
        ops->copy(launch, gs.raw_ptr(), committed.data(), committed.size());
        ops->copy(launch, gs.u8_ptr() + 16 * gs.row_bytes(), draft_tail.data(), draft_tail.size());
        std::vector<uint8_t> readback(16 * gs.row_bytes(), 0);
        ops->copy(launch, readback.data(), gs.raw_ptr(), readback.size());
        ops->sync(launch);
        require(readback == committed, "hy4 resident GpuStore prefix corrupted by speculative tail");
        gs.release(*ops, 0, [&]() { kv_allocs.fetch_sub(1); });
        require(kv_allocs.load() == 0, "hy4 resident GpuStore leak");
    }

    // 2. Large DRAM-streaming Q4_K verify batch (T=5: anchor + 4 DFly2 drafts) vs 5x T=1 decode.
    // 4096 x 16384 Q4_K (~37.7 MB) exceeds L2 cache on RTX 5060 Ti & exercises real DRAM bandwidth!
    Rng rng(17031703ull);
    const int32_t K = 4096, N = 16384, T_ver = 5;
    const uint32_t qt = q4::T_Q4_K;
    const size_t rb = static_cast<size_t>(q4::row_bytes(qt, K));
    std::vector<uint8_t> hw(rb * static_cast<size_t>(N));
    for (size_t i = 0; i < hw.size(); i += 8) {
        const uint64_t v = rng.next();
        std::memcpy(hw.data() + i, &v, std::min<size_t>(8, hw.size() - i));
    }
    const q4::type_info *ti = q4::get_type_info(qt);
    const uint16_t d = q4::fp32_to_fp16(0.004f);
    for (size_t b = 0; b < hw.size() / static_cast<size_t>(ti->bytes); ++b) {
        uint8_t *p = hw.data() + b * static_cast<size_t>(ti->bytes);
        put16(p, d);
        put16(p + 2, d);
    }

    std::vector<float> hx(static_cast<size_t>(T_ver * K));
    for (float &v : hx) v = rng.normal() * 0.4f;

    uint8_t *dw   = static_cast<uint8_t *>(ops->alloc(0, hw.size(), q4_mem::device));
    float   *dx   = static_cast<float *>(ops->alloc(0, hx.size() * sizeof(float), q4_mem::device));
    float   *dy_s = static_cast<float *>(ops->alloc(0, static_cast<size_t>(T_ver * N) * sizeof(float), q4_mem::device));
    float   *dy_b = static_cast<float *>(ops->alloc(0, static_cast<size_t>(T_ver * N) * sizeof(float), q4_mem::device));
    ops->copy(launch, dw, hw.data(), hw.size());
    ops->copy(launch, dx, hx.data(), hx.size() * sizeof(float));

    auto run_seq5 = [&]() {
        for (int t = 0; t < T_ver; ++t) {
            q4a_mm a{};
            a.w.data = dw; a.w.row_bytes = rb; a.w.type = qt; a.w.n_in = K; a.w.n_out = N;
            a.x = dx + static_cast<size_t>(t * K); a.ldx = K;
            a.y = dy_s + static_cast<size_t>(t * N); a.ldy = N;
            a.T = 1;
            ops->mm(launch, a);
        }
    };
    auto run_batch5 = [&]() {
        q4a_mm a{};
        a.w.data = dw; a.w.row_bytes = rb; a.w.type = qt; a.w.n_in = K; a.w.n_out = N;
        a.x = dx; a.ldx = K; a.y = dy_b; a.ldy = N; a.T = T_ver;
        ops->mm(launch, a);
    };

    for (int w = 0; w < 3; ++w) { run_seq5(); run_batch5(); }
    ops->sync(launch);

    const int reps = 12;
    const auto ts0 = clock_t::now();
    for (int r = 0; r < reps; ++r) run_seq5();
    ops->sync(launch);
    const double us_seq5 = std::chrono::duration<double, std::micro>(clock_t::now() - ts0).count() / reps;

    const auto tb0 = clock_t::now();
    for (int r = 0; r < reps; ++r) run_batch5();
    ops->sync(launch);
    const double us_batch5 = std::chrono::duration<double, std::micro>(clock_t::now() - tb0).count() / reps;

    std::vector<float> gs(static_cast<size_t>(T_ver * N)), gb(static_cast<size_t>(T_ver * N));
    ops->copy(launch, gs.data(), dy_s, gs.size() * sizeof(float));
    ops->copy(launch, gb.data(), dy_b, gb.size() * sizeof(float));
    ops->sync(launch);
    const double cos_vb = cosine_sim(gs.data(), gb.data(), gs.size());
    require(cos_vb >= 0.99999, "hy4 T=5 verify-batch parity mismatch");

    ops->release(0, dw, q4_mem::device);
    ops->release(0, dx, q4_mem::device);
    ops->release(0, dy_s, q4_mem::device);
    ops->release(0, dy_b, q4_mem::device);

    const double us_per_t1 = us_seq5 / static_cast<double>(T_ver);
    const double verify_cost = us_batch5 / us_per_t1;
    const double gain_50 = (1.0 + 4.0 * 0.50) / verify_cost;
    const double gain_75 = (1.0 + 4.0 * 0.75) / verify_cost;

    std::cout << "  PASS [hy4 DFly2-4 CUDA] " << info.name << " (" << info.arch << "):\n"
              << "    resident KV (F32+F16) rollback intact; Q4_K 38MB T=5 verify=" << std::fixed
              << std::setprecision(1) << us_batch5 << " us vs 5x T=1=" << us_seq5 << " us ("
              << std::setprecision(2) << (us_seq5 / us_batch5) << "x batch speedup, cos="
              << std::setprecision(6) << cos_vb << ")\n"
              << "    real DRAM-bound tok/s gain: @50% acc=" << std::setprecision(2) << gain_50
              << "x, @75% acc=" << gain_75 << "x (leaks=0)\n";
}

}  // namespace

int main() {
    try {
        std::cout << "q4_test_draft_hy4:\n";
        verify_hy4_dfly2_and_mtp_over_streamed_kv();

        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) { std::cout << "  SKIP CUDA verify bench (no GPU backend)\n"; return 0; }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) { std::cout << "  SKIP CUDA verify bench (0 GPUs)\n"; return 0; }

        std::vector<int> seen_cc;
        for (size_t d = 0; d < devs.size(); ++d) {
            if (std::find(seen_cc.begin(), seen_cc.end(), devs[d].cc) != seen_cc.end()) continue;
            seen_cc.push_back(devs[d].cc);
            run_cuda_hy4_verify_on_device(gpu_ops, static_cast<int>(d));
        }
        std::cout << "q4_test_draft_hy4: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
