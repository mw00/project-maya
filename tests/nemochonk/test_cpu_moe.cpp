// Project Maya - nemochonk
// Unit & parity tests (plus optional --bench cold-RAM probe) for nc_cpu_moe.
#include "nc_cpu_moe.h"
#include "nc_threads.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr int kBlk = 32;
constexpr int kBlkBytes = 17;
constexpr float kVals[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

uint32_t lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float e8m0_half_f32(uint32_t c) {
    const uint32_t bits = (c >= 2u) ? ((c - 1u) << 23) : (0x00200000u << c);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float ref_clamped_relu2(float v) {
    if (!(v > 0.0f)) { return 0.0f; }
    if (v >= 160.0f) { return 256.0f; }
    const float t = 16.0f * std::tanh(v * 0.0625f);
    return t * t;
}

void fill_mxfp4(std::vector<uint8_t> & buf, int rows, int cols, uint32_t & seed) {
    const size_t rb = (size_t) (cols / kBlk) * (size_t) kBlkBytes;
    buf.resize((size_t) rows * rb);
    for (int r = 0; r < rows; ++r) {
        uint8_t * p = buf.data() + (size_t) r * rb;
        for (int b = 0; b < cols / kBlk; ++b, p += kBlkBytes) {
            p[0] = (uint8_t) (118u + (lcg(seed) % 12u));  // moderate E8M0 scale
            for (int j = 0; j < 16; ++j) {
                p[1 + j] = (uint8_t) (lcg(seed) >> 24);
            }
        }
    }
}

void ref_mxfp4_matvec(const uint8_t * w, int rows, int cols, const float * x, float * y) {
    const size_t rb = (size_t) (cols / kBlk) * (size_t) kBlkBytes;
    for (int r = 0; r < rows; ++r) {
        const uint8_t * p = w + (size_t) r * rb;
        double acc = 0.0;
        for (int b = 0; b < cols / kBlk; ++b, p += kBlkBytes) {
            const float dw = e8m0_half_f32(p[0]);
            const float * xb = x + b * kBlk;
            double bs = 0.0;
            for (int j = 0; j < 16; ++j) {
                bs += (double) kVals[p[1 + j] & 15] * (double) xb[j];
                bs += (double) kVals[p[1 + j] >> 4] * (double) xb[16 + j];
            }
            acc += bs * (double) dw;
        }
        y[r] = (float) acc;
    }
}

void ref_moe_fp32(int n_uniq, const std::vector<const uint8_t *> & up, const std::vector<const uint8_t *> & dn,
                  const int32_t * exp_off, const int32_t * pair_toks, const float * pair_wts,
                  const float * latent, float * out, int T, int L, int Fx) {
    std::memset(out, 0, (size_t) T * (size_t) L * sizeof(float));
    std::vector<float> h((size_t) Fx), o((size_t) L);
    for (int u = 0; u < n_uniq; ++u) {
        for (int p = exp_off[u]; p < exp_off[u + 1]; ++p) {
            const int t = pair_toks[p];
            ref_mxfp4_matvec(up[(size_t) u], Fx, L, latent + (size_t) t * (size_t) L, h.data());
            for (int j = 0; j < Fx; ++j) { h[(size_t) j] = ref_clamped_relu2(h[(size_t) j]); }
            ref_mxfp4_matvec(dn[(size_t) u], L, Fx, h.data(), o.data());
            float * dst = out + (size_t) t * (size_t) L;
            for (int j = 0; j < L; ++j) { dst[j] += pair_wts[p] * o[(size_t) j]; }
        }
    }
}

bool check_rel_l2(const char * label, const std::vector<float> & a, const std::vector<float> & b, double tol) {
    double num = 0.0, den = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
        if (std::fabs(d) > max_abs) { max_abs = std::fabs(d); }
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    if (rel > tol || !std::isfinite(rel)) {
        std::fprintf(stderr, "FAIL %s: rel_l2=%.6g max_abs=%.6g (tol=%.6g)\n", label, rel, max_abs, tol);
        return false;
    }
    std::printf("PASS %s: rel_l2=%.3e max_abs=%.3e\n", label, rel, max_abs);
    return true;
}

bool check_bit_exact(const char * label, const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", label, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            std::fprintf(stderr, "FAIL %s: first diff at %zu: %.8g (0x%08x) vs %.8g (0x%08x)\n",
                         label, i, a[i], ua, b[i], ub);
            return false;
        }
    }
    std::printf("PASS %s: bit-exact (%zu floats)\n", label, a.size());
    return true;
}

int run_bench() {
    const auto nodes = nc::numa_physical_cpus();
    const int nh = std::min((int) nodes.size(), nc::kMaxNumaPools);
    std::vector<std::unique_ptr<nc::thread_pool>> pools;
    std::vector<nc::thread_pool *> ptrs;
    int total_t = 0;
    for (int X = 0; X < nh; ++X) {
        const int nt = std::max(1, (int) nodes[(size_t) X].size());
        pools.emplace_back(new nc::thread_pool(nt, nodes[(size_t) X], 200, X == 0));
        ptrs.push_back(pools.back().get());
        total_t += nt;
    }
    constexpr int L = 768, Fx = 4096;
    const double gbps = nc::mxfp4_cpu_probe_gbps(ptrs.data(), nh, L, Fx);
    std::printf("CPU MoE bench: tier=%s [%s] threads=%d numa=%d cold_mxfp4_read=%.2f GB/s\n",
                nc::mxfp4_cpu_tier_name(), nc::mxfp4_cpu_tier_report(), total_t, nh, gbps);

    // Time a realistic 10-expert decode layer (T=1 and T=4, cold 64-expert rotating pool = 214 MiB)
    constexpr int kPoolExp = 64;
    const size_t up_rb = (size_t) (L / kBlk) * (size_t) kBlkBytes;
    const size_t dn_rb = (size_t) (Fx / kBlk) * (size_t) kBlkBytes;
    const size_t up_ps = (size_t) (Fx / nh) * up_rb;
    const size_t dn_ps = (size_t) (L / nh) * dn_rb;
    std::vector<std::vector<uint8_t>> up_pool((size_t) nh), dn_pool((size_t) nh);
    for (int X = 0; X < nh; ++X) {
        up_pool[(size_t) X].assign((size_t) kPoolExp * up_ps, 0x5Au);
        dn_pool[(size_t) X].assign((size_t) kPoolExp * dn_ps, 0xA5u);
    }
    std::vector<float> lat(4u * (size_t) L), out(4u * (size_t) L);
    for (size_t i = 0; i < lat.size(); ++i) { lat[i] = ((float) ((i * 17u) & 31u) - 16.0f) * 0.08f; }
    nc::CpuMoeScratch sc;
    for (int T : {1, 4}) {
        const int n_uniq = (T == 1) ? 10 : 28;
        std::vector<int32_t> off((size_t) n_uniq + 1u), toks;
        std::vector<float> wts;
        off[0] = 0;
        for (int u = 0; u < n_uniq; ++u) {
            const int cnt = (T == 1) ? 1 : (1 + (u % 2));
            for (int c = 0; c < cnt; ++c) {
                toks.push_back((u + c) % T);
                wts.push_back(0.1f);
            }
            off[(size_t) u + 1u] = (int32_t) toks.size();
        }
        std::vector<const uint8_t *> up_p[nc::kMaxNumaPools], dn_p[nc::kMaxNumaPools];
        const uint8_t * const * up_arr[nc::kMaxNumaPools];
        const uint8_t * const * dn_arr[nc::kMaxNumaPools];
        auto set_round = [&](int round) {
            for (int X = 0; X < nh; ++X) {
                up_p[X].resize((size_t) n_uniq);
                dn_p[X].resize((size_t) n_uniq);
                for (int u = 0; u < n_uniq; ++u) {
                    const int slot = (round * 11 + u) % kPoolExp;
                    up_p[X][(size_t) u] = up_pool[(size_t) X].data() + (size_t) slot * up_ps;
                    dn_p[X][(size_t) u] = dn_pool[(size_t) X].data() + (size_t) slot * dn_ps;
                }
                up_arr[X] = up_p[X].data();
                dn_arr[X] = dn_p[X].data();
            }
        };
        set_round(0);
        nc::mxfp4_moe_cpu_batch(ptrs.data(), nh, sc, n_uniq, up_arr, dn_arr,
                                off.data(), toks.data(), wts.data(), lat.data(), out.data(), T, L, Fx);
        constexpr int kIters = 28;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            set_round(it + 1);
            nc::mxfp4_moe_cpu_batch(ptrs.data(), nh, sc, n_uniq, up_arr, dn_arr,
                                    off.data(), toks.data(), wts.data(), lat.data(), out.data(), T, L, Fx);
        }
        const double ms = (double) std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - t0).count() * 1e-3;
        const double bytes = (double) kIters * (double) n_uniq * (double) (Fx * up_rb + L * dn_rb);
        std::printf("  T=%d (%d exp/layer x %d layers): %.2f ms total (%.3f ms/layer, eff=%.1f GB/s)\n",
                    T, n_uniq, kIters, ms, ms / (double) kIters, bytes / (ms * 1e6));
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        return run_bench();
    }
    std::printf("Active CPU MoE tier: %s [%s]\n", nc::mxfp4_cpu_tier_name(), nc::mxfp4_cpu_tier_report());

    bool ok = true;
    uint32_t seed = 0x12345678u;
    constexpr int L = 768;
    constexpr int Fx = 1024;  // % 256 == 0, fast to run in CI
    constexpr int kExps = 6;
    std::vector<std::vector<uint8_t>> up_w(kExps), dn_w(kExps);
    std::vector<const uint8_t *> up_p(kExps), dn_p(kExps);
    for (int e = 0; e < kExps; ++e) {
        fill_mxfp4(up_w[(size_t) e], Fx, L, seed);
        fill_mxfp4(dn_w[(size_t) e], L, Fx, seed);
        up_p[(size_t) e] = up_w[(size_t) e].data();
        dn_p[(size_t) e] = dn_w[(size_t) e].data();
    }

    constexpr int T = 4;
    std::vector<float> lat((size_t) T * (size_t) L);
    for (size_t i = 0; i < lat.size(); ++i) {
        lat[i] = ((float) ((int) (lcg(seed) % 2001u) - 1000)) * 0.002f;
    }

    // Build sparse routing for T=4 across kExps=6 experts
    const int32_t exp_off[kExps + 1] = {0, 2, 5, 6, 9, 10, 12};
    const int32_t pair_toks[12]      = {0, 2, 0, 1, 3, 1, 0, 2, 3, 2, 1, 3};
    const float   pair_wts[12]       = {0.4f, 0.3f, 0.25f, 0.5f, 0.2f, 0.3f, 0.35f, 0.4f, 0.5f, 0.3f, 0.2f, 0.3f};

    std::vector<float> ref_out((size_t) T * (size_t) L);
    ref_moe_fp32(kExps, up_p, dn_p, exp_off, pair_toks, pair_wts, lat.data(), ref_out.data(), T, L, Fx);

    nc::thread_pool pool1(1, {}, 50, true);
    nc::thread_pool pool4(4, {}, 50, true);
    nc::thread_pool * p1[1] = {&pool1};
    nc::thread_pool * p4[1] = {&pool4};
    const uint8_t * const * up_arr[1] = {up_p.data()};
    const uint8_t * const * dn_arr[1] = {dn_p.data()};

    nc::CpuMoeScratch sc;
    std::vector<float> out_scalar((size_t) T * (size_t) L);
    nc::mxfp4_moe_cpu_batch_tier("scalar", p4, 1, sc, kExps, up_arr, dn_arr,
                                 exp_off, pair_toks, pair_wts, lat.data(), out_scalar.data(), T, L, Fx);
    ok &= check_rel_l2("scalar vs fp32_ref", out_scalar, ref_out, 2.5e-2);

    // Every available SIMD tier must match fp32 ref closely and match avx2 bit-for-bit!
    const char * tiers[] = {"avx2", "avxvnni", "avx512", "avx512vnni"};
    std::vector<float> first_vec;
    const char * first_vec_name = nullptr;
    for (const char * tn : tiers) {
        if (!nc::mxfp4_cpu_tier_supported(tn)) { continue; }
        std::vector<float> out_t((size_t) T * (size_t) L);
        nc::mxfp4_moe_cpu_batch_tier(tn, p4, 1, sc, kExps, up_arr, dn_arr,
                                     exp_off, pair_toks, pair_wts, lat.data(), out_t.data(), T, L, Fx);
        ok &= check_rel_l2(tn, out_t, out_scalar, 1e-5);
        if (first_vec.empty()) {
            first_vec = out_t;
            first_vec_name = tn;
        } else {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "%s == %s", tn, first_vec_name);
            ok &= check_bit_exact(lbl, out_t, first_vec);
        }
    }

    // 1-thread vs 4-thread bit-identity
    std::vector<float> out_1t((size_t) T * (size_t) L), out_4t((size_t) T * (size_t) L);
    nc::mxfp4_moe_cpu_batch(p1, 1, sc, kExps, up_arr, dn_arr,
                            exp_off, pair_toks, pair_wts, lat.data(), out_1t.data(), T, L, Fx);
    nc::mxfp4_moe_cpu_batch(p4, 1, sc, kExps, up_arr, dn_arr,
                            exp_off, pair_toks, pair_wts, lat.data(), out_4t.data(), T, L, Fx);
    ok &= check_bit_exact("1-thread == 4-thread (flow)", out_1t, out_4t);

    // MTP bit-identity: token 0 computed alone (T=1) == token 0 inside T=4 batch!
    // Token 0 uses experts 0 (wt 0.4), 1 (wt 0.25), 3 (wt 0.35).
    const uint8_t * up_t0[3] = {up_p[0], up_p[1], up_p[3]};
    const uint8_t * dn_t0[3] = {dn_p[0], dn_p[1], dn_p[3]};
    const uint8_t * const * up_t0_arr[1] = {up_t0};
    const uint8_t * const * dn_t0_arr[1] = {dn_t0};
    const int32_t off_t0[4] = {0, 1, 2, 3};
    const int32_t tok_t0[3] = {0, 0, 0};
    const float   wt_t0[3]  = {0.4f, 0.25f, 0.35f};
    std::vector<float> out_t0((size_t) L);
    nc::mxfp4_moe_cpu_batch(p4, 1, sc, 3, up_t0_arr, dn_t0_arr,
                            off_t0, tok_t0, wt_t0, lat.data(), out_t0.data(), 1, L, Fx);
    std::vector<float> out_4t_tok0(out_4t.begin(), out_4t.begin() + L);
    ok &= check_bit_exact("T=1 == T=4[tok0] (MTP parity)", out_t0, out_4t_tok0);

    // 2-pool NUMA row-split == 1-pool bit-identity
    nc::thread_pool pool_a(2, {}, 50, true);
    nc::thread_pool pool_b(2, {}, 50, false);
    nc::thread_pool * p2[2] = {&pool_a, &pool_b};
    const size_t up_half = (size_t) (Fx / 2) * (size_t) (L / kBlk) * (size_t) kBlkBytes;
    const size_t dn_half = (size_t) (L / 2) * (size_t) (Fx / kBlk) * (size_t) kBlkBytes;
    std::vector<const uint8_t *> up_n0(kExps), up_n1(kExps), dn_n0(kExps), dn_n1(kExps);
    for (int e = 0; e < kExps; ++e) {
        up_n0[(size_t) e] = up_p[(size_t) e];
        up_n1[(size_t) e] = up_p[(size_t) e] + up_half;
        dn_n0[(size_t) e] = dn_p[(size_t) e];
        dn_n1[(size_t) e] = dn_p[(size_t) e] + dn_half;
    }
    const uint8_t * const * up_2[2] = {up_n0.data(), up_n1.data()};
    const uint8_t * const * dn_2[2] = {dn_n0.data(), dn_n1.data()};
    std::vector<float> out_2n((size_t) T * (size_t) L);
    nc::mxfp4_moe_cpu_batch(p2, 2, sc, kExps, up_2, dn_2,
                            exp_off, pair_toks, pair_wts, lat.data(), out_2n.data(), T, L, Fx);
    ok &= check_bit_exact("NH=2 NUMA == NH=1 flow", out_2n, out_4t);

    // CPU lane order (DS4_CPU_LANE_ORDER): filter disallowed, ignore dupes, append remaining allowed
    {
        const std::vector<int> allowed = {0, 1, 2, 3, 4, 5, 6, 7};
        const auto ord = nc::apply_cpu_lane_order(allowed, "4, 0, 99, 4, 2, -1");
        const std::vector<int> expect = {4, 0, 2, 1, 3, 5, 6, 7};
        const bool match = (ord == expect);
        std::printf("%s apply_cpu_lane_order\n", match ? "PASS" : "FAIL");
        ok &= match;
    }

    // Wave-balanced row-block sizing (ds4_lane_wave): L=768, ne=2, nt=16 -> r=48 (96 rows vs 128 at r=64)
    {
        const int r1 = nc::mxfp4_lane_wave_rows(768, 2, 16, 16, 64);
        const int r2 = nc::mxfp4_lane_wave_rows(4096, 1, 16, 32, 64);
        const bool match = (r1 == 48) && (r2 == 64);
        std::printf("%s mxfp4_lane_wave_rows (r1=%d r2=%d)\n", match ? "PASS" : "FAIL", r1, r2);
        ok &= match;
    }

    // Frozen load-time prefill stage cost fit & deterministic hardware-adaptive split solver
    {
        // 1. Exact linear recovery of two-term CPU cost (per-expert weight stream + per-pair compute)
        double ce = -1.0, cp = -1.0;
        const int n_exp = 32, c_lo = 32 * 4, c_hi = 32 * 16;
        const double true_ce = 22.5, true_cp = 3.25;
        const double t_lo = (double) n_exp * true_ce + (double) c_lo * true_cp;
        const double t_hi = (double) n_exp * true_ce + (double) c_hi * true_cp;
        nc::fit_prefill_cpu_cost(n_exp, c_lo, t_lo, c_hi, t_hi, ce, cp);
        bool fit_ok = (std::fabs(ce - true_ce) < 1e-6) && (std::fabs(cp - true_cp) < 1e-6);

        // Fallback when probe timing is noisy/flat (t_hi <= t_lo or negative intercept)
        double ce_fb = -1.0, cp_fb = -1.0;
        nc::fit_prefill_cpu_cost(n_exp, c_lo, 2000.0, c_hi, 1800.0, ce_fb, cp_fb);
        fit_ok &= (ce_fb == 0.0) && (std::fabs(cp_fb - (1800.0 / (double) c_hi)) < 1e-6);

        double ce_neg = -1.0, cp_neg = -1.0;
        nc::fit_prefill_cpu_cost(n_exp, c_lo, 200.0, c_hi, 2000.0, ce_neg, cp_neg);
        fit_ok &= (ce_neg == 0.0) && (std::fabs(cp_neg - (2000.0 / (double) c_hi)) < 1e-6);

        std::printf("%s fit_prefill_cpu_cost (ce=%.2f cp=%.2f fb_cp=%.2f)\n",
                    fit_ok ? "PASS" : "FAIL", ce, cp, cp_fb);
        ok &= fit_ok;

        // 2. Deterministic split + hardware adaptation across diverse simulated PCs
        std::vector<int32_t> counts(360);
        for (int i = 0; i < 360; ++i) {
            // Zipf-like descending active RAM expert counts for a T=512..2048 prefill chunk
            counts[(size_t) i] = std::max(1, (int) (180.0 / (1.0 + 0.12 * (double) i)));
        }
        const nc::PrefillStageCost slow_egpu{850.0, 20.0, 3.0};   // e.g. PCIe4 x4 eGPU + fast CPU
        const nc::PrefillStageCost fast_pcie{420.0, 35.0, 6.5};   // e.g. PCIe3/4 x16 + moderate CPU
        const nc::PrefillStageCost slow_cpu {300.0, 80.0, 18.0};  // e.g. fast PCIe + small/slow CPU
        const nc::PrefillStageCost tiny_link{5000.0, 2.0, 0.4};   // ultra-slow link -> stay on CPU

        const int k_egpu = nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 4, slow_egpu);
        const int k_pcie = nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 4, fast_pcie);
        const int k_scpu = nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 4, slow_cpu);
        const int k_tiny = nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 4, tiny_link);

        // Repeat determinism: 64 consecutive calls must return the exact same k
        bool det_ok = true;
        for (int r = 0; r < 64; ++r) {
            det_ok &= (nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 4, slow_egpu) == k_egpu);
            det_ok &= (nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 4, fast_pcie) == k_pcie);
        }
        // Optimality check for k_pcie against brute-force scan
        int64_t tot_p = 0;
        for (int32_t c : counts) { tot_p += c; }
        auto eval_t = [&](int k, const nc::PrefillStageCost & cost) {
            int64_t sp = 0;
            for (int i = 0; i < k; ++i) { sp += counts[(size_t) i]; }
            const double tg = (double) k * std::max(50.0, cost.gpu_us_per_exp);
            const double tc = (double) ((int) counts.size() - k) * std::max(0.0, cost.cpu_us_per_exp)
                            + (double) (tot_p - sp) * std::max(0.25, cost.cpu_us_per_pair);
            return std::max(tg, tc);
        };
        const double best_pcie_t = eval_t(k_pcie, fast_pcie);
        bool opt_ok = (best_pcie_t <= eval_t(0, fast_pcie) + 1e-6);
        for (int k = 4; k <= (int) counts.size(); ++k) {
            opt_ok &= (best_pcie_t <= eval_t(k, fast_pcie) + 1e-6);
        }
        // Edge cases
        const int k_small = nc::pick_prefill_stage_count(counts.data(), 3, 4, fast_pcie);
        const std::vector<int32_t> zeros(16, 0);
        const int k_zero = nc::pick_prefill_stage_count(zeros.data(), (int) zeros.size(), 4, fast_pcie);

        const bool split_ok = det_ok && opt_ok && (k_tiny == 0) && (k_small == 0) && (k_zero == 0) &&
                              (k_egpu >= 4) && (k_pcie > k_egpu) && (k_scpu > k_pcie);
        std::printf("%s pick_prefill_stage_count (egpu=%d pcie=%d slow_cpu=%d tiny=%d det=%d opt=%d)\n",
                    split_ok ? "PASS" : "FAIL", k_egpu, k_pcie, k_scpu, k_tiny, (int) det_ok, (int) opt_ok);
        ok &= split_ok;

        // 3. Deep-ring prefill-early overlap cost model: determinism, brute-force optimality,
        //    ring-depth benefit, and CPU-hidden-behind-Mixer zero-stage check
        nc::PrefillStageCost ring64{200.0, 20.0, 6.0, 80.0, 4.5, 64, 8};
        nc::PrefillStageCost ring16{200.0, 20.0, 6.0, 80.0, 4.5, 16, 8};
        const int k_early_2k = nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 2, ring64, true, 2048);
        const int k_early_4k = nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 2, ring64, true, 4096);
        const int k_no_early = nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 2, ring64, false, 2048);
        const int k_r16_2k   = nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 2, ring16, true, 2048);

        bool ring_det = true;
        for (int r = 0; r < 64; ++r) {
            ring_det &= (nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 2, ring64, true, 2048) == k_early_2k);
            ring_det &= (nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 2, ring64, true, 4096) == k_early_4k);
        }
        auto eval_ring = [&](int k, const nc::PrefillStageCost & c, bool early, int T_cur) {
            int64_t sp = 0;
            for (int i = 0; i < k; ++i) { sp += counts[(size_t) i]; }
            const double hs = (early && T_cur > 0) ? ((double) T_cur * c.head_us_per_tok) : 0.0;
            const double tc = (double) ((int) counts.size() - k) * c.cpu_us_per_exp
                            + (double) (tot_p - sp) * c.cpu_us_per_pair;
            if (k == 0) { return std::max(hs, tc); }
            const double dma = (k <= c.ring_experts)
                ? ((double) k * c.gpu_us_per_exp)
                : (std::max(hs, (double) c.ring_experts * c.gpu_us_per_exp) +
                   (double) (k - c.ring_experts) * c.gpu_us_per_exp);
            const double tg = std::max(hs + (double) k * c.gpu_wmma_us_per_exp,
                                       dma + (double) std::min(k, c.batch_experts) * c.gpu_wmma_us_per_exp);
            return std::max(tg, tc);
        };
        bool ring_opt = true;
        for (auto tc : std::vector<std::pair<bool, int>>{{true, 2048}, {true, 4096}, {false, 2048}}) {
            const int best_k = nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 2, ring64, tc.first, tc.second);
            const double best_val = eval_ring(best_k, ring64, tc.first, tc.second);
            ring_opt &= (best_val <= eval_ring(0, ring64, tc.first, tc.second) + 1e-6);
            for (int k = 2; k <= (int) counts.size(); ++k) {
                ring_opt &= (best_val <= eval_ring(k, ring64, tc.first, tc.second) + 1e-6);
            }
        }
        // When CPU finishes completely behind Mixer headstart (very fast CPU / huge headstart), stage 0
        nc::PrefillStageCost cpu_hidden{200.0, 2.0, 0.5, 80.0, 20.0, 64, 8};
        const int k_hidden = nc::pick_prefill_stage_count(counts.data(), (int) counts.size(), 2, cpu_hidden, true, 4096);
        const bool ring_ok = ring_det && ring_opt && (k_hidden == 0) &&
                             (k_early_2k >= 2) && (k_no_early >= 2) && (k_early_2k >= k_r16_2k);
        std::printf("%s pick_prefill_stage_count ring-overlap (e2k=%d e4k=%d no_e=%d r16=%d hid=%d det=%d opt=%d)\n",
                    ring_ok ? "PASS" : "FAIL", k_early_2k, k_early_4k, k_no_early, k_r16_2k, k_hidden,
                    (int) ring_det, (int) ring_opt);
        ok &= ring_ok;

        // A 128-pair expert costs four 32-pair probe units. With two experts
        // per batch, k=3 takes max(900,150)+400=1300us on GPU vs 1280us on CPU;
        // k=2 takes 2560us overall, k=4 takes 1700us. Legacy constant cost picks 4.
        const int32_t dense_counts[] = {128, 128, 128, 128};
        nc::PrefillStageCost density{50.0, 0.0, 10.0, 100.0, 0.0, 64, 2, 32};
        const int kd = nc::pick_prefill_stage_count(dense_counts, 4, 2, density);
        density.wmma_probe_pairs = 0;
        const int kl = nc::pick_prefill_stage_count(dense_counts, 4, 2, density);
        const bool density_ok = kd == 3 && kl == 4;
        std::printf("%s density-aware FIFO staging (scaled=%d legacy=%d)\n",
                    density_ok ? "PASS" : "FAIL", kd, kl);
        ok &= density_ok;

    }

    if (!ok) { return 1; }
    std::printf("ALL nc_test_cpu_moe CHECKS PASSED\n");
    return 0;
}
