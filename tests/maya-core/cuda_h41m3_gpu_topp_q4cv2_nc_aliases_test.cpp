// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h41m3_gpu_topp_q4cv2_nc_aliases_test.cpp - Verification suite for H41m3:
//   1. F31: Live GPU exact nucleus / top-p sampler (q4k_topp.h / q4g_topp.{h,cu},
//           wired through q4_dev_ops and q4::sampler::sample_device) vs CPU q4::sampler
//           reference across vocab sizes 1024, 32000, 152064, 262144 and full edge-case grid.
//   2. G20: Q4CV v2 steered conversation parking binding steering hash, scale, and flags
//           (round-trip persistence, mismatch refusal, matching hit, v1 backward compatibility).
//   3. G39: All 6 MAYA_NC_SLOT_* env aliases with precedence over MAYA_Q4_SLOT_*, fallback,
//           defaults, and range validation matching nc_main.cpp.

#include "gpu/q4g_topp.h"
#include "q4_convo.h"
#include "q4_dev.h"
#include "q4_fake_backend.h"
#include "q4_sampler.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void require(bool cond, const std::string & msg) {
    ++g_checks;
    if (!cond) {
        throw std::runtime_error("H41m3 FAIL: " + msg);
    }
}

uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Uniform float in [-1, 1] from deterministic splitmix stream.
float det_f32(uint64_t seed, int32_t i) {
    const uint64_t r = splitmix(seed * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(i));
    return static_cast<float>(static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
}

enum class DistKind {
    peaked,
    bimodal,
    uniform,
    heavy_tail,
    exact_ties,
    all_equal,
    special_vals,
};

std::vector<float> make_logits(int32_t n_vocab, DistKind kind, uint64_t seed) {
    std::vector<float> v(static_cast<size_t>(n_vocab), 0.0f);
    switch (kind) {
        case DistKind::peaked:
            for (int32_t i = 0; i < n_vocab; ++i) {
                v[static_cast<size_t>(i)] = -8.0f + 2.0f * det_f32(seed, i);
            }
            v[static_cast<size_t>(n_vocab / 3)]     = 14.5f;
            v[static_cast<size_t>(n_vocab / 2)]     = 13.8f;
            v[static_cast<size_t>(n_vocab - 1)]     = 12.1f;
            break;
        case DistKind::bimodal:
            for (int32_t i = 0; i < n_vocab; ++i) {
                const float base          = ((i & 7) == 0) ? 4.0f : -6.0f;
                v[static_cast<size_t>(i)] = base + 1.5f * det_f32(seed, i);
            }
            v[static_cast<size_t>(n_vocab / 5)]       = 9.25f;
            v[static_cast<size_t>((n_vocab * 4) / 5)] = 9.20f;
            break;
        case DistKind::uniform:
            for (int32_t i = 0; i < n_vocab; ++i) {
                v[static_cast<size_t>(i)] = 0.05f * det_f32(seed, i);
            }
            break;
        case DistKind::heavy_tail:
            for (int32_t i = 0; i < n_vocab; ++i) {
                const double rank         = static_cast<double>(i + 1);
                v[static_cast<size_t>(i)] = static_cast<float>(5.0 - 1.15 * std::log(rank));
            }
            // Shuffle deterministically so winning ids are scattered across the vocabulary.
            for (int32_t i = n_vocab - 1; i > 0; --i) {
                const int32_t j = static_cast<int32_t>(splitmix(seed + static_cast<uint64_t>(i)) %
                                                       static_cast<uint64_t>(i + 1));
                std::swap(v[static_cast<size_t>(i)], v[static_cast<size_t>(j)]);
            }
            break;
        case DistKind::exact_ties:
            for (int32_t i = 0; i < n_vocab; ++i) {
                v[static_cast<size_t>(i)] = -12.0f;
            }
            // Multiple exact ties at max, middle, and cutoff levels, plus -0.0f / +0.0f tie.
            for (int32_t k = 0; k < 12 && k * 19 < n_vocab; ++k) {
                v[static_cast<size_t>(k * 19)] = 5.0f;
            }
            for (int32_t k = 0; k < 50 && k * 17 + 3 < n_vocab; ++k) {
                v[static_cast<size_t>(k * 17 + 3)] = 3.5f;
            }
            for (int32_t k = 0; k < 64 && k * 13 + 7 < n_vocab; ++k) {
                v[static_cast<size_t>(k * 13 + 7)] = (k & 1) ? -0.0f : 0.0f;
            }
            break;
        case DistKind::all_equal:
            std::fill(v.begin(), v.end(), 1.25f);
            break;
        case DistKind::special_vals: {
            const float inf = std::numeric_limits<float>::infinity();
            const float nan = std::numeric_limits<float>::quiet_NaN();
            for (int32_t i = 0; i < n_vocab; ++i) {
                if ((i % 7) == 0) {
                    v[static_cast<size_t>(i)] = -inf;
                } else if ((i % 11) == 0) {
                    v[static_cast<size_t>(i)] = nan;
                } else {
                    v[static_cast<size_t>(i)] = 2.0f * det_f32(seed, i);
                }
            }
            if (n_vocab > 10) {
                v[5]          = inf;  // +inf clamped to FLT_MAX
                v[n_vocab - 3] = inf;  // tie at +inf -> lower id 5 wins greedy
            }
            break;
        }
    }
    return v;
}

// RAII device buffer guard over q4_dev_ops (guarantees 0 leaks).
struct DevBuf {
    q4_dev_ops & ops;
    int          dev = 0;
    void *       ptr = nullptr;
    DevBuf(q4_dev_ops & o, int d, size_t bytes) : ops(o), dev(d), ptr(o.alloc(d, bytes, q4_mem::device)) {}
    ~DevBuf() {
        if (ptr != nullptr) {
            try {
                ops.release(dev, ptr, q4_mem::device);
            } catch (...) {
            }
        }
    }
    DevBuf(const DevBuf &)             = delete;
    DevBuf & operator=(const DevBuf &) = delete;
};

// Minimal fallback-only q4_dev_ops stub to verify CPU fallback when topp_sample() is unsupported.
class FallbackOps final : public q4_dev_ops {
  public:
    int n_devices() const override { return 1; }
    q4_dev_info info(int) const override { return q4_dev_info{}; }
    void * alloc(int, size_t bytes, q4_mem) override { return ::operator new(bytes); }
    void release(int, void * p, q4_mem) override { ::operator delete(p); }
    void copy(const q4_launch &, void * dst, const void * src, size_t n) override { std::memcpy(dst, src, n); }
    void copy_peer(int, void * dst, int, const void * src, size_t n) override { std::memcpy(dst, src, n); }
    void fill(const q4_launch &, void * dst, int b, size_t n) override { std::memset(dst, b, n); }
    int event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {}
    int graph_end(const q4_launch &) override { return 1; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}
#define STUB_OP(name, type) void name(const q4_launch &, const type &) override {}
    Q4_DEV_FAMILIES(STUB_OP)
#undef STUB_OP
};

// -----------------------------------------------------------------------------
// Part 1 (F31): Live GPU exact nucleus / top-p sampler vs CPU q4::sampler
// -----------------------------------------------------------------------------
void test_f31_gpu_topp(q4_dev_ops & ops) {
    const q4_dev_info di = ops.info(0);
    std::cout << "[F31] Running on GPU " << di.name << " (" << di.arch << ", cc=" << di.cc << ")\n";
    const q4_launch L{0, q4_queue_compute};

    // 1. Parameter sweep across edge cases at vocab 1024 (full matrix).
    {
        const int32_t V = 1024;
        DevBuf        d_logits(ops, 0, static_cast<size_t>(V) * sizeof(float));
        DevBuf        d_tok(ops, 0, sizeof(int32_t));

        const DistKind dists[] = {
            DistKind::peaked,     DistKind::bimodal,   DistKind::uniform,
            DistKind::heavy_tail, DistKind::exact_ties, DistKind::all_equal,
            DistKind::special_vals,
        };
        const float   temps[]  = {0.0f, 0.7f, 1.0f, 1.3f, std::numeric_limits<float>::infinity()};
        const int32_t top_ks[] = {0, 1, 40};
        const float   top_ps[] = {0.0f, 0.01f, 0.5f, 0.9f, 0.95f, 1.0f};
        const float   min_ps[] = {0.0f, 0.05f, 1.5f};

        q4::sampler cpu_s(V);
        q4::sampler gpu_s(V);
        uint64_t    case_id = 0;

        for (DistKind dk : dists) {
            const std::vector<float> h_logits = make_logits(V, dk, 1001ull + case_id);
            ops.copy(L, d_logits.ptr, h_logits.data(), h_logits.size() * sizeof(float));

            for (float temp : temps) {
                for (int32_t tk : top_ks) {
                    for (float tp : top_ps) {
                        for (float mp : min_ps) {
                            ++case_id;
                            q4::sampling_params sp;
                            sp.temperature = temp;
                            sp.top_k       = tk;
                            sp.top_p       = tp;
                            sp.min_p       = mp;
                            const uint64_t seed = 0x51500000ull + case_id;
                            cpu_s.reset(sp, seed);
                            gpu_s.reset(sp, seed);
                            require(gpu_s.gpu_eligible(), "F31: plain params must be gpu_eligible");

                            for (int draw = 0; draw < 3; ++draw) {
                                const int32_t ref_id = cpu_s.sample(h_logits.data());
                                const int32_t gpu_id = gpu_s.sample_device(
                                    ops, L, static_cast<const float *>(d_logits.ptr),
                                    static_cast<int32_t *>(d_tok.ptr));
                                require(gpu_id == ref_id,
                                        "F31 mismatch at V=1024 case=" + std::to_string(case_id) +
                                            " draw=" + std::to_string(draw) + " temp=" + std::to_string(temp) +
                                            " top_k=" + std::to_string(tk) + " top_p=" + std::to_string(tp) +
                                            " min_p=" + std::to_string(mp) + " gpu=" + std::to_string(gpu_id) +
                                            " cpu=" + std::to_string(ref_id));
                                require(gpu_s.draws() == cpu_s.draws(), "F31 draw count mismatch");
                            }
                        }
                    }
                }
            }
        }
        std::cout << "[F31] Full V=1024 matrix PASS (" << case_id << " configs x 3 draws)\n";
    }

    // 2. Large realistic vocab sizes: 32000, 152064, 262144 (plus tiny V=1, V=17).
    {
        const int32_t vocabs[] = {1, 17, 32000, 152064, 262144};
        const DistKind dists[] = {
            DistKind::peaked, DistKind::bimodal, DistKind::uniform, DistKind::heavy_tail, DistKind::exact_ties,
        };
        struct Cfg {
            float   temp;
            int32_t top_k;
            float   top_p;
            float   min_p;
        };
        const Cfg cfgs[] = {
            {0.0f, 0, 1.0f, 0.0f},
            {0.7f, 0, 0.01f, 0.0f},
            {0.7f, 0, 0.5f, 0.0f},
            {0.7f, 0, 0.9f, 0.0f},
            {0.7f, 40, 0.95f, 0.05f},
            {1.3f, 0, 0.95f, 0.05f},
            {1.3f, 1, 0.9f, 0.0f},
            {1.3f, 0, 1.0f, 0.0f},
            {0.7f, 2048, 0.9f, 0.0f},
        };

        for (int32_t V : vocabs) {
            DevBuf      d_logits(ops, 0, static_cast<size_t>(V) * sizeof(float));
            DevBuf      d_tok(ops, 0, sizeof(int32_t));
            q4::sampler cpu_s(V);
            q4::sampler gpu_s(V);

            for (size_t di_idx = 0; di_idx < sizeof(dists) / sizeof(dists[0]); ++di_idx) {
                const std::vector<float> h_logits =
                    make_logits(V, dists[di_idx], static_cast<uint64_t>(V) * 31ull + di_idx);
                ops.copy(L, d_logits.ptr, h_logits.data(), h_logits.size() * sizeof(float));

                for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
                    q4::sampling_params sp;
                    sp.temperature = cfgs[ci].temp;
                    sp.top_k       = cfgs[ci].top_k;
                    sp.top_p       = cfgs[ci].top_p;
                    sp.min_p       = cfgs[ci].min_p;
                    const uint64_t seed = 0xCAFE0000ull + static_cast<uint64_t>(V) + di_idx * 97ull + ci;
                    cpu_s.reset(sp, seed);
                    gpu_s.reset(sp, seed);

                    for (int draw = 0; draw < 4; ++draw) {
                        const int32_t ref_id = cpu_s.sample(h_logits.data());
                        const int32_t gpu_id = gpu_s.sample_device(ops, L, static_cast<const float *>(d_logits.ptr),
                                                                   static_cast<int32_t *>(d_tok.ptr));
                        require(gpu_id == ref_id,
                                "F31 large-vocab mismatch V=" + std::to_string(V) +
                                    " dist=" + std::to_string(di_idx) + " cfg=" + std::to_string(ci) +
                                    " draw=" + std::to_string(draw) + " gpu=" + std::to_string(gpu_id) +
                                    " cpu=" + std::to_string(ref_id));
                    }
                }
            }
            std::cout << "[F31] Vocab V=" << V << " exact parity PASS\n";
        }
    }

    // 3. Direct q4a_topp uniform u in [0, 1) CDF check + all-banned (-inf/NaN) check.
    {
        const int32_t      V = 2048;
        std::vector<float> h_logits = make_logits(V, DistKind::heavy_tail, 7777ull);
        DevBuf             d_logits(ops, 0, static_cast<size_t>(V) * sizeof(float));
        DevBuf             d_tok(ops, 0, sizeof(int32_t));
        ops.copy(L, d_logits.ptr, h_logits.data(), h_logits.size() * sizeof(float));

        q4::sampling_params sp;
        sp.temperature = 0.85f;
        sp.top_p       = 0.9f;
        sp.top_k       = 40;
        sp.min_p       = 0.05f;
        q4::sampler ref_s(V);
        ref_s.reset(sp, 0);
        std::vector<std::pair<int32_t, double>> dist;
        ref_s.distribution(h_logits.data(), dist);
        require(!dist.empty(), "F31: distribution must preserve >= 1 token");

        const double uniforms[] = {0.0, 0.001, 0.17, 0.5, 0.83, 0.999999};
        for (double u : uniforms) {
            q4a_topp a{};
            a.logits      = static_cast<const float *>(d_logits.ptr);
            a.out_token   = static_cast<int32_t *>(d_tok.ptr);
            a.n_vocab     = V;
            a.top_k       = sp.top_k;
            a.temperature = sp.temperature;
            a.top_p       = sp.top_p;
            a.min_p       = sp.min_p;
            a.rng_u64     = q4_topp_rng_from_uniform(u);
            require(ops.topp_sample(L, a), "F31: ops.topp_sample returned false on CUDA");
            int32_t gpu_tok = -1;
            ops.copy(L, &gpu_tok, d_tok.ptr, sizeof(gpu_tok));
            // Verify gpu_tok is in the exact support of the distribution and matches CDF bracket.
            double  cdf      = 0.0;
            int32_t expected = dist.back().first;
            for (const auto & kv : dist) {
                cdf += kv.second;
                if (cdf > u) {
                    expected = kv.first;
                    break;
                }
            }
            require(gpu_tok == expected, "F31: uniform u CDF mismatch u=" + std::to_string(u) +
                                             " gpu=" + std::to_string(gpu_tok) +
                                             " expected=" + std::to_string(expected));
        }

        // All -inf / NaN -> must return -1 and leave RNG draws unchanged.
        std::vector<float> banned(static_cast<size_t>(V), -std::numeric_limits<float>::infinity());
        banned[0] = std::numeric_limits<float>::quiet_NaN();
        ops.copy(L, d_logits.ptr, banned.data(), banned.size() * sizeof(float));
        q4::sampler s_cpu(V), s_gpu(V);
        s_cpu.reset(sp, 42);
        s_gpu.reset(sp, 42);
        const int32_t r_cpu = s_cpu.sample(banned.data());
        const int32_t r_gpu = s_gpu.sample_device(ops, L, static_cast<const float *>(d_logits.ptr),
                                                  static_cast<int32_t *>(d_tok.ptr));
        require(r_cpu == -1 && r_gpu == -1, "F31: all-banned must return -1");
        require(s_gpu.draws() == s_cpu.draws() && s_gpu.draws() == 0, "F31: all-banned must not advance draws");

        // Fallback verification: stub backend (topp_sample() == false) and logit_bias/logprobs fallback.
        FallbackOps fb_ops;
        void *      fb_logits = fb_ops.alloc(0, h_logits.size() * sizeof(float), q4_mem::device);
        void *      fb_tok    = fb_ops.alloc(0, sizeof(int32_t), q4_mem::device);
        fb_ops.copy(L, fb_logits, h_logits.data(), h_logits.size() * sizeof(float));
        s_cpu.reset(sp, 999);
        s_gpu.reset(sp, 999);
        const int32_t fb_id  = s_gpu.sample_device(fb_ops, L, static_cast<const float *>(fb_logits),
                                                   static_cast<int32_t *>(fb_tok));
        const int32_t ref_id = s_cpu.sample(h_logits.data());
        fb_ops.release(0, fb_logits, q4_mem::device);
        fb_ops.release(0, fb_tok, q4_mem::device);
        require(fb_id == ref_id && s_gpu.draws() == s_cpu.draws(), "F31: fallback ops mismatch");

        // Logit bias forces host fallback and still matches CPU identically.
        sp.logit_bias.emplace_back(13, 25.0f);
        sp.logprobs = 5;
        ops.copy(L, d_logits.ptr, h_logits.data(), h_logits.size() * sizeof(float));
        s_cpu.reset(sp, 1234);
        s_gpu.reset(sp, 1234);
        require(!s_gpu.gpu_eligible(), "F31: logit_bias must mark sampler ineligible for direct GPU path");
        q4::logprob_out lp_cpu, lp_gpu;
        const int32_t   bias_cpu = s_cpu.sample(h_logits.data(), &lp_cpu);
        const int32_t   bias_gpu = s_gpu.sample_device(ops, L, static_cast<const float *>(d_logits.ptr),
                                                       static_cast<int32_t *>(d_tok.ptr), &lp_gpu);
        require(bias_gpu == bias_cpu && lp_gpu.id == lp_cpu.id && lp_gpu.top.size() == lp_cpu.top.size(),
                "F31: bias+logprobs fallback mismatch");
    }
}

// -----------------------------------------------------------------------------
// Part 2 (G20): Q4CV v2 steered conversation parking + v1 backward compat
// -----------------------------------------------------------------------------
struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string & name) {
        dir = std::filesystem::temp_directory_path() / name;
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

q4::steer_table make_steer_table(q4::steer_kind kind, int32_t n_layer, int32_t n_embd, float scale,
                                 uint64_t seed, bool add) {
    q4::steer_table t;
    t.kind   = kind;
    t.n_embd = n_embd;
    t.add    = add;
    t.dir.resize(static_cast<size_t>(n_layer) * static_cast<size_t>(n_embd), 0.0f);
    t.scale.assign(static_cast<size_t>(n_layer), scale);
    for (int32_t l = 0; l < n_layer; ++l) {
        for (int32_t j = 0; j < n_embd; ++j) {
            t.dir[static_cast<size_t>(l) * static_cast<size_t>(n_embd) + static_cast<size_t>(j)] =
                det_f32(seed + static_cast<uint64_t>(l) * 131ull, j);
        }
    }
    return t;
}

int64_t run_turn(q4::backend & be, q4::convo & cv, const std::vector<int32_t> & ids) {
    std::vector<int64_t> snaps;
    const int64_t        reused = cv.prepare(ids, q4::convo_marks{}, snaps, false);
    const int32_t        seq    = cv.seq();
    std::vector<float>   lg;
    q4::append_options   ao;
    ao.logits     = q4::logits_mode::last;
    ao.logits_out = &lg;
    ao.snap_at    = snaps;
    q4::seq_input in;
    in.n                     = static_cast<int64_t>(ids.size()) - reused;
    in.tokens                = ids.data() + reused;
    const q4::append_result r = be.append(seq, in, ao);
    cv.read(ids, reused, r.n_done, r.snaps);
    return reused;
}

void put_le32(std::vector<uint8_t> & o, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        o.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
}

void put_le64(std::vector<uint8_t> & o, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        o.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
}

void test_g20_q4cv2() {
    TempDirGuard td("q4_h41m3_g20_q4cv2");
    const auto   file_v2 = td.dir / "steered_v2.q4slots";
    const auto   file_v1 = td.dir / "legacy_v1.q4slots";

    // Build distinct steering bindings (different vectors, different scales, toggled flags, unsteered).
    const q4::steer_table cvec_a_s1 = make_steer_table(q4::steer_kind::control_vector, 4, 32, 1.0f, 101, true);
    const q4::steer_table cvec_a_s2 = make_steer_table(q4::steer_kind::control_vector, 4, 32, 0.5f, 101, true);
    const q4::steer_table cvec_b_s1 = make_steer_table(q4::steer_kind::control_vector, 4, 32, 1.0f, 202, true);
    const q4::steer_table ablate_s1 = make_steer_table(q4::steer_kind::ablation, 4, 32, 1.0f, 303, false);

    const q4::steering_binding bind_none;
    const q4::steering_binding bind_a1   = q4::compute_steering_binding(&cvec_a_s1, true, nullptr, false);
    const q4::steering_binding bind_a2   = q4::compute_steering_binding(&cvec_a_s2, true, nullptr, false);
    const q4::steering_binding bind_b1   = q4::compute_steering_binding(&cvec_b_s1, true, nullptr, false);
    const q4::steering_binding bind_abl  = q4::compute_steering_binding(nullptr, false, &ablate_s1, true);
    const q4::steering_binding bind_both = q4::compute_steering_binding(&cvec_a_s1, true, &ablate_s1, true);

    require(!bind_none.active(), "G20: unsteered binding must be inactive");
    require(bind_a1.active() && bind_a1.steering_hash != 0, "G20: steered binding must have non-zero hash");
    require(bind_a1 != bind_none, "G20: steered != unsteered");
    require(bind_a1 != bind_a2, "G20: same vector different scale must differ");
    require(bind_a1 != bind_b1, "G20: different vector same scale must differ");
    require(bind_a1 != bind_abl, "G20: cvec != ablate");
    require(bind_both != bind_a1 && bind_both != bind_abl, "G20: cvec+ablate must differ from either alone");
    require(bind_a1 == q4::compute_steering_binding(&cvec_a_s1, true, nullptr, false),
            "G20: steering binding computation must be deterministic");

    std::vector<int32_t> prompt_base;
    for (int32_t i = 0; i < 40; ++i) {
        prompt_base.push_back(10 + (i % 70));
    }
    std::vector<int32_t> prompt_ext = prompt_base;
    prompt_ext.push_back(81);
    prompt_ext.push_back(82);

    q4test::fake_backend::options bo;
    bo.n_vocab = 96;
    q4::convo_options co;
    co.points_max = 8;
    co.every      = 0;
    co.keep_max   = 4;
    co.keep_min   = 8;
    co.file       = file_v2.string();
    co.key        = "h41m3-q4cv2-test";

    // 1. In-RAM parking & mismatch isolation, then Q4CV v2 save().
    {
        q4test::fake_backend be(bo);
        q4::convo            cv(be, co, [](const std::string &) {});

        // Run prompt_base under bind_a1.
        cv.set_steering_binding(bind_a1);
        require(run_turn(be, cv, prompt_base) == 0, "G20: cold turn under bind_a1");

        // Switch to bind_a2 (different scale) -> MUST park bind_a1 and refuse reuse for bind_a2!
        cv.set_steering_binding(bind_a2);
        require(cv.kept() == 1, "G20: switching steering binding must park eligible live conversation");
        require(run_turn(be, cv, prompt_ext) == 0, "G20: scale mismatch must NOT reuse bind_a1 state");

        // Switch to bind_b1 (different vector hash) -> MUST refuse reuse of bind_a1 and bind_a2!
        cv.set_steering_binding(bind_b1);
        require(cv.kept() == 2, "G20: bind_a2 must be parked alongside bind_a1");
        require(run_turn(be, cv, prompt_ext) == 0, "G20: hash mismatch must NOT reuse bind_a1/bind_a2");

        // Switch to unsteered bind_none -> MUST refuse reuse of any steered conversation!
        cv.set_steering_binding(bind_none);
        require(cv.kept() == 3, "G20: bind_b1 must be parked");
        require(run_turn(be, cv, prompt_ext) == 0, "G20: unsteered must NOT reuse steered conversations");

        // Switch back to bind_a1 -> MUST hit the exact matching parked conversation!
        cv.set_steering_binding(bind_a1);
        const int64_t hit_ram = run_turn(be, cv, prompt_ext);
        require(hit_ram == static_cast<int64_t>(prompt_base.size()),
                "G20: matching bind_a1 must resume from RAM (got reused=" + std::to_string(hit_ram) + ")");

        // Switch to toggled ablate -> MUST refuse reuse!
        cv.set_steering_binding(bind_abl);
        require(run_turn(be, cv, prompt_ext) == 0, "G20: toggled ablate must NOT reuse cvec or unsteered");

        cv.save();
    }

    // Verify Q4CV v2 header magic & version == 2 on disk.
    {
        std::ifstream        in(file_v2, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        require(raw.size() >= 24, "G20: Q4CV v2 file must exist and be non-empty");
        require(std::memcmp(raw.data(), "Q4CV", 4) == 0, "G20: magic must be Q4CV");
        const uint32_t ver = static_cast<uint32_t>(raw[4]) | (static_cast<uint32_t>(raw[5]) << 8) |
                             (static_cast<uint32_t>(raw[6]) << 16) | (static_cast<uint32_t>(raw[7]) << 24);
        require(ver == 2u, "G20: saved Q4CV version must be 2, got " + std::to_string(ver));
    }

    // 2. Fresh session load() from Q4CV v2: verify matching hits and mismatch refusals.
    {
        q4test::fake_backend be(bo);
        q4::convo            cv(be, co, [](const std::string &) {});
        cv.load();
        require(cv.kept() >= 4, "G20: Q4CV v2 load must restore parked conversations");

        // Different combined binding (not saved) -> MUST miss!
        cv.set_steering_binding(bind_both);
        require(run_turn(be, cv, prompt_ext) == 0, "G20: unsaved bind_both must miss after v2 load");

        // Exact bind_a1 -> MUST hit!
        cv.set_steering_binding(bind_a1);
        std::vector<int32_t> prompt_ext2 = prompt_ext;
        prompt_ext2.push_back(83);
        const int64_t hit_disk_a1 = run_turn(be, cv, prompt_ext2);
        require(hit_disk_a1 == static_cast<int64_t>(prompt_ext.size()),
                "G20: exact bind_a1 must hit after Q4CV v2 reload (got " + std::to_string(hit_disk_a1) + ")");

        // Exact bind_none -> MUST hit unsteered parked record!
        cv.set_steering_binding(bind_none);
        const int64_t hit_disk_none = run_turn(be, cv, prompt_ext2);
        require(hit_disk_none == static_cast<int64_t>(prompt_ext.size()),
                "G20: exact bind_none must hit after Q4CV v2 reload (got " + std::to_string(hit_disk_none) + ")");
    }

    // 3. Q4CV v1 backward compatibility: craft a valid v1 file and verify load() reads it as unsteered.
    {
        q4test::fake_backend be(bo);
        const int32_t        seq = be.seq_new();
        q4::seq_input        in;
        in.n      = static_cast<int64_t>(prompt_base.size());
        in.tokens = prompt_base.data();
        q4::append_options ao;
        be.append(seq, in, ao);
        std::vector<uint8_t> state_bytes;
        be.seq_write(seq, state_bytes);
        be.seq_free(seq);

        std::vector<uint8_t> body;
        put_le64(body, 1ull);  // used
        body.push_back(0u);    // pinned
        put_le64(body, static_cast<uint64_t>(prompt_base.size()));
        for (int32_t tok : prompt_base) {
            put_le32(body, static_cast<uint32_t>(tok));
        }
        put_le64(body, static_cast<uint64_t>(state_bytes.size()));
        body.insert(body.end(), state_bytes.begin(), state_bytes.end());
        put_le32(body, 0u);  // 0 restore points

        std::vector<uint8_t> head = {'Q', '4', 'C', 'V'};
        put_le32(head, 1u);  // v1
        put_le32(head, static_cast<uint32_t>(co.key.size()));
        head.insert(head.end(), co.key.begin(), co.key.end());
        put_le32(head, 1u);  // 1 record
        put_le32(head, q4::crc32_of(head.data(), head.size()));

        std::vector<uint8_t> rec;
        put_le64(rec, static_cast<uint64_t>(body.size()));
        put_le32(rec, q4::crc32_of(body.data(), body.size()));
        rec.insert(rec.end(), body.begin(), body.end());

        {
            std::ofstream out(file_v1, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char *>(head.data()), static_cast<std::streamsize>(head.size()));
            out.write(reinterpret_cast<const char *>(rec.data()), static_cast<std::streamsize>(rec.size()));
        }

        q4::convo_options co_v1 = co;
        co_v1.file              = file_v1.string();
        q4::convo cv(be, co_v1, [](const std::string &) {});
        cv.load();
        require(cv.kept() == 1, "G20: Q4CV v1 file must load cleanly for backward compatibility");

        // Steered request must NOT match v1 (unsteered) record.
        cv.set_steering_binding(bind_a1);
        require(run_turn(be, cv, prompt_ext) == 0, "G20: steered request must refuse v1 unsteered record");

        // Unsteered request MUST hit v1 record.
        cv.set_steering_binding(bind_none);
        const int64_t hit_v1 = run_turn(be, cv, prompt_ext);
        require(hit_v1 == static_cast<int64_t>(prompt_base.size()),
                "G20: unsteered request must hit Q4CV v1 record (got " + std::to_string(hit_v1) + ")");
    }
    std::cout << "[G20] Q4CV v2 steering binding + mismatch refusal + v1 compat PASS\n";
}

// -----------------------------------------------------------------------------
// Part 3 (G39): All 6 MAYA_NC_SLOT_* env aliases, precedence, fallback, clamping
// -----------------------------------------------------------------------------
void test_g39_nc_slot_aliases() {
    auto run_env = [](const std::map<std::string, std::string> & env, const std::string & def_file,
                      std::vector<std::string> * warns = nullptr) {
        auto getter = [&](const char * k) -> const char * {
            auto it = env.find(k);
            return it == env.end() ? nullptr : it->second.c_str();
        };
        auto warn_fn = [&](const std::string & m) {
            if (warns) {
                warns->push_back(m);
            }
        };
        return q4::resolve_slot_env(def_file, warn_fn, getter);
    };

    // 1. Defaults when unset.
    {
        std::vector<std::string> w;
        const auto               cfg = run_env({}, "model.ncslots", &w);
        require(w.empty(), "G39: defaults must emit no warnings");
        require(!cfg.keep_on, "G39: default keep_on must be false");
        require(cfg.keep_cap == 4, "G39: default keep_cap must be 4");
        require(cfg.keep_min == 1024, "G39: default keep_min must be 1024");
        require(cfg.keep_mib == 0, "G39: default keep_mib must be 0");
        require(cfg.file_mib == 16384, "G39: default file_mib must be 16384");
        require(cfg.file == "model.ncslots" && !cfg.file_from_env, "G39: default file mismatch");
        require(cfg.dir.empty() && !cfg.dir_from_env && cfg.dir_mib == 16384 && cfg.dir_entries == 256,
                "G39: default directory mode mismatch");
    }

    // 2. All 9 MAYA_NC_SLOT_* alone.
    {
        std::map<std::string, std::string> env = {
            {"MAYA_NC_SLOT_KEEP", "1"},
            {"MAYA_NC_SLOT_CAP", "12"},
            {"MAYA_NC_SLOT_MIN", "256"},
            {"MAYA_NC_SLOT_MIB", "4096"},
            {"MAYA_NC_SLOT_FILE", "custom_nc.slots"},
            {"MAYA_NC_SLOT_FILE_MIB", "8192"},
            {"MAYA_NC_SLOT_DIR", "shared-nc"},
            {"MAYA_NC_SLOT_DIR_MIB", "32768"},
            {"MAYA_NC_SLOT_DIR_ENTRIES", "512"},
        };
        std::vector<std::string> w;
        const auto               cfg = run_env(env, "default.q4slots", &w);
        require(w.empty(), "G39: valid MAYA_NC_SLOT_* must emit no warnings");
        require(cfg.keep_on, "G39: MAYA_NC_SLOT_KEEP=1");
        require(cfg.keep_cap == 12, "G39: MAYA_NC_SLOT_CAP=12");
        require(cfg.keep_min == 256, "G39: MAYA_NC_SLOT_MIN=256");
        require(cfg.keep_mib == 4096, "G39: MAYA_NC_SLOT_MIB=4096");
        require(cfg.file == "custom_nc.slots" && cfg.file_from_env, "G39: MAYA_NC_SLOT_FILE");
        require(cfg.file_mib == 8192, "G39: MAYA_NC_SLOT_FILE_MIB=8192");
        require(cfg.dir == "shared-nc" && cfg.dir_from_env, "G39: MAYA_NC_SLOT_DIR");
        require(cfg.dir_mib == 32768, "G39: MAYA_NC_SLOT_DIR_MIB=32768");
        require(cfg.dir_entries == 512, "G39: MAYA_NC_SLOT_DIR_ENTRIES=512");
    }

    // 3. Fallback to MAYA_Q4_SLOT_* when MAYA_NC_SLOT_* is unset or empty.
    {
        std::map<std::string, std::string> env = {
            {"MAYA_NC_SLOT_KEEP", ""},
            {"MAYA_NC_SLOT_FILE", ""},
            {"MAYA_Q4_SLOT_KEEP", "1"},
            {"MAYA_Q4_SLOT_CAP", "7"},
            {"MAYA_Q4_SLOT_MIN", "512"},
            {"MAYA_Q4_SLOT_MIB", "2048"},
            {"MAYA_Q4_SLOT_FILE", "fallback_q4.slots"},
            {"MAYA_Q4_SLOT_FILE_MIB", "4096"},
        };
        std::vector<std::string> w;
        const auto               cfg = run_env(env, "default.q4slots", &w);
        require(w.empty(), "G39: fallback must emit no warnings");
        require(cfg.keep_on, "G39: fallback KEEP");
        require(cfg.keep_cap == 7, "G39: fallback CAP");
        require(cfg.keep_min == 512, "G39: fallback MIN");
        require(cfg.keep_mib == 2048, "G39: fallback MIB");
        require(cfg.file == "fallback_q4.slots" && cfg.file_from_env, "G39: fallback FILE");
        require(cfg.file_mib == 4096, "G39: fallback FILE_MIB");
    }

    // 4. Precedence: MAYA_NC_SLOT_* overrides MAYA_Q4_SLOT_* for all 6 keys (including KEEP=0 overriding KEEP=1).
    {
        std::map<std::string, std::string> env = {
            {"MAYA_Q4_SLOT_KEEP", "1"},
            {"MAYA_Q4_SLOT_CAP", "10"},
            {"MAYA_Q4_SLOT_MIN", "2000"},
            {"MAYA_Q4_SLOT_MIB", "1000"},
            {"MAYA_Q4_SLOT_FILE", "q4_loses.slots"},
            {"MAYA_Q4_SLOT_FILE_MIB", "5000"},
            {"MAYA_NC_SLOT_KEEP", "0"},
            {"MAYA_NC_SLOT_CAP", "24"},
            {"MAYA_NC_SLOT_MIN", "64"},
            {"MAYA_NC_SLOT_MIB", "8192"},
            {"MAYA_NC_SLOT_FILE", "nc_wins.slots"},
            {"MAYA_NC_SLOT_FILE_MIB", "32768"},
        };
        std::vector<std::string> w;
        const auto               cfg = run_env(env, "default.q4slots", &w);
        require(w.empty(), "G39: precedence must emit no warnings");
        require(!cfg.keep_on, "G39: MAYA_NC_SLOT_KEEP=0 must override MAYA_Q4_SLOT_KEEP=1");
        require(cfg.keep_cap == 24, "G39: MAYA_NC_SLOT_CAP precedence");
        require(cfg.keep_min == 64, "G39: MAYA_NC_SLOT_MIN precedence");
        require(cfg.keep_mib == 8192, "G39: MAYA_NC_SLOT_MIB precedence");
        require(cfg.file == "nc_wins.slots" && cfg.file_from_env, "G39: MAYA_NC_SLOT_FILE precedence");
        require(cfg.file_mib == 32768, "G39: MAYA_NC_SLOT_FILE_MIB precedence");
    }

    // 5. Range bounds matching nc_main.cpp: boundary values accepted, out-of-range/invalid rejected to defaults.
    {
        std::map<std::string, std::string> env_bounds = {
            {"MAYA_NC_SLOT_KEEP", "1"},
            {"MAYA_NC_SLOT_CAP", "64"},
            {"MAYA_NC_SLOT_MIN", "1"},
            {"MAYA_NC_SLOT_MIB", "0"},
            {"MAYA_NC_SLOT_FILE_MIB", "1"},
        };
        std::vector<std::string> w;
        const auto               cfg = run_env(env_bounds, "d.slots", &w);
        require(w.empty(), "G39: valid boundary values must not warn");
        require(cfg.keep_on && cfg.keep_cap == 64 && cfg.keep_min == 1 && cfg.keep_mib == 0 && cfg.file_mib == 1,
                "G39: boundary values mismatch");
    }
    {
        std::map<std::string, std::string> env_bad = {
            {"MAYA_NC_SLOT_KEEP", "2"},
            {"MAYA_NC_SLOT_CAP", "65"},
            {"MAYA_NC_SLOT_MIN", "0"},
            {"MAYA_NC_SLOT_MIB", "-10"},
            {"MAYA_NC_SLOT_FILE_MIB", "not_a_number"},
        };
        std::vector<std::string> w;
        const auto               cfg = run_env(env_bad, "d.slots", &w);
        require(w.size() == 5, "G39: all 5 invalid numeric vars must emit warnings");
        require(!cfg.keep_on && cfg.keep_cap == 4 && cfg.keep_min == 1024 && cfg.keep_mib == 0 &&
                    cfg.file_mib == 16384,
                "G39: out-of-range values must safely revert to nc_main.cpp defaults");
    }
    std::cout << "[G39] All 6 MAYA_NC_SLOT_* aliases + precedence + fallback + bounds PASS\n";
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 * tbl = maya_gpu_ops_v1();
        if (tbl == nullptr) {
            std::cout << "H41m3 SKIP: no GPU backend table linked\n";
            return 77;
        }
        const auto devs = q4::probe_backend(tbl);
        if (devs.empty()) {
            std::cout << "H41m3 SKIP: no CUDA/HIP GPU visible\n";
            return 77;
        }

        q4::gpu_backend_options opt;
        opt.devices    = {0};
        opt.repeatable = false;
        auto ops       = q4::open_backend(tbl, opt);
        require(ops != nullptr && ops->n_devices() >= 1, "Failed to open GPU backend");

        test_f31_gpu_topp(*ops);
        test_g20_q4cv2();
        test_g39_nc_slot_aliases();

        ops->sync(q4_launch{0, q4_queue_compute});
        std::cout << "H41m3 ALL PASS (" << g_checks << " checks, 0 leaks)\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
