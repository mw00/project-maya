// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h41k_glm_wy_dflash2_policy_test.cpp - Live GPU + shared-core test suite for Wave-4B Tier-2 H41k:
//   1. Live GPU GLM-5.3 KDA WY chunked prefill kernel vs FP64 reference across T = 1, 8, 32, 64
//      and DK = 128 (and DK = 64), verifying < 1e-4 max abs diff on both outputs and recurrent state,
//      plus multi-chunk streaming equivalence.
//   2. #2069: quant-block-aligned TP byte range alignment (`align_tp_byte_range`, `split_tp_quant_ranges`)
//      across Q4_0, Q4_K, Q6_K, Q8_0, F16, F32 for world sizes 2, 3, 4.
//   3. #1816: DraftPolicy least-squares quadratic cost fit (`t(k) = c0 + c1*k + c2*k^2`) + `MAYA_DS4_DRAFT_MAX`.
//   4. #1280: 16-token Hy4 copy-draft verify (`kHy4CopyDraftMax == 16`, live `verify_window_max() == 16`).
//   5. #2052 + live `dspark_chain` wiring: `dedup_tied_embed_output` + live `gpu_model` tied-embed VRAM
//      savings, prompt-chunk embedding dedup (`dedup_chunk_tokens`), 2-block DSpark XS2 chaining
//      (`DSparkChainConfig`, `should_chain_dspark_block2`, `dspark_block2_trim_rows`), and sampled DSpark
//      (`DS4_DSPARK_SAMPLE`, `DS4_DSPARK_QTEMP`).
//   6. #1702: Multi-slot `kda_bak_` snapshot/restore isolation + concurrent `--parallel 2` DFlash2
//      (`ModuleDFlash2Drafter` + `q4::serve_session`) verifying bit-exact parity and zero cross-slot clobber.
//   7. #1863: Explicit `slot=<N>` / `id_slot=<N>` pinning in `q4::serve_session` (pinning, auto `-1`,
//      out-of-range `ERR`, and busy-slot `ERR`).

#include "gpu/q4a_glm53.h"
#include "include/maya/model_recipe.h"
#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_serve.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/draft/draft_policy_h41k.h"
#include "src/draft/dspark_chain.h"
#include "src/draft/module_dflash2.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

#include <algorithm>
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
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h41k FAIL: " + msg);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.25f; }
};

std::vector<float> rand_vec(size_t n, float scale, Rng &rng) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = rng.normal() * scale;
    return v;
}

std::vector<uint8_t> f32_bytes(const std::vector<float> &v) {
    std::vector<uint8_t> b(v.size() * sizeof(float));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// -----------------------------------------------------------------------------
// Minimal GGUF v3 binary writer
// -----------------------------------------------------------------------------

struct GgufKv {
    std::string key;
    uint32_t type = 0;
    std::vector<uint8_t> val;
};

struct GgufTen {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    std::vector<uint8_t> data;
};

void push_u32(std::vector<uint8_t> &b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void push_i32(std::vector<uint8_t> &b, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    push_u32(b, u);
}
void push_u64(std::vector<uint8_t> &b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void push_f32(std::vector<uint8_t> &b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    push_u32(b, u);
}
void push_str(std::vector<uint8_t> &b, const std::string &s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

void kv_str(std::vector<GgufKv> &kvs, const std::string &k, const std::string &v) {
    GgufKv e{k, 8u, {}};
    push_str(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_u32(std::vector<GgufKv> &kvs, const std::string &k, uint32_t v) {
    GgufKv e{k, 4u, {}};
    push_u32(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_i32(std::vector<GgufKv> &kvs, const std::string &k, int32_t v) {
    GgufKv e{k, 5u, {}};
    push_i32(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_f32(std::vector<GgufKv> &kvs, const std::string &k, float v) {
    GgufKv e{k, 6u, {}};
    push_f32(e.val, v);
    kvs.push_back(std::move(e));
}
void kv_bool(std::vector<GgufKv> &kvs, const std::string &k, bool v) {
    GgufKv e{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}};
    kvs.push_back(std::move(e));
}
void kv_u32_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<uint32_t> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 4u);
    push_u64(e.val, a.size());
    for (uint32_t x : a) push_u32(e.val, x);
    kvs.push_back(std::move(e));
}
void kv_i32_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<int32_t> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 5u);
    push_u64(e.val, a.size());
    for (int32_t x : a) push_i32(e.val, x);
    kvs.push_back(std::move(e));
}
void kv_f32_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<float> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 6u);
    push_u64(e.val, a.size());
    for (float x : a) push_f32(e.val, x);
    kvs.push_back(std::move(e));
}
void kv_str_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<std::string> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 8u);
    push_u64(e.val, a.size());
    for (const auto &s : a) push_str(e.val, s);
    kvs.push_back(std::move(e));
}

void kv_bool_arr(std::vector<GgufKv> &kvs, const std::string &k, const std::vector<uint8_t> &a) {
    GgufKv e{k, 9u, {}};
    push_u32(e.val, 7u);
    push_u64(e.val, a.size());
    for (uint8_t x : a) e.val.push_back(x ? 1u : 0u);
    kvs.push_back(std::move(e));
}

void write_gguf_file(const std::string &path, const std::vector<GgufKv> &kvs, const std::vector<GgufTen> &ts) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(out, 3u);
    push_u64(out, ts.size());
    push_u64(out, kvs.size());
    for (const auto &kv : kvs) {
        push_str(out, kv.key);
        push_u32(out, kv.type);
        out.insert(out.end(), kv.val.begin(), kv.val.end());
    }
    const uint64_t align = 32ull;
    std::vector<uint64_t> offsets(ts.size(), 0ull);
    uint64_t cur = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        offsets[i] = cur;
        cur += ts[i].data.size();
        cur = (cur + align - 1ull) & ~(align - 1ull);
    }
    for (size_t i = 0; i < ts.size(); ++i) {
        push_str(out, ts[i].name);
        push_u32(out, static_cast<uint32_t>(ts[i].dims.size()));
        for (uint64_t d : ts[i].dims) push_u64(out, d);
        push_u32(out, ts[i].type);
        push_u64(out, offsets[i]);
    }
    while ((out.size() & (align - 1ull)) != 0ull) out.push_back(0u);
    const size_t data_base = out.size();
    out.resize(data_base + static_cast<size_t>(cur), 0u);
    for (size_t i = 0; i < ts.size(); ++i) {
        if (!ts[i].data.empty()) {
            std::memcpy(out.data() + data_base + offsets[i], ts[i].data.data(), ts[i].data.size());
        }
    }
    std::ofstream ofs(path, std::ios::binary);
    require(ofs.good(), "failed to open output file: " + path);
    ofs.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
    require(ofs.good(), "failed to write output file: " + path);
}

// -----------------------------------------------------------------------------
// Test 1: Live GPU GLM-5.3 KDA WY chunked prefill vs FP64 reference
// -----------------------------------------------------------------------------

void kda_recurrence_fp64_ref(int32_t T, int32_t H, int32_t DK,
                             const std::vector<float> &q, const std::vector<float> &k,
                             const std::vector<float> &v, const std::vector<float> &g1,
                             const std::vector<float> &beta,
                             std::vector<double> &state, std::vector<double> &out) {
    const size_t di    = static_cast<size_t>(H) * static_cast<size_t>(DK);
    const double scale = 1.0 / std::sqrt(static_cast<double>(DK));
    out.assign(static_cast<size_t>(T) * di, 0.0);

    for (int32_t h = 0; h < H; ++h) {
        double *S_h = state.data() + static_cast<size_t>(h) * static_cast<size_t>(DK) * static_cast<size_t>(DK);
        for (int32_t t = 0; t < T; ++t) {
            const size_t off = static_cast<size_t>(t) * di + static_cast<size_t>(h) * static_cast<size_t>(DK);
            const double bh  = static_cast<double>(beta[static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                        static_cast<size_t>(h)]);
            std::vector<double> eg(static_cast<size_t>(DK));
            for (int32_t i = 0; i < DK; ++i) eg[static_cast<size_t>(i)] = std::exp(static_cast<double>(g1[off + i]));
            for (int32_t j = 0; j < DK; ++j) {
                double u = 0.0;
                for (int32_t i = 0; i < DK; ++i) {
                    const double s_dec = S_h[static_cast<size_t>(i) * DK + j] * eg[static_cast<size_t>(i)];
                    u += s_dec * static_cast<double>(k[off + i]);
                }
                const double delta = (static_cast<double>(v[off + j]) - u) * bh;
                double o = 0.0;
                for (int32_t i = 0; i < DK; ++i) {
                    const double s_dec = S_h[static_cast<size_t>(i) * DK + j] * eg[static_cast<size_t>(i)];
                    const double s_new = s_dec + static_cast<double>(k[off + i]) * delta;
                    S_h[static_cast<size_t>(i) * DK + j] = s_new;
                    o += s_new * static_cast<double>(q[off + i]);
                }
                out[off + j] = o * scale;
            }
        }
    }
}

void test_1_glm53_kda_wy_gpu(q4_dev_ops *ops, int dev) {
    q4_launch launch{};
    launch.dev   = dev;
    launch.queue = q4_queue_compute;

    const int32_t H = 4;
    const int32_t dks[] = {128, 64};
    const int32_t ts[]  = {1, 8, 32, 64};

    for (int32_t DK : dks) {
        for (int32_t T : ts) {
            Rng rng(0x414b0000ull ^ (static_cast<uint64_t>(DK) << 16) ^ static_cast<uint64_t>(T));
            const size_t di    = static_cast<size_t>(H) * static_cast<size_t>(DK);
            const size_t tot   = static_cast<size_t>(T) * di;
            const size_t st_n  = static_cast<size_t>(H) * static_cast<size_t>(DK) * static_cast<size_t>(DK);
            const size_t bt_n  = static_cast<size_t>(T) * static_cast<size_t>(H);

            std::vector<float> h_q(tot), h_k(tot), h_v(tot), h_g1(tot), h_beta(bt_n), h_s0(st_n);
            for (size_t i = 0; i < tot; ++i) {
                h_q[i]  = rng.normal() * 0.25f;
                h_k[i]  = rng.normal() * 0.15f;
                h_v[i]  = rng.normal() * 0.35f;
                h_g1[i] = -0.05f - 0.8f * rng.uniform();  // negative log-decay as in GLM-5.3 KDA
            }
            // L2-normalize q and k per (t, h) like real GLM-5.3 KDA.
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t h = 0; h < H; ++h) {
                    const size_t off = static_cast<size_t>(t) * di + static_cast<size_t>(h) * DK;
                    double nq = 1e-6, nk = 1e-6;
                    for (int32_t i = 0; i < DK; ++i) {
                        nq += static_cast<double>(h_q[off + i]) * h_q[off + i];
                        nk += static_cast<double>(h_k[off + i]) * h_k[off + i];
                    }
                    const float iq = static_cast<float>(1.0 / std::sqrt(nq));
                    const float ik = static_cast<float>(1.0 / std::sqrt(nk));
                    for (int32_t i = 0; i < DK; ++i) {
                        h_q[off + i] *= iq;
                        h_k[off + i] *= ik;
                    }
                }
            }
            for (size_t i = 0; i < bt_n; ++i) h_beta[i] = 0.05f + 0.9f * rng.uniform();
            for (size_t i = 0; i < st_n; ++i) h_s0[i] = rng.normal() * 0.2f;

            std::vector<double> ref_state(h_s0.begin(), h_s0.end());
            std::vector<double> ref_out;
            kda_recurrence_fp64_ref(T, H, DK, h_q, h_k, h_v, h_g1, h_beta, ref_state, ref_out);

            float *d_q = static_cast<float *>(ops->alloc(dev, tot * sizeof(float), q4_mem::device));
            float *d_k = static_cast<float *>(ops->alloc(dev, tot * sizeof(float), q4_mem::device));
            float *d_v = static_cast<float *>(ops->alloc(dev, tot * sizeof(float), q4_mem::device));
            float *d_g = static_cast<float *>(ops->alloc(dev, tot * sizeof(float), q4_mem::device));
            float *d_b = static_cast<float *>(ops->alloc(dev, bt_n * sizeof(float), q4_mem::device));
            float *d_s = static_cast<float *>(ops->alloc(dev, st_n * sizeof(float), q4_mem::device));
            float *d_o = static_cast<float *>(ops->alloc(dev, tot * sizeof(float), q4_mem::device));

            ops->copy(launch, d_q, h_q.data(), tot * sizeof(float));
            ops->copy(launch, d_k, h_k.data(), tot * sizeof(float));
            ops->copy(launch, d_v, h_v.data(), tot * sizeof(float));
            ops->copy(launch, d_g, h_g1.data(), tot * sizeof(float));
            ops->copy(launch, d_b, h_beta.data(), bt_n * sizeof(float));
            ops->copy(launch, d_s, h_s0.data(), st_n * sizeof(float));

            q4a_glm53 a{};
            a.op    = q4_glm53_kda_recurrence;
            a.T     = T;
            a.H     = H;
            a.DK    = DK;
            a.x     = d_q;
            a.x2    = d_k;
            a.x3    = d_v;
            a.x4    = d_g;
            a.x5    = d_b;
            a.state = d_s;
            a.out   = d_o;
            ops->glm53_ext(launch, a);

            std::vector<float> gpu_out(tot), gpu_state(st_n);
            ops->copy(launch, gpu_out.data(), d_o, tot * sizeof(float));
            ops->copy(launch, gpu_state.data(), d_s, st_n * sizeof(float));
            ops->sync(launch);

            double max_out_diff = 0.0;
            for (size_t i = 0; i < tot; ++i) {
                require(std::isfinite(gpu_out[i]), "non-finite KDA output");
                max_out_diff = std::max(max_out_diff, std::fabs(static_cast<double>(gpu_out[i]) - ref_out[i]));
            }
            double max_st_diff = 0.0;
            for (size_t i = 0; i < st_n; ++i) {
                require(std::isfinite(gpu_state[i]), "non-finite KDA state");
                max_st_diff = std::max(max_st_diff, std::fabs(static_cast<double>(gpu_state[i]) - ref_state[i]));
            }
            require(max_out_diff < 1e-4, "KDA WY out diff >= 1e-4 for DK=" + std::to_string(DK) +
                                             " T=" + std::to_string(T) + " diff=" + std::to_string(max_out_diff));
            require(max_st_diff < 1e-4, "KDA WY state diff >= 1e-4 for DK=" + std::to_string(DK) +
                                            " T=" + std::to_string(T) + " diff=" + std::to_string(max_st_diff));

            // Multi-chunk streaming check at DK=128, T=32: 4 chunks of 8 must match 1 call of 32.
            if (DK == 128 && T == 32) {
                ops->copy(launch, d_s, h_s0.data(), st_n * sizeof(float));
                for (int32_t c0 = 0; c0 < T; c0 += 8) {
                    q4a_glm53 ac = a;
                    ac.T   = 8;
                    ac.x   = d_q + static_cast<size_t>(c0) * di;
                    ac.x2  = d_k + static_cast<size_t>(c0) * di;
                    ac.x3  = d_v + static_cast<size_t>(c0) * di;
                    ac.x4  = d_g + static_cast<size_t>(c0) * di;
                    ac.x5  = d_b + static_cast<size_t>(c0) * H;
                    ac.out = d_o + static_cast<size_t>(c0) * di;
                    ops->glm53_ext(launch, ac);
                }
                std::vector<float> chunk_out(tot), chunk_state(st_n);
                ops->copy(launch, chunk_out.data(), d_o, tot * sizeof(float));
                ops->copy(launch, chunk_state.data(), d_s, st_n * sizeof(float));
                ops->sync(launch);
                double cd = 0.0;
                for (size_t i = 0; i < tot; ++i) cd = std::max(cd, std::fabs(double(chunk_out[i] - gpu_out[i])));
                for (size_t i = 0; i < st_n; ++i) cd = std::max(cd, std::fabs(double(chunk_state[i] - gpu_state[i])));
                require(cd < 1e-5, "KDA WY 4x8 vs 1x32 mismatch: " + std::to_string(cd));
            }

            ops->release(dev, d_q, q4_mem::device);
            ops->release(dev, d_k, q4_mem::device);
            ops->release(dev, d_v, q4_mem::device);
            ops->release(dev, d_g, q4_mem::device);
            ops->release(dev, d_b, q4_mem::device);
            ops->release(dev, d_s, q4_mem::device);
            ops->release(dev, d_o, q4_mem::device);
            std::printf("  PASS  KDA WY GPU vs FP64 ref DK=%d T=%d (out_max=%.3e state_max=%.3e)\n",
                        DK, T, max_out_diff, max_st_diff);
        }
    }
}

// -----------------------------------------------------------------------------
// Test 2: #2069 Quant-block-aligned TP byte ranges
// -----------------------------------------------------------------------------

void test_2_tp_byte_range_alignment() {
    const uint32_t types[] = {q4::T_Q4_0, q4::T_Q4_K, q4::T_Q6_K, q4::T_Q8_0, q4::T_F16, q4::T_F32};
    for (uint32_t t : types) {
        const q4::type_info *ti = q4::get_type_info(t);
        require(ti != nullptr && ti->block > 0, "valid type info");
        const uint64_t total_elems = static_cast<uint64_t>(ti->block) * 17ull;  // prime block count
        const uint64_t total_bytes = q4::row_bytes(t, static_cast<int64_t>(total_elems));
        const uint64_t blk_bytes   = q4::row_bytes(t, ti->block);

        // Misaligned interior byte slice must expand cleanly to block boundaries without tearing.
        const uint64_t mis_b = (blk_bytes > 1ull) ? 1ull : 0ull;
        const uint64_t mis_e = blk_bytes * 3ull + ((blk_bytes > 1ull) ? 1ull : 0ull);
        const auto aligned   = maya::draft::align_tp_byte_range(t, mis_b, mis_e, total_bytes);
        require(aligned.aligned(), "aligned flag true");
        require(aligned.begin_byte == 0ull, "begin snaps down to block 0");
        const uint64_t expect_end_blk = (blk_bytes > 1ull) ? 4ull : 3ull;
        require(aligned.end_byte == blk_bytes * expect_end_blk, "end snaps up to quant block boundary");
        require(aligned.begin_elem == 0ull && aligned.end_elem == static_cast<uint64_t>(ti->block) * expect_end_blk,
                "element offsets match quant block boundaries");

        for (uint32_t world : {2u, 3u, 4u}) {
            const auto parts = maya::draft::split_tp_quant_ranges(t, total_elems, world);
            require(parts.size() == world, "world shard count");
            uint64_t cur_b = 0, cur_e = 0;
            for (const auto &p : parts) {
                require(p.aligned(), "every TP shard block-aligned");
                require(p.begin_byte == cur_b && p.begin_elem == cur_e, "contiguous non-overlapping TP shards");
                cur_b = p.end_byte;
                cur_e = p.end_elem;
            }
            require(cur_b == total_bytes && cur_e == total_elems, "TP shards cover full row exactly");
        }
    }
    std::printf("  PASS  #2069 align_tp_byte_range + split_tp_quant_ranges (6 quant types x worlds 2,3,4)\n");
}

// -----------------------------------------------------------------------------
// Test 3: #1816 DraftPolicy quadratic cost fit + MAYA_DS4_DRAFT_MAX
// -----------------------------------------------------------------------------

void test_3_draft_policy_quadratic() {
    // MAYA_DS4_DRAFT_MAX parsing.
    require(maya::draft::parse_ds4_draft_max(6, "") == 6, "empty falls back to default");
    require(maya::draft::parse_ds4_draft_max(6, "invalid") == 6, "invalid falls back to default");
    require(maya::draft::parse_ds4_draft_max(6, "-3") == 6, "negative falls back to default");
    require(maya::draft::parse_ds4_draft_max(6, "12") == 12, "valid override honored");
    require(maya::draft::parse_ds4_draft_max(6, "99") == maya::draft::kDraftMaxHardCap, "clamped to hard cap");

    // Exact quadratic verify latency t(k) = 10.0 + 0.8*k + 0.12*k^2.
    maya::draft::DraftPolicy pol(maya::draft::parse_ds4_draft_max(12, "10"));
    require(pol.max_drafts() == 10, "policy max_drafts reflects MAYA_DS4_DRAFT_MAX");
    for (int k = 0; k <= 8; ++k) {
        const double t_ms = 10.0 + 0.8 * k + 0.12 * k * k;
        pol.observe_timing(k, t_ms);
    }
    const auto f = pol.fit();
    require(f.valid, "quadratic fit valid");
    require(std::fabs(f.c0 - 10.0) < 1e-6 && std::fabs(f.c1 - 0.8) < 1e-6 && std::fabs(f.c2 - 0.12) < 1e-6,
            "least-squares quadratic fit exact");

    const int k_low  = pol.optimal_k(0.30);
    const int k_high = pol.optimal_k(0.92);
    require(k_high > k_low, "higher acceptance selects larger optimal k*");
    require(k_high <= pol.max_drafts(), "k* bounded by max_drafts");

    // Verify observed acceptance rate drives optimal_k when no override is passed.
    pol.observe_accept(10, 9);
    const int k_obs = pol.optimal_k();
    require(k_obs >= k_low && k_obs <= pol.max_drafts(), "observed acceptance k* in range");

    std::printf("  PASS  #1816 DraftPolicy quadratic fit (c0=%.2f c1=%.2f c2=%.2f k_low=%d k_high=%d)\n",
                f.c0, f.c1, f.c2, k_low, k_high);
}

// -----------------------------------------------------------------------------
// Test 4: #1280 16-token Hy4 copy-draft verify
// -----------------------------------------------------------------------------

void test_4_hy4_copy_draft_16() {
    require(maya::draft::kHy4CopyDraftMax == 16u, "kHy4CopyDraftMax == 16");
    require(maya::draft::hy4_copy_draft_verify_window(16u, 100u) == 16u, "16 drafts verify in one window");
    require(maya::draft::hy4_copy_draft_verify_window(24u, 100u) == 16u, "clamps at 16, not 8");
    require(maya::draft::hy4_copy_draft_verify_window(16u, 11u) == 11u, "bounded by remaining context");
    require(maya::draft::hy4_copy_draft_verify_window(0u, 32u) == 16u, "default 0 requests full 16");
    std::printf("  PASS  #1280 Hy4 16-token copy-draft verify window\n");
}

// -----------------------------------------------------------------------------
// Synthetic GLM-5.3-Flash + DFlash2 + DSpark XS2 builders (temp_directory_path)
// -----------------------------------------------------------------------------

struct SynthGlm53Dims {
    uint32_t n_layer      = 4;  // 3 KDA + 1 MLA/DSA
    uint32_t lead_dense   = 1;
    uint32_t E            = 64;
    uint32_t H            = 2;
    uint32_t kda_hd       = 64;  // Exercises new WY chunked KDA kernel (DK=64)!
    uint32_t CK           = 4;
    uint32_t QR           = 32;
    uint32_t KVR          = 512;
    uint32_t MK           = 32;
    uint32_t MV           = 32;
    uint32_t IH           = 2;
    uint32_t ID           = 32;
    uint32_t KP           = 4;
    uint32_t top_k        = 2048;
    uint32_t HC           = 4;
    uint32_t NE           = 8;
    uint32_t K_used       = 2;
    uint32_t FF           = 64;
    uint32_t FFD          = 64;
    uint32_t SFF          = 64;
    uint32_t V            = 64;
};

void write_synthetic_glm53_gguf(const std::string &path, const SynthGlm53Dims &d, bool tied_copy_output) {
    Rng rng(0x53a11f41ull);
    std::vector<GgufKv> kvs;
    kv_str(kvs, "general.architecture", "glm5-next");
    kv_str(kvs, "general.name", "synthetic-glm53-h41k");
    kv_u32(kvs, "glm5-next.block_count", d.n_layer);
    kv_u32(kvs, "glm5-next.leading_dense_block_count", d.lead_dense);
    kv_u32(kvs, "glm5-next.embedding_length", d.E);
    kv_u32(kvs, "glm5-next.attention.head_count", d.H);
    std::vector<uint32_t> hkv(d.n_layer, 0u);
    hkv[d.n_layer - 1u] = 1u;  // Last layer is MLA/DSA; earlier layers are KDA.
    kv_u32_arr(kvs, "glm5-next.attention.head_count_kv", hkv);
    kv_u32(kvs, "glm5-next.kda.head_dim", d.kda_hd);
    kv_u32(kvs, "glm5-next.ssm.conv_kernel", d.CK);
    kv_u32(kvs, "glm5-next.attention.key_length", d.KVR);
    kv_u32(kvs, "glm5-next.attention.key_length_mla", d.MK);
    kv_u32(kvs, "glm5-next.attention.value_length_mla", d.MV);
    kv_u32(kvs, "glm5-next.attention.q_lora_rank", d.QR);
    kv_u32(kvs, "glm5-next.attention.kv_lora_rank", d.KVR);
    kv_u32(kvs, "glm5-next.attention.indexer.head_count", d.IH);
    kv_u32(kvs, "glm5-next.attention.indexer.key_length", d.ID);
    kv_u32(kvs, "glm5-next.attention.indexer.kpool", d.KP);
    kv_u32(kvs, "glm5-next.attention.indexer.top_k", d.top_k);
    kv_bool(kvs, "glm5-next.attention.indexer.kpool_select_tail", true);
    kv_u32(kvs, "glm5-next.hyper_connection.count", d.HC);
    kv_u32(kvs, "glm5-next.hyper_connection.sinkhorn_iterations", 4u);
    kv_u32(kvs, "glm5-next.expert_count", d.NE);
    kv_u32(kvs, "glm5-next.expert_used_count", d.K_used);
    kv_u32(kvs, "glm5-next.expert_feed_forward_length", d.FF);
    kv_u32(kvs, "glm5-next.feed_forward_length", d.FFD);
    kv_u32(kvs, "glm5-next.expert_shared_count", 1u);
    kv_bool(kvs, "glm5-next.expert_weights_norm", true);
    kv_f32(kvs, "glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_f32(kvs, "glm5-next.attention.layer_norm_epsilon", 1e-4f);
    kv_f32(kvs, "glm5-next.hyper_connection.epsilon", 1e-6f);
    kv_f32(kvs, "glm5-next.kda.gate_lower_bound", -5.0f);
    kv_f32_arr(kvs, "glm5-next.swiglu_clamp_exp", std::vector<float>(d.n_layer, 7.0f));
    kv_u32(kvs, "glm5-next.vocab_size", d.V);
    kv_u32(kvs, "glm5-next.context_length", 4096u);

    std::vector<std::string> toks(d.V);
    for (uint32_t i = 0; i < d.V; ++i) toks[i] = "t" + std::to_string(i);
    kv_str_arr(kvs, "tokenizer.ggml.tokens", toks);
    kv_str(kvs, "tokenizer.ggml.model", "gpt2");
    kv_u32(kvs, "tokenizer.ggml.eos_token_id", d.V - 1u);

    std::vector<GgufTen> ts;
    auto add_f32 = [&](const std::string &name, std::vector<uint64_t> dims, const std::vector<float> &vals) {
        ts.push_back(GgufTen{name, std::move(dims), q4::T_F32, f32_bytes(vals)});
    };

    std::vector<float> emb(static_cast<size_t>(d.V) * d.E, 0.0f);
    for (uint32_t v = 0; v < d.V; ++v) {
        for (uint32_t e = 0; e < d.E; ++e) emb[static_cast<size_t>(v) * d.E + e] = rng.normal() * 0.08f;
        emb[static_cast<size_t>(v) * d.E + (v % d.E)] += 0.9f;
    }
    add_f32("token_embd.weight", {d.E, d.V}, emb);
    add_f32("output_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));

    if (tied_copy_output) {
        // Byte-identical separate output.weight tensor to exercise #2052 dedup_tied_embed_output!
        add_f32("output.weight", {d.E, d.V}, emb);
    } else {
        std::vector<float> out_w(static_cast<size_t>(d.V) * d.E, 0.0f);
        for (uint32_t v = 0; v < d.V; ++v) {
            for (uint32_t e = 0; e < d.E; ++e) out_w[static_cast<size_t>(v) * d.E + e] = rng.normal() * 0.04f;
            const uint32_t prev = (v == 0u) ? (d.V - 2u) : (v - 1u);
            if (v + 1u < d.V) out_w[static_cast<size_t>(v) * d.E + (prev % d.E)] += 3.5f;
        }
        add_f32("output.weight", {d.E, d.V}, out_w);
    }

    const uint32_t DI     = d.H * d.kda_hd;
    const uint32_t HC_OUT = d.HC * d.HC + 2u * d.HC;
    for (uint32_t il = 0; il < d.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool is_kda   = (hkv[il] == 0u);
        const float w_scale = 0.03f;

        add_f32(p + "attn_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
        add_f32(p + "ffn_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
        add_f32(p + "hc_attn_fn.weight", {d.HC * d.E, HC_OUT}, rand_vec(d.HC * d.E * HC_OUT, 0.02f, rng));
        add_f32(p + "hc_attn_base.weight", {HC_OUT}, rand_vec(HC_OUT, 0.1f, rng));
        add_f32(p + "hc_attn_scale.weight", {3u}, {0.1f, 0.1f, 0.1f});
        add_f32(p + "hc_ffn_fn.weight", {d.HC * d.E, HC_OUT}, rand_vec(d.HC * d.E * HC_OUT, 0.02f, rng));
        add_f32(p + "hc_ffn_base.weight", {HC_OUT}, rand_vec(HC_OUT, 0.1f, rng));
        add_f32(p + "hc_ffn_scale.weight", {3u}, {0.1f, 0.1f, 0.1f});

        if (is_kda) {
            add_f32(p + "attn_q.weight", {d.E, DI}, rand_vec(d.E * DI, w_scale, rng));
            add_f32(p + "attn_k.weight", {d.E, DI}, rand_vec(d.E * DI, w_scale, rng));
            add_f32(p + "attn_v.weight", {d.E, DI}, rand_vec(d.E * DI, w_scale, rng));
            add_f32(p + "attn_output.weight", {DI, d.E}, rand_vec(DI * d.E, w_scale, rng));
            add_f32(p + "ssm_conv1d_q.weight", {d.CK, DI}, rand_vec(d.CK * DI, 0.25f, rng));
            add_f32(p + "ssm_conv1d_k.weight", {d.CK, DI}, rand_vec(d.CK * DI, 0.25f, rng));
            add_f32(p + "ssm_conv1d_v.weight", {d.CK, DI}, rand_vec(d.CK * DI, 0.25f, rng));
            add_f32(p + "ssm_f_a.weight", {d.E, d.kda_hd}, rand_vec(d.E * d.kda_hd, w_scale, rng));
            add_f32(p + "ssm_f_b.weight", {d.kda_hd, DI}, rand_vec(d.kda_hd * DI, w_scale, rng));
            add_f32(p + "ssm_beta.weight", {d.E, d.H}, rand_vec(d.E * d.H, w_scale, rng));
            add_f32(p + "ssm_a", {d.H}, std::vector<float>(d.H, -0.5f));
            add_f32(p + "ssm_dt.bias", {DI}, rand_vec(DI, 0.1f, rng));
            add_f32(p + "ssm_g_a.weight", {d.E, d.kda_hd}, rand_vec(d.E * d.kda_hd, w_scale, rng));
            add_f32(p + "ssm_g_b.weight", {d.kda_hd, DI}, rand_vec(d.kda_hd * DI, w_scale, rng));
            add_f32(p + "ssm_norm.weight", {d.kda_hd}, std::vector<float>(d.kda_hd, 1.0f));
        } else {
            add_f32(p + "attn_q_a.weight", {d.E, d.QR}, rand_vec(d.E * d.QR, w_scale, rng));
            add_f32(p + "attn_q_a_norm.weight", {d.QR}, std::vector<float>(d.QR, 1.0f));
            add_f32(p + "attn_q_b.weight", {d.QR, d.H * d.MK}, rand_vec(d.QR * d.H * d.MK, w_scale, rng));
            add_f32(p + "attn_kv_a_mqa.weight", {d.E, d.KVR}, rand_vec(d.E * d.KVR, w_scale, rng));
            add_f32(p + "attn_kv_a_norm.weight", {d.KVR}, std::vector<float>(d.KVR, 1.0f));
            add_f32(p + "attn_k_b.weight", {d.MK, d.KVR, d.H}, rand_vec(d.MK * d.KVR * d.H, w_scale, rng));
            add_f32(p + "attn_v_b.weight", {d.KVR, d.MV, d.H}, rand_vec(d.KVR * d.MV * d.H, w_scale, rng));
            add_f32(p + "attn_output.weight", {d.H * d.MV, d.E}, rand_vec(d.H * d.MV * d.E, w_scale, rng));
            add_f32(p + "indexer.k_norm.weight", {d.ID}, std::vector<float>(d.ID, 1.0f));
            add_f32(p + "indexer.k_norm.bias", {d.ID}, rand_vec(d.ID, 0.05f, rng));
            add_f32(p + "indexer.proj.weight", {d.E, d.IH}, rand_vec(d.E * d.IH, w_scale, rng));
            add_f32(p + "indexer.attn_k.weight", {d.E, d.ID}, rand_vec(d.E * d.ID, w_scale, rng));
            add_f32(p + "indexer.attn_q_b.weight", {d.QR, d.IH * d.ID}, rand_vec(d.QR * d.IH * d.ID, w_scale, rng));
            add_f32(p + "indexer_compressor_gate.weight", {d.E, d.ID}, rand_vec(d.E * d.ID, w_scale, rng));
            add_f32(p + "indexer_compressor_ape.weight", {d.ID, d.KP}, rand_vec(d.ID * d.KP, 0.1f, rng));
        }

        if (il < d.lead_dense) {
            add_f32(p + "ffn_gate.weight", {d.E, d.FFD}, rand_vec(d.E * d.FFD, w_scale, rng));
            add_f32(p + "ffn_up.weight", {d.E, d.FFD}, rand_vec(d.E * d.FFD, w_scale, rng));
            add_f32(p + "ffn_down.weight", {d.FFD, d.E}, rand_vec(d.FFD * d.E, w_scale, rng));
        } else {
            add_f32(p + "ffn_gate_inp.weight", {d.E, d.NE}, rand_vec(d.E * d.NE, w_scale, rng));
            add_f32(p + "exp_probs_b.bias", {d.NE}, rand_vec(d.NE, 0.05f, rng));
            add_f32(p + "ffn_gate_exps.weight", {d.E, d.FF, d.NE}, rand_vec(d.E * d.FF * d.NE, w_scale, rng));
            add_f32(p + "ffn_up_exps.weight", {d.E, d.FF, d.NE}, rand_vec(d.E * d.FF * d.NE, w_scale, rng));
            add_f32(p + "ffn_down_exps.weight", {d.FF, d.E, d.NE}, rand_vec(d.FF * d.E * d.NE, w_scale, rng));
            add_f32(p + "ffn_gate_shexp.weight", {d.E, d.SFF}, rand_vec(d.E * d.SFF, w_scale, rng));
            add_f32(p + "ffn_up_shexp.weight", {d.E, d.SFF}, rand_vec(d.E * d.SFF, w_scale, rng));
            add_f32(p + "ffn_down_shexp.weight", {d.SFF, d.E}, rand_vec(d.SFF * d.E, w_scale, rng));
        }
    }
    write_gguf_file(path, kvs, ts);
}

void write_synthetic_dflash2_gguf(const std::string &path, const SynthGlm53Dims &d) {
    Rng rng(0xdf1a5241ull);
    const std::vector<int32_t> taps = {0, 3};
    const uint32_t head_dim = d.E / 2u;

    std::vector<GgufKv> kvs;
    kv_str(kvs, "general.architecture", "dflash");
    kv_str(kvs, "general.name", "synthetic-glm53-dflash2-h41k");
    kv_str(kvs, "dflash.target_feature", "hc_mixed");
    kv_u32(kvs, "dflash.block_count", 1u);
    kv_u32(kvs, "dflash.context_length", 4096u);
    kv_u32(kvs, "dflash.embedding_length", d.E);
    kv_u32(kvs, "dflash.feed_forward_length", d.E);
    kv_u32(kvs, "dflash.attention.head_count", 2u);
    kv_u32(kvs, "dflash.attention.head_count_kv", 2u);
    kv_u32(kvs, "dflash.attention.key_length", head_dim);
    kv_u32(kvs, "dflash.attention.value_length", head_dim);
    kv_u32(kvs, "dflash.rope.dimension_count", head_dim);
    kv_f32(kvs, "dflash.rope.freq_base", 10000.0f);
    kv_f32(kvs, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    kv_bool(kvs, "dflash.attention.causal", false);
    kv_u32(kvs, "dflash.attention.sliding_window", 2048u);
    kv_u32(kvs, "dflash.block_size", 5u);
    kv_u32(kvs, "dflash.conv_kernel_size", 2u);
    kv_u32(kvs, "dflash.conv_group_size", 16u);
    kv_i32(kvs, "tokenizer.ggml.mask_token_id", 0);
    kv_i32_arr(kvs, "dflash.target_layers", taps);

    std::vector<GgufTen> ts;
    auto add_f32 = [&](const std::string &name, std::vector<uint64_t> dims, const std::vector<float> &vals) {
        ts.push_back(GgufTen{name, std::move(dims), q4::T_F32, f32_bytes(vals)});
    };

    const uint32_t fc_in = static_cast<uint32_t>(taps.size()) * d.E;
    add_f32("fc.weight", {fc_in, d.E}, rand_vec(static_cast<size_t>(fc_in) * d.E, 0.02f, rng));
    add_f32("enc.output_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
    add_f32("output_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));

    const std::string p = "blk.0.";
    add_f32(p + "attn_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
    add_f32(p + "ffn_norm.weight", {d.E}, std::vector<float>(d.E, 1.0f));
    add_f32(p + "attn_q_norm.weight", {head_dim}, std::vector<float>(head_dim, 1.0f));
    add_f32(p + "attn_k_norm.weight", {head_dim}, std::vector<float>(head_dim, 1.0f));

    std::vector<float> conv_base(static_cast<size_t>(d.E) * 4u, 0.0f);
    for (uint32_t e = 0; e < d.E; ++e) {
        conv_base[1u * d.E + e] = 1.0f;
        conv_base[2u * d.E + e] = 1.0f;
    }
    const uint32_t conv_proj_out = (d.E / 16u) * 4u;
    add_f32(p + "attn_conv_base", {d.E, 2u, 2u}, conv_base);
    add_f32(p + "attn_conv_proj.weight", {d.E, conv_proj_out}, std::vector<float>(d.E * conv_proj_out, 0.0f));

    std::vector<float> eye(static_cast<size_t>(d.E) * d.E, 0.0f);
    for (uint32_t e = 0; e < d.E; ++e) eye[static_cast<size_t>(e) * d.E + e] = 1.0f;
    add_f32(p + "attn_q.weight", {d.E, d.E}, eye);
    add_f32(p + "attn_k.weight", {d.E, d.E}, eye);
    add_f32(p + "attn_v.weight", {d.E, d.E}, eye);
    add_f32(p + "attn_output.weight", {d.E, d.E}, eye);
    add_f32(p + "ffn_gate.weight", {d.E, d.E}, rand_vec(d.E * d.E, 0.005f, rng));
    add_f32(p + "ffn_up.weight", {d.E, d.E}, rand_vec(d.E * d.E, 0.005f, rng));
    add_f32(p + "ffn_down.weight", {d.E, d.E}, rand_vec(d.E * d.E, 0.005f, rng));
    write_gguf_file(path, kvs, ts);
}

// Synthetic recipe IK2 GGUF + DSpark XS2 (.json + .bin) for live #2052 + dspark_chain GPU tests.
void write_synthetic_ik2_gguf(const std::string &path, uint32_t E, uint32_t V, bool tied_copy_output) {
    Rng rng(0x14241000ull);
    using namespace maya::recipe;
    constexpr uint32_t kH = 2u, kKVH = 1u, kHD = 32u, kROT = 8u, kWin = 8u, kNE = 4u, kNEU = 2u, kNFF = 32u, kNS = 16u;
    const layer_recipe ik2_layers[4] = {
        {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(flag_moe | flag_swa_sinks | flag_rel_bias)},
        {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(flag_moe | flag_swa_sinks | flag_rel_bias)},
        {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe)},
        {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_swa_sinks)},
    };
    model_config_view v{};
    v.n_layer       = 4u;
    v.n_embd        = E;
    v.n_head        = kH;
    v.n_kv_head     = kKVH;
    v.head_dim      = kHD;
    v.n_expert      = kNE;
    v.n_expert_used = kNEU;
    v.n_ff          = kNFF;
    v.n_shared      = kNS;
    v.hc_mult       = 0u;
    v.n_rot         = kROT;
    v.n_vocab       = V;
    v.window        = kWin;
    v.capabilities  = cap_parallel;
    v.layers        = ik2_layers;

    std::vector<GgufKv> kvs;
    kv_str(kvs, "general.architecture", "inkling2");
    kv_str(kvs, "general.name", "synthetic-ik2-h41k");
    kv_str(kvs, "maya.meta_prefix", "ik2");
    kv_str(kvs, "tokenizer.ggml.pre", "qwen4");
    kv_u32(kvs, "ik2.vocab_size", V);
    kv_u32(kvs, "ik2.block_count", 4u);
    kv_u32(kvs, "ik2.context_length", 512u);
    kv_u32(kvs, "ik2.embedding_length", E);
    kv_u32(kvs, "ik2.attention.head_count", kH);
    kv_u32(kvs, "ik2.attention.head_count_kv", kKVH);
    kv_u32(kvs, "ik2.attention.key_length", kHD);
    kv_u32(kvs, "ik2.expert_count", kNE);
    kv_u32(kvs, "ik2.expert_used_count", kNEU);
    kv_u32(kvs, "ik2.feed_forward_length", kNFF);
    kv_u32(kvs, "ik2.expert_shared_feed_forward_length", kNS);
    kv_u32(kvs, "ik2.hyper_connection.count", 0u);
    kv_u32(kvs, "ik2.rope.dimension_count", kROT);
    kv_u32(kvs, "ik2.attention.sliding_window", kWin);
    kv_str(kvs, "ik2.kv_format", kv_format_name(ik2_layers[0].kv_format));
    kv_bool_arr(kvs, "maya.layer_is_recurrent", {0, 0, 0, 0});
    kv_bool_arr(kvs, "maya.layer_is_side", {0, 0, 0, 0});

    std::vector<std::string> toks(V);
    for (uint32_t i = 0; i < V; ++i) toks[i] = "t" + std::to_string(i);
    kv_str_arr(kvs, "tokenizer.ggml.tokens", toks);
    kv_str(kvs, "tokenizer.ggml.model", "gpt2");
    kv_u32(kvs, "tokenizer.ggml.eos_token_id", V - 1u);

    std::vector<GgufTen> ts;
    auto add_f32 = [&](const std::string &name, std::vector<uint64_t> dims, const std::vector<float> &vals) {
        ts.push_back(GgufTen{name, std::move(dims), q4::T_F32, f32_bytes(vals)});
    };

    for (uint32_t il = 0; il < 4u; ++il) {
        role_binding list[48];
        const uint32_t n = collect_layer_bindings(v, il, list, 48);
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<uint64_t> dims;
            size_t elems = 1u;
            for (uint32_t d = 0; d < list[i].rank; ++d) {
                dims.push_back(static_cast<uint64_t>(list[i].dims[d]));
                elems *= static_cast<size_t>(list[i].dims[d]);
            }
            const bool is_norm = std::string(list[i].name).find("norm") != std::string::npos;
            add_f32(list[i].name, std::move(dims), is_norm ? std::vector<float>(elems, 1.0f) : rand_vec(elems, 0.04f, rng));
        }
    }

    std::vector<float> emb(static_cast<size_t>(V) * E, 0.0f);
    for (uint32_t vv = 0; vv < V; ++vv) {
        for (uint32_t e = 0; e < E; ++e) emb[static_cast<size_t>(vv) * E + e] = rng.normal() * 0.05f;
        emb[static_cast<size_t>(vv) * E + (vv % E)] += 1.5f;
    }
    add_f32("token_embd.weight", {E, V}, emb);
    add_f32("output_norm.weight", {E}, std::vector<float>(E, 1.0f));
    if (tied_copy_output) {
        add_f32("output.weight", {E, V}, emb);
    } else {
        add_f32("output.weight", {E, V}, rand_vec(static_cast<size_t>(V) * E, 0.1f, rng));
    }
    write_gguf_file(path, kvs, ts);
}

void write_synthetic_dspark_xs2(const std::filesystem::path &dir, uint32_t E) {
    // Write dspark-xs2.bin with two F32 tensors: dspark.fc.weight ([E]) and confidence_head.weight ([E])
    // configured so confidence_head produces high confidence (~0.95) to trigger 2-block chaining!
    std::vector<float> fc(E, 1.0f);
    std::vector<float> cw(E, 1.5f);
    std::vector<uint8_t> bin;
    const auto b_fc = f32_bytes(fc);
    const auto b_cw = f32_bytes(cw);
    bin.insert(bin.end(), b_fc.begin(), b_fc.end());
    const uint64_t off_cw = bin.size();
    bin.insert(bin.end(), b_cw.begin(), b_cw.end());

    const auto bin_path  = dir / "dspark-xs2.bin";
    const auto json_path = dir / "dspark-xs2.json";
    {
        std::ofstream ofs(bin_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(bin.data()), static_cast<std::streamsize>(bin.size()));
        require(ofs.good(), "failed writing dspark-xs2.bin");
    }
    {
        std::ofstream ofs(json_path);
        ofs << "{\n"
            << "  \"config\": {\"dspark_block_size\": 4, \"dspark_num_layers\": 1, \"dspark_markov_rank\": 16},\n"
            << "  \"tensors\": [\n"
            << "    [\"dspark.fc.weight\", \"F32\", 0, " << b_fc.size() << ", [" << E << "]],\n"
            << "    [\"confidence_head.weight\", \"F32\", " << off_cw << ", " << b_cw.size() << ", [" << E << "]]\n"
            << "  ]\n"
            << "}\n";
        require(ofs.good(), "failed writing dspark-xs2.json");
    }
}

// -----------------------------------------------------------------------------
// Test 5: #2052 tied embed/output dedup + live dspark_chain wiring in gpu_model
// -----------------------------------------------------------------------------

void test_5_tied_dedup_and_dspark_chain_live(const maya_backend_ops_v1 *gpu_ops, q4_dev_ops *ops, int dev,
                                             const std::filesystem::path &tmp_dir) {
    (void) gpu_ops;
    // 5a. Pure unit checks of dedup_tied_embed_output.
    std::vector<float> payload_a(64, 1.25f);
    std::vector<float> payload_b(64, 1.25f);
    std::vector<float> payload_c(64, 2.50f);
    q4::gguf_tensor ta{}, tb{}, tc{};
    ta.type = tb.type = tc.type = q4::T_F32;
    ta.n_dims = tb.n_dims = tc.n_dims = 2;
    ta.ne[0] = tb.ne[0] = tc.ne[0] = 8;
    ta.ne[1] = tb.ne[1] = tc.ne[1] = 8;
    ta.nbytes = tb.nbytes = tc.nbytes = payload_a.size() * sizeof(float);
    ta.data = reinterpret_cast<const uint8_t *>(payload_a.data());
    tb.data = reinterpret_cast<const uint8_t *>(payload_b.data());
    tc.data = reinterpret_cast<const uint8_t *>(payload_c.data());

    const auto r_same = maya::draft::dedup_tied_embed_output(&ta, &ta);
    require(r_same.tied && r_same.bytes_saved == ta.nbytes, "same pointer tied");
    const auto r_copy = maya::draft::dedup_tied_embed_output(&ta, &tb);
    require(r_copy.tied && r_copy.bytes_saved == tb.nbytes, "byte-identical separate tensors tied");
    const auto r_diff = maya::draft::dedup_tied_embed_output(&ta, &tc);
    require(!r_diff.tied && r_diff.bytes_saved == 0u, "distinct payloads not tied");

    // 5b. Live gpu_model with byte-identical token_embd & output.weight + repeated prompt chunk dedup
    //     + live DSpark XS2 2-block chaining + sampled DSpark!
    const uint32_t E = 64u, V = 64u;
    const auto ik2_path = tmp_dir / "h41k_ik2_tied.gguf";
    write_synthetic_ik2_gguf(ik2_path.string(), E, V, /*tied_copy_output=*/true);
    write_synthetic_dspark_xs2(tmp_dir, E);

    auto reg   = maya::loader::builtin_registry(maya::loader::Paths{});
    auto mod   = reg.open("ik2");
    auto src   = maya::loader::gguf_source::open(ik2_path.string());
    auto files = maya::loader::make_model_files(*src);
    auto inst  = maya::loader::create(mod, nullptr, &files->files);
    const auto geom = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, "ik2 bind failed: " + binder.error());

    {
        maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, dev,
                                /*repeatable=*/true);
        // Verify #1280 live verify_window_max == 16.
        require(gm.verify_window_max() == 16, "live gpu_model verify_window_max == 16");
        // Verify #2052 tied embed/output deduplication saved output.weight VRAM bytes.
        const uint64_t expected_emb_bytes = static_cast<uint64_t>(E) * V * sizeof(float);
        require(gm.stats().tied_embed_bytes_saved == expected_emb_bytes,
                "live gpu_model tied_embed_bytes_saved exact");

        // Attach synthetic DSpark XS2 drafter before first forward (as required by attach_dspark).
        gm.attach_dspark((tmp_dir / "dspark-xs2.json").string());
        require(gm.has_dspark_xs2(), "DSpark XS2 attached");

        // Exercise #2008 live dedup_chunk_tokens on a repetitive 8-token prompt chunk.
        const std::vector<uint32_t> rep_prompt = {1, 2, 1, 2, 1, 2, 3, 1};
        const auto logits_rep = gm.forward(rep_prompt.data(), static_cast<uint32_t>(rep_prompt.size()));
        require(logits_rep.size() == V, "ik2 forward logits width");
        require(gm.stats().chunk_embed_dedup_saved >= 5u,
                "live gpu_model chunk_embed_dedup_saved >= 5 on repetitive chunk");

        // Forward 1 token so dspark_xs2_.has_h is populated and exercise live 2-block chaining + sampled DSpark!
        (void) gm.forward_argmax(3u);

        maya::draft::DSparkChainConfig ccfg{};
        ccfg.chain_enabled  = true;
        ccfg.chain_cum_min  = 0.05f;
        ccfg.chain_last_min = 0.05f;
        ccfg.chain_scale    = 0.9f;
        ccfg.sample_drafts  = false;
        gm.set_dspark_chain_config(ccfg);

        // block_size=4 => block1 drafts=3, max_n=5 => dspark_block2_trim_rows(3, 5, 5) == 2 -> total 5 drafts!
        std::vector<int32_t> d_toks;
        std::vector<float> d_confs;
        const int32_t n_chained = gm.draft_mtp(3u, 5, 0.0f, d_toks, d_confs);
        require(n_chained == 5 && d_toks.size() == 5u && d_confs.size() == 5u,
                "live 2-block DSpark chain produced trimmed 3+2=5 drafts (got " + std::to_string(n_chained) + ")");
        require(gm.stats().dspark_chain_blocks2 >= 1u, "dspark_chain_blocks2 incremented");

        // Sampled DSpark via DS4_DSPARK_SAMPLE / DS4_DSPARK_QTEMP config.
        ccfg.sample_drafts = true;
        ccfg.q_temp_scale  = 0.8f;
        gm.set_dspark_chain_config(ccfg);
        std::vector<int32_t> s_toks;
        std::vector<float> s_confs;
        const int32_t n_sampled = gm.draft_mtp(3u, 5, 0.0f, s_toks, s_confs);
        require(n_sampled >= 1 && s_toks.size() == static_cast<size_t>(n_sampled), "sampled DSpark produced drafts");
        for (int32_t tk : s_toks) require(tk >= 0 && static_cast<uint32_t>(tk) < V, "sampled draft token valid");
    }
    std::printf("  PASS  #2052 tied embed dedup + live dspark_chain (chunk dedup, 2-block chain, sampled DSpark)\n");
}

// -----------------------------------------------------------------------------
// Blocking pipe helpers for live in-process q4::serve_session tests
// -----------------------------------------------------------------------------

class SyncPipeBuf final : public std::streambuf {
  public:
    void push(const std::string &text) {
        std::lock_guard<std::mutex> lk(mu_);
        for (char c : text) q_.push_back(c);
        cv_.notify_all();
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }
  protected:
    int_type underflow() override {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !q_.empty() || closed_; });
        if (q_.empty()) return traits_type::eof();
        ch_ = q_.front();
        q_.pop_front();
        setg(&ch_, &ch_, &ch_ + 1);
        return traits_type::to_int_type(ch_);
    }
  private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<char> q_;
    bool closed_ = false;
    char ch_ = 0;
};

class SyncOutBuf final : public std::streambuf {
  public:
    std::vector<std::string> take_all() {
        std::lock_guard<std::mutex> lk(mu_);
        return lines_;
    }
    void wait_for_done(size_t want) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return done_count_ >= want; });
    }
  protected:
    int_type overflow(int_type c) override {
        if (c == traits_type::eof()) return c;
        const char ch = static_cast<char>(c);
        if (ch == '\n') {
            std::lock_guard<std::mutex> lk(mu_);
            lines_.push_back(cur_);
            if (cur_.rfind("DONE ", 0) == 0) ++done_count_;
            cur_.clear();
            cv_.notify_all();
        } else if (ch != '\r') {
            cur_.push_back(ch);
        }
        return c;
    }
  private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::string cur_;
    std::vector<std::string> lines_;
    size_t done_count_ = 0;
};

// -----------------------------------------------------------------------------
// Test 6: #1702 Multi-slot kda_bak_ isolation + concurrent --parallel 2 DFlash2
// -----------------------------------------------------------------------------

void test_6_multislot_kda_bak_and_dflash2(const maya_backend_ops_v1 *gpu_ops, q4_dev_ops *ops, int dev,
                                          const std::filesystem::path &tmp_dir) {
    SynthGlm53Dims dims{};
    const auto model_path  = tmp_dir / "h41k_glm53.gguf";
    const auto dflash_path = tmp_dir / "h41k_glm53_dflash2.gguf";
    write_synthetic_glm53_gguf(model_path.string(), dims, /*tied_copy_output=*/false);
    write_synthetic_dflash2_gguf(dflash_path.string(), dims);

    // 6a. Direct multi-slot kda_bak_ snapshot/restore isolation on live GPU gpu_model!
    {
        auto reg   = maya::loader::builtin_registry(maya::loader::Paths{});
        auto mod   = reg.open("glm53");
        auto src   = maya::loader::gguf_source::open(model_path.string());
        auto files = maya::loader::make_model_files(*src);
        auto inst  = maya::loader::create(mod, nullptr, &files->files);
        const auto geom = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, files->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "glm53 bind failed: " + binder.error());

        {
            maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, dev,
                                    /*repeatable=*/true);
            const std::vector<uint32_t> p0 = {1, 4, 7, 10};
            const std::vector<uint32_t> p1 = {20, 25, 30, 35};

            gm.select_slot(0);
            (void) gm.forward(p0.data(), static_cast<uint32_t>(p0.size()));
            gm.snapshot_kda_slot(0);

            gm.select_slot(1);
            (void) gm.forward(p1.data(), static_cast<uint32_t>(p1.size()));
            gm.snapshot_kda_slot(1);

            // Capture baseline next-token logits for slot 0 and slot 1 after snapshot.
            gm.select_slot(0);
            const auto s0_base = gm.forward(std::vector<uint32_t>{11u}.data(), 1u);
            gm.select_slot(1);
            const auto s1_base = gm.forward(std::vector<uint32_t>{36u}.data(), 1u);

            // Advance slot 0 speculatively, then restore ONLY slot 0 via kda_bak_!
            gm.select_slot(0);
            (void) gm.forward(std::vector<uint32_t>{12u, 13u, 14u}.data(), 3u);
            gm.rewind(static_cast<uint32_t>(p0.size()));
            require(gm.restore_kda_slot(0), "restore_kda_slot(0) succeeded");
            const auto s0_after = gm.forward(std::vector<uint32_t>{11u}.data(), 1u);

            // Verify slot 0 restored to exact baseline logits.
            double max_diff0 = 0.0;
            for (size_t i = 0; i < s0_base.size(); ++i) {
                max_diff0 = std::max(max_diff0, std::fabs(double(s0_after[i] - s0_base[i])));
            }
            require(max_diff0 < 1e-5, "slot 0 KDA restore exact (diff=" + std::to_string(max_diff0) + ")");

            // Restore slot 1 as well and verify slot 1 was completely untouched by slot 0's rollback.
            gm.select_slot(1);
            gm.rewind(static_cast<uint32_t>(p1.size()));
            require(gm.restore_kda_slot(1), "restore_kda_slot(1) succeeded");
            const auto s1_after = gm.forward(std::vector<uint32_t>{36u}.data(), 1u);
            double max_diff1 = 0.0;
            for (size_t i = 0; i < s1_base.size(); ++i) {
                max_diff1 = std::max(max_diff1, std::fabs(double(s1_after[i] - s1_base[i])));
            }
            require(max_diff1 < 1e-5, "slot 1 KDA isolated & exact (diff=" + std::to_string(max_diff1) + ")");
        }
    }

    // 6b. Live concurrent --parallel 2 q4::serve_session with ModuleDFlash2Drafter attached!
    auto run_par2 = [&](bool use_dflash2) -> std::pair<std::vector<int32_t>, std::vector<int32_t>> {
        maya::exec::module_backend_options mopt;
        mopt.model_path   = model_path.string();
#if defined(Q4_WITH_HIP)
        mopt.backend_name = "hip";
#else
        mopt.backend_name = "cuda";
#endif
        mopt.gpu_ops      = gpu_ops;
        mopt.device_index = dev;
        mopt.n_ctx        = 512;
        mopt.n_seq_max    = 2;
        mopt.repeatable   = true;
        auto be = maya::exec::make_module_backend(mopt);

        std::unique_ptr<maya::draft::ModuleDFlash2Drafter> df;
        q4::serve_options so;
        so.parallel = 2;
        so.n_ctx    = 512;
        so.end_ids  = {static_cast<int32_t>(dims.V - 1u)};
        so.draft.mtp    = false;
        so.draft.lookup = false;
        if (use_dflash2) {
            df = std::make_unique<maya::draft::ModuleDFlash2Drafter>(dflash_path.string(), *be, 2);
            so.extra_drafters.push_back(df.get());
            so.draft.window = 5;
        } else {
            so.draft.window = 1;
        }

        SyncPipeBuf in_buf;
        SyncOutBuf out_buf;
        std::istream in(&in_buf);
        std::ostream out(&out_buf);
        std::ostringstream log;

        q4::serve_session sess(*be, so, in, out, log);
        std::thread worker([&]() { sess.run(); });

        in_buf.push("GEN 8 rid=10 slot=0 temperature=0 1,2,3,4\n");
        in_buf.push("GEN 8 rid=20 slot=1 temperature=0 15,16,17,18\n");
        out_buf.wait_for_done(2);
        in_buf.push("QUIT\n");
        in_buf.close();
        worker.join();

        std::vector<int32_t> t10, t20;
        for (const auto &line : out_buf.take_all()) {
            require(line.rfind("ERR ", 0) != 0, "unexpected ERR in parallel DFlash2 serve: " + line);
            int64_t rid = 0;
            int32_t tok = 0;
            if (std::sscanf(line.c_str(), "T %lld %d", reinterpret_cast<long long *>(&rid), &tok) == 2) {
                if (rid == 10) t10.push_back(tok);
                else if (rid == 20) t20.push_back(tok);
            }
        }
        require(t10.size() == 8u && t20.size() == 8u, "both parallel slots produced 8 tokens");
        return {t10, t20};
    };

    const auto ref_par2 = run_par2(/*use_dflash2=*/false);
    const auto df2_par2 = run_par2(/*use_dflash2=*/true);
    require(df2_par2.first == ref_par2.first, "parallel=2 DFlash2 slot 0 exact greedy parity vs draft-off");
    require(df2_par2.second == ref_par2.second, "parallel=2 DFlash2 slot 1 exact greedy parity vs draft-off");
    std::printf("  PASS  #1702 Multi-slot kda_bak_ isolation + live --parallel 2 DFlash2 parity\n");
}

// -----------------------------------------------------------------------------
// Test 7: #1863 Explicit slot=<N> / id_slot=<N> pinning in q4::serve_session
// -----------------------------------------------------------------------------

class SlotSpyBackend final : public q4::backend {
  public:
    explicit SlotSpyBackend(int n_seq) {
        info_.name       = "slot-spy";
        info_.n_vocab    = 32;
        info_.n_embd     = 8;
        info_.n_ctx      = 256;
        info_.n_seq_max  = n_seq;
        info_.n_threads  = 1;
        lens_.assign(static_cast<size_t>(n_seq), 0);
    }

    const q4::backend_info &info() const override { return info_; }
    q4::backend_memory memory() const override { return {}; }
    q4::backend_counters counters() const override { return {}; }
    int32_t seq_new() override {
        const int32_t id = next_seq_++;
        return id;
    }
    void seq_free(int32_t) override {}
    void seq_clear(int32_t seq) override { lens_[static_cast<size_t>(seq)] = 0; }
    int64_t seq_len(int32_t seq) const override { return lens_[static_cast<size_t>(seq)]; }
    void seq_copy(int32_t dst, int32_t src) override {
        lens_[static_cast<size_t>(dst)] = lens_[static_cast<size_t>(src)];
    }
    q4::restore_point rp_take(int32_t seq) override {
        const int32_t id = next_rp_++;
        rps_[id]         = lens_[static_cast<size_t>(seq)];
        return q4::restore_point{id, lens_[static_cast<size_t>(seq)], 0};
    }
    void rp_free(int32_t rp) override { rps_.erase(rp); }
    void seq_restore(int32_t seq, int32_t rp) override {
        auto it = rps_.find(rp);
        if (it != rps_.end()) lens_[static_cast<size_t>(seq)] = it->second;
    }

    q4::append_result append(int32_t seq, const q4::seq_input &in, const q4::append_options &opt) override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (in.tokens && in.n > 0) {
                seq_first_token_[in.tokens[0]] = seq;
            }
        }
        lens_[static_cast<size_t>(seq)] += in.n;
        if (opt.logits_out) {
            opt.logits_out->assign(info_.n_vocab, 0.0f);
            // Encode seq id into the winning token so output proves which slot ran the request!
            (*opt.logits_out)[static_cast<size_t>(seq + 1)] = 10.0f;
        }
        q4::append_result ar{};
        ar.n_done = in.n;
        return ar;
    }

    int32_t slot_for_first_token(int32_t tok) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = seq_first_token_.find(tok);
        return (it == seq_first_token_.end()) ? -1 : it->second;
    }

  private:
    q4::backend_info info_{};
    int32_t next_seq_ = 0;
    int32_t next_rp_  = 1;
    std::vector<int64_t> lens_;
    std::map<int32_t, int64_t> rps_;
    mutable std::mutex mu_;
    std::map<int32_t, int32_t> seq_first_token_;
};

void test_7_explicit_slot_pinning() {
    SlotSpyBackend be(2);
    q4::serve_options so;
    so.parallel = 2;
    so.n_ctx    = 256;
    so.end_ids  = {31};
    so.draft.window = 1;

    SyncPipeBuf in_buf;
    SyncOutBuf out_buf;
    std::istream in(&in_buf);
    std::ostream out(&out_buf);
    std::ostringstream log;

    q4::serve_session sess(be, so, in, out, log);
    std::thread worker([&]() { sess.run(); });
    struct JoinGuard {
        SyncPipeBuf &ib;
        std::thread &th;
        ~JoinGuard() {
            ib.push("QUIT\n");
            ib.close();
            if (th.joinable()) th.join();
        }
    } jg{in_buf, worker};

    // 1. Prime slot=0 (gets seq 0) and slot=1 (gets seq 1) with distinct prefixes.
    in_buf.push("GEN 1 rid=1 slot=0 temperature=0 1,2,3,4\n");
    out_buf.wait_for_done(1);
    require(be.slot_for_first_token(1) == 0, "slot=0 initialized seq 0");

    in_buf.push("GEN 1 rid=2 slot=1 temperature=0 20,21,22,23\n");
    out_buf.wait_for_done(2);
    require(be.slot_for_first_token(20) == 1, "slot=1 initialized seq 1");

    // 2. Send a prompt matching slot 0's prefix [1,2,3,4], explicitly pinned to slot=1 via slot=1:
    //    must route to seq 1 (overriding prefix auto-routing!).
    in_buf.push("GEN 1 rid=3 slot=1 temperature=0 1,2,3,4,5\n");
    out_buf.wait_for_done(3);
    require(be.slot_for_first_token(1) == 1, "explicit slot=1 overrides prefix match on slot 0");

    // 3. Pin explicitly to slot=0 via id_slot=0.
    in_buf.push("GEN 1 rid=4 id_slot=0 temperature=0 12,13\n");
    out_buf.wait_for_done(4);
    require(be.slot_for_first_token(12) == 0, "id_slot=0 routed to seq 0");

    // 4. Auto slot=-1 succeeds.
    in_buf.push("GEN 1 rid=5 slot=-1 temperature=0 14,15\n");
    out_buf.wait_for_done(5);

    // 5. Out-of-range slot=5 returns clear ERR + DONE.
    in_buf.push("GEN 1 rid=6 slot=5 temperature=0 16,17\n");
    out_buf.wait_for_done(6);

    // 6. Busy slot: push two simultaneous requests both pinned to slot=0 (first runs >1 token,
    //    second arrives while first is active on slot 0 -> must return ERR slot 0 is busy).
    in_buf.push("GEN 4 rid=7 slot=0 temperature=0 18,19\nGEN 1 rid=8 slot=0 temperature=0 24,25\n");
    out_buf.wait_for_done(8);

    in_buf.push("QUIT\n");
    in_buf.close();
    worker.join();

    bool saw_oor = false, saw_busy = false;
    for (const auto &l : out_buf.take_all()) {
        if (l.find("ERR 6 ") == 0 && l.find("out of range") != std::string::npos) saw_oor = true;
        if (l.find("ERR 8 ") == 0 && l.find("slot 0 is busy") != std::string::npos) saw_busy = true;
    }
    require(saw_oor, "out-of-range slot=5 produced ERR 6 ... out of range");
    require(saw_busy, "busy pinned slot=0 produced ERR 8 ... slot 0 is busy");
    std::printf("  PASS  #1863 q4::serve_session slot=<N> / id_slot=<N> pinning + out-of-range & busy ERR\n");
}

}  // namespace

int main() {
    try {
        std::printf("=== q4_test_h41k_glm_wy_dflash2_policy ===\n");
        test_2_tp_byte_range_alignment();
        test_3_draft_policy_quadratic();
        test_4_hy4_copy_draft_16();
        test_7_explicit_slot_pinning();

        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::printf("SKIP: no live GPU backend available\n");
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::printf("SKIP: no live GPU device available\n");
            return 77;
        }
        const int dev = 0;
        q4::gpu_backend_options gopt{};
        gopt.devices    = {dev};
        gopt.repeatable = true;
        auto ops = q4::open_backend(gpu_ops, gopt);

        test_1_glm53_kda_wy_gpu(ops.get(), dev);

        const auto tmp_dir = std::filesystem::temp_directory_path() / "maya_h41k_test_tmp";
        std::error_code ec;
        std::filesystem::remove_all(tmp_dir, ec);
        std::filesystem::create_directories(tmp_dir, ec);

        test_5_tied_dedup_and_dspark_chain_live(gpu_ops, ops.get(), dev, tmp_dir);
        test_6_multislot_kda_bak_and_dflash2(gpu_ops, ops.get(), dev, tmp_dir);

        std::filesystem::remove_all(tmp_dir, ec);
        require(maya::e2e::gpu_model::global_live_allocs() == 0u, "zero leaked GPU allocations");
        std::printf("ALL H41k TESTS PASSED\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
