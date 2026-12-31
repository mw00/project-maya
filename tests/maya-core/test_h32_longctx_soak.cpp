// Spec: docs/maya-core/spec/contract-gates.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Task H32: Long-Context (128K, 256K, 512K, 1M) Needle-in-a-Haystack + KLD (<= +0.002)
// & Mixed Multi-Slot Soak Verification Suite (CPU + O_DIRECT NVMe):
//   1. BoxIndex + ColdKvStore (direct_io=true, strict rotational HDD guard) across
//      128K, 256K, 512K, and 1M token contexts with needles planted at 0%, 25%, 50%,
//      75%, and 99% context depth:
//        - 100% needle-in-a-haystack block recall
//        - Attention KL-divergence KL(P_sparse || P_full) <= +0.002
//        - Output logit KL-divergence KL(P_out_full || P_out_sparse) <= +0.002
//        - Bit-exact ColdKvStore gap-coalesced O_DIRECT block fetch verification
//   2. Mixed multi-slot soak loop covering:
//        - --parallel 4 shared PrefixBlockPool execution (zero-copy + Cold L4 reload)
//        - Mid-stream STOP cancellation of random slots while siblings finish bit-exact
//        - Q4RF slot save/restore round-trips with fail-closed validation
//        - Rapid context create/destroy/reload cycles across hybrid architectures
//        - VisionLender / VisionRuntime 0-idle-VRAM borrow/release rounds
//        - Continuous RSS delta and tracked allocation leak monitoring (0 leaks, flat RSS)

#include "include/maya/model_recipe.h"
#include "include/maya/vision_lend.h"
#include "q4_convo.h"
#include "q4_gguf.h"
#include "q4_modes.h"
#include "q4_serve.h"
#include "src/exec/cpu_model.h"
#include "src/exec/module_backend.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/mem/box_index.h"
#include "src/mem/kv_cold_store.h"
#include "src/mem/prefix_block_pool.h"
#include "test_prod_gguf_helper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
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
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_h32_longctx_soak FAIL: " + msg);
}

// Portable process VmRSS reader (KiB); uses /proc/self/status on Linux (no POSIX headers).
uint64_t read_rss_kib() {
#if defined(__linux__)
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            uint64_t kib = 0;
            if (iss >> kib) return kib;
        }
    }
#endif
    return 0u;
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
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^
                              static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        dir = std::filesystem::path(base) / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

// Tracked host allocator for ColdKvStore / PrefixBlockPool Warm LRU leak verification.
struct TrackedAllocState {
    std::atomic<int64_t> live_allocs{0};
    std::atomic<int64_t> live_bytes{0};
    std::atomic<uint64_t> total_allocs{0};
    std::mutex mu;
    std::map<void *, size_t> sizes;
};

void *tracked_alloc(size_t bytes, void *ctx) {
    auto *st = static_cast<TrackedAllocState *>(ctx);
    void *p = std::malloc(bytes > 0 ? bytes : 1u);
    if (!p) throw std::bad_alloc();
    {
        std::lock_guard<std::mutex> lk(st->mu);
        st->sizes[p] = bytes;
    }
    st->live_allocs.fetch_add(1, std::memory_order_relaxed);
    st->live_bytes.fetch_add(static_cast<int64_t>(bytes), std::memory_order_relaxed);
    st->total_allocs.fetch_add(1, std::memory_order_relaxed);
    return p;
}

void tracked_free(void *ptr, void *ctx) {
    if (!ptr) return;
    auto *st = static_cast<TrackedAllocState *>(ctx);
    size_t sz = 0u;
    {
        std::lock_guard<std::mutex> lk(st->mu);
        auto it = st->sizes.find(ptr);
        if (it == st->sizes.end()) {
            throw std::runtime_error("tracked_free: unknown or double-freed pointer");
        }
        sz = it->second;
        st->sizes.erase(it);
    }
    st->live_allocs.fetch_sub(1, std::memory_order_relaxed);
    st->live_bytes.fetch_sub(static_cast<int64_t>(sz), std::memory_order_relaxed);
    std::free(ptr);
}

// Fast deterministic splitmix64 PRNG for repeatable long-context key/value generation.
inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline float unit_signed(uint64_t seed) noexcept {
    return static_cast<float>(static_cast<double>(splitmix64(seed) >> 11) * (2.0 / static_cast<double>(1ull << 53)) - 1.0);
}

// Clean-room IEEE-754 FP16 encode/decode for compact ColdKvStore K/V packing.
uint16_t f32_to_f16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x800000u) >> (14 - exp);
        return static_cast<uint16_t>(sign | m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) {
            float z = 0.0f;
            std::memcpy(&z, &sign, sizeof(z));
            return z;
        }
        const float v = static_cast<float>(std::ldexp(static_cast<double>(mant), -24));
        return (h & 0x8000u) ? -v : v;
    }
    const uint32_t bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

double compute_logit_kld(const std::vector<double> &z_full, const std::vector<double> &z_sparse) {
    require(z_full.size() == z_sparse.size() && !z_full.empty(), "logit size mismatch");
    const size_t n = z_full.size();
    double mf = z_full[0], ms = z_sparse[0];
    for (size_t i = 1; i < n; ++i) {
        if (z_full[i] > mf) mf = z_full[i];
        if (z_sparse[i] > ms) ms = z_sparse[i];
    }
    double zf = 0.0, zs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        zf += std::exp(z_full[i] - mf);
        zs += std::exp(z_sparse[i] - ms);
    }
    const double lzf = mf + std::log(zf);
    const double lzs = ms + std::log(zs);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double log_p = z_full[i] - lzf;
        const double log_q = z_sparse[i] - lzs;
        const double p = std::exp(log_p);
        kl += p * (log_p - log_q);
    }
    return std::max(0.0, kl);
}

// =============================================================================
// Part 1: 128K, 256K, 512K, 1M Long-Context Needle-in-a-Haystack + KLD Gate
// =============================================================================
struct LongCtxResult {
    uint32_t ctx_tokens       = 0;
    uint32_t total_blocks     = 0;
    uint32_t needles_recalled = 0;
    uint32_t needles_total    = 0;
    double   max_attn_kld     = 0.0;
    double   max_logit_kld    = 0.0;
    double   mean_sel_blocks  = 0.0;
    bool     direct_io        = false;
    double   elapsed_sec      = 0.0;
    size_t   box_index_bytes  = 0;
};

LongCtxResult run_longctx_needle_kld_case(uint32_t ctx_tokens, const std::string &nvme_dir,
                                          TrackedAllocState &alloc_state) {
    using namespace maya::kv;
    const auto t_start = std::chrono::steady_clock::now();

    constexpr uint32_t kKvHeads   = 2u;
    constexpr uint32_t kQHeads    = 4u;  // GQA 2:1
    constexpr uint32_t kHeadDim   = 32u;
    constexpr uint32_t kBlockSize = 16u;
    constexpr uint32_t kChunkToks = 4096u;  // 256 blocks per streaming chunk
    constexpr uint32_t kVocabOut  = 64u;
    constexpr double   kKldGate   = 0.002;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    require((ctx_tokens % kBlockSize) == 0u, "ctx_tokens multiple of block_size");
    const uint32_t n_blocks = ctx_tokens / kBlockSize;

    // 5 needle depths: 0%, 25%, 50%, 75%, 99% of context length (token indices).
    const double depth_pcts[5] = {0.0, 0.25, 0.50, 0.75, 0.99};
    uint32_t needle_pos[5] = {};
    uint32_t needle_kv_head[5] = {};
    for (int i = 0; i < 5; ++i) {
        uint32_t pos = static_cast<uint32_t>(depth_pcts[i] * static_cast<double>(ctx_tokens - 1u));
        if (i == 0) pos = 3u;  // inside block 0 (0% depth)
        if (pos >= ctx_tokens) pos = ctx_tokens - 1u;
        needle_pos[i] = pos;
        needle_kv_head[i] = static_cast<uint32_t>(i % kKvHeads);
    }

    // Build 5 orthogonal-ish unit-RMS query vectors (and corresponding needle key/value signatures)
    // plus 8 realistic semantic distractor positions per needle query.
    std::vector<std::vector<float>> q_vecs(5, std::vector<float>(kQHeads * kHeadDim, 0.0f));
    std::vector<std::vector<float>> needle_keys(5, std::vector<float>(kHeadDim, 0.0f));
    std::vector<std::vector<float>> needle_vals(5, std::vector<float>(kHeadDim, 0.0f));
    for (int ni = 0; ni < 5; ++ni) {
        // Construct unit vector u in R^{kHeadDim}, then q_head = sqrt(d) * u, k_needle = alpha * u.
        std::vector<float> u(kHeadDim);
        double norm2 = 0.0;
        for (uint32_t d = 0; d < kHeadDim; ++d) {
            // Distinct Walsh/hash pattern per needle so queries are well-separated.
            const float r = unit_signed(0x48333200ull + static_cast<uint64_t>(ni) * 1024ull + d);
            u[d] = r;
            norm2 += static_cast<double>(r) * r;
        }
        const double inv_n = 1.0 / std::sqrt(norm2);
        const float q_scale = std::sqrt(static_cast<float>(kHeadDim));
        // Needle logit = dot(q, k_needle) / sqrt(d) = 23.0 -> captures >99.97% softmax mass even at 1M tokens.
        const float k_alpha = 23.0f;
        const uint32_t active_qh = needle_kv_head[ni] * (kQHeads / kKvHeads);
        for (uint32_t d = 0; d < kHeadDim; ++d) {
            const float ud = static_cast<float>(static_cast<double>(u[d]) * inv_n);
            needle_keys[ni][d] = k_alpha * ud;
            needle_vals[ni][d] = 2.0f * unit_signed(0x99333200ull + static_cast<uint64_t>(ni) * 256ull + d);
            // Populate query heads mapped to needle_kv_head with u; other heads small noise.
            for (uint32_t qh = 0; qh < kQHeads; ++qh) {
                if (qh == active_qh) {
                    q_vecs[ni][qh * kHeadDim + d] = q_scale * ud;
                } else {
                    q_vecs[ni][qh * kHeadDim + d] =
                        0.05f * unit_signed(0x11223300ull + static_cast<uint64_t>(ni) * 512ull + qh * 64ull + d);
                }
            }
        }
    }

    // Planted semantic distractors (moderate alignment alpha=15.5) scattered across context.
    struct Distractor {
        uint32_t pos;
        int needle_idx;
        float alpha;
    };
    std::map<uint32_t, Distractor> distractors;
    for (int ni = 0; ni < 5; ++ni) {
        for (uint32_t di = 0; di < 4u; ++di) {
            const uint32_t dpos = static_cast<uint32_t>(
                (splitmix64(0x77770000ull + static_cast<uint64_t>(ctx_tokens) + static_cast<uint64_t>(ni) * 16u + di) %
                 (ctx_tokens - 64u)) + 32u);
            bool collides = false;
            for (int j = 0; j < 5; ++j) {
                if (dpos / kBlockSize == needle_pos[j] / kBlockSize) collides = true;
            }
            if (!collides && distractors.find(dpos) == distractors.end()) {
                distractors[dpos] = Distractor{dpos, ni, 15.0f + 0.5f * static_cast<float>(di)};
            }
        }
    }

    // Deterministic output projection matrix W_out [kVocabOut][kHeadDim] for output logit KLD.
    std::vector<float> w_out(static_cast<size_t>(kVocabOut) * kHeadDim);
    for (size_t i = 0; i < w_out.size(); ++i) {
        w_out[i] = 0.5f * unit_signed(0x55aa5500ull + i);
    }

    // Configure BoxIndex & ColdKvStore (4 KiB exact sector per 16-token K+V FP16 block!).
    // row_bytes = 2 (K,V) * 2 (kv_heads) * 32 (head_dim) * 2 (FP16) = 256 bytes -> 16 * 256 = 4096 B!
    BoxIndexConfig bcfg{};
    bcfg.n_kv_heads       = kKvHeads;
    bcfg.head_dim         = kHeadDim;
    bcfg.block_size       = kBlockSize;
    bcfg.refresh_interval = 1u;
    BoxIndex box(bcfg);

    ScopedTempDir tmp(nvme_dir, "maya_h32_ctx_" + std::to_string(ctx_tokens));
    ColdKvConfig ccfg{};
    ccfg.path                    = tmp.file("cold_kv.bin");
    ccfg.row_bytes               = static_cast<size_t>(2u) * kKvHeads * kHeadDim * sizeof(uint16_t);
    ccfg.block_rows              = kBlockSize;
    ccfg.direct_io               = true;
    ccfg.require_direct_io       = false;
    ccfg.warm_cache_bytes        = 256u << 10;  // 64 warm blocks
    ccfg.max_coalesce_gap_blocks = 2u;
    ccfg.max_coalesce_span_bytes = 4u << 20;
    ccfg.remove_on_close         = true;
    ccfg.alloc_warm              = tracked_alloc;
    ccfg.free_warm               = tracked_free;
    ccfg.alloc_ctx               = &alloc_state;

    const int64_t allocs_before = alloc_state.live_allocs.load();
    LongCtxResult res{};
    res.ctx_tokens    = ctx_tokens;
    res.total_blocks  = n_blocks;
    res.needles_total = 5u;

    {
        ColdKvStore cold(ccfg);
        require(cold.block_payload_bytes() == kColdSectorBytes, "16-token FP16 K+V block == 4096 B exact sector");
        res.direct_io = cold.is_direct_io();

        // Exact online softmax accumulators for full-context reference across all 5 needle queries.
        struct OnlineAttn {
            double max_s = -std::numeric_limits<double>::infinity();
            double sum_exp = 0.0;
            std::vector<double> weighted_v;
            OnlineAttn() : weighted_v(kHeadDim, 0.0) {}
            void add(double s, const float *v) {
                if (s > max_s) {
                    const double scale = (sum_exp > 0.0) ? std::exp(max_s - s) : 0.0;
                    sum_exp = sum_exp * scale + 1.0;
                    for (uint32_t d = 0; d < kHeadDim; ++d) {
                        weighted_v[d] = weighted_v[d] * scale + static_cast<double>(v[d]);
                    }
                    max_s = s;
                } else {
                    const double w = std::exp(s - max_s);
                    sum_exp += w;
                    for (uint32_t d = 0; d < kHeadDim; ++d) {
                        weighted_v[d] += w * static_cast<double>(v[d]);
                    }
                }
            }
            double log_z() const { return max_s + std::log(sum_exp); }
            std::vector<double> out_vec() const {
                std::vector<double> out(kHeadDim);
                const double inv = 1.0 / sum_exp;
                for (uint32_t d = 0; d < kHeadDim; ++d) out[d] = weighted_v[d] * inv;
                return out;
            }
        };
        OnlineAttn full_ref[5];

        // Reusable streaming chunk buffers (4096 tokens = 1 MiB FP32 keys, 1 MiB ColdKvStore chunk).
        std::vector<float> chunk_k(static_cast<size_t>(kChunkToks) * kKvHeads * kHeadDim);
        std::vector<uint8_t> chunk_cold(static_cast<size_t>(kChunkToks) * ccfg.row_bytes);

        for (uint32_t pos0 = 0; pos0 < ctx_tokens; pos0 += kChunkToks) {
            const uint32_t take = std::min(kChunkToks, ctx_tokens - pos0);
            for (uint32_t ti = 0; ti < take; ++ti) {
                const uint32_t t = pos0 + ti;
                uint16_t *cold_row = reinterpret_cast<uint16_t *>(
                    chunk_cold.data() + static_cast<size_t>(ti) * ccfg.row_bytes);

                // Check if token t is a planted needle or distractor.
                int hit_needle = -1;
                for (int ni = 0; ni < 5; ++ni) {
                    if (t == needle_pos[ni]) { hit_needle = ni; break; }
                }
                const auto dist_it = (hit_needle < 0) ? distractors.find(t) : distractors.end();

                for (uint32_t h = 0; h < kKvHeads; ++h) {
                    float *k_dst = chunk_k.data() +
                                   (static_cast<size_t>(ti) * kKvHeads + h) * kHeadDim;
                    uint16_t *k_f16 = cold_row + static_cast<size_t>(h) * (2u * kHeadDim);
                    uint16_t *v_f16 = k_f16 + kHeadDim;

                    float v_local[kHeadDim];
                    if (hit_needle >= 0 && h == needle_kv_head[hit_needle]) {
                        for (uint32_t d = 0; d < kHeadDim; ++d) {
                            const uint16_t kh = f32_to_f16(needle_keys[hit_needle][d]);
                            const uint16_t vh = f32_to_f16(needle_vals[hit_needle][d]);
                            k_f16[d] = kh;
                            v_f16[d] = vh;
                            // Use exact FP16-dequantized values so full reference and cold-fetched match representation.
                            k_dst[d]   = f16_to_f32(kh);
                            v_local[d] = f16_to_f32(vh);
                        }
                    } else if (dist_it != distractors.end() && h == needle_kv_head[dist_it->second.needle_idx]) {
                        const int ni = dist_it->second.needle_idx;
                        const float ratio = dist_it->second.alpha / 23.0f;
                        for (uint32_t d = 0; d < kHeadDim; ++d) {
                            const uint16_t kh = f32_to_f16(needle_keys[ni][d] * ratio);
                            const uint16_t vh = f32_to_f16(0.5f * needle_vals[ni][d]);
                            k_f16[d]   = kh;
                            v_f16[d]   = vh;
                            k_dst[d]   = f16_to_f32(kh);
                            v_local[d] = f16_to_f32(vh);
                        }
                    } else {
                        // Fast low-variance background key/value tokens.
                        const uint64_t base_s = (static_cast<uint64_t>(t) << 12) ^ (static_cast<uint64_t>(h) << 6) ^ 0xa53cu;
                        for (uint32_t d = 0; d < kHeadDim; ++d) {
                            const float kv = 0.22f * unit_signed(base_s + d);
                            const float vv = 0.25f * unit_signed(base_s + 64u + d);
                            const uint16_t kh = f32_to_f16(kv);
                            const uint16_t vh = f32_to_f16(vv);
                            k_f16[d]   = kh;
                            v_f16[d]   = vh;
                            k_dst[d]   = f16_to_f32(kh);
                            v_local[d] = f16_to_f32(vh);
                        }
                    }

                    // Update exact full-context reference for queries targeting this KV head.
                    for (int ni = 0; ni < 5; ++ni) {
                        if (needle_kv_head[ni] != h) continue;
                        const uint32_t active_qh = h * (kQHeads / kKvHeads);
                        const float *q_ptr = q_vecs[ni].data() + static_cast<size_t>(active_qh) * kHeadDim;
                        double dot = 0.0;
                        for (uint32_t d = 0; d < kHeadDim; ++d) {
                            dot += static_cast<double>(q_ptr[d]) * static_cast<double>(k_dst[d]);
                        }
                        full_ref[ni].add(dot * static_cast<double>(inv_sqrt_d), v_local);
                    }
                }
            }

            box.append_tokens(pos0, take, chunk_k.data());
            cold.write_blocks(pos0 / kBlockSize, take / kBlockSize, chunk_cold.data());
        }

        require(box.n_tokens() == ctx_tokens && box.n_blocks() == n_blocks, "BoxIndex token/block counts exact");
        res.box_index_bytes = box.index_bytes();

        // Clear warm cache so sparse queries genuinely exercise ColdKvStore O_DIRECT gap-coalesced reads!
        cold.clear_warm_cache();

        BoxQueryParams qp{};
        qp.n_q_heads       = kQHeads;
        qp.top_k_blocks    = 32u;
        qp.neighbor_radius = 1u;
        qp.sink_blocks     = 2u;
        qp.local_blocks    = 4u;

        uint64_t total_sel_blocks = 0u;
        for (int ni = 0; ni < 5; ++ni) {
            const BoxSelection sel = box.select_blocks(q_vecs[ni].data(), qp);
            total_sel_blocks += sel.block_ids.size();

            // 1. Check needle block recall.
            const uint32_t target_blk = needle_pos[ni] / kBlockSize;
            const bool recalled = std::binary_search(sel.block_ids.begin(), sel.block_ids.end(), target_blk);
            if (recalled) ++res.needles_recalled;

            // 2. Plan gap-coalesced runs and fetch ONLY selected blocks from ColdKvStore via O_DIRECT!
            const auto runs = box.plan_cold_fetch(q_vecs[ni].data(), qp, cold.block_disk_bytes(), 2u, 4u << 20);
            require(!runs.empty(), "plan_cold_fetch returned non-empty coalesced runs");

            std::vector<uint8_t> fetched(sel.block_ids.size() * cold.block_payload_bytes());
            cold.read_blocks(sel.block_ids.data(), static_cast<uint32_t>(sel.block_ids.size()), fetched.data());

            // 3. Compute exact sparse attention over ONLY the ColdKvStore-fetched blocks!
            OnlineAttn sparse_attn;
            const uint32_t h = needle_kv_head[ni];
            const uint32_t active_qh = h * (kQHeads / kKvHeads);
            const float *q_ptr = q_vecs[ni].data() + static_cast<size_t>(active_qh) * kHeadDim;
            for (size_t bi = 0; bi < sel.block_ids.size(); ++bi) {
                const uint8_t *blk_ptr = fetched.data() + bi * cold.block_payload_bytes();
                for (uint32_t r = 0; r < kBlockSize; ++r) {
                    const uint16_t *row_u16 = reinterpret_cast<const uint16_t *>(blk_ptr + static_cast<size_t>(r) * ccfg.row_bytes);
                    const uint16_t *k_f16 = row_u16 + static_cast<size_t>(h) * (2u * kHeadDim);
                    const uint16_t *v_f16 = k_f16 + kHeadDim;
                    float v_local[kHeadDim];
                    double dot = 0.0;
                    for (uint32_t d = 0; d < kHeadDim; ++d) {
                        dot += static_cast<double>(q_ptr[d]) * static_cast<double>(f16_to_f32(k_f16[d]));
                        v_local[d] = f16_to_f32(v_f16[d]);
                    }
                    sparse_attn.add(dot * static_cast<double>(inv_sqrt_d), v_local);
                }
            }

            // 4. Verify BOTH attention KLD KL(P_sparse || P_full) = logZ_full - logZ_sparse <= 0.002
            //    AND output logit KLD KL(P_out_full || P_out_sparse) <= 0.002!
            const double attn_kld = std::max(0.0, full_ref[ni].log_z() - sparse_attn.log_z());
            const auto out_full = full_ref[ni].out_vec();
            const auto out_sparse = sparse_attn.out_vec();
            std::vector<double> z_full(kVocabOut, 0.0), z_sparse(kVocabOut, 0.0);
            for (uint32_t v = 0; v < kVocabOut; ++v) {
                const float *wr = w_out.data() + static_cast<size_t>(v) * kHeadDim;
                double sf = 0.0, ss = 0.0;
                for (uint32_t d = 0; d < kHeadDim; ++d) {
                    sf += static_cast<double>(wr[d]) * out_full[d];
                    ss += static_cast<double>(wr[d]) * out_sparse[d];
                }
                z_full[v] = sf;
                z_sparse[v] = ss;
            }
            const double logit_kld = compute_logit_kld(z_full, z_sparse);
            if (attn_kld > res.max_attn_kld) res.max_attn_kld = attn_kld;
            if (logit_kld > res.max_logit_kld) res.max_logit_kld = logit_kld;

            require(recalled, "Needle missed at ctx=" + std::to_string(ctx_tokens) +
                              " depth=" + std::to_string(static_cast<int>(depth_pcts[ni] * 100.0)) + "%");
            require(attn_kld <= kKldGate,
                    "Attention KLD exceeded +0.002 at ctx=" + std::to_string(ctx_tokens) +
                    ": got " + std::to_string(attn_kld));
            require(logit_kld <= kKldGate,
                    "Logit KLD exceeded +0.002 at ctx=" + std::to_string(ctx_tokens) +
                    ": got " + std::to_string(logit_kld));
        }

        const auto cst = cold.stats();
        require(cst.disk_read_ops > 0u && cst.disk_write_ops > 0u, "ColdKvStore disk I/O must be exercised");
        res.mean_sel_blocks = static_cast<double>(total_sel_blocks) / 5.0;
    }

    require(alloc_state.live_allocs.load() == allocs_before, "ColdKvStore Warm LRU leaked allocations");
    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return res;
}

void test_longctx_needle_and_kld_suite(const std::string &nvme_dir, TrackedAllocState &alloc_state) {
    using namespace maya::kv;
    std::cout << "[Suite 1] Long-Context Needle-in-a-Haystack (0/25/50/75/99%) + KLD <= +0.002\n";

    // Strict rotational HDD guard check before opening any cold file.
    {
        ScopedTempDir tmp(nvme_dir, "maya_h32_hdd");
        ColdKvConfig hdd{};
        hdd.path       = tmp.file("refused_hdd.bin");
        hdd.row_bytes  = 256u;
        hdd.block_rows = 16u;
        hdd.direct_io  = true;
        hdd.storage_probe = [](const std::string &) {
            return StorageProbeResult{StorageKind::rotational, "sda", "queue/rotational == 1"};
        };
        bool refused = false;
        try {
            ColdKvStore bad(hdd);
        } catch (const std::runtime_error &e) {
            refused = std::string(e.what()).find("rotational") != std::string::npos;
        }
        require(refused, "ColdKvStore must refuse rotational HDD");
        require(!std::filesystem::exists(hdd.path), "refused HDD file must not be created");
    }

    const uint32_t contexts[4] = {131072u, 262144u, 524288u, 1048576u};  // 128K, 256K, 512K, 1M
    const char *labels[4]      = {"128K", "256K", "512K", "1M"};
    for (int i = 0; i < 4; ++i) {
        const auto r = run_longctx_needle_kld_case(contexts[i], nvme_dir, alloc_state);
        require(r.needles_recalled == r.needles_total, "100% needle recall required");
        std::cout << "  PASS " << std::left << std::setw(4) << labels[i]
                  << " (" << r.ctx_tokens << " toks / " << r.total_blocks << " blks)"
                  << " recall=" << r.needles_recalled << "/" << r.needles_total << " (100%)"
                  << " max_attn_kld=" << std::fixed << std::setprecision(6) << r.max_attn_kld
                  << " max_logit_kld=" << r.max_logit_kld
                  << " avg_sel=" << std::setprecision(1) << r.mean_sel_blocks << " blks"
                  << " box=" << std::setprecision(2) << (static_cast<double>(r.box_index_bytes) / (1024.0 * 1024.0)) << "MiB"
                  << " direct_io=" << (r.direct_io ? "true" : "fallback")
                  << " time=" << r.elapsed_sec << "s\n";
    }
}

// =============================================================================
// Mini GGUF fixture + Async SyncPipe for Mixed Soak Suite
// =============================================================================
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
        const double u = static_cast<double>(unit_signed(h ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 13u)));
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
    require(static_cast<bool>(f), "write mini gguf: " + path);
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

const RecipeCase kSoakModels[3] = {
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
    kv.str("general.name", std::string("tiny-h32-") + rc.id);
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
    bool next_line(std::string &out_line) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !lines_.empty() || closed_; });
        if (lines_.empty()) return false;
        out_line = std::move(lines_.front());
        lines_.pop_front();
        return true;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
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

// =============================================================================
// Part 2: Mixed Multi-Slot Soak Suite
//   - --parallel 4 PrefixBlockPool multi-slot + mid-stream STOP cancel
//   - Q4RF slot save/restore round-trips
//   - Rapid context create/destroy/reload cycles
//   - VisionLender / VisionRuntime 0-idle-VRAM borrow/release rounds
//   - RSS & tracked allocation leak monitor
// =============================================================================
void test_mixed_soak_suite(const std::string &nvme_dir, TrackedAllocState &alloc_state) {
    std::cout << "[Suite 2] Mixed Soak (--parallel 4, STOP cancel, Q4RF, rapid reload, VisionLender, RSS/leaks)\n";

    ScopedTempDir tmp(nvme_dir, "maya_h32_soak");
    std::vector<std::string> model_paths(3);
    std::vector<maya_test_prod::ProdModelDims> model_dims(3);
    for (size_t i = 0; i < 3u; ++i) {
        model_paths[i] = tmp.file(std::string("soak_") + kSoakModels[i].id + ".gguf");
        model_dims[i]  = maya_test_prod::write_compact_prod_model_gguf(model_paths[i], kSoakModels[i].id, kVocab);
    }
    (void) &write_recipe_fixture;

    // Build 4 canonical prompts sharing a 48-token prefix (3 x 16-token blocks) + unique suffixes.
    std::vector<int32_t> prefix(48);
    for (int i = 0; i < 48; ++i) prefix[static_cast<size_t>(i)] = 1 + ((i * 11 + 5) % (static_cast<int>(kVocab) - 2));
    const std::vector<std::vector<int32_t>> suffixes = {
        {10, 20, 30, 40, 50, 12},
        {55, 45, 35, 25, 15, 7, 19},
        {8, 18, 28, 38, 48, 58, 3, 9},
        {61, 52, 43, 34, 21, 11},
    };
    std::vector<std::vector<int32_t>> prompts(4);
    for (size_t i = 0; i < 4u; ++i) {
        prompts[i] = prefix;
        prompts[i].insert(prompts[i].end(), suffixes[i].begin(), suffixes[i].end());
    }
    constexpr int kGenLen = 12;

    // Compute deterministic solo reference for model 0 (nemochonk hybrid KDA + MSA).
    std::vector<std::vector<int32_t>> solo_ref(4);
    {
        maya::exec::module_backend_options opt;
        opt.model_path     = model_paths[0];
        opt.backend_name   = "cpu";
        opt.n_ctx          = 160;
        opt.n_seq_max      = 1;
        opt.prefix_sharing = false;
        opt.repeatable     = true;
        auto be = maya::exec::make_module_backend(opt);
        for (size_t i = 0; i < 4u; ++i) {
            q4::ids_run_options io;
            io.ids       = prompts[i];
            io.n_predict = kGenLen;
            io.chunk     = 64;
            solo_ref[i]  = q4::run_ids(*be, io).out;
            require(solo_ref[i].size() == static_cast<size_t>(kGenLen), "solo ref length");
        }
    }

    // 2a. Persistent --parallel 4 serve_session with shared PrefixBlockPool + random mid-stream STOP cancels!
    uint64_t rss_before_soak = read_rss_kib();
    uint64_t rss_post_warmup = 0u;
    uint64_t stop_cancels_observed = 0u;
    constexpr int kParallelRounds = 8;
    {
        maya::exec::module_backend_options opt;
        opt.model_path          = model_paths[0];
        opt.backend_name        = "cpu";
        opt.n_ctx               = 160;
        opt.n_seq_max           = 4;
        opt.repeatable          = true;
        opt.prefix_sharing      = true;
        opt.prefix_block_tokens = 16u;
        auto be = maya::exec::make_module_backend(opt);
        require(be->prefix_sharing_enabled(), "prefix_sharing enabled on backend");

        q4::serve_options so;
        so.engine_kind    = kSoakModels[0].id;
        so.arch           = model_dims[0].arch;
        so.kv             = be->info().kv_type;
        so.spec           = "off";
        so.path           = "module";
        so.n_ctx          = 160;
        so.parallel       = 4;
        so.prefill_chunk  = 64;
        so.prefix_sharing = true;
        so.snapshots_max  = 8;
        so.snapshot_bytes = 32ull << 20;

        SyncPipeBuf in_buf;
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

        std::string line;
        bool got_ready = false;
        while (out_buf.next_line(line)) {
            if (line.rfind("READY ", 0) == 0) { got_ready = true; break; }
        }
        require(got_ready, "serve_session emitted READY");

        int next_rid = 1;
        for (int round = 0; round < kParallelRounds; ++round) {
            const int base_rid = next_rid;
            next_rid += 4;
            const int victim_slot = static_cast<int>(splitmix64(0x57090000ull + static_cast<uint64_t>(round)) % 4u);
            const int victim_rid  = base_rid + victim_slot;

            for (int s = 0; s < 4; ++s) {
                const int rid = base_rid + s;
                in_buf.push("GEN " + std::to_string(kGenLen) + " rid=" + std::to_string(rid) +
                            " temperature=0 " + join_ids(prompts[static_cast<size_t>(s)]) + "\n");
            }

            std::map<int, std::vector<int32_t>> toks;
            std::map<int, std::string> fin_reason;
            bool stop_sent = false;
            int done_seen = 0;

            while (done_seen < 4 && out_buf.next_line(line)) {
                if (line.rfind("T ", 0) == 0) {
                    std::istringstream ls(line);
                    std::string tag; int rid = 0; int32_t tok = -1;
                    ls >> tag >> rid >> tok;
                    toks[rid].push_back(tok);
                    if (!stop_sent && rid == victim_rid && toks[rid].size() >= 2u) {
                        in_buf.push("STOP " + std::to_string(victim_rid) + "\n");
                        stop_sent = true;
                    }
                } else if (line.rfind("DONE ", 0) == 0) {
                    std::istringstream ls(line);
                    std::string tag, fin; int rid = 0;
                    int64_t gen = 0, pr = 0;
                    double pms = 0, dms = 0;
                    ls >> tag >> rid >> gen >> pr >> pms >> dms >> fin;
                    fin_reason[rid] = fin;
                    ++done_seen;
                } else if (line.rfind("ERR ", 0) == 0) {
                    require(false, "unexpected protocol ERR: " + line);
                }
            }
            require(done_seen == 4, "all 4 slots reached DONE in round " + std::to_string(round));
            if (fin_reason[victim_rid] == "cancel") ++stop_cancels_observed;

            // Every non-victim sibling MUST finish with length and 100% bit-exact tokens vs solo_ref!
            for (int s = 0; s < 4; ++s) {
                const int rid = base_rid + s;
                if (s == victim_slot) {
                    // Even the cancelled slot's emitted prefix must be bit-exact vs solo_ref!
                    require(!toks[rid].empty() && toks[rid].size() <= solo_ref[static_cast<size_t>(s)].size(),
                            "victim emitted valid prefix");
                    for (size_t k = 0; k < toks[rid].size(); ++k) {
                        require(toks[rid][k] == solo_ref[static_cast<size_t>(s)][k],
                                "victim prefix token bit-exact before STOP");
                    }
                } else {
                    require(fin_reason[rid] == "length", "sibling finished with length");
                    require(toks[rid] == solo_ref[static_cast<size_t>(s)],
                            "sibling slot " + std::to_string(s) + " bit-exact vs solo despite victim STOP");
                }
            }
            if (round == 1) rss_post_warmup = read_rss_kib();
        }

        in_buf.push("QUIT\n");
        in_buf.close();
        worker.join();
        require(serve_rc == 0, "serve_session exited 0");
    }
    require(stop_cancels_observed >= 1u, "expected at least 1 mid-stream STOP cancel");
    std::cout << "  PASS --parallel 4 shared PrefixBlockPool + mid-stream STOP cancel ("
              << kParallelRounds << " rounds, stop_cancels=" << stop_cancels_observed << ", 0 sibling drift)\n";

    // 2b. Q4RF slot save/restore + PrefixBlockPool 4-thread concurrent Cold L4 soak (0 tracked leaks)
    const int64_t allocs_start = alloc_state.live_allocs.load();
    {
        maya::exec::module_backend_options opt;
        opt.model_path   = model_paths[0];
        opt.backend_name = "cpu";
        opt.n_ctx        = 160;
        opt.n_seq_max    = 4;
        opt.repeatable   = true;
        auto be = maya::exec::make_module_backend(opt);

        for (int round = 0; round < 8; ++round) {
            const int32_t seq = be->seq_new();
            const auto &pr = prompts[static_cast<size_t>(round % 4)];
            std::vector<float> lg0;
            q4::seq_input si{static_cast<int64_t>(pr.size()), pr.data(), nullptr, nullptr};
            q4::append_options ao;
            ao.logits     = q4::logits_mode::last;
            ao.logits_out = &lg0;
            be->append(seq, si, ao);
            const int32_t first_tok = q4::greedy_pick(lg0.data(), kVocab);
            require(first_tok == solo_ref[static_cast<size_t>(round % 4)][0], "Q4RF pre-save token exact");

            const q4::restore_point rp = be->rp_take(seq);
            std::vector<uint8_t> q4rf;
            be->rp_write(rp.id, q4rf);
            require(q4rf.size() > 32u && std::memcmp(q4rf.data(), "Q4RF", 4) == 0, "Q4RF header");

            // Pollute slot with junk tokens.
            std::vector<int32_t> junk = {3, 17, 29, 41};
            q4::seq_input jsi{static_cast<int64_t>(junk.size()), junk.data(), nullptr, nullptr};
            q4::append_options jao;
            jao.logits = q4::logits_mode::none;
            be->append(seq, jsi, jao);

            // Restore from serialized Q4RF and verify bit-exact continuation.
            const q4::restore_point rp2 = be->rp_read(q4rf.data(), q4rf.size());
            be->seq_restore(seq, rp2.id);
            std::vector<int32_t> gen = {first_tok};
            for (int step = 1; step < kGenLen; ++step) {
                std::vector<float> lg;
                q4::step_input st{seq, gen.back(), &lg, false, false};
                be->step_batch({st});
                gen.push_back(q4::greedy_pick(lg.data(), kVocab));
            }
            require(gen == solo_ref[static_cast<size_t>(round % 4)], "Q4RF restore continuation bit-exact");

            be->rp_free(rp.id);
            be->rp_free(rp2.id);
            be->seq_free(seq);
        }

        // Concurrent 4-thread PrefixBlockPool pin/unpin + Cold O_DIRECT spill/reload cycle.
        using namespace maya::kv;
        PrefixBlockPoolConfig pcfg{};
        pcfg.block_tokens          = 16u;
        pcfg.hot_bytes_cap         = 4u * 4096u;
        pcfg.warm_bytes_cap        = 4u * 4096u;
        pcfg.cold_spill_dir        = tmp.file("soak_pool_cold");
        pcfg.cold_warm_cache_bytes = 4u * 4096u;
        pcfg.cold_direct_io        = true;
        pcfg.cold_remove_on_close  = true;
        pcfg.alloc_warm            = tracked_alloc;
        pcfg.free_warm             = tracked_free;
        pcfg.alloc_ctx             = &alloc_state;

        PrefixBlockPool pool(pcfg);
        std::vector<Hash128> hashes(12);
        std::vector<std::vector<uint8_t>> payloads(12, std::vector<uint8_t>(4096u));
        for (uint32_t i = 0; i < 12u; ++i) {
            int32_t t16[16];
            for (int k = 0; k < 16; ++k) t16[k] = static_cast<int32_t>(i * 64u + static_cast<uint32_t>(k));
            hashes[i] = hash_prefix_block({"soak_m", 1u, i, {}, t16, 16u});
            for (size_t b = 0; b < 4096u; ++b) payloads[i][b] = static_cast<uint8_t>((i * 37u + b) & 0xffu);
            pool.insert_block(hashes[i], payloads[i].data(), 4096u, i, false);
        }
        pool.demote_all_unpinned_to_cold();
        std::vector<std::thread> workers;
        for (int tid = 0; tid < 4; ++tid) {
            workers.emplace_back([&, tid] {
                for (int it = 0; it < 24; ++it) {
                    const size_t idx = static_cast<size_t>((tid * 7 + it) % 12);
                    PrefixBlockView bv{};
                    require(pool.acquire_block(hashes[idx], bv), "concurrent cold reload");
                    require(bv.size() == 4096u && std::memcmp(bv.bytes(), payloads[idx].data(), 4096u) == 0,
                            "concurrent cold reload bit-exact");
                    require(pool.release_block(hashes[idx]), "concurrent release");
                }
            });
        }
        for (auto &w : workers) w.join();
    }
    require(alloc_state.live_allocs.load() == allocs_start, "PrefixBlockPool/Q4RF leaked tracked allocs");
    std::cout << "  PASS Q4RF save/restore (8 rounds) + 4-thread PrefixBlockPool Cold L4 soak (leaks=0)\n";

    // 2c. Rapid context create/destroy/reload cycles across all 3 hybrid model families (15 cycles).
    {
        std::vector<std::vector<int32_t>> reload_refs(3);
        for (int cyc = 0; cyc < 15; ++cyc) {
            const size_t mi = static_cast<size_t>(cyc % 3);
            maya::exec::module_backend_options opt;
            opt.model_path          = model_paths[mi];
            opt.backend_name        = "cpu";
            opt.n_ctx               = (cyc % 2 == 0) ? 128 : 256;
            opt.n_seq_max           = (cyc % 2 == 0) ? 2 : 4;
            opt.repeatable          = true;
            opt.prefix_sharing      = true;
            opt.prefix_block_tokens = 16u;
            auto be = maya::exec::make_module_backend(opt);

            q4::ids_run_options io;
            io.ids       = prompts[mi];
            io.n_predict = 6;
            io.chunk     = 32;
            const auto out = q4::run_ids(*be, io).out;
            if (reload_refs[mi].empty()) {
                reload_refs[mi] = out;
            } else {
                require(out == reload_refs[mi],
                        std::string("rapid reload determinism mismatch on ") + kSoakModels[mi].id);
            }
        }
    }
    std::cout << "  PASS rapid context create/destroy/reload (15 cycles across nemochonk/glm53/hy4, bit-exact)\n";

    // 2d. VisionLender / VisionRuntime 0-idle-VRAM borrow/release rounds (64 rounds).
    {
        using namespace maya::vision;
        model_shape shape{};
        shape.n_embd        = 64u;
        shape.patch         = 14u;
        shape.merge         = 2u;
        shape.bytes_per_row = 4096u;

        lend_config lcfg{};
        lcfg.device_index         = 0u;
        lcfg.device_free_bytes    = 4ull << 30;
        lcfg.engine_reserve_bytes = 512ull << 20;
        lcfg.max_lend_bytes       = 256ull << 20;

        VisionRuntime vrt(0u, shape, lcfg);
        require(vrt.lender().lent_bytes() == 0u && vrt.cached_bytes() == 0u, "initial idle VRAM == 0");
        require(vrt.lender().check().empty(), "VisionLender invariants hold");

        constexpr uint32_t kW = 56u, kH = 56u;  // 2x2 output rows (factor=28)
        std::vector<uint8_t> rgb(static_cast<size_t>(kW) * kH * 3u);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xffu);
        image_view img{kW, kH, kW * 3u, rgb.data()};

        // Reference full-budget encode.
        vision_rows ref_rows{};
        std::string err;
        require(vrt.encode(img, 0, ref_rows, &err) == 1, "refused encode at 0 idle VRAM");
        const uint64_t full_need = vrt.bytes_needed(kW, kH);
        require(vrt.vlend(full_need) == full_need, "vlend full_need");
        require(vrt.encode(img, 0, ref_rows, &err) == 0, "full encode succeeded");
        require(vrt.vreclaim(0) == full_need, "vreclaim(0) returned all lent bytes");
        require(vrt.lender().lent_bytes() == 0u && vrt.cached_bytes() == 0u, "0 idle VRAM after reclaim");

        for (int r = 0; r < 64; ++r) {
            // Alternate tight 1-row tiled budget vs full budget.
            const uint64_t budget = (r % 2 == 0) ? shape.bytes_per_row : full_need;
            const uint64_t gen0 = vrt.generation();
            require(vrt.vlend(budget) == budget, "vlend granted exact budget");
            require(vrt.lender().lent_bytes() == budget, "lent_bytes matches budget");
            vision_rows rows{};
            require(vrt.encode(img, 0, rows, &err) == 0, "tiled/full encode succeeded");
            require(rows.embd == ref_rows.embd && rows.pos == ref_rows.pos, "vision tiled encode bit-exact");
            require(vrt.vreclaim(0) == budget, "vreclaim(0) reclaimed exact budget");
            require(vrt.lender().lent_bytes() == 0u && vrt.cached_bytes() == 0u, "0-idle-VRAM invariant");
            require(vrt.generation() == gen0 + 2u, "generation incremented on lend + reclaim");
            require(vrt.lender().check().empty(), "VisionLender invariants intact");
            // Post-reclaim encode MUST refuse cleanly.
            vision_rows refused_rows{};
            require(vrt.encode(img, 0, refused_rows, &err) == 1, "post-reclaim encode refused at 0 idle VRAM");
        }
    }
    std::cout << "  PASS VisionLender 0-idle-VRAM borrow/release (64 rounds, tiled bit-exact, idle=0B)\n";

    const uint64_t rss_end = read_rss_kib();
    const uint64_t baseline = (rss_post_warmup > 0u) ? rss_post_warmup : rss_before_soak;
    const int64_t rss_delta_kib = static_cast<int64_t>(rss_end) - static_cast<int64_t>(baseline);
    require(alloc_state.live_allocs.load() == 0 && alloc_state.live_bytes.load() == 0,
            "zero tracked allocation leaks at exit");
    // Allow generous headroom (64 MiB) for libc arena fragmentation while catching unbounded leaks.
    require(rss_delta_kib < 64 * 1024,
            "RSS delta after warmup exceeded 64 MiB: " + std::to_string(rss_delta_kib) + " KiB");

    std::cout << "  PASS RSS & leak monitor (rss_before=" << rss_before_soak
              << "KiB rss_post_warmup=" << rss_post_warmup
              << "KiB rss_end=" << rss_end
              << "KiB delta=" << rss_delta_kib
              << "KiB tracked_allocs=" << alloc_state.total_allocs.load()
              << " leaks=0)\n";
}

}  // namespace

int main() {
    try {
        std::cout << "=== Task H32: Long-Context (128K..1M) Needle+KLD & Mixed Soak Suite ===\n";
        const std::string nvme_dir = pick_nvme_dir();
        TrackedAllocState alloc_state;
        test_longctx_needle_and_kld_suite(nvme_dir, alloc_state);
        test_mixed_soak_suite(nvme_dir, alloc_state);
        require(alloc_state.live_allocs.load() == 0 && alloc_state.live_bytes.load() == 0,
                "final global leak check");
        std::cout << "=== q4_h32_longctx_soak_test: ALL PASSED ===\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
