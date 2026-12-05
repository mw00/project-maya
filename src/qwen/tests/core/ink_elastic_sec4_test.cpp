// ink_elastic_sec4_test.cpp - host test of InkElasticSec4Pool (the elastic expert pool of strata-inkling) and of the FP16 scaling TC_ATTN uses for K8V8 / K8V4
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Self-contained: no GPU. `strata::core::VmmRange` is replaced by a stub over simulated 2 MiB pages (so this test does not link strata_engine), then
//   1. the packing order: the 3x-looped core experts outscore the 1x prelude / coda experts,
//   2. reclaim_chunks(): a hot expert in the tail is rescued by a swap with a colder one below the cut and its bytes arrive intact,
//   3. the heat: a prefill chunk (M >= 16) does not change it, decode steps do,
//   4. the chunks move from the pool to the K/V and back without a new physical chunk (no driver release / create),
//   5. regrow_chunks(): the experts that left come back,
//   6. a reclaim that would go under the floor takes nothing,
//   7. K8V4 / K8V8 pre-scaling: every value is exact in FP16 and the P*V product never reaches 65504.
// (The kit's version of this test used assert(), which is compiled out in a Release build; CHECK below is not.)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "maya/qwen/core/vmm.hpp"

namespace {
constexpr uint64_t kSimGran = 2ull << 20;  // 2 MiB
uint64_t g_next_handle = 1;
size_t g_live_os_chunks = 0;
std::unordered_map<maya::qwen::core::VmmChunk, std::vector<uint8_t>> g_phys_pages;
std::unordered_map<unsigned long long, std::vector<uint8_t>*> g_backing;
int g_failures = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__);       \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
}  // namespace

namespace maya::qwen::core {
bool vmm_available() { return true; }
uint64_t vmm_granularity() { return kSimGran; }
VmmChunk vmm_chunk_new() {
    const VmmChunk h = g_next_handle++;
    g_phys_pages[h].assign(kSimGran, 0);
    ++g_live_os_chunks;
    return h;
}
void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && g_phys_pages.erase(h) > 0) --g_live_os_chunks;
}
bool VmmRange::reserve(uint64_t bytes) {
    release();
    const uint64_t n = (bytes + kSimGran - 1) / kSimGran;
    auto* backing = new std::vector<uint8_t>(n * kSimGran, 0);
    base_ = reinterpret_cast<unsigned long long>(backing->data());
    g_backing[base_] = backing;
    h_.assign((size_t)n, 0);
    return true;
}
void VmmRange::release() {
    if (base_ == 0) return;
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    auto it = g_backing.find(base_);
    if (it != g_backing.end()) { delete it->second; g_backing.erase(it); }
    base_ = 0;
    h_.clear();
}
int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (VmmChunk h : h_) n += (h != 0);
    return n;
}
bool VmmRange::map_one(int64_t i, VmmChunk h) {
    h_[(size_t)i] = h;
    return true;
}
bool VmmRange::set_access(int64_t, int64_t) { return true; }
bool VmmRange::commit_run(int64_t lo, int64_t hi) { return set_access(lo, hi); }
VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const VmmChunk h = h_[(size_t)i];
    h_[(size_t)i] = 0;
    return h;
}
}  // namespace strata::core

#include "ink_elastic_sec4.hpp"

namespace {

// IEEE-754 FP16 round-to-nearest-even software reference (matches CUDA `__float2half_rn`)
uint16_t f32_to_f16_rn(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t h = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t h = (uint32_t)(exp << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t)(sign | h);
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t f = (e == 0) ? s : (s | ((e + 112u) << 23) | (m << 13));
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

void test_elastic_pool_shrink_rescue_and_regrow() {
    set_env("MAYA_INK_ELASTIC_MIN_EXP_MIB", "256");  // 256 MiB floor for the compact test (384 MiB pool)
    maya::qwen::ink::InkElasticSec4Pool pool;

    constexpr int kLayers = 24;
    constexpr int kExpPerLayer = 8;  // 192 experts * 2 MiB = 384 MiB
    constexpr int kTotal = kLayers * kExpPerLayer;
    constexpr uint32_t kBodyBytes = 2u << 20;

    std::vector<uint16_t> order;
    for (int il = 6; il < 18; ++il)
        for (int e = 0; e < kExpPerLayer; ++e) order.push_back((uint16_t)(il * kExpPerLayer + e));
    for (int il = 0; il < 6; ++il)
        for (int e = 0; e < kExpPerLayer; ++e) order.push_back((uint16_t)(il * kExpPerLayer + e));
    for (int il = 18; il < 24; ++il)
        for (int e = 0; e < kExpPerLayer; ++e) order.push_back((uint16_t)(il * kExpPerLayer + e));

    pool.heat().init(kLayers, kExpPerLayer, 6, 18, order);

    // 1. the 3x-looped core experts strictly outscore the 1x prelude / coda experts at start-up
    CHECK(pool.heat().score(6 * kExpPerLayer + 0) > 2.5f * pool.heat().score(0 * kExpPerLayer + 0));

    std::vector<maya::qwen::ink::InkElasticSlot> slots;
    std::vector<uint32_t> host_sig((size_t)kTotal, 0);
    uint64_t off = 0;
    for (uint16_t key : order) {
        maya::qwen::ink::InkElasticSlot s{};
        s.key        = key;
        s.body_off   = off;
        s.body_bytes = kBodyBytes;
        s.gu_code    = 1;
        s.dn_code    = 1;
        s.resident   = true;
        slots.push_back(s);
        host_sig[key] = 0xA5000000u | (uint32_t)key;
        off += kBodyBytes;
    }

    const bool ok = pool.init_vmm(off, off, slots);
    CHECK(ok && pool.resident_count() == (size_t)kTotal);
    if (!ok) return;
    const size_t os_chunks_at_load = g_live_os_chunks;
    CHECK(os_chunks_at_load == (size_t)kTotal);

    for (const auto& s : pool.slots()) std::memcpy(pool.base() + s.body_off, &host_sig[(size_t)s.key], 4);

    // 2. a prefill chunk (M = 128) does not change the heat
    const int tail_hot_key = order.back();  // the very last tail expert (coda, layer 23)
    const float pre_pf = pool.heat().score(tail_hot_key);
    for (int step = 0; step < 20; ++step) pool.heat().record_step(&tail_hot_key, 1, /*batch_m=*/128);
    CHECK(std::fabs(pool.heat().score(tail_hot_key) - pre_pf) < 1e-7f);

    // 3. decode steps do: 40 consecutive hits make the tail expert hotter than a prelude expert
    for (int step = 0; step < 40; ++step) pool.heat().record_step(&tail_hot_key, 1, /*batch_m=*/1);
    CHECK(pool.heat().score(tail_hot_key) > pool.heat().score(0 * kExpPerLayer + 7));

    // 3b. the card's decayed counts: the token count behind them is read off their total, and a measured rate outvotes the prior only as that grows
    {
        maya::qwen::ink::InkExpertHeatTracker t;
        t.init(kLayers, kExpPerLayer, 6, 18, order);
        const double full = 8.0 * 48.0 / (1.0 - (double)maya::qwen::ink::InkExpertHeatTracker::kDecayPerToken);
        std::vector<float> counts((size_t)kTotal, 0.0f);
        const int hot_key = order.back();
        counts[(size_t)hot_key] = (float)(full * (1.0 - std::pow((double)maya::qwen::ink::InkExpertHeatTracker::kDecayPerToken, 64.0)));   // all the mass on one expert
        t.set_recent(counts.data(), kTotal);
        CHECK(std::fabs(t.tokens_seen() - 64.0f) < 1.5f);
        CHECK(t.score(hot_key) > t.score(order.front()));       // 64 tokens of a single pick: it beats the prior of the best core expert
        t.set_recent(std::vector<float>((size_t)kTotal, 0.0f).data(), kTotal);
        CHECK(t.tokens_seen() < 0.5f);                          // nothing seen: back to the prior
        CHECK(t.score(order.front()) > 2.5f * t.score(0));
    }

    // 4. reclaim 16 chunks (32 MiB) for the K/V: the hot tail expert is rescued into a safe chunk
    std::vector<int> tier_of((size_t)kTotal, 0);
    std::vector<uint64_t> dev_off((size_t)kTotal, 0);
    for (const auto& s : pool.slots()) dev_off[(size_t)s.key] = s.body_off;

    const int64_t reclaimed = pool.reclaim_chunks(
        16, /*release_to_os=*/false,
        []() {},
        [&](uint64_t a, uint64_t b, uint32_t bytes) {
            std::vector<uint8_t> tmp(bytes);
            std::memcpy(tmp.data(), pool.base() + a, bytes);
            std::memcpy(pool.base() + a, pool.base() + b, bytes);
            std::memcpy(pool.base() + b, tmp.data(), bytes);
            return true;
        },
        [&](const std::vector<int>& evicted, const std::vector<std::pair<int, uint64_t>>& moved) {
            for (const auto& mv : moved) dev_off[(size_t)mv.first] = mv.second;
            for (int k : evicted) tier_of[(size_t)k] = 2;
        });

    CHECK(reclaimed == 16);
    CHECK(pool.donated_chunk_count() == 16);
    CHECK(g_live_os_chunks == os_chunks_at_load);  // no driver release / create
    CHECK(tier_of[(size_t)tail_hot_key] == 0);     // the rescued expert stayed on the card
    {
        uint32_t check_sig = 0;
        std::memcpy(&check_sig, pool.base() + dev_off[(size_t)tail_hot_key], 4);
        CHECK(check_sig == host_sig[(size_t)tail_hot_key]);  // its bytes arrived intact
    }
    size_t evicted_n = 0;
    for (int k = 0; k < kTotal; ++k) evicted_n += (tier_of[(size_t)k] == 2);
    CHECK(evicted_n == (size_t)(kTotal - pool.resident_count()));

    // 5. the K/V takes the 16 chunks and gives them back, then the experts return
    std::vector<maya::qwen::core::VmmChunk> kv_held;
    while (pool.donated_chunk_count() > 0) kv_held.push_back(pool.take_donated_chunk());
    CHECK(kv_held.size() == 16);
    for (auto h : kv_held) pool.donate_chunk(h);

    const int64_t regrown = pool.regrow_chunks(
        16, /*allow_os_alloc=*/false,
        [&](int key, uint64_t dst_off, uint32_t /*bytes*/) {
            std::memcpy(pool.base() + dst_off, &host_sig[(size_t)key], 4);
            return true;
        },
        []() {},
        [&](const std::vector<std::pair<int, uint64_t>>& restored) {
            for (const auto& r : restored) {
                tier_of[(size_t)r.first] = 0;
                dev_off[(size_t)r.first] = r.second;
            }
        });

    CHECK(regrown == 16);
    CHECK(pool.resident_count() == (size_t)kTotal);
    for (int k = 0; k < kTotal; ++k) {
        CHECK(tier_of[(size_t)k] == 0);
        uint32_t sig = 0;
        std::memcpy(&sig, pool.base() + dev_off[(size_t)k], 4);
        CHECK(sig == host_sig[(size_t)k]);
    }

    // 6. the floor: with 256 MiB kept (128 chunks) of 192 chunks mapped, at most 64 chunks can go, however many are asked for
    const int64_t big = pool.reclaim_chunks(
        1000, /*allow=*/false, []() {}, [](uint64_t, uint64_t, uint32_t) { return false; },
        [&](const std::vector<int>& evicted, const std::vector<std::pair<int, uint64_t>>&) { for (int k : evicted) tier_of[(size_t)k] = 2; });
    CHECK(big == 64);
    CHECK(pool.mapped_chunks() == 128);
    CHECK(pool.reclaim_chunks(1, false, []() {}, [](uint64_t, uint64_t, uint32_t) { return false; },
                              [](const std::vector<int>&, const std::vector<std::pair<int, uint64_t>>&) {}) == 0);

    std::printf("[PASS] InkElasticSec4Pool: 3x-loop order, prefill freeze, hot rescue, chunk hand-over and regrow, floor\n");
}

// A pool with no expert table (the hybrid engine's slot pool): the caller moves the end of the mapped prefix itself.
// Several slots: the pool is not used (one allocation, the old placement); the decision is one function the loader and this test share.
void test_pool_is_for_one_slot_only() {
    CHECK(maya::qwen::ink::InkElasticSec4Pool::slots_allowed(1));
    CHECK(!maya::qwen::ink::InkElasticSec4Pool::slots_allowed(2));
    CHECK(!maya::qwen::ink::InkElasticSec4Pool::slots_allowed(16));
    CHECK(!maya::qwen::ink::InkElasticSec4Pool::slots_allowed(64));
    std::printf("[PASS] InkElasticSec4Pool: several slots keep the old placement\n");
}

void test_tail_moves_for_a_caller_managed_pool() {
    set_env("MAYA_INK_ELASTIC_MIN_EXP_MIB", "256");   // 128 chunks kept
    maya::qwen::ink::InkElasticSec4Pool pool;
    CHECK(pool.init_vmm(200 * kSimGran, 200 * kSimGran, {}));
    CHECK(pool.active() && pool.mapped_chunks() == 200);
    const size_t live0 = g_live_os_chunks;
    CHECK(pool.unmap_tail(50, /*release_to_os=*/false) == 50);   // 200 -> 150
    CHECK(pool.mapped_chunks() == 150 && pool.donated_chunk_count() == 50 && g_live_os_chunks == live0);
    CHECK(pool.unmap_tail(50, false) == 22);                    // the floor: 128 chunks stay
    CHECK(pool.mapped_chunks() == 128 && pool.donated_chunk_count() == 72);
    CHECK(pool.unmap_tail(1, false) == 0);
    // the K/V takes 10 donated chunks and later gives them back; the pool maps what it is given first
    std::vector<maya::qwen::core::VmmChunk> kv;
    for (int i = 0; i < 10; ++i) kv.push_back(pool.take_donated_chunk());
    CHECK(pool.donated_chunk_count() == 62);
    CHECK(pool.map_tail(100, /*allow_os_alloc=*/false) == 62);  // only donated chunks: 128 -> 190
    CHECK(pool.mapped_chunks() == 190 && g_live_os_chunks == live0);
    for (auto h : kv) pool.donate_chunk(h);
    CHECK(pool.map_tail(100, false) == 10 && pool.mapped_chunks() == 200);
    CHECK(pool.map_tail(1, true) == 0);                         // the range is full
    CHECK(pool.unmap_tail(30, /*release_to_os=*/true) == 30 && g_live_os_chunks == live0 - 30);
    std::printf("[PASS] InkElasticSec4Pool: unmap_tail / map_tail for a caller-managed pool\n");
}

void test_k8v4_and_k8v8_tc_attn_non_saturation() {
    constexpr float kPScale = 32768.0f;
    // value amplitudes amax in [0.01, 64] and probabilities p in [0.05, 1]
    const float amaxes[] = {0.01f, 0.5f, 2.0f, 16.0f, 32.0f, 64.0f};
    const float probs[]  = {0.05f, 0.25f, 0.75f, 1.0f};

    for (float am : amaxes) {
        // K8V4: nib - 8 in [-7, 7], stored scale amax / 7; the kernel stores V * 64 and the scale / 64 (= amax / 448, the FP8 range)
        const float v_sc_k8v4 = am / 7.0f;
        const float svs_tc4   = v_sc_k8v4 * 0.015625f;
        for (int qv = -7; qv <= 7; ++qv) {
            const float ref_v  = (float)qv * v_sc_k8v4;
            const float smem_v = f16_to_f32(f32_to_f16_rn((float)qv * 64.0f));
            CHECK(smem_v == (float)qv * 64.0f);  // exact in FP16
            for (float p : probs) {
                CHECK(p * svs_tc4 * kPScale < 65504.0f);  // never saturates, even at amax = 64 and p = 1
                const float p_scaled_f16 = f16_to_f32(f32_to_f16_rn(std::min(p * svs_tc4 * kPScale, 65504.0f)));
                const float tc_prod  = (p_scaled_f16 * smem_v) * (1.0f / kPScale);
                const float ref_prod = p * ref_v;
                CHECK(std::fabs(tc_prod - ref_prod) <= 1.5e-3f * std::fabs(ref_prod) + 1e-9f);
            }
        }
        // the unscaled form saturates above amax 14 for K8V4: the reason for the pre-scaling
        if (am > 14.5f) CHECK(1.0f * v_sc_k8v4 * kPScale > 65504.0f);

        // K8V8: int8 in [-127, 127], stored scale amax / 127; V * 4 and the scale / 4
        const float v_sc_k8v8 = am / 127.0f;
        const float svs_tc8   = v_sc_k8v8 * 0.25f;
        for (int qv : {-127, -63, -1, 0, 1, 63, 127}) {
            const float ref_v  = (float)qv * v_sc_k8v8;
            const float smem_v = f16_to_f32(f32_to_f16_rn((float)qv * 4.0f));
            CHECK(smem_v == (float)qv * 4.0f);
            for (float p : probs) {
                CHECK(p * svs_tc8 * kPScale < 65504.0f);
                const float p_scaled_f16 = f16_to_f32(f32_to_f16_rn(std::min(p * svs_tc8 * kPScale, 65504.0f)));
                const float tc_prod  = (p_scaled_f16 * smem_v) * (1.0f / kPScale);
                const float ref_prod = p * ref_v;
                CHECK(std::fabs(tc_prod - ref_prod) <= 1.5e-3f * std::fabs(ref_prod) + 1e-9f);
            }
        }
    }
    std::printf("[PASS] K8V4 and K8V8 TC_ATTN scaling: exact FP16 values and no 65504 saturation up to amax 64\n");
}

}  // namespace

int main() {
    test_elastic_pool_shrink_rescue_and_regrow();
    test_pool_is_for_one_slot_only();
    test_tail_moves_for_a_caller_managed_pool();
    test_k8v4_and_k8v8_tc_attn_non_saturation();
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL TESTS PASSED.\n");
    return 0;
}
