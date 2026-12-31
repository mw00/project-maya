// tests/ds4_topk_policy_test.cpp - unit tests for topk_merge_kernel's per-device / per-kernel
// dynamic shared memory sizing (ds4_topk_policy.hpp) and segmented-merge ordering parity at
// 32K, 52K, and 128K row lengths (CPU-only; no GPU required).
#include "ds4_topk_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace maya::ds4;

namespace {

int g_fails = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

uint32_t ord_key(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Single-pass reference matching ds4 topk_kernel: strictly above k-th in index order, then ties at k-th in index order.
std::vector<int> ref_topk_single(const std::vector<float>& vals, int k, float& kth_out) {
    const int n = (int) vals.size();
    std::vector<int> ord((size_t) n);
    for (int i = 0; i < n; ++i) ord[(size_t) i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        return ord_key(vals[(size_t) a]) > ord_key(vals[(size_t) b]);
    });
    const uint32_t thr = ord_key(vals[(size_t) ord[(size_t) k - 1]]);
    kth_out = vals[(size_t) ord[(size_t) k - 1]];
    std::vector<int> out;
    out.reserve((size_t) k);
    for (int i = 0; i < n; ++i)
        if (ord_key(vals[(size_t) i]) > thr) out.push_back(i);
    for (int i = 0; i < n && (int) out.size() < k; ++i)
        if (ord_key(vals[(size_t) i]) == thr) out.push_back(i);
    return out;
}

// Host model of topk_seg_kernel + topk_merge_kernel with explicit cap (including the fits / !fits fallback).
std::vector<int> ref_topk_segmented(const std::vector<float>& vals, int k, int cap, bool& used_fallback) {
    constexpr int kSeg = 16384;
    constexpr int kSegMax = 64;
    const int n = (int) vals.size();
    const int P = std::min(kSegMax, std::max(2, (n + kSeg - 1) / kSeg));
    const int S = (n + P - 1) / P;

    std::vector<std::vector<float>> sv((size_t) P);
    std::vector<std::vector<int>> si((size_t) P);
    std::vector<uint32_t> sk((size_t) P, 0u);

    for (int p = 0; p < P; ++p) {
        const int lo = p * S;
        const int ns = std::max(0, std::min(n, lo + S) - lo);
        if (ns <= k) {
            for (int i = 0; i < ns; ++i) {
                sv[(size_t) p].push_back(vals[(size_t) (lo + i)]);
                si[(size_t) p].push_back(lo + i);
            }
            sk[(size_t) p] = 0u;
            continue;
        }
        std::vector<int> seg_ord((size_t) ns);
        for (int i = 0; i < ns; ++i) seg_ord[(size_t) i] = i;
        std::stable_sort(seg_ord.begin(), seg_ord.end(), [&](int a, int b) {
            return ord_key(vals[(size_t) (lo + a)]) > ord_key(vals[(size_t) (lo + b)]);
        });
        const uint32_t thr = ord_key(vals[(size_t) (lo + seg_ord[(size_t) k - 1])]);
        int gt_count = 0;
        for (int i = 0; i < ns; ++i)
            if (ord_key(vals[(size_t) (lo + i)]) > thr) ++gt_count;
        const int rem = k - gt_count;
        int eq_seen = 0;
        for (int i = 0; i < ns; ++i) {
            const uint32_t u = ord_key(vals[(size_t) (lo + i)]);
            if (u > thr || (u == thr && eq_seen++ < rem)) {
                sv[(size_t) p].push_back(vals[(size_t) (lo + i)]);
                si[(size_t) p].push_back(lo + i);
            }
        }
        sk[(size_t) p] = thr;
    }

    uint32_t floor_k = 0u;
    for (int p = 0; p < P; ++p) floor_k = std::max(floor_k, sk[(size_t) p]);

    std::vector<float> mv;
    std::vector<int> mi;
    bool fits = true;
    for (int p = 0; p < P && fits; ++p) {
        for (size_t j = 0; j < sv[(size_t) p].size(); ++j) {
            if (ord_key(sv[(size_t) p][j]) >= floor_k) {
                if ((int) mv.size() >= cap) {
                    fits = false;
                    break;
                }
                mv.push_back(sv[(size_t) p][j]);
                mi.push_back(si[(size_t) p][j]);
            }
        }
    }
    used_fallback = !fits;

    if (!fits) {
        mv.clear();
        mi.clear();
        for (int p = 0; p < P; ++p) {
            for (size_t j = 0; j < sv[(size_t) p].size(); ++j) {
                mv.push_back(sv[(size_t) p][j]);
                mi.push_back(si[(size_t) p][j]);
            }
        }
    }

    float dummy_kth = 0.0f;
    const std::vector<int> local = ref_topk_single(mv, k, dummy_kth);
    std::vector<int> out;
    out.reserve((size_t) k);
    for (int idx : local) out.push_back(mi[(size_t) idx]);
    return out;
}

void test_index_all() {
    expect(index_all_requested("1"), "explicit opt-in");
    expect(!index_all_requested(nullptr), "unset by default");
    for (const char* value : {"", "0", "01", "1 ", "1x", "true", "2"})
        expect(!index_all_requested(value), "only the exact value 1 enables the shortcut");

    for (int n = 1; n <= 512; ++n) {
        const int blocks = (n + 7) / 8;
        expect(index_all_blocks(n, n, n, 8, 2048) == blocks, "all keys and blocks fit");
        expect(index_all_blocks(n, n, n, 8, blocks) == blocks, "exact block capacity");
        expect(!index_all_blocks(n, n, n, 8, blocks - 1), "candidate filtering required");
        expect(!index_all_blocks(n, n - 1, n, 8, 2048), "key ranking required");
        expect(!index_all_blocks(n, n, n - 1, 8, 2048), "window plan disagrees");
    }
    expect(!index_all_blocks(0, 0, 0, 8, 2048), "no completed group");
    expect(!index_all_blocks(513, 512, 512, 8, 2048), "first ranked key row");
    expect(!index_all_blocks(513, 513, 513, 8, 2048), "outside the short-row limit");
    expect(!index_all_blocks(512, 512, 512, 0, 2048), "missing block size");
}

void test_cap_policy() {
    // Battlemage (128 KiB SLM) with 40960 B SYCL build cap
    {
        const int cap = topk_merge_cap_for(131072, 40960);
        expect(cap == 5120, "Battlemage 128 KiB SLM + 40960 B SYCL cap -> cap == 5120");
        expect(topk_merge_smem_bytes(cap) == 40960u, "Battlemage smem == 40960 B");
        expect(topk_merge_smem_bytes(cap) <= 40960u, "Battlemage smem <= compiled cap");
        expect((cap & 31) == 0, "Battlemage cap is 32-aligned");
    }
    // Alchemist (64 KiB SLM) with 40960 B SYCL build cap: preserves 64 KiB SLM headroom
    {
        const int cap = topk_merge_cap_for(65536, 40960);
        expect(cap == 5120, "Alchemist 64 KiB SLM + 40960 B SYCL cap -> cap == 5120");
        expect(topk_merge_smem_bytes(cap) <= 40960u, "Alchemist smem <= compiled cap");
        expect(topk_merge_smem_bytes(cap) + kTopkMergeStaticReserveBytes <= 65536u,
               "Alchemist dynamic + static reserve fits in 64 KiB SLM");
    }
    // Smaller 32 KiB SLM device with 40960 B SYCL build cap
    {
        const int cap = topk_merge_cap_for(32768, 40960);
        expect(cap == 3584, "32 KiB SLM device -> cap == 3584");
        expect(topk_merge_smem_bytes(cap) + kTopkMergeStaticReserveBytes <= 32768u,
               "32 KiB SLM device dynamic + static reserve fits in 32 KiB");
    }
    // Default 32 KiB SYCL build cap on 128 KiB SLM device
    {
        const int cap = topk_merge_cap_for(131072, 32768);
        expect(cap == 4096, "128 KiB SLM + 32768 B SYCL cap -> cap == 4096");
        expect(topk_merge_smem_bytes(cap) == 32768u, "32768 B SYCL cap respected");
    }
    // Tiny compile-time cap never exceeds dyn_cap_bytes
    {
        const int cap = topk_merge_cap_for(65536, 4096);
        expect(cap == 512, "4096 B cap -> cap == 512");
        expect(topk_merge_smem_bytes(cap) <= 4096u, "tiny cap never exceeded");
    }
    // CUDA Ampere/Ada/Blackwell/Volta (no separate SYCL dyn cap)
    {
        const int cap = topk_merge_cap_for(98304);
        expect(cap == 8192, "CUDA 96 KiB opt-in -> full cap 8192");
        expect(topk_merge_smem_bytes(cap) == 65536u, "CUDA 96 KiB opt-in -> 65536 B");
    }
    // CUDA Turing / AMD RDNA (64 KiB opt-in, no separate SYCL dyn cap)
    {
        const int cap = topk_merge_cap_for(65536);
        expect(cap == 7680, "64 KiB opt-in -> cap 7680");
        expect(topk_merge_smem_bytes(cap) == 61440u, "64 KiB opt-in -> 61440 B");
    }
    // Zero / error fallback on CUDA/HIP
    {
        const int cap = topk_merge_cap_for(0);
        expect(cap == 1024, "0 opt-in fallback -> cap 1024");
        expect(topk_merge_smem_bytes(cap) == 8192u, "0 opt-in fallback -> 8192 B");
    }
    // HIP RDNA 3 / 3.5 (64 KiB LDS, measured static sharedSizeBytes = 3008 B on gfx1100/gfx1151)
    {
        const TopkMergeCapPlan plan = plan_topk_merge_cap(65536, 3008, true);
        expect(plan.cap == 7680, "HIP 64 KiB LDS + 3008 B static -> cap 7680");
        expect(plan.max_dyn_bytes == 62528u, "HIP 64 KiB LDS + 3008 B static -> max_dyn 62528 B");
        expect(!plan.need_optin_attr, "HIP skips CUDA opt-in carveout when cap fits in max_dyn");
        expect(topk_merge_smem_bytes(plan.cap) + 3008u <= 65536u, "HIP dynamic + static <= 64 KiB");
    }
    // HIP 64 KiB LDS when static shared memory exceeds the 4 KiB default reserve (e.g. 4608 B or 8192 B)
    {
        const TopkMergeCapPlan plan4608 = plan_topk_merge_cap(65536, 4608, true);
        expect(plan4608.cap == 7616, "HIP 64 KiB LDS + 4608 B static -> cap 7616");
        expect(!plan4608.need_optin_attr, "HIP 4608 B static skips opt-in carveout");
        expect(topk_merge_smem_bytes(plan4608.cap) + 4608u <= 65536u, "HIP 4608 B static fits in 64 KiB");

        const TopkMergeCapPlan plan8192 = plan_topk_merge_cap(65536, 8192, true);
        expect(plan8192.cap == 7168, "HIP 64 KiB LDS + 8192 B static -> cap 7168");
        expect(!plan8192.need_optin_attr, "HIP 8192 B static skips opt-in carveout");
        expect(topk_merge_smem_bytes(plan8192.cap) + 8192u <= 65536u, "HIP 8192 B static fits in 64 KiB");
    }
    // CUDA Turing / Ampere still request opt-in carveout and step down cleanly in 256-entry increments
    {
        const TopkMergeCapPlan turing = plan_topk_merge_cap(65536, 3008, false);
        expect(turing.cap == 7680 && turing.need_optin_attr, "CUDA Turing requests opt-in attr for cap 7680");

        const TopkMergeCapPlan ampere = plan_topk_merge_cap(98304, 3008, false);
        expect(ampere.cap == 8192 && ampere.need_optin_attr, "CUDA Ampere requests opt-in attr for cap 8192");

        expect(topk_merge_step_down_cap(60928, 7680, 256) == 7424, "step_down(60928, 7680, 256) == 7424");
        expect(topk_merge_step_down_cap(57344, 7680, 256) == 7168, "step_down(57344, 7680, 256) == 7168");
        expect(topk_merge_step_down_cap(45056, 7680, 256) == 5632, "step_down(45056, 7680, 256) == 5632");
        expect(topk_merge_step_down_cap(0, 7680, 256) == 1024, "step_down(0, 7680, 256) == 1024");
    }
}

void test_long_context_hip_cap_avoids_fallback() {
    // 155648 positions -> P=10 segments of ~15565, K=2048; construct exact >4096 surviving candidates
    // (base_n = 2048 + 9 * 384 = 5504) so clamped cap=4096 falls back while HIP cap=7680 stays in LDS.
    constexpr int n = 155648;
    constexpr int k = 2048;
    std::mt19937 rng(2062);
    std::vector<float> v((size_t) n, -10.0f);
    std::uniform_real_distribution<float> seg0_dist(1.0f, 2.0f);
    std::uniform_real_distribution<float> hi_dist(2.1f, 4.0f);
    std::uniform_real_distribution<float> lo_dist(-1.0f, 0.5f);
    const int P = 10;
    const int S = (n + P - 1) / P;
    for (int j = 0; j < k; ++j) v[(size_t) j] = seg0_dist(rng);
    for (int p = 1; p < P; ++p) {
        const int lo = p * S;
        for (int j = 0; j < 384 && lo + j < n; ++j) v[(size_t) (lo + j)] = hi_dist(rng);
        for (int j = 384; j < k && lo + j < n; ++j) v[(size_t) (lo + j)] = lo_dist(rng);
    }
    float kth = 0.0f;
    const std::vector<int> want = ref_topk_single(v, k, kth);
    bool fb_clamped = false;
    bool fb_hip = false;
    const std::vector<int> got_clamped = ref_topk_segmented(v, k, 4096, fb_clamped);
    const std::vector<int> got_hip = ref_topk_segmented(v, k, 7680, fb_hip);
    expect(fb_clamped, "155K P=10 with 5504 survivors triggers fallback when cap is clamped to 4096");
    expect(!fb_hip, "155K P=10 with 5504 survivors stays in LDS fast path when cap is 7680");
    expect(got_clamped == want, "clamped cap=4096 matches exact top-K reference");
    expect(got_hip == want, "HIP cap=7680 matches exact top-K reference");
}

void test_segmented_merge_parity() {
    std::mt19937 rng(1927);
    const int sycl_cap = topk_merge_cap_for(131072, 40960);
    bool saw_fast = false;
    bool saw_fallback = false;

    for (int n : {32768, 53248, 131072}) {
        for (int k : {512, 2048}) {
            for (int kind = 0; kind < 3; ++kind) {
                std::vector<float> v((size_t) n);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::uniform_int_distribution<int> few(0, 20);
                for (float& x : v) x = kind == 0 ? nd(rng) : kind == 1 ? (float) (few(rng) / 4) : 1.5f;

                float kth = 0.0f;
                const std::vector<int> want = ref_topk_single(v, k, kth);
                bool used_fb = false;
                const std::vector<int> got = ref_topk_segmented(v, k, sycl_cap, used_fb);
                saw_fast = saw_fast || !used_fb;
                saw_fallback = saw_fallback || used_fb;

                bool ok = (got == want);
                if (ok) {
                    // Verify score values and deterministic ordering invariant (> kth before == kth, each ascending).
                    bool in_eq = false;
                    for (int j = 0; j < k; ++j) {
                        const float s = v[(size_t) got[(size_t) j]];
                        const float sw = v[(size_t) want[(size_t) j]];
                        if (std::memcmp(&s, &sw, sizeof(float)) != 0) ok = false;
                        if (ord_key(s) < ord_key(kth)) ok = false;
                        if (ord_key(s) == ord_key(kth)) in_eq = true;
                        else if (in_eq) ok = false;
                        if (j > 0) {
                            const bool prev_eq = ord_key(v[(size_t) got[(size_t) (j - 1)]]) == ord_key(kth);
                            const bool cur_eq = ord_key(s) == ord_key(kth);
                            if (prev_eq == cur_eq && got[(size_t) (j - 1)] >= got[(size_t) j]) ok = false;
                        }
                    }
                }
                if (!ok) {
                    std::fprintf(stderr, "FAIL: segmented merge mismatch n=%d k=%d kind=%d cap=%d\n", n, k, kind, sycl_cap);
                    ++g_fails;
                }
            }
        }
    }
    expect(saw_fast, "segmented merge exercised SLM fast path");
    expect(saw_fallback, "segmented merge exercised >cap fallback path");
}

}  // namespace

int main() {
    test_index_all();
    test_cap_policy();
    test_segmented_merge_parity();
    test_long_context_hip_cap_avoids_fallback();
    if (g_fails != 0) {
        std::printf("FAIL (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("PASS (ds4_topk_policy_test: all-selected rows + cap policy + 32K/52K/128K segmented merge parity)\n");
    return 0;
}
