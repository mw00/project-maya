#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cmath>
// src/kernels/cuda/glm_prompt_dsa_engine.cuh - dsa_indexer: glm_prompt_dsa.cuh
// for glm_prefill.cu, one plan per (device, stream). Included inside
// glm_batch.cu's namespace, after dsa_score / dsa_select. Same cells and n_sel.
// MAYA_GLM_PROMPT_DSA=0: the pair. MAYA_GLM_PROMPT_DSA_CHECK=n: the first n
// calls run both on the same inputs and compare cells.
#pragma once

namespace pdsa_engine {

constexpr int kGrowPools = 32768;   // the plan grows in steps of 128K positions (a 1M prompt: <= 8 regrowths)

struct Slot {
    int dev = -1;
    dpct::queue_ptr s = &dpct::get_in_order_queue();
    pdsa::Plan pl{};
    bool ready = false;
    bool bad = false;   // its plan failed once: the pair from then on (no set-up and free on every call)
};

// this device takes the path: sm_80+ and a block's shared-memory opt-in holds score_smem(true) (RTX 30 / 40 / 50: 99 KB
// a block, the 16-pool tile; A100 / H100 / B200 the 32-pool one, see pdsa::init). Asked once per device: a mixed rig's
// cards differ.
inline bool device_ok() {
    static int cap[64];   // 0 unknown, 1 takes it, 2 keeps the pair
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return false;
    if (cap[dev] == 0) {
        int major = 0, minor = 0, optin = 0;
        major = dpct::get_device(dev).get_major_version();
        minor = dpct::get_device(dev).get_minor_version();
        /* DPCT1019: local_mem_size in SYCL is not a complete equivalent of cudaDevAttrMaxSharedMemoryPerBlockOptin in CUDA. You may need to adjust the code. */
        optin = dpct::get_device(dev).get_local_mem_size();
        const bool half_ok = maya::core::glm_prompt_dsa_half_allowed(std::getenv("MAYA_GLM_PROMPT_DSA_HALF"));
        const size_t full_need = std::max(pdsa::score_smem(false), pdsa::select_smem());
        const size_t half_need = std::max(pdsa::score_smem(true), pdsa::select_smem());
        const size_t need = half_ok ? half_need : full_need;
        cap[dev] = maya::core::glm_prompt_dsa_device_ok(major, (size_t) optin, full_need, half_need, half_ok) ? 1 : 2;
        if (cap[dev] == 2 && major >= 8)
            std::fprintf(stderr, "glm prefill: prompt DSA indexer: GPU %d (sm_%d%d) allows %d B of shared memory a block, "
                         "it needs %zu%s; dsa_score + dsa_select stay there\n", dev, major, minor, optin, need,
                         !half_ok ? " (MAYA_GLM_PROMPT_DSA_HALF=0)" : "");
    }
    return cap[dev] == 1;
}

inline Slot *slot(dpct::queue_ptr s) {
    static Slot tab[16];
    static std::atomic_flag lock = ATOMIC_FLAG_INIT;
    int dev = 0;
    dev = dpct::get_current_device_id();
    while (lock.test_and_set(std::memory_order_acquire)) {
    }
    Slot* x = nullptr;
    for (Slot& t : tab)
        if (t.dev == dev && t.s == s) { x = &t; break; }
    if (x == nullptr)
        for (Slot& t : tab)
            if (t.dev < 0) {
                t.dev = dev;
                t.s = s;
                x = &t;
                break;
            }
    lock.clear(std::memory_order_release);
    return x;
}

// a plan holding max_vis pools and T tokens (grown on demand); false: no memory for it (the pair runs)
inline bool ensure(Slot *x, int max_vis, int T) try {
    if (x->ready && max_vis <= x->pl.max_pools && T <= x->pl.max_T) return true;
    const int pools = std::max((max_vis + kGrowPools - 1) / kGrowPools * kGrowPools, x->ready ? x->pl.max_pools : 0);
    const int toks = std::max(T, x->ready ? x->pl.max_T : 0);
    if (x->ready) {
        x->s->wait();
        pdsa::release(x->pl);
        x->ready = false;
    }
    if (pdsa::init(x->pl, pools, toks) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        pdsa::release(x->pl);
        x->bad = true;
        static std::atomic<bool> told{false};
        if (!told.exchange(true))
            std::fprintf(stderr, "glm prefill: prompt DSA indexer: no VRAM for a %d-pool plan; dsa_score + dsa_select stay\n", pools);
        return false;
    }
    x->ready = true;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

struct Check {
    long left = 0, calls = 0, rows = 0, rows_eq = 0;
    int* cells = nullptr;   // the pair's cells / n_sel of the call being checked
    int* n_sel = nullptr;
    size_t cap = 0;
};
inline Check& check_state() {
    static Check c = [] {
        Check k;
        if (const char* v = std::getenv("MAYA_GLM_PROMPT_DSA_CHECK")) k.left = std::atol(v);
        return k;
    }();
    return c;
}

}   // namespace pdsa_engine

bool dsa_indexer(const float *iq, const float *pooled, const float *iw,
                 int key_dim, int idx_heads, int p0, int kpool, int T,
                 int max_vis, float *score, int score_ld, int top_pools_max,
                 int tail, int n_sel_max, int *cells, int *n_sel,
                 dpct::queue_ptr s) {
    namespace oe = pdsa_engine;
    static const bool on = [] {
        const char* e = std::getenv("MAYA_GLM_PROMPT_DSA");
        return !(e != nullptr && e[0] == '0' && e[1] == 0);
    }();
    if (!on || T <= 0 || key_dim != pdsa::kKey || idx_heads != pdsa::kHeads ||
        top_pools_max > pdsa::kMaxTop || !oe::device_ok())
        return false;
    static std::atomic<bool> told{false};
    if (!told.exchange(true))
        std::fprintf(stderr, "glm prefill: prompt DSA indexer in one pass (MAYA_GLM_PROMPT_DSA)%s\n",
                     oe::check_state().left > 0 ? ", checking its cells against dsa_score + dsa_select" : "");
    oe::Slot* x = oe::slot(s);
    if (x == nullptr || x->bad || !oe::ensure(x, std::max(max_vis, 1), T)) return false;
    oe::Check& ck = oe::check_state();
    const bool chk = ck.left > 0;
    if (chk) {   // the pair first, its cells and n_sel kept aside
        const size_t need = (size_t) T * n_sel_max;
        if (ck.cap < need) {
            sycl::free((void *) ck.cells, dpct::get_in_order_queue());
            sycl::free((void *) ck.n_sel, dpct::get_in_order_queue());
            ck.cap = 0;
            if (DPCT_CHECK_ERROR(ck.cells = sycl::malloc_device<int>(
                                     need, dpct::get_in_order_queue())) != 0 ||
                DPCT_CHECK_ERROR(ck.n_sel = sycl::malloc_device<int>(
                                     (size_t)std::max(T, 1024),
                                     dpct::get_in_order_queue())) != 0) {
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                ck.left = 0;
                return false;
            }
            ck.cap = need;
        }
        if (max_vis > top_pools_max)
            dsa_score(iq, pooled, iw, key_dim, idx_heads, p0, kpool, T, max_vis, score, score_ld, s);
        dsa_select(score, score_ld, p0, kpool, top_pools_max, tail, T, n_sel_max, cells, n_sel, s);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        s->memcpy(ck.cells, cells, need * sizeof(int));
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        s->memcpy(ck.n_sel, n_sel, (size_t)T * sizeof(int));
    }
    if (pdsa::score_select(x->pl, iq, pooled, nullptr, iw, key_dim, idx_heads,
                           p0, kpool, T, max_vis, score, score_ld,
                           top_pools_max, tail, n_sel_max, cells, n_sel,
                           s) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
; // not sticky: the caller runs the pair (it overwrites anything written)
        return false;
    }
    if (chk) {
        std::vector<int> a((size_t) T * n_sel_max), b(a.size()), na(T), nb(T);
        s->wait();
        dpct::get_in_order_queue().memcpy(a.data(), ck.cells,
                                          a.size() * sizeof(int)).wait();
        dpct::get_in_order_queue()
            .memcpy(b.data(), cells, b.size() * sizeof(int))
            .wait();
        dpct::get_in_order_queue()
            .memcpy(na.data(), ck.n_sel, (size_t)T * sizeof(int))
            .wait();
        dpct::get_in_order_queue()
            .memcpy(nb.data(), n_sel, (size_t)T * sizeof(int))
            .wait();
        ++ck.calls;
        for (int t = 0; t < T; ++t) {
            bool eq = na[t] == nb[t];
            for (int i = 0; eq && i < na[t] && i < n_sel_max; ++i)
                eq = a[(size_t) t * n_sel_max + i] == b[(size_t) t * n_sel_max + i];
            ++ck.rows;
            ck.rows_eq += eq;
            if (!eq && ck.rows - ck.rows_eq == 1)
                std::fprintf(stderr, "glm prefill: prompt DSA check: first differing token: call %ld token %d (p0 %d)\n",
                             ck.calls, t, p0);
        }
        if (--ck.left == 0)
            std::fprintf(stderr, "glm prefill: prompt DSA check over %ld calls: tokens with identical cells %ld / %ld\n",
                         ck.calls, ck.rows_eq, ck.rows);
    }
    return true;
}
