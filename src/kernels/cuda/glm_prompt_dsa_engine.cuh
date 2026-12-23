#if !defined(MAYA_USE_HIP)
// src/kernels/cuda/glm_prompt_dsa_engine.cuh - dsa_indexer: glm_prompt_dsa.cuh for glm_prefill.cu, one plan per
// (device, stream). Included inside glm_batch.cu's namespace, after dsa_score / dsa_select. Same cells and n_sel.
// MAYA_GLM_PROMPT_DSA=0: the pair. MAYA_GLM_PROMPT_DSA_CHECK=n: the first n calls run both on the same inputs and
// compare cells.
#pragma once

namespace pdsa_engine {

constexpr int kGrowPools = 4096;   // the plan grows in steps of 128K positions (a 1M prompt: <= 8 regrowths)

struct Slot {
    int dev = -1;
    cudaStream_t s = nullptr;
    pdsa::Plan pl{};
    bool ready = false;
    bool meta_ready = false;
    int meta_sms = 0;
    bool meta_half = false;
    unsigned* meta_stats = nullptr;
    bool bad = false;   // fatal init failure (e.g. attribute opt-in); transient OOM is non-sticky
};

// this device takes the path: sm_80+ and a block's shared-memory opt-in holds score_smem(true) (RTX 30 / 40 / 50: 99 KB
// a block, the 16-pool tile; A100 / H100 / B200 the 32-pool one, see pdsa::init). Asked once per device: a mixed rig's
// cards differ.
inline bool device_ok() {
    static int cap[64];   // 0 unknown, 1 takes it, 2 keeps the pair
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (cap[dev] == 0) {
        int major = 0, minor = 0, optin = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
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

inline Slot* slot(cudaStream_t s) {
    static Slot tab[16];
    static std::atomic_flag lock = ATOMIC_FLAG_INIT;
    int dev = 0;
    cudaGetDevice(&dev);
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

// Lightweight metadata init (16 bytes VRAM) for zero-allocation external scratch path
inline bool ensure_meta(Slot* x) {
    if (x->meta_ready) return true;
    int dev = 0, sms = 0, optin = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const bool half = (size_t) optin < pdsa::score_smem();
    const int sm = (int) pdsa::score_smem(half), ss = (int) pdsa::select_smem();
    const cudaFuncAttribute at = cudaFuncAttributeMaxDynamicSharedMemorySize;
    cudaError_t e = half ? cudaFuncSetAttribute(pdsa::score_kernel<3, 2, true>, at, sm)
                         : cudaFuncSetAttribute(pdsa::score_kernel<>, at, sm);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(pdsa::select_kernel<1>, at, ss);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(pdsa::select_kernel<2>, at, ss);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(pdsa::select_kernel<4>, at, ss);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(pdsa::select_kernel<8>, at, ss);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(pdsa::select_kernel<16>, at, ss);
    if (e == cudaSuccess) e = cudaMalloc(&x->meta_stats, 4 * sizeof(unsigned));
    if (e == cudaSuccess) e = cudaMemset(x->meta_stats, 0, 4 * sizeof(unsigned));
    if (e != cudaSuccess) {
        cudaGetLastError();
        if (x->meta_stats) { cudaFree(x->meta_stats); x->meta_stats = nullptr; }
        return false;
    }
    x->meta_sms = sms;
    x->meta_half = half;
    x->meta_ready = true;
    return true;
}

// a plan holding max_vis pools and T tokens (grown on demand); false: no memory for it (the pair runs)
inline bool ensure(Slot* x, int max_vis, int T) {
    if (x->ready && max_vis <= x->pl.max_pools && T <= x->pl.max_T) return true;
    const int pools = std::max((max_vis + kGrowPools - 1) / kGrowPools * kGrowPools, x->ready ? x->pl.max_pools : 0);
    const int toks = std::max(T, x->ready ? x->pl.max_T : 0);
    if (x->ready) {
        cudaStreamSynchronize(x->s);
        pdsa::release(x->pl);
        x->ready = false;
    }
    if (pdsa::init(x->pl, pools, toks) != cudaSuccess) {
        cudaGetLastError();
        pdsa::release(x->pl);
        static std::atomic<bool> told{false};
        if (!told.exchange(true))
            std::fprintf(stderr, "glm prefill: prompt DSA indexer: no VRAM for a %d-pool plan; dsa_score + dsa_select stay\n", pools);
        return false;
    }
    x->ready = true;
    return true;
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

bool dsa_indexer(const float* iq, const float* pooled, const float* iw, int key_dim, int idx_heads, int p0,
                     int kpool, int T, int max_vis, float* score, int score_ld, int top_pools_max, int tail,
                     int n_sel_max, int* cells, int* n_sel, cudaStream_t s, uint16_t* ext_scratch, int64_t ext_scratch_elems) {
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
    if (x == nullptr || x->bad) return false;
    const int need_pools = std::max(max_vis, 1);
    const int gld = (need_pools + pdsa::kGroup - 1) / pdsa::kGroup;
    const size_t k16_b = (((size_t) need_pools * pdsa::kKey * sizeof(__half)) + 255u) & ~255u;
    const size_t gmax_b = (((size_t) T * (size_t) gld * sizeof(unsigned)) + 255u) & ~255u;
    const size_t ext_b = ext_scratch != nullptr && ext_scratch_elems > 0 ? (size_t) ext_scratch_elems * sizeof(uint16_t) : 0u;
    pdsa::Plan ext_pl{};
    const pdsa::Plan* use_pl = nullptr;
    if (ext_b >= k16_b + gmax_b && oe::ensure_meta(x)) {
        ext_pl.sms = x->meta_sms;
        ext_pl.max_pools = need_pools;
        ext_pl.max_T = T;
        ext_pl.gld = gld;
        ext_pl.k16 = reinterpret_cast<__half*>(ext_scratch);
        ext_pl.gmax = reinterpret_cast<unsigned*>(reinterpret_cast<uint8_t*>(ext_scratch) + k16_b);
        ext_pl.stats = x->meta_stats;
        ext_pl.half = x->meta_half;
        use_pl = &ext_pl;
    } else {
        if (!oe::ensure(x, need_pools, T)) return false;
        use_pl = &x->pl;
    }
    oe::Check& ck = oe::check_state();
    const bool chk = ck.left > 0;
    if (chk) {   // the pair first, its cells and n_sel kept aside
        const size_t need = (size_t) T * n_sel_max;
        if (ck.cap < need) {
            cudaFree(ck.cells);
            cudaFree(ck.n_sel);
            ck.cap = 0;
            if (cudaMalloc(&ck.cells, need * sizeof(int)) != cudaSuccess ||
                cudaMalloc(&ck.n_sel, (size_t) std::max(T, 1024) * sizeof(int)) != cudaSuccess) {
                cudaGetLastError();
                ck.left = 0;
                return false;
            }
            ck.cap = need;
        }
        if (max_vis > top_pools_max)
            dsa_score(iq, pooled, iw, key_dim, idx_heads, p0, kpool, T, max_vis, score, score_ld, s);
        dsa_select(score, score_ld, p0, kpool, top_pools_max, tail, T, n_sel_max, cells, n_sel, s);
        cudaMemcpyAsync(ck.cells, cells, need * sizeof(int), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(ck.n_sel, n_sel, (size_t) T * sizeof(int), cudaMemcpyDeviceToDevice, s);
    }
    if (pdsa::score_select(*use_pl, iq, pooled, nullptr, iw, key_dim, idx_heads, p0, kpool, T, max_vis, score,
                                score_ld, top_pools_max, tail, n_sel_max, cells, n_sel, s) != cudaSuccess) {
        cudaGetLastError();   // not sticky: the caller runs the pair (it overwrites anything written)
        return false;
    }
    if (chk) {
        std::vector<int> a((size_t) T * n_sel_max), b(a.size()), na(T), nb(T);
        cudaStreamSynchronize(s);
        cudaMemcpy(a.data(), ck.cells, a.size() * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), cells, b.size() * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(na.data(), ck.n_sel, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(nb.data(), n_sel, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost);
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

#endif
