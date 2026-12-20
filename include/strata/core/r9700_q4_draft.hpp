// include/strata/core/r9700_q4_draft.hpp - STRATA_R9700_Q4 drafter switches for main `strata` GGUF engine
// on Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >= 30 GiB discrete VRAM).
//
// The request is r9700_q4_resolve (strata/core/r9700_q4.hpp): unset = exact on a validated R9700 (default), =0 off (the
// stock path unchanged), =1 fast, =1 + STRATA_R9700_Q4_EXACT=1 exact. Every other card: refused (silently for the default).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/ubtree.hpp"
#include <cstdlib>
#include <cstring>

#include "strata/core/halo_env.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/kernels/window_limits.hpp"

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>
#include "strata/kernels/gfx_arch.hpp"
#elif !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    (defined(__CUDACC__) || defined(STRATA_ENABLE_CUDA) || defined(CUDART_VERSION) || __has_include(<cuda_runtime.h>))
#include <cuda_runtime.h>
#include "strata/core/kqp_cuda.hpp"
#define STRATA_R9700_DRAFT_CUDA_BUILT 1
#endif

namespace strata::core {

inline bool r9700_q4_draft_env(const char* name) { return halo_env_truthy(std::getenv(name)); }

inline bool r9700_q4_draft_requested() { return r9700_q4_request().mode != 0; }

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
inline bool r9700_q4_draft_card(int dev) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    const bool is_gfx1201 = p.gcnArchName[0] != '\0' && std::strstr(p.gcnArchName, "gfx1201") != nullptr;
    const bool cu_ok = (p.multiProcessorCount == 64 || p.multiProcessorCount == 32);
    const bool vram_ok = static_cast<uint64_t>(p.totalGlobalMem) >= (30ULL << 30);
    return is_gfx1201 && cu_ok && vram_ok && (p.integrated == 0);
}
#endif

/// True iff the R9700 path is requested on a validated R9700 (HIP), STRATA_KQP_R9700 / STRATA_KQP_STRIX is active on
/// its validated AMD HIP card, OR STRATA_KQP_CUDA=1 is active on a wide (kWindowMaxT >= 16) discrete NVIDIA
/// sm_86 / sm_89 / sm_120 GPU (lossless C1 DFlash2 + GPU SAM + Tree16).
inline bool r9700_q4_draft_active() {
    static const bool on = [] {
        if (kqp_amd_active()) return true;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        if (!r9700_q4_draft_requested()) return false;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
            (void)cudaGetLastError();
            if (r9700_q4_request().explicit_req) std::fprintf(stderr, "strata: STRATA_R9700_Q4=1 drafter refused: no HIP device\n");
            return false;
        }
        for (int d = 0; d < n && d < 64; ++d) {
            if (!r9700_q4_draft_card(d)) {
                cudaDeviceProp p{};
                const bool got = cudaGetDeviceProperties(&p, d) == cudaSuccess;
                if (!got) (void)cudaGetLastError();
                if (r9700_q4_request().explicit_req)   // the unset default is refused silently
                std::fprintf(stderr, "strata: STRATA_R9700_Q4=1 drafter refused: device %d (%s, %d MPs, %.1f GiB, %s) "
                                     "is not a Radeon AI PRO R9700 (gfx1201, 64 CUs/32 WGPs, >=30 GiB discrete)\n",
                             d, got ? p.gcnArchName : "?", got ? p.multiProcessorCount : 0,
                             got ? static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0) : 0.0,
                             got && p.integrated ? "integrated" : "discrete");
                return false;
            }
        }
        return true;
#elif defined(STRATA_R9700_DRAFT_CUDA_BUILT)
        if (r9700_q4_request().explicit_req) {
            std::fprintf(stderr, "strata: STRATA_R9700_Q4=1 drafter refused: not a HIP build\n");
        }
        return strata::kernels::kWindowMaxT >= 16 && kqp_cuda_active() && halo_env_truthy(std::getenv("STRATA_UBTREE"));
#else
        if (r9700_q4_request().explicit_req) std::fprintf(stderr, "strata: STRATA_R9700_Q4=1 drafter refused: not a HIP build\n");
        return false;
#endif
    }();
    return on;
}

inline bool r9700_q4_draft_exact() {
#if defined(STRATA_R9700_DRAFT_CUDA_BUILT)
    static const bool e = r9700_q4_draft_active() && kqp_cuda_exact();
#else
    static const bool e = kqp_amd_exact() || (r9700_q4_draft_active() && r9700_q4_request().mode == 1);
#endif
    return e;
}

/// The KQP switches' share of the drafter gates above: false whenever every KQP switch is off, so a check written
/// `<its 0.2.33 form> || kqp_draft_active()` is the 0.2.33 check by default.  CUDA builds: STRATA_KQP_CUDA (wide build,
/// STRATA_UBTREE); HIP and the rest: STRATA_KQP_R9700 / STRATA_KQP_STRIX on their card.
inline bool kqp_draft_active() {
#if defined(STRATA_R9700_DRAFT_CUDA_BUILT)
    return r9700_q4_draft_active();
#else
    return kqp_amd_active();
#endif
}

inline bool kqp_draft_exact() {
#if defined(STRATA_R9700_DRAFT_CUDA_BUILT)
    return r9700_q4_draft_exact();
#else
    return kqp_amd_exact();
#endif
}

inline bool r9700_q4_draft_part(const char* name, bool def_on = true) {
    if (!r9700_q4_draft_active()) return false;
    const char* v = std::getenv(name);
    if (!v || !*v) return def_on;
    return halo_env_truthy(v);
}


/// Online empirical Dinkelbach (renewal-reward) linear/chained window optimizer (100% lossless).
/// Maintains per-width EMA round latency ms[1..16] (adapting automatically to stock OR fast
/// verifier, 4K OR 128K context) and chooses T* = argmax_{T in [1..cap]} E[C(T)] / ms[T],
/// where E[C(T)] = 1 + sum_{k=0..T-2} prod_{j=0..k} p[j].
struct R9700LinearDinkelbach {
    static constexpr int kMaxN = 32;
    double ms[kMaxN + 1] = {};
    int    obs[kMaxN + 1] = {};
    double rank_hit[kMaxN + 1] = {};
    int rank_obs[kMaxN + 1] = {};

    R9700LinearDinkelbach() { reset(); }

    // Calibrated directly to Phase-2 Addition 2 cooperative R9700 mega-kernel verifier (#1175)
    // + ~1.48 ms Addition 1 QSA-Eagle3 draft:
    // Verifier Q4=1: T1=10.54, T2=11.20, T4=9.68 (WMMA on at T>=4), T6=10.97, T8=11.91,
    //                T12=13.75, T16=16.20, T20=18.47, T24=20.20, T28=22.25, T32=24.15 ms.
    static constexpr double kPriorFast[kMaxN + 1] = {
        11.00, 11.04, 11.08, 11.12, 11.16, 11.80, 12.45, 12.92, 13.39,
        14.12, 14.80, 15.42, 15.96, 16.41, 16.84, 17.25, 17.65,
        // Native MTILE=2 single-weight-read mega-kernels eliminate the old +6.0ms T=17 cliff:
        18.25, 18.82, 19.38, 19.95, 20.38, 20.81, 21.25, 21.68,
        22.19, 22.71, 23.22, 23.73, 24.21, 24.68, 25.16, 25.63
    };
    // Phase-2 Addition 2 EXACT=1: T1=11.84, T2=12.46, T4=13.65, T6=15.99, T8=17.77,
    //                             T12=20.44, T16=25.08, T20=32.57, T24=36.00, T32=42.99 ms (+1.48ms draft)
    static constexpr double kPriorExact[kMaxN + 1] = {
        13.15, 13.32, 13.94, 14.53, 15.13, 16.30, 17.47, 18.36, 19.25,
        19.92, 20.59, 21.25, 21.92, 23.08, 24.24, 25.40, 26.56,
        28.43, 30.30, 32.18, 34.05, 34.91, 35.77, 36.62, 37.48,
        38.35, 39.23, 40.10, 40.98, 41.85, 42.73, 43.60, 44.47
    };

    // CUDA sm_86/sm_89/sm_120 0-ULP INT8 TC + sh9 T=1..16 calibrated prior (auto-shifts via observe() per card):
    static constexpr double kPriorCudaExact[kMaxN + 1] = {
        6.10, 6.20, 6.32, 6.45, 6.60, 6.78, 6.96, 7.15, 7.35,
        7.58, 7.80, 8.02, 8.24, 8.46, 8.68, 8.90, 9.12,
        9.48, 9.84, 10.20, 10.56, 10.90, 11.24, 11.58, 11.92,
        12.26, 12.60, 12.94, 13.28, 13.62, 13.96, 14.30, 14.64
    };

    static inline double prior_of(int t) {
        const int idx = std::clamp(t, 0, kMaxN);
#if defined(STRATA_R9700_DRAFT_CUDA_BUILT)
        return kPriorCudaExact[idx];
#else
        return r9700_q4_draft_exact() ? kPriorExact[idx] : kPriorFast[idx];
#endif
    }

    void reset() {
        for (int t = 0; t <= kMaxN; ++t) {
            ms[t] = prior_of(t);
            obs[t] = 0;
            rank_hit[t] = 0.0;
            rank_obs[t] = 0;
        }
    }

    void observe_tree_path(const int32_t* path, int n_keep, int T_used) {
        if (path == nullptr || T_used < 2) return;
        const int lim = std::min(T_used, kMaxN);
        uint64_t hit_mask = 0ull;
        for (int k = 1; k < n_keep; ++k) {
            const int u = path[k];
            if (u >= 1 && u < lim) hit_mask |= (1ull << u);
        }
        for (int u = 1; u < lim; ++u) {
            const double y = ((hit_mask >> u) & 1ull) ? 1.0 : 0.0;
            const double a = (rank_obs[u] < 8) ? 0.25 : 0.06;
            rank_hit[u] = (rank_obs[u] == 0) ? y : ((1.0 - a) * rank_hit[u] + a * y);
            ++rank_obs[u];
        }
    }

    void observe(int T, double round_ms) {
        if (T < 1 || T > kMaxN || round_ms <= 0.1 || round_ms > 500.0) return;
        // Reject transient capture/OS spikes so a single outlier never poisons ms[T]
        if (obs[T] >= 1 && round_ms > 1.55 * ms[T]) return;
        if (obs[T] == 0 && T >= 2 && round_ms > ms[T - 1] + 12.0) return;
        const double alpha = (obs[T] < 4) ? 0.35 : 0.12;
        ms[T] = (obs[T] == 0) ? round_ms : ((1.0 - alpha) * ms[T] + alpha * round_ms);
        ++obs[T];
        // Anchor unobserved widths smoothly to kPrior shifted by observed EMA offset (avoids penalizing T=6..16)
        double off_sum = 0.0;
        int off_n = 0;
        for (int u = 1; u <= kMaxN; ++u) {
            if (obs[u] > 0) { off_sum += (ms[u] - prior_of(u)); ++off_n; }
        }
        const double shift = (off_n > 0) ? (off_sum / (double) off_n) : 0.0;
        for (int u = 1; u <= kMaxN; ++u) {
            if (obs[u] == 0) {
                ms[u] = std::max(1.0, prior_of(u) + shift);
            }
            if (u >= 2 && ms[u] < ms[u - 1] + 0.10) {
                ms[u] = ms[u - 1] + 0.10;
            }
        }
    }

    double est_ms(int T) const {
        if (T < 1) return ms[1];
        if (T > kMaxN) return ms[kMaxN] + 0.75 * (double) (T - kMaxN);
        return ms[T];
    }

    /// Optimal linear window width T* in [1..cap] maximizing expected tok/ms.
    int choose_T(const float* dprob, int cap) const {
        const int lim = std::min(cap, kMaxN);
        if (lim <= 1 || dprob == nullptr) return 1;
        double best_rate = 1.0 / std::max(est_ms(1), 0.5);
        int best_T = 1;
        double surv = 1.0;
        double ec = 1.0;
        for (int t = 2; t <= lim; ++t) {
            const double p = std::clamp((double) dprob[t - 2], 0.0, 1.0);
            surv *= p;
            ec += surv;
            const double rate = ec / std::max(est_ms(t), 0.5);
            if (rate > best_rate) {
                best_rate = rate;
                best_T = t;
            }
            if (surv < 0.02) break;
        }
        return best_T;
    }

    /// True iff cumulative survival across Block 1 (7 drafts) justifies launching Block 2 (draft_block_only).
    bool should_chain(const float* pp7, float min_surv = 0.10f) const {
        if (pp7 == nullptr) return false;
        double surv = 1.0;
        for (int i = 0; i < 7; ++i) surv *= std::clamp((double) pp7[i], 0.0, 1.0);
        return surv >= (double) min_surv;
    }

    /// Globally Bayes-optimal prefix size T* in [2..cap] for a reach-sorted TreePlan16 maximizing E[C(T)] / ms[T].
    /// Calibrates raw DFlash2 product probabilities (exponent beta < 1) + blends with online empirical per-rank hit EMA
    /// so high-value chained/branching nodes are never prematurely pruned by conservative drafter entropy.
    /// `draft_ms_saved` subtracts skipped draft latency (e.g. 1.25 ms on SAM fast-skip rounds) from ms[t].
    int choose_tree16_T(const strata::spec::TreePlan16& plan, int cap, double draft_ms_saved = 0.0) const {
        const int lim = std::min({cap, plan.T, kMaxN});
        if (lim <= 1) return std::max(1, lim);
        static const double beta = [] {
            const char* e = std::getenv("STRATA_R9700_Q4_REACH_BETA");
            return (e && e[0]) ? std::clamp(std::atof(e), 0.25, 1.0) : 1.0;
        }();
        static const int min_tree_t = [] {
            const char* e = std::getenv("STRATA_R9700_Q4_MIN_TREE_T");
            if (e && e[0]) return std::clamp(std::atoi(e), 0, 32);
            return r9700_q4_draft_exact() ? 0 : 4;
        }();
        if (min_tree_t >= lim) return lim;
        // For Tree32 widths (T > 16), restrict argmax to {20, 24, 28, 32} (or lim) so extra graph captures stay <= 4
        // AND never snap upward to a T whose actual cost/yield loses to T <= 16 across the +6ms WMMA cliff.
        static const bool ladder_hi = [] {
            const char* e = std::getenv("STRATA_R9700_Q4_TREE_LADDER");
            return !(e && e[0] == '0');
        }();
        double best_rate = 1.0 / std::max(est_ms(1) - draft_ms_saved, 0.5);
        int best_T = 1;
        double ec = 1.0;
        for (int t = 2; t <= lim; ++t) {
            const int u = t - 1;
            const double r_raw = std::clamp((double) plan.reach[u], 0.0, 1.0);
            if (r_raw <= 1e-5) break;
            double r_cal = (beta < 0.999) ? std::pow(r_raw, beta) : r_raw;
            // Optional empirical rank calibration blend (off by default: pure reach^beta verified optimal in P4A2)
            static const bool use_rank_ema = [] {
                const char* e = std::getenv("STRATA_R9700_Q4_RANK_EMA");
                return e && e[0] == '1';
            }();
            if (use_rank_ema && rank_obs[u] >= 8) {
                r_cal = 0.75 * r_cal + 0.25 * rank_hit[u];
            }
            ec += r_cal;
            if (ladder_hi && t > 16 && (t & 3) != 0 && t != lim) continue;
            const double rate = ec / std::max(est_ms(t) - draft_ms_saved, 0.5);
            if (rate >= best_rate || t <= min_tree_t) {
                best_rate = std::max(best_rate, rate);
                best_T = t;
            }
        }
        return best_T;
    }
};

/// Merge Block-1 TreePlan16 (depths 0..7) and Block-2 TreePlan16 (rooted at Block-1 depth-7 leaf `leaf_u`)
/// into ONE Bayes-optimal 16-node Hybrid 2-Block TreePlan16 in strictly non-increasing reach order.
inline void r9700_merge_two_block_tree16(const strata::spec::TreePlan16& b1,
                                         const strata::spec::TreePlan16& b2,
                                         int leaf_u,
                                         strata::spec::TreePlan16& out) {
    if (leaf_u <= 0 || leaf_u >= b1.T || b1.reach[leaf_u] <= 0.0f || b2.T < 2) {
        out = b1;
        return;
    }
    struct Cand {
        int32_t tok;
        int src_par;   // index into combined pool (0..n_pool-1)
        int depth;
        float reach;
    };
    constexpr int kMaxT = strata::spec::TreePlan16::kMaxT;
    Cand pool[64];
    int n_pool = 0;
    for (int u = 0; u < b1.T && n_pool < kMaxT; ++u) {
        pool[n_pool++] = {b1.tok[u], b1.parent[u], b1.depth[u], b1.reach[u]};
    }
    const float r_leaf = b1.reach[leaf_u];
    const int d_leaf = b1.depth[leaf_u];
    int b2_map[kMaxT];
    for (int i = 0; i < kMaxT; ++i) b2_map[i] = -1;
    b2_map[0] = leaf_u;
    for (int v = 1; v < b2.T && n_pool < 64; ++v) {
        if (b2.reach[v] <= 1e-5f) continue;
        const int bp = b2.parent[v];
        if (bp < 0 || bp >= kMaxT || b2_map[bp] < 0) continue;
        b2_map[v] = n_pool;
        pool[n_pool++] = {b2.tok[v], b2_map[bp], d_leaf + b2.depth[v], r_leaf * b2.reach[v]};
    }
    // Best-first selection of top kMaxT reachable nodes (root first, always expanding highest-reach frontier)
    int map_out[64];
    for (int i = 0; i < 64; ++i) map_out[i] = -1;
    out = {};
    out.tok[0] = pool[0].tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.anc_mask[0] = 0u;
    out.reach[0] = 1.0f;
    map_out[0] = 0;
    int cnt = 1;
    while (cnt < strata::spec::TreePlan16::kMaxT) {
        int best = -1;
        float best_r = 0.0f;
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] >= 0) continue;
            if (pool[i].src_par < 0 || map_out[pool[i].src_par] < 0) continue;
            if (pool[i].reach > best_r) { best_r = pool[i].reach; best = i; }
        }
        if (best < 0 || best_r <= 1e-5f) break;
        const int pout = map_out[pool[best].src_par];
        // Deduplicate identical sibling token under same parent
        bool dup = false;
        for (int u = 1; u < cnt; ++u) {
            if (out.parent[u] == pout && out.tok[u] == pool[best].tok) { dup = true; break; }
        }
        if (dup) { map_out[best] = -2; continue; }
        out.tok[cnt] = pool[best].tok;
        out.parent[cnt] = pout;
        out.depth[cnt] = out.depth[pout] + 1;
        out.anc_mask[cnt] = out.anc_mask[pout] | (1u << pout);
        out.reach[cnt] = best_r;
        map_out[best] = cnt;
        ++cnt;
    }
    out.T = cnt;
}

/// Graft a v2 SuffixDrafter match `sbuf[0..k-1]` directly into a TreePlan16 using a best-first
/// reach-sorted top-16 merger so both DFlash2 and context-suffix continuations (up to 14 tokens)
/// are verified in the same pass in strictly non-increasing reach order (zero extra draft latency!).
inline void r9700_graft_suffix_tree16(strata::spec::TreePlan16& plan,
                                      const int32_t* sbuf, int k, int match_len,
                                      bool dominant = false) {
    if (sbuf == nullptr || k < 2 || plan.T < 1) return;
    constexpr int kMaxT = strata::spec::TreePlan16::kMaxT;
    const int max_graft = std::min(k, dominant ? (kMaxT - 1) : ((match_len >= 6) ? (kMaxT - 2) : ((match_len >= 4) ? 10 : 5)));
    struct Cand {
        int32_t tok;
        int src_par;
        float reach;
    };
    Cand pool[64];
    int n_pool = 0;
    for (int u = 0; u < plan.T && n_pool < kMaxT; ++u) {
        pool[n_pool++] = {plan.tok[u], plan.parent[u], plan.reach[u]};
    }
    // Walk any already-present prefix of sbuf along the existing tree, boosting reach on agreed nodes
    int cur = 0;
    int si = 0;
    const float agree_floor = dominant ? 0.96f : ((match_len >= 6) ? 0.88f : ((match_len >= 4) ? 0.68f : 0.48f));
    const float step_decay  = dominant ? 0.94f : ((match_len >= 6) ? 0.91f : ((match_len >= 4) ? 0.82f : 0.68f));
    float cur_boost = agree_floor;
    while (si < max_graft) {
        int found = -1;
        for (int u = cur + 1; u < n_pool; ++u) {
            if (pool[u].src_par == cur && pool[u].tok == sbuf[si]) { found = u; break; }
        }
        if (found < 0) break;
        pool[found].reach = std::max(pool[found].reach, cur_boost);
        cur = found;
        cur_boost *= step_decay;
        ++si;
    }
    // Append remaining suffix tokens into candidate pool under `cur`
    float r_s = dominant
        ? std::max(0.15f, cur_boost)
        : (pool[cur].reach * ((si == 0) ? ((match_len >= 6) ? 0.62f : ((match_len >= 4) ? 0.42f : 0.28f)) : step_decay));
    while (si < max_graft && n_pool < 64 && r_s >= 0.08f) {
        const int idx = n_pool++;
        pool[idx] = {sbuf[si], cur, r_s};
        cur = idx;
        r_s *= step_decay;
        ++si;
    }
    // Best-first selection of top kMaxT reachable nodes (root first, strictly non-increasing reach order!)
    int map_out[64];
    for (int i = 0; i < 64; ++i) map_out[i] = -1;
    strata::spec::TreePlan16 out{};
    out.tok[0] = pool[0].tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.anc_mask[0] = 0u;
    out.reach[0] = 1.0f;
    map_out[0] = 0;
    int cnt = 1;
    while (cnt < strata::spec::TreePlan16::kMaxT) {
        int best = -1;
        float best_r = 0.0f;
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] >= 0 || map_out[i] == -2) continue;
            if (pool[i].src_par < 0 || map_out[pool[i].src_par] < 0) continue;
            if (pool[i].reach > best_r) { best_r = pool[i].reach; best = i; }
        }
        if (best < 0 || best_r <= 1e-5f) break;
        const int pout = map_out[pool[best].src_par];
        bool dup = false;
        for (int u = 1; u < cnt; ++u) {
            if (out.parent[u] == pout && out.tok[u] == pool[best].tok) { dup = true; break; }
        }
        if (dup) { map_out[best] = -2; continue; }
        out.tok[cnt] = pool[best].tok;
        out.parent[cnt] = pout;
        out.depth[cnt] = out.depth[pout] + 1;
        out.anc_mask[cnt] = out.anc_mask[pout] | (1u << pout);
        out.reach[cnt] = best_r;
        map_out[best] = cnt;
        ++cnt;
    }
    out.T = cnt;
    plan = out;
}


/// Graft a linear continuation `toks[0..k-1]` with per-step conditional probs `probs[0..k-1]` (or uniform `p_step` if null)
/// onto ANY node `attach_u` in `plan` using best-first reach-sorted top-kMaxT selection.
inline bool r9700_graft_chain_at_node(strata::spec::TreePlan16& plan,
                                      int attach_u,
                                      const int32_t* toks,
                                      const float* probs,
                                      int k,
                                      float p_step_default) {
    if (plan.T < 1 || attach_u < 0 || attach_u >= plan.T || toks == nullptr || k < 1) return false;
    const float r_attach = plan.reach[attach_u];
    if (r_attach <= 1e-5f) return false;
    struct Cand {
        int32_t tok;
        int src_par;
        int depth;
        float reach;
    };
    constexpr int kPoolMax = 64;
    Cand pool[kPoolMax];
    int n_pool = 0;
    for (int u = 0; u < plan.T && n_pool < strata::spec::TreePlan16::kMaxT; ++u) {
        pool[n_pool++] = {plan.tok[u], plan.parent[u], plan.depth[u], plan.reach[u]};
    }
    int cur = attach_u;
    float r = r_attach;
    int added_any = 0;
    const int lim = std::min(k, strata::spec::TreePlan16::kMaxT - 1);
    for (int i = 0; i < lim && n_pool < kPoolMax; ++i) {
        const float ps = (probs != nullptr) ? std::clamp(probs[i], 0.01f, 0.99f) : p_step_default;
        r *= ps;
        if (r <= 1e-5f) break;
        const int32_t tk = toks[i];
        int match = -1;
        for (int j = 1; j < n_pool; ++j) {
            if (pool[j].src_par == cur && pool[j].tok == tk) { match = j; break; }
        }
        if (match >= 0) {
            if (r > pool[match].reach) pool[match].reach = r;
            cur = match;
        } else {
            const int d = pool[cur].depth + 1;
            const int idx = n_pool++;
            pool[idx] = {tk, cur, d, r};
            cur = idx;
            ++added_any;
        }
    }
    if (added_any == 0) return false;
    int map_out[kPoolMax];
    for (int i = 0; i < n_pool; ++i) map_out[i] = -1;
    strata::spec::TreePlan16 out{};
    out.tok[0] = pool[0].tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.anc_mask[0] = 0u;
    out.reach[0] = 1.0f;
    map_out[0] = 0;
    int cnt = 1;
    while (cnt < strata::spec::TreePlan16::kMaxT) {
        int best = -1;
        float best_r = 0.0f;
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] >= 0) continue;
            if (pool[i].src_par < 0 || map_out[pool[i].src_par] < 0) continue;
            if (pool[i].reach > best_r) { best_r = pool[i].reach; best = i; }
        }
        if (best < 0 || best_r <= 1e-5f) break;
        const int pout = map_out[pool[best].src_par];
        out.tok[cnt] = pool[best].tok;
        out.parent[cnt] = pout;
        out.depth[cnt] = out.depth[pout] + 1;
        out.anc_mask[cnt] = out.anc_mask[pout] | (1u << pout);
        out.reach[cnt] = best_r;
        map_out[best] = cnt;
        ++cnt;
    }
    out.T = cnt;
    plan = out;
    return true;
}

inline bool r9700_graft_suffix_at_node(strata::spec::TreePlan16& plan,
                                       int attach_u,
                                       const int32_t* sbuf, int k, int match_len) {
    if (k < 2 || match_len < 3) return false;
    const int k_cap = (match_len >= 6) ? (strata::spec::TreePlan16::kMaxT - 1)
                    : (match_len == 5) ? 14
                    : (match_len == 4) ? 10 : 6;
    const float p_step = (match_len >= 6) ? 0.90f
                       : (match_len == 5) ? 0.82f
                       : (match_len == 4) ? 0.76f : 0.68f;
    return r9700_graft_chain_at_node(plan, attach_u, sbuf, nullptr, std::min(k, k_cap), p_step);
}

/// True iff a root 128K SAM match is high-certainty enough to trigger Zero-Draft Fast-Skip
/// (skipping the ~1.30 ms DFlash2 GPU launch via solo_df2_defer and verifying an instant 12-28 tok Tree32).
inline bool r9700_sam_should_fast_skip(const strata::spec::SamProposal& prop) {
    if (prop.n_branches < 1) return false;
    static const int min_l = [] {
        const char* e = std::getenv("STRATA_R9700_Q4_SAM_SKIP_MIN_L");
        return (e && e[0]) ? std::clamp(std::atoi(e), 3, 32) : 7;
    }();
    static const float min_p = [] {
        const char* e = std::getenv("STRATA_R9700_Q4_SAM_SKIP_MIN_P");
        return (e && e[0]) ? std::clamp((float) std::atof(e), 0.50f, 0.99f) : 0.85f;
    }();
    static const int min_k = [] {
        const char* e = std::getenv("STRATA_R9700_Q4_SAM_SKIP_MIN_K");
        return (e && e[0]) ? std::clamp(std::atoi(e), 4, 28) : 10;
    }();
    const auto& b0 = prop.branches[0];
    if (b0.cont_len < min_k || b0.step_prob[0] < min_p) return false;
    if (prop.match_len >= min_l) return true;
    // Allow L == min_l - 1 (e.g. L=6) ONLY when strongly confirmed by repeated occurrence or very recent recency.
    const uint32_t dist = (prop.hist_len > b0.last_pos + 1u) ? (prop.hist_len - 1u - b0.last_pos) : 0u;
    return prop.match_len >= std::max(5, min_l - 1) && (b0.count >= 2 || dist <= 2048u) && b0.step_prob[0] >= 0.87f;
}

/// Graft a multi-branch 128K SAM proposal (up to 3 distinct branches, up to 28 tokens deep) onto
/// node `attach_u` (0 for root, or any neural DFlash2 spine/fork node) in `plan` using Dirichlet-smoothed
/// step-by-step survival probabilities and Bayesian agreement boosting.
inline bool r9700_graft_sam_at_node(strata::spec::TreePlan16& plan,
                                    int attach_u,
                                    const strata::spec::SamProposal& prop,
                                    bool dominant = false) {
    if (plan.T < 1 || attach_u < 0 || attach_u >= plan.T || prop.n_branches < 1 || prop.match_len < 3) return false;
    const float r_attach = plan.reach[attach_u];
    if (r_attach <= 1e-4f) return false;

    constexpr int kMaxT = strata::spec::TreePlan16::kMaxT;
    constexpr int kPoolMax = 128;
    struct Cand {
        int32_t tok;
        int src_par;
        int depth;
        float reach;
    };
    Cand pool[kPoolMax];
    int n_pool = 0;
    for (int u = 0; u < plan.T && n_pool < kMaxT; ++u) {
        pool[n_pool++] = {plan.tok[u], plan.parent[u], plan.depth[u], plan.reach[u]};
    }

    const int max_depth_cap = (dominant || prop.match_len >= 8)
        ? (kMaxT - 1)
        : ((prop.match_len >= 6) ? 14 : ((prop.match_len == 5) ? 10 : ((prop.match_len == 4) ? 5 : 3)));
    const float min_reach = dominant ? 0.05f : 0.11f;

    int added_or_boosted = 0;
    const int nb = std::min(prop.n_branches, strata::spec::SamProposal::kMaxBranches);
    for (int b = 0; b < nb; ++b) {
        const strata::spec::SamBranch& br = prop.branches[b];
        if (br.cont_len < 1) continue;
        int cur = attach_u;
        float r = r_attach;
        const int lim = std::min({br.cont_len, max_depth_cap, strata::spec::SamBranch::kMaxCont});
        for (int i = 0; i < lim && n_pool < kPoolMax; ++i) {
            const float ps = std::clamp(br.step_prob[i], 0.01f, 0.992f);
            r *= ps;
            if (r < min_reach) break;
            const int32_t tk = br.cont_toks[i];
            int match = -1;
            for (int j = 1; j < n_pool; ++j) {
                if (pool[j].src_par == cur && pool[j].tok == tk) { match = j; break; }
            }
            if (match >= 0) {
                const float ra = pool[match].reach;
                const float boosted = std::min(0.992f, std::max(ra, r) + 0.15f * std::min(ra, r));
                if (boosted > ra + 1e-4f) {
                    pool[match].reach = boosted;
                    ++added_or_boosted;
                }
                // Blend SAM's continuation survival toward agreed node without letting weak L=3 inherit 0.95!
                r = std::min(pool[match].reach, 0.55f * r + 0.45f * pool[match].reach);
                cur = match;
            } else {
                const int d = pool[cur].depth + 1;
                if (d >= kMaxT) break;
                const int idx = n_pool++;
                pool[idx] = {tk, cur, d, r};
                cur = idx;
                ++added_or_boosted;
            }
        }
    }
    if (added_or_boosted == 0) return false;

    int map_out[kPoolMax];
    for (int i = 0; i < n_pool; ++i) map_out[i] = -1;
    strata::spec::TreePlan16 out{};
    out.tok[0] = pool[0].tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.anc_mask[0] = 0u;
    out.reach[0] = 1.0f;
    map_out[0] = 0;
    int cnt = 1;
    while (cnt < kMaxT) {
        int best = -1;
        float best_r = 0.0f;
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] >= 0) continue;
            if (pool[i].src_par < 0 || map_out[pool[i].src_par] < 0) continue;
            if (pool[i].reach > best_r) { best_r = pool[i].reach; best = i; }
        }
        if (best < 0 || best_r <= 1e-5f) break;
        const int pout = map_out[pool[best].src_par];
        out.tok[cnt] = pool[best].tok;
        out.parent[cnt] = pout;
        out.depth[cnt] = out.depth[pout] + 1;
        out.anc_mask[cnt] = out.anc_mask[pout] | (1u << pout);
        out.reach[cnt] = best_r;
        map_out[best] = cnt;
        ++cnt;
    }
    out.T = cnt;
    plan = out;
    return true;
}

/// Build an instant Zero-Draft Fast-Skip TreePlan16 (T <= 32) directly from a high-certainty
/// multi-branch 128K SAM match (cost < 5 us, zero DFlash2 GPU launch).
inline void r9700_build_sam_only_tree32(int32_t anchor_tok,
                                        const strata::spec::SamProposal& prop,
                                        strata::spec::TreePlan16& out) {
    out = {};
    out.T = 1;
    out.tok[0] = anchor_tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.anc_mask[0] = 0u;
    out.reach[0] = 1.0f;
    (void) r9700_graft_sam_at_node(out, 0, prop, /*dominant=*/true);
}


/// Ultra-fast L2-resident 2-gram secondary tree brancher (O(1) incremental sync, ~0.001 ms probe).
/// Never replaces DFlash2's primary spine; only proposes consensus/recent 2-gram continuations as
/// secondary tree branches with conservative calibrated reach so Tree16/Tree32 catches 2-token code/prose/term echoes.
struct R9700BigramSuffix {
    static constexpr size_t kMask = (1u << 14) - 1u;  // 16384 buckets x 4 ways (~384 KiB L2-resident)
    struct Bucket {
        uint64_t key = 0;
        uint32_t pos[4] = {};
        uint8_t n = 0;
    };
    std::vector<Bucket> tab;
    size_t indexed = 0;
    int32_t first_tok = -1;

    static inline uint64_t hash2(int32_t a, int32_t b) {
        uint64_t x = ((uint64_t) (uint32_t) a << 32) | (uint64_t) (uint32_t) b;
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
        return x | 1ULL;
    }

    void reset() {
        if (tab.size() != kMask + 1) tab.assign(kMask + 1, Bucket{});
        else for (auto& b : tab) { b.key = 0; b.n = 0; }
        indexed = 0;
        first_tok = -1;
    }

    void insert_at(int32_t a, int32_t b, uint32_t end_pos) {
        const uint64_t k = hash2(a, b);
        size_t idx = (size_t) (k & kMask);
        for (size_t probe = 0; probe < 8; ++probe) {
            Bucket& bk = tab[(idx + probe) & kMask];
            if (bk.key == 0 || bk.key == k) {
                bk.key = k;
                if (bk.n < 4) {
                    for (int j = bk.n; j > 0; --j) bk.pos[j] = bk.pos[j - 1];
                    bk.pos[0] = end_pos;
                    ++bk.n;
                } else {
                    bk.pos[3] = bk.pos[2]; bk.pos[2] = bk.pos[1]; bk.pos[1] = bk.pos[0];
                    bk.pos[0] = end_pos;
                }
                return;
            }
        }
        Bucket& bk = tab[idx];
        bk.key = k; bk.n = 1; bk.pos[0] = end_pos;
    }

    void sync(const std::vector<int32_t>& hist) {
        if (hist.size() < 2) { reset(); return; }
        if (tab.size() != kMask + 1 || hist.size() < indexed || first_tok != hist[0]) {
            reset();
            first_tok = hist[0];
        }
        const size_t lim = hist.size() - 1;
        for (size_t i = std::max<size_t>(indexed, 1); i < lim; ++i) {
            insert_at(hist[i - 1], hist[i], (uint32_t) i);
        }
        indexed = lim;
    }

    int propose(const std::vector<int32_t>& hist, int32_t a, int32_t b, int max_k,
                int32_t* out, float& p_first, float& p_step) const {
        if (tab.size() != kMask + 1 || hist.size() < 4 || max_k < 1) return 0;
        const uint64_t k = hash2(a, b);
        size_t idx = (size_t) (k & kMask);
        const Bucket* found = nullptr;
        for (size_t probe = 0; probe < 8; ++probe) {
            const Bucket& bk = tab[(idx + probe) & kMask];
            if (bk.key == 0) return 0;
            if (bk.key == k) { found = &bk; break; }
        }
        if (found == nullptr || found->n == 0) return 0;
        const uint32_t p0 = found->pos[0];
        if ((size_t) p0 + 1 >= hist.size() || (hist[p0 - 1] != a || hist[p0] != b)) return 0;
        const int32_t cand0 = hist[p0 + 1];
        int agree = 1;
        for (int w = 1; w < found->n; ++w) {
            const uint32_t pw = found->pos[w];
            if ((size_t) pw + 1 < hist.size() && hist[pw - 1] == a && hist[pw] == b && hist[pw + 1] == cand0) ++agree;
        }
        const bool recent = (hist.size() - 1 - (size_t) p0) <= 1024;
        if (agree >= 2) {
            p_first = (agree >= 3) ? 0.58f : 0.45f;
            p_step = 0.72f;
        } else if (recent) {
            p_first = 0.24f;
            p_step = 0.62f;
        } else {
            return 0;
        }
        const int lim = std::min<int>({max_k, agree >= 2 ? 6 : 4, (int) (hist.size() - 1 - (size_t) p0)});
        for (int i = 0; i < lim; ++i) out[i] = hist[(size_t) p0 + 1 + i];
        return lim;
    }
};


/// Fuse 128K-aware autoregressive blk.40 MTP Top-4 comb (`n_steps x 4`) + parallel DFlash2 TreePlan16/32
/// into ONE Bayes-optimal reach-sorted TreePlan16 (kMaxT=32).
/// Agreement between MTP and DFlash2 on the same (parent, token) receives a Bayesian agreement boost;
/// at long contexts (p > 4096, past DFlash2's 2048 ring), MTP receives higher prior weight.
inline void r9700_merge_mtp_top4_tree32(strata::spec::TreePlan16& plan,
                                        int n_steps,
                                        const int32_t* top4_tok,
                                        const float* top4_prob,
                                        bool long_ctx) {
    if (plan.T < 1 || n_steps < 1 || top4_tok == nullptr || top4_prob == nullptr) return;
    constexpr int kMaxT = strata::spec::TreePlan16::kMaxT;
    constexpr int kPoolMax = 96;
    struct Cand {
        int32_t tok;
        int src_par;
        int depth;
        float reach;
    };
    Cand pool[kPoolMax];
    int n_pool = 0;
    (void) long_ctx;
    const float w_df2 = 0.96f;
    const float w_mtp = 1.00f;
    pool[n_pool++] = {plan.tok[0], -1, 0, 1.0f};
    for (int u = 1; u < plan.T && n_pool < kMaxT; ++u) {
        pool[n_pool++] = {plan.tok[u], plan.parent[u], plan.depth[u], std::clamp(plan.reach[u] * w_df2, 0.0f, 0.99f)};
    }
    int cur_par = 0;
    float cur_r = 1.0f;
    for (int j = 0; j < n_steps && cur_par >= 0; ++j) {
        int next_par = -1;
        float next_r = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int32_t tk = top4_tok[j * 4 + k];
            const float pk = std::clamp(top4_prob[j * 4 + k], 0.0f, 1.0f);
            const float rk = std::clamp(cur_r * pk * (j == 0 ? w_mtp : 1.0f), 0.0f, 0.995f);
            if (rk <= 1e-4f) continue;
            int match = -1;
            for (int i = 1; i < n_pool; ++i) {
                if (pool[i].src_par == cur_par && pool[i].tok == tk) { match = i; break; }
            }
            if (match >= 0) {
                const float ra = pool[match].reach;
                pool[match].reach = std::min(0.995f, std::max(ra, rk) + 0.18f * std::min(ra, rk));
                if (k == 0) { next_par = match; next_r = pool[match].reach; }
            } else if (n_pool < kPoolMax) {
                const int idx = n_pool++;
                pool[idx] = {tk, cur_par, pool[cur_par].depth + 1, rk};
                if (k == 0) { next_par = idx; next_r = rk; }
            }
        }
        cur_par = next_par;
        cur_r = next_r;
    }
    int map_out[kPoolMax];
    for (int i = 0; i < n_pool; ++i) map_out[i] = -1;
    strata::spec::TreePlan16 out{};
    out.tok[0] = pool[0].tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.anc_mask[0] = 0u;
    out.reach[0] = 1.0f;
    map_out[0] = 0;
    int cnt = 1;
    while (cnt < kMaxT) {
        int best = -1;
        float best_r = 0.0f;
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] >= 0) continue;
            if (pool[i].src_par < 0 || map_out[pool[i].src_par] < 0) continue;
            if (pool[i].reach > best_r) { best_r = pool[i].reach; best = i; }
        }
        if (best < 0 || best_r <= 1e-4f) break;
        const int pout = map_out[pool[best].src_par];
        out.tok[cnt] = pool[best].tok;
        out.parent[cnt] = pout;
        out.depth[cnt] = out.depth[pout] + 1;
        out.anc_mask[cnt] = out.anc_mask[pout] | (1u << pout);
        out.reach[cnt] = best_r;
        map_out[best] = cnt;
        ++cnt;
    }
    out.T = cnt;
    plan = out;
}

/// Find the highest-reach leaf (or deep node without children) in [min_depth, max_depth] with reach >= min_reach,
/// returning its node index and filling `out_tail` with up to 4 ancestor tokens ending at that node (oldest first).
inline int r9700_find_best_leaf(const strata::spec::TreePlan16& plan, int min_depth, int max_depth,
                                float min_reach, int32_t* out_tail, int& out_tail_len) {
    out_tail_len = 0;
    if (plan.T < 2) return -1;
    bool has_child[strata::spec::TreePlan16::kMaxT] = {};
    for (int u = 1; u < plan.T; ++u) {
        const int par = plan.parent[u];
        if (par >= 0 && par < plan.T) has_child[par] = true;
    }
    int best_u = -1;
    float best_score = 0.0f;
    for (int u = 1; u < plan.T; ++u) {
        if (has_child[u]) continue;
        if (plan.depth[u] < min_depth || plan.depth[u] > max_depth) continue;
        if (plan.reach[u] < min_reach) continue;
        const float sc = plan.reach[u] * (1.0f + 0.04f * (float) plan.depth[u]);
        if (sc > best_score) { best_score = sc; best_u = u; }
    }
    if (best_u < 0) return -1;
    int32_t rev[3];
    int n = 0;
    for (int cur = best_u; cur > 0 && n < 3; cur = plan.parent[cur]) rev[n++] = plan.tok[cur];
    for (int i = 0; i < n; ++i) out_tail[i] = rev[n - 1 - i];
    out_tail_len = n;
    return best_u;
}

/// Merge two conditional DFlash2 sub-trees (`subA` rooted at `tokA`, `subB` rooted at `tokB`) + optional
/// extra depth-1 root candidates into ONE reach-sorted Bayes-optimal TreePlan16 (T <= 32).
inline void r9700_merge_2branch_tree32(int32_t root_tok,
                                       int32_t tokA, float pA, const strata::spec::TreePlan16& subA,
                                       int32_t tokB, float pB, const strata::spec::TreePlan16& subB,
                                       const int32_t* extra_d1_tok, const float* extra_d1_p, int n_extra_d1,
                                       strata::spec::TreePlan16& out) {
    constexpr int kMaxT = strata::spec::TreePlan16::kMaxT;
    constexpr int kPoolMax = 96;
    struct Cand { int32_t tok; int src_par; int depth; float reach; };
    Cand pool[kPoolMax];
    int n_pool = 0;
    pool[n_pool++] = {root_tok, -1, 0, 1.0f};
    auto add_branch = [&](int32_t tok1, float p1, const strata::spec::TreePlan16& sub) {
        if (p1 <= 1e-4f || n_pool >= kPoolMax) return;
        int par1 = -1;
        for (int i = 1; i < n_pool; ++i) {
            if (pool[i].src_par == 0 && pool[i].tok == tok1) { par1 = i; if (p1 > pool[i].reach) pool[i].reach = p1; break; }
        }
        if (par1 < 0) {
            par1 = n_pool++;
            pool[par1] = {tok1, 0, 1, std::clamp(p1, 0.0f, 0.995f)};
        }
        int map_sub[kMaxT];
        for (int i = 0; i < kMaxT; ++i) map_sub[i] = -1;
        map_sub[0] = par1;
        for (int v = 1; v < sub.T && n_pool < kPoolMax; ++v) {
            if (sub.reach[v] <= 1e-5f) continue;
            const int sp = sub.parent[v];
            if (sp < 0 || sp >= kMaxT || map_sub[sp] < 0) continue;
            const int pid = map_sub[sp];
            const float rr = std::clamp(p1 * sub.reach[v], 0.0f, 0.995f);
            if (rr <= 1e-5f) continue;
            int dup = -1;
            for (int i = 1; i < n_pool; ++i) {
                if (pool[i].src_par == pid && pool[i].tok == sub.tok[v]) { dup = i; break; }
            }
            if (dup >= 0) {
                if (rr > pool[dup].reach) pool[dup].reach = rr;
                map_sub[v] = dup;
            } else {
                map_sub[v] = n_pool;
                pool[n_pool++] = {sub.tok[v], pid, pool[pid].depth + 1, rr};
            }
        }
    };
    add_branch(tokA, pA, subA);
    if (tokB != tokA) add_branch(tokB, pB, subB);
    if (extra_d1_tok && extra_d1_p) {
        for (int k = 0; k < n_extra_d1 && n_pool < kPoolMax; ++k) {
            const float pk = std::clamp(extra_d1_p[k], 0.0f, 0.995f);
            if (pk <= 1e-4f) continue;
            bool dup = false;
            for (int i = 1; i < n_pool; ++i) {
                if (pool[i].src_par == 0 && pool[i].tok == extra_d1_tok[k]) { dup = true; break; }
            }
            if (!dup) pool[n_pool++] = {extra_d1_tok[k], 0, 1, pk};
        }
    }
    int map_out[kPoolMax];
    for (int i = 0; i < n_pool; ++i) map_out[i] = -1;
    out = {};
    out.tok[0] = root_tok; out.parent[0] = -1; out.depth[0] = 0; out.anc_mask[0] = 0u; out.reach[0] = 1.0f;
    map_out[0] = 0;
    int cnt = 1;
    while (cnt < kMaxT) {
        int best = -1; float best_r = 0.0f;
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] >= 0) continue;
            if (pool[i].src_par < 0 || map_out[pool[i].src_par] < 0) continue;
            if (pool[i].reach > best_r) { best_r = pool[i].reach; best = i; }
        }
        if (best < 0 || best_r <= 1e-5f) break;
        const int pout = map_out[pool[best].src_par];
        out.tok[cnt] = pool[best].tok;
        out.parent[cnt] = pout;
        out.depth[cnt] = out.depth[pout] + 1;
        out.anc_mask[cnt] = out.anc_mask[pout] | (1u << pout);
        out.reach[cnt] = best_r;
        map_out[best] = cnt;
        ++cnt;
    }
    out.T = cnt;
}


/// Merge a depth-2 conditional 2-branch split: root -> tokA -> { (tokA2a, subA), (tokA2b, subB) }
/// plus optional depth-1 alternatives (`extra_d1_tok`) and depth-2 alternatives (`extra_d2_tok`)
/// into ONE reach-sorted Bayes-optimal TreePlan16 (T <= 32).
inline void r9700_merge_2branch_d2_tree32(int32_t root_tok,
                                          int32_t tokA, float pA,
                                          int32_t tokA2a, float p2a, const strata::spec::TreePlan16& subA,
                                          int32_t tokA2b, float p2b, const strata::spec::TreePlan16& subB,
                                          const int32_t* extra_d1_tok, const float* extra_d1_p, int n_extra_d1,
                                          const int32_t* extra_d2_tok, const float* extra_d2_p, int n_extra_d2,
                                          strata::spec::TreePlan16& out) {
    constexpr int kMaxT = strata::spec::TreePlan16::kMaxT;
    constexpr int kPoolMax = 96;
    struct Cand { int32_t tok; int src_par; int depth; float reach; };
    Cand pool[kPoolMax];
    int n_pool = 0;
    pool[n_pool++] = {root_tok, -1, 0, 1.0f};
    const float rA = std::clamp(pA, 0.0f, 0.995f);
    const int idA = n_pool++;
    pool[idA] = {tokA, 0, 1, rA};
    auto add_d2 = [&](int32_t tok2, float p2, const strata::spec::TreePlan16& sub) {
        const float r2 = std::clamp(rA * p2, 0.0f, 0.995f);
        if (r2 <= 1e-4f || n_pool >= kPoolMax) return;
        int par2 = -1;
        for (int i = 1; i < n_pool; ++i) {
            if (pool[i].src_par == idA && pool[i].tok == tok2) { par2 = i; if (r2 > pool[i].reach) pool[i].reach = r2; break; }
        }
        if (par2 < 0) { par2 = n_pool++; pool[par2] = {tok2, idA, 2, r2}; }
        int map_sub[kMaxT];
        for (int i = 0; i < kMaxT; ++i) map_sub[i] = -1;
        map_sub[0] = par2;
        for (int v = 1; v < sub.T && n_pool < kPoolMax; ++v) {
            if (sub.reach[v] <= 1e-5f) continue;
            const int sp = sub.parent[v];
            if (sp < 0 || sp >= kMaxT || map_sub[sp] < 0) continue;
            const int pid = map_sub[sp];
            const float rr = std::clamp(r2 * sub.reach[v], 0.0f, 0.995f);
            if (rr <= 1e-5f) continue;
            int dup = -1;
            for (int i = 1; i < n_pool; ++i) {
                if (pool[i].src_par == pid && pool[i].tok == sub.tok[v]) { dup = i; break; }
            }
            if (dup >= 0) { if (rr > pool[dup].reach) pool[dup].reach = rr; map_sub[v] = dup; }
            else { map_sub[v] = n_pool; pool[n_pool++] = {sub.tok[v], pid, pool[pid].depth + 1, rr}; }
        }
    };
    add_d2(tokA2a, p2a, subA);
    if (tokA2b != tokA2a) add_d2(tokA2b, p2b, subB);
    if (extra_d1_tok && extra_d1_p) {
        for (int k = 0; k < n_extra_d1 && n_pool < kPoolMax; ++k) {
            const float pk = std::clamp(extra_d1_p[k], 0.0f, 0.995f);
            if (pk <= 1e-4f || extra_d1_tok[k] == tokA) continue;
            bool dup = false;
            for (int i = 1; i < n_pool; ++i) if (pool[i].src_par == 0 && pool[i].tok == extra_d1_tok[k]) { dup = true; break; }
            if (!dup) pool[n_pool++] = {extra_d1_tok[k], 0, 1, pk};
        }
    }
    if (extra_d2_tok && extra_d2_p) {
        for (int k = 0; k < n_extra_d2 && n_pool < kPoolMax; ++k) {
            const float pk = std::clamp(rA * extra_d2_p[k], 0.0f, 0.995f);
            if (pk <= 1e-4f) continue;
            bool dup = false;
            for (int i = 1; i < n_pool; ++i) if (pool[i].src_par == idA && pool[i].tok == extra_d2_tok[k]) { dup = true; break; }
            if (!dup) pool[n_pool++] = {extra_d2_tok[k], idA, 2, pk};
        }
    }
    int map_out[kPoolMax];
    for (int i = 0; i < n_pool; ++i) map_out[i] = -1;
    out = {};
    out.tok[0] = root_tok; out.parent[0] = -1; out.depth[0] = 0; out.anc_mask[0] = 0u; out.reach[0] = 1.0f;
    map_out[0] = 0;
    int cnt = 1;
    while (cnt < kMaxT) {
        int best = -1; float best_r = 0.0f;
        for (int i = 1; i < n_pool; ++i) {
            if (map_out[i] >= 0) continue;
            if (pool[i].src_par < 0 || map_out[pool[i].src_par] < 0) continue;
            if (pool[i].reach > best_r) { best_r = pool[i].reach; best = i; }
        }
        if (best < 0 || best_r <= 1e-5f) break;
        const int pout = map_out[pool[best].src_par];
        out.tok[cnt] = pool[best].tok;
        out.parent[cnt] = pout;
        out.depth[cnt] = out.depth[pout] + 1;
        out.anc_mask[cnt] = out.anc_mask[pout] | (1u << pout);
        out.reach[cnt] = best_r;
        map_out[best] = cnt;
        ++cnt;
    }
    out.T = cnt;
}

}  // namespace strata::core
