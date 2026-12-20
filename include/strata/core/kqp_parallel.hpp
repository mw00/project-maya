// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/kqp_parallel.hpp - Per-device opt-in switch for C1..C64 K-quant parallel serving
// (owner/gpu-kquantsparallel: STRATA_KQP_PARALLEL=1, OFF by default).
//
//   STRATA_KQP_PARALLEL unset/0     OFF (stock code paths run byte-identically).
//   STRATA_KQP_PARALLEL=1           ON in EXACT mode on matched CUDA sm_80+ discrete GPUs (sm_86, sm_89, sm_120):
//                                   greedy temp=0 output 100% identical to switch OFF on short + 8K+ prompts.
//   STRATA_KQP_PARALLEL_EXACT=1     Explicit EXACT mode (also overrides STRATA_KQP_PARALLEL_FAST=1).
//   STRATA_KQP_PARALLEL_FAST=1      Opt-in FAST mode (requires STRATA_KQP_PARALLEL=1 and _EXACT unset/0).
//
// Sub-switches (active only when STRATA_KQP_PARALLEL is active):
//   STRATA_KQP_PARALLEL_MOE         Multiplicity-bucketed MoE scheduler (0=off, 1=bucketed, 2=all-TC; default 1).
//   STRATA_KQP_PARALLEL_MOE_TC_MIN  Minimum group multiplicity for Swap-AB INT8 TC bucket (default 5; 9999 = DP4A-only exact).
//   STRATA_KQP_PARALLEL_KV          On-demand slot KV policy ("elastic", "shared", "static"; default "elastic").
//   STRATA_KQP_PARALLEL_DF2_LEASE   DFlash2 leased workspace pool size P=1..4 (0=legacy eager clone; default 4).
//   STRATA_KQP_PARALLEL_GDN_R2      Exact FP32 GDN R2 chronological replay (0=off, 1=on; default 0).
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(STRATA_USE_HIP)
#include "strata/core/kqp_amd.hpp"
#endif

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    (defined(__CUDACC__) || defined(STRATA_ENABLE_CUDA) || defined(CUDART_VERSION) || __has_include(<cuda_runtime.h>))
#include <cuda_runtime.h>
#define STRATA_KQP_PARALLEL_CUDA_BUILT 1
#else
#define STRATA_KQP_PARALLEL_CUDA_BUILT 0
#endif

namespace strata::core {

inline bool kqp_parallel_env_truthy(const char* v) {
    if (!v || !v[0]) return false;
    return v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

inline int kqp_parallel_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    return std::atoi(v);
}

struct KqpParallelRequest {
    int mode;           // 0 = off, 1 = exact, 2 = fast
    bool explicit_req;  // true if user set STRATA_KQP_PARALLEL or STRATA_KQP_PARALLEL_EXACT
};

/// Pure resolver (unit-testable): OFF by default when unset.
/// STRATA_KQP_PARALLEL=1 defaults to EXACT (mode=1); FAST (mode=2) requires explicit STRATA_KQP_PARALLEL_FAST=1
/// with STRATA_KQP_PARALLEL_EXACT unset/0.
inline KqpParallelRequest kqp_parallel_resolve(const char* p, const char* ex, const char* fast = nullptr) {
    const bool p_set = p != nullptr && p[0] != '\0';
    const bool ex_set = ex != nullptr && ex[0] != '\0';
    const bool fast_set = fast != nullptr && fast[0] != '\0';
    if (p_set) {
        if (!kqp_parallel_env_truthy(p)) return {0, true};
        if (ex_set && kqp_parallel_env_truthy(ex)) return {1, true};
        if (fast_set && kqp_parallel_env_truthy(fast)) return {2, true};
        return {1, true};
    }
    if (ex_set) return {kqp_parallel_env_truthy(ex) ? 1 : 0, true};
    return {0, false};
}

inline KqpParallelRequest kqp_parallel_request() {
    static const KqpParallelRequest r = kqp_parallel_resolve(
        std::getenv("STRATA_KQP_PARALLEL"),
        std::getenv("STRATA_KQP_PARALLEL_EXACT"),
        std::getenv("STRATA_KQP_PARALLEL_FAST"));
    return r;
}

/// Pure card capability guard: discrete CUDA sm_80+ (Ampere sm_86, Ada sm_89, Blackwell sm_120) with >= 6 GiB VRAM.
inline bool kqp_parallel_card_props_ok(int cc_major, int cc_minor, int integrated, uint64_t total_mem, int sm_count) {
    (void) cc_minor;
    return cc_major >= 8 && integrated == 0 && sm_count > 0 && total_mem >= (6ULL << 30);
}

namespace kqp_parallel_detail {

inline bool device_ok(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> cache[64]{};
    const int st = cache[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 1;
#if STRATA_KQP_PARALLEL_CUDA_BUILT
    cudaDeviceProp p{};
    const bool got = (cudaGetDeviceProperties(&p, dev) == cudaSuccess);
    if (!got) (void) cudaGetLastError();
    const bool ok = got && kqp_parallel_card_props_ok(p.major, p.minor, p.integrated,
                                                      static_cast<uint64_t>(p.totalGlobalMem), p.multiProcessorCount);
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, ok ? 1 : 2, std::memory_order_acq_rel)) {
        if (kqp_parallel_request().explicit_req && kqp_parallel_request().mode > 0) {
            if (!ok) {
                std::fprintf(stderr,
                             "strata: STRATA_KQP_PARALLEL refused on device %d (%s, sm_%d%d, %d SMs, %.1f GiB, %s): "
                             "requires discrete CUDA sm_80+ GPU (>=6 GiB); running stock path\n",
                             dev, got ? p.name : "?", got ? p.major : 0, got ? p.minor : 0,
                             got ? p.multiProcessorCount : 0,
                             got ? static_cast<double>(p.totalGlobalMem) / 1073741824.0 : 0.0,
                             got && p.integrated ? "integrated" : "discrete");
            } else {
                std::fprintf(stderr,
                             "strata: STRATA_KQP_PARALLEL=1 active on device %d (%s, sm_%d%d, %d SMs, %.1f GiB), %s mode\n",
                             dev, p.name, p.major, p.minor, p.multiProcessorCount,
                             static_cast<double>(p.totalGlobalMem) / 1073741824.0,
                             kqp_parallel_request().mode == 1 ? "exact" : "fast");
            }
        }
    }
    return ok;
#else
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, 2, std::memory_order_acq_rel)) {
        if (kqp_parallel_request().explicit_req && kqp_parallel_request().mode > 0) {
            std::fprintf(stderr,
                         "strata: STRATA_KQP_PARALLEL refused on device %d: not a CUDA build; running stock path\n",
                         dev);
        }
    }
    return false;
#endif
}

inline int current_device() {
#if STRATA_KQP_PARALLEL_CUDA_BUILT
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return dev;
#else
    return 0;
#endif
}

}  // namespace kqp_parallel_detail

/// Per-device check: true iff STRATA_KQP_PARALLEL is requested AND `dev` passes the CUDA sm_80+ guard.
inline bool kqp_parallel_active_dev(int dev) {
    if (kqp_parallel_request().mode <= 0) return false;
    return kqp_parallel_detail::device_ok(dev);
}

inline bool kqp_parallel_active() {
    if (kqp_parallel_request().mode <= 0) return false;
    return kqp_parallel_active_dev(kqp_parallel_detail::current_device());
}

/// Thread-local fast-draft scope for pure drafters (e.g. MtpDrafter):
/// Verifier always checks every draft token at 0-ULP exact, so accelerating drafter GEMVs/MoE/head
/// via fast INT8 TC never changes a single output token bit.
inline int& kqp_fast_draft_depth() {
    thread_local int depth = 0;
    return depth;
}

inline bool kqp_fast_draft_active() {
    return kqp_fast_draft_depth() > 0;
}

struct KqpFastDraftScope {
    bool active = false;
    explicit KqpFastDraftScope(bool enable = true) : active(enable) {
        if (active) ++kqp_fast_draft_depth();
    }
    ~KqpFastDraftScope() {
        if (active) --kqp_fast_draft_depth();
    }
    KqpFastDraftScope(const KqpFastDraftScope&) = delete;
    KqpFastDraftScope& operator=(const KqpFastDraftScope&) = delete;
};

inline bool kqp_parallel_exact_dev(int dev) {
    return !kqp_fast_draft_active() && kqp_parallel_request().mode == 1 && kqp_parallel_active_dev(dev);
}

inline bool kqp_parallel_exact() {
    return !kqp_fast_draft_active() && kqp_parallel_request().mode == 1 && kqp_parallel_active();
}

inline bool kqp_parallel_fast_dev(int dev) {
    return (kqp_parallel_request().mode == 2 || kqp_fast_draft_active()) && kqp_parallel_active_dev(dev);
}

inline bool kqp_parallel_fast() {
    return (kqp_parallel_request().mode == 2 || kqp_fast_draft_active()) && kqp_parallel_active();
}

inline int kqp_parallel_moe_mode() {
    if (!kqp_parallel_active()) return 0;
    // Both exact (tc_min=9999 compact DP4A) and fast (tc_min=1 TC on Q2_K/Q2_0/IQ4_XS/Q4_K/Q5_K/Q6_K,
    // compact DP4A on Q3_K) use mode 8 (kqp_parallel_moe_mode()==1); explicit =2 forces all-TC on all types.
    return kqp_parallel_env_int("STRATA_KQP_PARALLEL_MOE", 1);
}

inline int kqp_parallel_moe_tc_min() {
    const int dflt = kqp_parallel_fast() ? 1 : 9999;
    const int v = kqp_parallel_env_int("STRATA_KQP_PARALLEL_MOE_TC_MIN", dflt);
    return v < 1 ? 1 : v;
}

inline bool kqp_parallel_or_amd_batch() {
#if defined(STRATA_USE_HIP)
    return kqp_parallel_active() || kqp_amd_batch();
#else
    return kqp_parallel_active();
#endif
}

inline int kqp_parallel_df2_lease_count() {
    if (!kqp_parallel_or_amd_batch()) return 0;
    const int v = kqp_parallel_env_int("STRATA_KQP_PARALLEL_DF2_LEASE", 4);
    return v < 0 ? 0 : (v > 32 ? 32 : v);
}

inline bool kqp_parallel_gdn_r2_enabled() {
    if (!kqp_parallel_active()) return false;
    return kqp_parallel_env_truthy(std::getenv("STRATA_KQP_PARALLEL_GDN_R2"));
}

/// Auto-coalesced multi-prompt BGEN admission + batched first-token verify (default ON under STRATA_KQP_PARALLEL=1 or KQP AMD).
/// In EXACT mode (default): runs each prompt at its exact single-prompt M directly into bslot_ss (0 copies, 0-ULP)
/// followed by ONE batched K-row first-token verify. In FAST mode (or STRATA_KQP_COALESCE_BGEN=fast/2): stacks prompts
/// into ONE layer-major Prefill::run_multi pass.
inline bool kqp_parallel_coalesce_bgen() {
    if (!kqp_parallel_or_amd_batch()) return false;
    const char* v = std::getenv("STRATA_KQP_COALESCE_BGEN");
    if (v != nullptr && v[0] != '\0') return kqp_parallel_env_truthy(v);
    return true;
}

inline bool kqp_parallel_coalesce_bgen_stacked() {
    if (!kqp_parallel_coalesce_bgen()) return false;
    const char* v = std::getenv("STRATA_KQP_COALESCE_BGEN");
    if (v != nullptr && v[0] != '\0') {
        if (v[0] == '2' || v[0] == 'f' || v[0] == 'F') return true;
        if (v[0] == 'e' || v[0] == 'E') return false;
    }
#if defined(STRATA_USE_HIP)
    return kqp_parallel_fast() || kqp_r9700_fast() || kqp_strix_fast();
#else
    return kqp_parallel_fast();
#endif
}

/// Power-of-two bucketed fixed graphs {8, 16, 32, 64, 128} under self-commit (default ON under STRATA_KQP_PARALLEL=1 or KQP AMD).
inline bool kqp_parallel_bucket_graph() {
    if (!kqp_parallel_or_amd_batch()) return false;
    const char* v = std::getenv("STRATA_KQP_BUCKET_GRAPH");
    if (v != nullptr && v[0] != '\0') return kqp_parallel_env_truthy(v);
    return true;
}

/// Multi-slot lossless speculative batching (Suffix + Sliding-Ring Batch MTP) under STRATA_KQP_PARALLEL=1 or KQP AMD (default ON).
/// Set STRATA_KQP_SPEC_BATCH=2 (or =force) to bypass the online acceptance-rate auto-gate.
inline bool kqp_parallel_spec_batch() {
    if (!kqp_parallel_or_amd_batch()) return false;
    const char* v = std::getenv("STRATA_KQP_SPEC_BATCH");
    if (v != nullptr && v[0] != '\0') return kqp_parallel_env_truthy(v);
    return true;
}

inline bool kqp_parallel_spec_batch_force() {
    if (!kqp_parallel_spec_batch()) return false;
    const char* v = std::getenv("STRATA_KQP_SPEC_BATCH");
    return v != nullptr && (v[0] == '2' || v[0] == 'f' || v[0] == 'F');
}

/// Sliding-ring KV window (in cells) for batch slot MTP drafters under STRATA_KQP_PARALLEL=1 or KQP AMD (default 512 -> ~1.5 MiB/slot).
inline int64_t kqp_parallel_mtp_ring() {
    if (!kqp_parallel_or_amd_batch()) return 0;
    const int v = kqp_parallel_env_int("STRATA_KQP_MTP_RING", 512);
    return v < 0 ? 0 : (int64_t) v;
}

}  // namespace strata::core
