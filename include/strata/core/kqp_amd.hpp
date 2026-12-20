// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/kqp_amd.hpp - Per-device AMD HIP K-Quant & Parallel C64 switches:
//   STRATA_KQP_R9700=1 (+ STRATA_KQP_R9700_EXACT=1)
//     Discrete Radeon AI PRO R9700 (gfx1201, integrated == 0, >= 28 GiB VRAM, 64 CUs / 32 WGPs).
//     Refuses cleanly on 16 GiB RX 9070 (gfx1201), Strix Halo, and non-HIP builds.
//   STRATA_KQP_STRIX=1 (+ STRATA_KQP_STRIX_EXACT=1)
//     Integrated Strix Halo Radeon 8060S (gfx1151, integrated != 0, 40 CUs / 20 WGPs).
//     Refuses cleanly on discrete cards, 32-CU 8050S, and non-HIP builds.
//
// Both switches are OFF by default. Exact mode keeps only optimizations whose temp=0 greedy output
// matches switch OFF identically; fast mode enables the full fused prefill & wide-batch kernels.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include <cuda_runtime.h>
#endif

namespace strata::core {

constexpr uint64_t kKqpAmdGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kKqpR9700MinVramBytes = 28ULL * kKqpAmdGiB;

inline bool kqp_amd_truthy(const char* v) {
    if (!v || !v[0]) return false;
    return v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

inline int kqp_amd_env_tri(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return -1;
    return kqp_amd_truthy(v) ? 1 : 0;
}

inline bool kqp_amd_env_flag(const char* name, bool dflt) {
    const int t = kqp_amd_env_tri(name);
    return t < 0 ? dflt : (t != 0);
}

inline const char* kqp_amd_env_str(const char* name) {
    const char* v = std::getenv(name);
    return (v && v[0]) ? v : nullptr;
}

namespace kqp_amd_detail {

inline bool arch_eq(const char* gcn, const char* target, size_t len) {
    if (!gcn) return false;
    if (std::strncmp(gcn, target, len) != 0) return false;
    const char c = gcn[len];
    return c == '\0' || c == ':' || c == '-';
}

inline bool r9700_props_ok(const char* gcn, int integrated, uint64_t vram, int mp_count) {
    return arch_eq(gcn, "gfx1201", 7) && integrated == 0 && vram >= kKqpR9700MinVramBytes &&
           (mp_count == 64 || mp_count == 32);
}

inline bool strix_props_ok(const char* gcn, int integrated, int mp_count) {
    return arch_eq(gcn, "gfx1151", 7) && integrated != 0 && (mp_count == 40 || mp_count == 20);
}

// 0 = off, 1 = exact, 2 = fast
inline int r9700_req_mode() {
    static const int m = []() -> int {
        const char* v = std::getenv("STRATA_KQP_R9700");
        if (!kqp_amd_truthy(v)) return 0;
        const char* ex = std::getenv("STRATA_KQP_R9700_EXACT");
        return kqp_amd_truthy(ex) ? 1 : 2;
    }();
    return m;
}

inline int strix_req_mode() {
    static const int m = []() -> int {
        const char* v = std::getenv("STRATA_KQP_STRIX");
        if (!kqp_amd_truthy(v)) return 0;
        const char* ex = std::getenv("STRATA_KQP_STRIX_EXACT");
        return kqp_amd_truthy(ex) ? 1 : 2;
    }();
    return m;
}

inline bool r9700_card_ok(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> cache[64]{};
    const int st = cache[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 1;
#if (defined(__HIPCC__) || defined(STRATA_USE_HIP)) && !defined(STRATA_HIP_GFX906)
    cudaDeviceProp p{};
    const bool got = (cudaGetDeviceProperties(&p, dev) == cudaSuccess);
    if (!got) (void) cudaGetLastError();
    const bool ok = got && r9700_props_ok(p.gcnArchName, p.integrated, static_cast<uint64_t>(p.totalGlobalMem),
                                          p.multiProcessorCount);
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, ok ? 1 : 2, std::memory_order_acq_rel)) {
        if (!ok) {
            std::fprintf(stderr,
                         "strata: STRATA_KQP_R9700 refused on device %d (%s, %d CUs, %.1f GiB, %s): "
                         "requires discrete Radeon AI PRO R9700 (gfx1201, 64 CUs / 32 WGPs, >=28 GiB); running stock path\n",
                         dev, got ? p.gcnArchName : "?", got ? p.multiProcessorCount : 0,
                         got ? static_cast<double>(p.totalGlobalMem) / static_cast<double>(kKqpAmdGiB) : 0.0,
                         got && p.integrated ? "integrated" : "discrete");
        }
    }
    return ok;
#else
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, 2, std::memory_order_acq_rel)) {
        std::fprintf(stderr, "strata: STRATA_KQP_R9700 refused on non-HIP build (device %d); running stock path\n", dev);
    }
    return false;
#endif
}

inline bool strix_card_ok(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> cache[64]{};
    const int st = cache[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 1;
#if (defined(__HIPCC__) || defined(STRATA_USE_HIP)) && !defined(STRATA_HIP_GFX906)
    cudaDeviceProp p{};
    const bool got = (cudaGetDeviceProperties(&p, dev) == cudaSuccess);
    if (!got) (void) cudaGetLastError();
    const bool ok = got && strix_props_ok(p.gcnArchName, p.integrated, p.multiProcessorCount);
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, ok ? 1 : 2, std::memory_order_acq_rel)) {
        if (!ok) {
            std::fprintf(stderr,
                         "strata: STRATA_KQP_STRIX refused on device %d (%s, %d CUs, %s): "
                         "requires integrated Strix Halo Radeon 8060S (gfx1151, 40 CUs / 20 WGPs); running stock path\n",
                         dev, got ? p.gcnArchName : "?", got ? p.multiProcessorCount : 0,
                         got && p.integrated ? "integrated" : "discrete");
        }
    }
    return ok;
#else
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, 2, std::memory_order_acq_rel)) {
        std::fprintf(stderr, "strata: STRATA_KQP_STRIX refused on non-HIP build (device %d); running stock path\n", dev);
    }
    return false;
#endif
}

inline int current_dev() {
#if (defined(__HIPCC__) || defined(STRATA_USE_HIP)) && !defined(STRATA_HIP_GFX906)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
    return dev;
#else
    return 0;
#endif
}

}  // namespace kqp_amd_detail

inline int kqp_r9700_mode(int dev) {
    const int m = kqp_amd_detail::r9700_req_mode();
    if (m == 0) return 0;
    return kqp_amd_detail::r9700_card_ok(dev) ? m : 0;
}
inline int kqp_r9700_mode() {
    if (kqp_amd_detail::r9700_req_mode() == 0) return 0;
    return kqp_r9700_mode(kqp_amd_detail::current_dev());
}
inline bool kqp_r9700_active(int dev) { return kqp_r9700_mode(dev) != 0; }
inline bool kqp_r9700_active()        { return kqp_r9700_mode() != 0; }
inline bool kqp_r9700_exact(int dev)  { return kqp_r9700_mode(dev) == 1; }
inline bool kqp_r9700_exact()         { return kqp_r9700_mode() == 1; }
inline bool kqp_r9700_fast(int dev)   { return kqp_r9700_mode(dev) == 2; }
inline bool kqp_r9700_fast()          { return kqp_r9700_mode() == 2; }

inline int kqp_strix_mode(int dev) {
    const int m = kqp_amd_detail::strix_req_mode();
    if (m == 0) return 0;
    return kqp_amd_detail::strix_card_ok(dev) ? m : 0;
}
inline int kqp_strix_mode() {
    if (kqp_amd_detail::strix_req_mode() == 0) return 0;
    return kqp_strix_mode(kqp_amd_detail::current_dev());
}
inline bool kqp_strix_active(int dev) { return kqp_strix_mode(dev) != 0; }
inline bool kqp_strix_active()        { return kqp_strix_mode() != 0; }
inline bool kqp_strix_exact(int dev)  { return kqp_strix_mode(dev) == 1; }
inline bool kqp_strix_exact()         { return kqp_strix_mode() == 1; }
inline bool kqp_strix_fast(int dev)   { return kqp_strix_mode(dev) == 2; }
inline bool kqp_strix_fast()          { return kqp_strix_mode() == 2; }

inline bool kqp_amd_active() { return kqp_r9700_active() || kqp_strix_active(); }
inline bool kqp_amd_fast()   { return kqp_r9700_fast() || kqp_strix_fast(); }
inline bool kqp_amd_exact()  { return kqp_amd_active() && !kqp_amd_fast(); }

// ---- Sub-switches for ablation & tuning ----

// Fused scalar K-quant grouped prefill kernels (Q2_K, Q3_K, Q2_0, Q4_K, Q5_K, IQ4_XS).
// Default ON in fast mode; OFF in exact mode (unless explicitly overridden for testing).
inline bool kqp_amd_pf() {
    if (!kqp_amd_active()) return false;
    static const int tri = kqp_amd_env_tri("STRATA_KQP_AMD_PF");
    return tri < 0 ? kqp_amd_fast() : (tri != 0);
}

// Prefill kernel flavor override:
//   0 = auto (h12p on R9700, h11p on Strix)
//   1 = fp16 wmma (h12p on R9700, h11p on Strix)
//   2 = int8 wmma (w12p on R9700, w11 on Strix)
//   3 = w11 (64-row int8 wmma)
inline int kqp_amd_pf_mode() {
    static const int m = []() -> int {
        const char* v = kqp_amd_env_str("STRATA_KQP_AMD_PF_MODE");
        if (!v) return 0;
        if (std::strcmp(v, "fp16") == 0 || std::strcmp(v, "h12p") == 0 || std::strcmp(v, "h11p") == 0) return 1;
        if (std::strcmp(v, "int8") == 0 || std::strcmp(v, "w12p") == 0) return 2;
        if (std::strcmp(v, "w11") == 0) return 3;
        return 0;
    }();
    return m;
}

// Bit-exact HIP decode optimizations (Q2_K cached activation half-sums, LNT=8 LDS8 GU, HALO_SUB512 down).
inline bool kqp_amd_dec() {
    if (!kqp_amd_active()) return false;
    static const bool on = kqp_amd_env_flag("STRATA_KQP_AMD_DEC", true);
    return on;
}

// Bit-exact persistent 1 MiB pinned staging + HIP batched sample_tokens_slots.
inline bool kqp_amd_sampler() {
    if (!kqp_amd_active()) return false;
    static const bool on = kqp_amd_env_flag("STRATA_KQP_AMD_SAMPLER", true);
    return on;
}

// Bit-exact early head demand classification (skip redundant bitplane argmax when full logits required).
inline bool kqp_amd_head() {
    if (!kqp_amd_active()) return false;
    static const bool on = kqp_amd_env_flag("STRATA_KQP_AMD_HEAD", true);
    return on;
}

// C64 parallel serving slot admission & non-stalling window rotation (never --kv-grow on HIP).
inline bool kqp_amd_batch() {
    if (!kqp_amd_active()) return false;
    static const bool on = kqp_amd_env_flag("STRATA_KQP_AMD_BATCH", true);
    return on;
}

// Optional batch window row cap override (0 = auto: 64/128 on R9700, 16/64 on Strix Halo).
inline int kqp_amd_win_cap() {
    static const int v = [] {
        const char* s = kqp_amd_env_str("STRATA_KQP_AMD_WIN_CAP");
        return s ? std::atoi(s) : 0;
    }();
    return v;
}

// 0-ULP bit-exact RDNA4/RDNA3.5 INT8 WMMA dense/shared/HC kernels (Q8_0, Q4_K, Q5_K, IQ4_XS; T=4..128).
// Enabled in both exact and fast modes under STRATA_KQP_R9700 / STRATA_KQP_STRIX.
inline bool kqp_amd_wmma_dense() {
    if (!kqp_amd_active()) return false;
    static const bool on = kqp_amd_env_flag("STRATA_KQP_AMD_WMMA_DENSE", true);
    return on;
}

// 0-ULP bit-exact RDNA4/RDNA3.5 INT8 WMMA grouped MoE kernels (IQ4_XS, Q4_K, Q3_K, Q2_K, Q2_0; hot buckets).
// Opt-in via STRATA_KQP_AMD_WMMA_MOE=1 (LNT=8 + R97_SUB8 beats first-gen WMMA on R9700).
inline bool kqp_amd_wmma_moe() {
    if (!kqp_amd_active()) return false;
    static const bool on = kqp_amd_env_flag("STRATA_KQP_AMD_WMMA_MOE", false);
    return on;
}

// Minimum routed entries per expert group to use 0-ULP INT8 WMMA grouped MoE (default 4).
inline int kqp_amd_wmma_moe_min() {
    static const int v = [] {
        const char* s = kqp_amd_env_str("STRATA_KQP_AMD_WMMA_MOE_MIN");
        int n = s ? std::atoi(s) : 4;
        return n < 1 ? 1 : n;
    }();
    return v;
}

}  // namespace strata::core
