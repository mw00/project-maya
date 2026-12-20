// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/rtx30_q4.hpp - Per-device NVIDIA Ampere consumer/workstation (sm_86: RTX 30 / RTX A-series)
// switch for Qwen4-35B-A3B optimizations.
//
// Everything gated on STRATA_RTX30_Q4 is OFF by default so all other cards and default runs execute the unchanged
// stock path with zero overhead:
//   STRATA_RTX30_Q4 unset / 0       off: stock path (zero behavior change, zero stderr output)
//   STRATA_RTX30_Q4=1               fast mode on validated sm_86 CUDA GPUs (opt-in; lossy/fast paths allowed)
//   STRATA_RTX30_Q4=1 +
//     STRATA_RTX30_Q4_EXACT=1       exact mode on validated sm_86 CUDA GPUs (greedy temp=0 bit-identical to stock)
//   STRATA_RTX30_Q4_EXACT=1 alone   exact mode on validated sm_86 CUDA GPUs
//   STRATA_RTX30_Q4=0 + _EXACT=1    off (STRATA_RTX30_Q4=0 is the master off switch)
//
// Multi-GPU safety: every device is checked independently by (major == 8 && minor == 6, discrete, mp_count >= 14,
// totalGlobalMem >= 3 GiB). Non-sm_86 GPUs (sm_80 A100/A30, sm_89 RTX 40, sm_120 RTX 50, sm_75 Turing, etc.) and
// non-CUDA builds (HIP, SYCL, Metal, CPU) refuse cleanly with a single stderr line per device and run stock.
//
// In .cpp translation units that query the GPU (rtx30_q4_active / rtx30_q4_mode / etc.), include <cuda_runtime.h>
// before this header. All .cu translation units and CPU-only unit tests work out of the box.
#pragma once

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(HIP_VERSION) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_ENABLE_HIP) && !defined(GGML_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_USE_SYCL) && !defined(STRATA_ENABLE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && \
    !defined(STRATA_GPU_METAL) && \
    (defined(__CUDACC__) || defined(CUDART_VERSION) || defined(CUDA_VERSION))
#define STRATA_RTX30_Q4_CUDA_RUNTIME 1
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#else
#define STRATA_RTX30_Q4_CUDA_RUNTIME 0
#endif

namespace strata::core {

inline constexpr uint64_t kRtx30MiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kRtx30GiB = 1024ULL * kRtx30MiB;
inline constexpr uint64_t kRtx30MinVramBytes = 3ULL * kRtx30GiB;
inline constexpr int kRtx30MinSmCount = 14;

inline bool rtx30_q4_env_truthy(const char* v) {
    if (!v || !v[0]) return false;
    return v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

inline bool rtx30_q4_env_sub(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    return rtx30_q4_env_truthy(v);
}

inline int rtx30_q4_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    return std::atoi(v);
}

/// Pure env resolution for STRATA_RTX30_Q4 / STRATA_RTX30_Q4_EXACT (unit-tested without GPU).
/// mode: 0 = off (default), 1 = exact, 2 = fast. explicit_req: true when user set either switch.
struct Rtx30Request {
    int mode;
    bool explicit_req;
};

inline Rtx30Request rtx30_q4_resolve(const char* q, const char* ex) {
    const bool q_set = q != nullptr && q[0] != '\0';
    const bool ex_set = ex != nullptr && ex[0] != '\0';
    if (q_set) {
        if (!rtx30_q4_env_truthy(q)) return {0, true};                           // =0: master off
        return {(ex_set && rtx30_q4_env_truthy(ex)) ? 1 : 2, true};              // =1: fast, + EXACT=1: exact
    }
    if (ex_set) return {rtx30_q4_env_truthy(ex) ? 1 : 0, true};                  // EXACT=1 alone: exact
    return {0, false};                                                           // unset: OFF by default
}

inline Rtx30Request rtx30_q4_request() {
    static const Rtx30Request r =
        rtx30_q4_resolve(std::getenv("STRATA_RTX30_Q4"), std::getenv("STRATA_RTX30_Q4_EXACT"));
    return r;
}

/// Pure card guard (unit-tested without GPU): discrete NVIDIA Ampere GA102/GA104/GA106/GA107 (sm_86).
/// Excludes sm_80 (A100/A30), sm_87 (Jetson Orin integrated), sm_89 (Ada), sm_120/121 (Blackwell), Turing/Volta/Pascal.
inline bool rtx30_card_props_ok(int major, int minor, int integrated, uint64_t total_mem, int mp_count) {
    return major == 8 && minor == 6 && integrated == 0 && mp_count >= kRtx30MinSmCount &&
           total_mem >= kRtx30MinVramBytes;
}

struct Rtx30CardInfo {
    bool ok = false;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    uint64_t vram_bytes = 0;
    bool laptop = false;
};

namespace rtx30_detail {

inline bool icontains(const char* hay, const char* needle) {
    if (!hay || !needle || !needle[0]) return false;
    const size_t n = std::strlen(needle);
    for (const char* p = hay; *p; ++p) {
        size_t i = 0;
        while (i < n && p[i] &&
               std::tolower(static_cast<unsigned char>(p[i])) == std::tolower(static_cast<unsigned char>(needle[i]))) {
            ++i;
        }
        if (i == n) return true;
    }
    return false;
}

inline int env_mode() {
    return rtx30_q4_request().mode;
}

inline Rtx30CardInfo probe_device(int dev) {
    Rtx30CardInfo info{};
    if (dev < 0 || dev >= 64) return info;
    static std::atomic<int> state[64]{};   // 0 = unprobed, 1 = probing, 2 = ready
    static Rtx30CardInfo cached[64]{};

    int st = state[dev].load(std::memory_order_acquire);
    if (st == 2) return cached[dev];

#if STRATA_RTX30_Q4_CUDA_RUNTIME
    cudaDeviceProp p{};
    const bool got = (cudaGetDeviceProperties(&p, dev) == cudaSuccess);
    if (!got) (void) cudaGetLastError();
    info.major = got ? p.major : 0;
    info.minor = got ? p.minor : 0;
    info.sm_count = got ? p.multiProcessorCount : 0;
    info.vram_bytes = got ? static_cast<uint64_t>(p.totalGlobalMem) : 0ULL;
    info.laptop = got && (icontains(p.name, "Laptop") || icontains(p.name, "Mobile") || icontains(p.name, "Max-Q"));
    info.ok = got && rtx30_card_props_ok(p.major, p.minor, p.integrated, info.vram_bytes, p.multiProcessorCount);

    int exp = 0;
    if (state[dev].compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
        cached[dev] = info;
        state[dev].store(2, std::memory_order_release);
        if (!info.ok && rtx30_q4_request().mode != 0) {
            std::fprintf(stderr,
                         "strata: STRATA_RTX30_Q4 refused on device %d (%s, sm_%d%d, %d SMs, %.1f GiB, %s): "
                         "requires discrete NVIDIA Ampere sm_86 GPU; running stock path\n",
                         dev, got ? p.name : "unknown", info.major, info.minor, info.sm_count,
                         static_cast<double>(info.vram_bytes) / static_cast<double>(kRtx30GiB),
                         (got && p.integrated) ? "integrated" : "discrete");
        }
    }
    return info;
#else
    int exp = 0;
    if (state[dev].compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
        cached[dev] = info;
        state[dev].store(2, std::memory_order_release);
        if (rtx30_q4_request().mode != 0) {
            std::fprintf(stderr,
                         "strata: STRATA_RTX30_Q4 refused on non-CUDA build (device %d): "
                         "requires NVIDIA CUDA sm_86 build; running stock path\n",
                         dev);
        }
    }
    return info;
#endif
}

}  // namespace rtx30_detail

/// Per-device mode: 0 = off (or refused), 1 = exact, 2 = fast. Zero CUDA calls when switch is off.
/// Passing dev < 0 queries the caller's active CUDA device (same as the zero-arg overload).
inline int rtx30_q4_mode();
inline Rtx30CardInfo rtx30_q4_card_info();

inline int rtx30_q4_mode(int dev) {
    const int m = rtx30_detail::env_mode();
    if (m == 0) return 0;
    if (dev < 0) return rtx30_q4_mode();
    return rtx30_detail::probe_device(dev).ok ? m : 0;
}

inline int rtx30_q4_mode() {
    if (rtx30_detail::env_mode() == 0) return 0;
#if STRATA_RTX30_Q4_CUDA_RUNTIME
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return 0;
    }
    return rtx30_detail::probe_device(dev).ok ? rtx30_detail::env_mode() : 0;
#else
    return rtx30_detail::probe_device(0).ok ? rtx30_detail::env_mode() : 0;
#endif
}

inline Rtx30CardInfo rtx30_q4_card_info(int dev) {
    if (rtx30_detail::env_mode() == 0) return {};
    if (dev < 0) return rtx30_q4_card_info();
    return rtx30_detail::probe_device(dev);
}

inline Rtx30CardInfo rtx30_q4_card_info() {
    if (rtx30_detail::env_mode() == 0) return {};
#if STRATA_RTX30_Q4_CUDA_RUNTIME
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    return rtx30_detail::probe_device(dev);
#else
    return rtx30_detail::probe_device(0);
#endif
}

inline bool rtx30_q4_active(int dev) { return rtx30_q4_mode(dev) != 0; }
inline bool rtx30_q4_active()        { return rtx30_q4_mode() != 0; }
inline bool rtx30_q4_exact(int dev)  { return rtx30_q4_mode(dev) == 1; }
inline bool rtx30_q4_exact()         { return rtx30_q4_mode() == 1; }
inline bool rtx30_q4_fast(int dev)   { return rtx30_q4_mode(dev) == 2; }
inline bool rtx30_q4_fast()          { return rtx30_q4_mode() == 2; }

/// Gate for a bit-exact feature (runs in both exact and fast modes when active, unless killed by `sub_env=0`).
inline bool rtx30_q4_feature_exact(const char* sub_env, bool dflt_on = true) {
    if (!rtx30_q4_active()) return false;
    return rtx30_q4_env_sub(sub_env, dflt_on);
}

/// Gate for a fast (lossy) feature (runs ONLY in fast mode, NEVER in _EXACT=1 mode).
inline bool rtx30_q4_feature_fast(const char* sub_env, bool dflt_on = true) {
    if (!rtx30_q4_fast()) return false;
    return rtx30_q4_env_sub(sub_env, dflt_on);
}

/// True on >= 20 GiB sm_86 cards (RTX 3090 / 3090 Ti / RTX A5000 / A6000) where Qwen4 IQ3_S/Compact fits resident.
inline bool rtx30_q4_resident_card() {
    if (!rtx30_q4_active()) return false;
    return rtx30_q4_card_info().vram_bytes >= 20ULL * kRtx30GiB;
}

/// 0-ULP exact intra-window QSA block scoring for tree verification up to 128K context on sm_86.
inline bool rtx30_q4_tree_exact() {
    return rtx30_q4_feature_exact("STRATA_RTX30_Q4_TREE_EXACT", true);
}

}  // namespace strata::core
