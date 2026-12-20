// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/rtx30_firstuse.hpp - PR 2 first-use & startup latency policy for discrete NVIDIA sm_86
// (RTX 30 / RTX A-series) under STRATA_RTX30_Q4=1 / STRATA_RTX30_Q4_EXACT=1.
//
// Everything here is OFF by default (returns false / 0 with zero side effects when STRATA_RTX30_Q4 and
// STRATA_RTX30_Q4_EXACT are unset or STRATA_RTX30_Q4=0).
//
// Two exact-safe improvements proven on RTX 3090 (sm_86, CUDA 12.8, driver 595.99.02, UD-Q4_K_XL):
//   1. CUDA_MODULE_LOADING=LAZY + explicit 48 MiB lazy-module headroom (STRATA_RTX30_LAZY_MODULES, default on
//      when STRATA_RTX30_Q4 is active; explicit user CUDA_MODULE_LOADING always wins):
//      EAGER preloads ~307 MiB of unused kernels before expert-cache sizing, whereas LAZY loads only ~50 MiB
//      across 4K/16K prefill + all 5 captured decode graphs. Adding 48 MiB of explicit headroom keeps free VRAM
//      above the 512 MiB driver-paging floor while reclaiming ~259 MiB (+127 resident experts on UD-Q4_K_XL)
//      with zero first-use TTFT penalty.
//   2. Synchronous cuBLAS GEMM warm-up before expert-arena cudaHostRegister (STRATA_RTX30_SYNC_WARM, default on
//      when STRATA_RTX30_Q4 is active on validated sm_86):
//      Running warm_gemm_libraries() concurrently on g_warm_thr while cudaHostRegister pins the 20 GiB arena
//      contends on the CUDA driver lock, stretching warm_gemm_libraries from ~0.2 s to 9.3-19.6 s and inflating
//      process-to-ready by 5-15 s. Running it synchronously right before cudaHostRegister eliminates the stall.
#pragma once

#include "strata/core/rtx30_q4.hpp"

#include <cstdint>
#include <cstdlib>
#if !defined(_WIN32) && STRATA_RTX30_Q4_CUDA_RUNTIME
#include <dlfcn.h>
#endif

namespace strata::core {

inline constexpr int64_t kRtx30LazyHeadroomDefaultMib = 48;

/// Pure helper (unit-tested without GPU): whether to set CUDA_MODULE_LOADING=LAZY before context creation.
/// Never overrides an explicit CUDA_MODULE_LOADING; never fires when STRATA_RTX30_Q4 is off or sub-switch is 0.
inline bool rtx30_want_lazy_modules_from(bool cuda_runtime,
                                         const char* rtx30_q4_env,
                                         const char* rtx30_exact_env,
                                         const char* lazy_sub_env,
                                         const char* cuda_mod_loading_env) noexcept {
    if (!cuda_runtime) return false;
    if (cuda_mod_loading_env != nullptr && cuda_mod_loading_env[0] != '\0') return false;
    const Rtx30Request req = rtx30_q4_resolve(rtx30_q4_env, rtx30_exact_env);
    if (req.mode == 0) return false;
    if (lazy_sub_env != nullptr && lazy_sub_env[0] != '\0') {
        return rtx30_q4_env_truthy(lazy_sub_env);
    }
    return true;
}

/// Pre-CUDA-context NVML check: returns false when NVML is loaded, enumerates >= 1 GPUs, and NONE is sm_86,
/// so setting STRATA_RTX30_Q4=1 on an RTX 40/50/A100/H100 machine leaves CUDA_MODULE_LOADING untouched.
inline bool rtx30_nvml_may_have_sm86() noexcept {
#if !defined(_WIN32) && STRATA_RTX30_Q4_CUDA_RUNTIME
    void* h = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) return true;
    using InitFn = int (*)();
    using ShutFn = int (*)();
    using CountFn = int (*)(unsigned int*);
    using HandleFn = int (*)(unsigned int, void**);
    using CapFn = int (*)(void*, int*, int*);
    auto fn_init = reinterpret_cast<InitFn>(dlsym(h, "nvmlInit_v2"));
    auto fn_shut = reinterpret_cast<ShutFn>(dlsym(h, "nvmlShutdown"));
    auto fn_cnt  = reinterpret_cast<CountFn>(dlsym(h, "nvmlDeviceGetCount_v2"));
    auto fn_dev  = reinterpret_cast<HandleFn>(dlsym(h, "nvmlDeviceGetHandleByIndex_v2"));
    auto fn_cap  = reinterpret_cast<CapFn>(dlsym(h, "nvmlDeviceGetCudaComputeCapability"));
    bool allow = true;
    if (fn_init && fn_cnt && fn_dev && fn_cap && fn_init() == 0) {
        unsigned int n = 0;
        if (fn_cnt(&n) == 0 && n > 0) {
            bool found_86 = false;
            for (unsigned int i = 0; i < n; ++i) {
                void* dev = nullptr;
                int maj = 0, min = 0;
                if (fn_dev(i, &dev) == 0 && fn_cap(dev, &maj, &min) == 0 && maj == 8 && min == 6) {
                    found_86 = true;
                    break;
                }
            }
            allow = found_86;
        }
        if (fn_shut) (void) fn_shut();
    }
    dlclose(h);
    return allow;
#else
    return true;
#endif
}

/// Sets CUDA_MODULE_LOADING=LAZY before the first CUDA call when STRATA_RTX30_Q4 / _EXACT is requested and the
/// caller did not explicitly set CUDA_MODULE_LOADING.  Returns true only if this helper actually set LAZY.
inline bool rtx30_apply_lazy_module_loading() noexcept {
#if STRATA_RTX30_Q4_CUDA_RUNTIME
    constexpr bool kCudaRt = true;
#else
    constexpr bool kCudaRt = false;
#endif
    if (!rtx30_want_lazy_modules_from(kCudaRt,
                                      std::getenv("STRATA_RTX30_Q4"),
                                      std::getenv("STRATA_RTX30_Q4_EXACT"),
                                      std::getenv("STRATA_RTX30_LAZY_MODULES"),
                                      std::getenv("CUDA_MODULE_LOADING"))) {
        return false;
    }
    if (!rtx30_nvml_may_have_sm86()) return false;
#if defined(_WIN32)
    _putenv_s("CUDA_MODULE_LOADING", "LAZY");
#else
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);
#endif
    return true;
}

/// Pure helper (unit-tested without GPU): extra late-allocation headroom (MiB) reserved for lazy kernel loads.
inline int64_t rtx30_lazy_headroom_mib_from(bool sm86_active, bool rtx30_set_lazy, const char* headroom_env) noexcept {
    if (!sm86_active || !rtx30_set_lazy) return 0;
    if (headroom_env != nullptr && headroom_env[0] != '\0') {
        const int v = std::atoi(headroom_env);
        return v > 0 ? (int64_t) v : 0;
    }
    return kRtx30LazyHeadroomDefaultMib;
}

/// Extra late-allocation headroom (MiB) for expert-cache auto sizing on validated sm_86 when LAZY was applied.
inline int64_t rtx30_lazy_module_headroom_mib(int dev, bool rtx30_set_lazy) noexcept {
    if (!rtx30_set_lazy || !rtx30_q4_active(dev)) return 0;
    return rtx30_lazy_headroom_mib_from(true, true, std::getenv("STRATA_RTX30_LAZY_HEADROOM_MIB"));
}

/// Whether warm_gemm_libraries(dev) should run synchronously before expert-arena cudaHostRegister on this sm_86 GPU.
inline bool rtx30_sync_gemm_warmup_on(int dev) noexcept {
    return rtx30_q4_active(dev) && rtx30_q4_env_sub("STRATA_RTX30_SYNC_WARM", true);
}

}  // namespace strata::core
