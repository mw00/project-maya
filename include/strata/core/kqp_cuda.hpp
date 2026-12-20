// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/kqp_cuda.hpp - Per-device CUDA scalar K-quant prompt & C1/verify decode switch
// for NVIDIA Ampere (sm_86), Ada (sm_89) and Blackwell (sm_120) discrete GPUs.
//
//   STRATA_KQP_CUDA unset / 0       OFF (default): the existing code paths run byte-identically.
//   STRATA_KQP_CUDA=1               EXACT mode: 0-ULP bit-exact C1/verify decode optimizations
//                                   (T=9..16 multi-output Q8_0, exact bit-plane LM head argmax +
//                                   early head demand classification, Q2_K half-sum reuse); greedy
//                                   (temp=0) outputs match stock on short and 8K+ prompts.
//   STRATA_KQP_CUDA_EXACT=1         EXACT mode (also valid on its own when STRATA_KQP_CUDA is unset;
//                                   overrides STRATA_KQP_CUDA_FAST=1).
//   STRATA_KQP_CUDA_FAST=1          FAST mode (requires STRATA_KQP_CUDA=1 and _EXACT unset/0):
//                                   adds independent-stage W2A8/W3A8/W4A8 fused INT8-activation
//                                   prompt kernels (Q2_K / Q3_K / Q2_0 / Q4_K / Q5_K / IQ4_XS;
//                                   40/40 GSQ-RCO layer coverage; same INT8 activation rounding
//                                   class as stock fused layers, differs from stock FP16 cuBLAS).
//
// Checked per CUDA device (multi-GPU safe); refuses cleanly without crash on unsupported cards.
#pragma once

#include "strata/core/emulate.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(HIP_VERSION) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_ENABLE_HIP) && !defined(GGML_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(STRATA_ENABLE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && \
    (defined(__CUDACC__) || defined(CUDART_VERSION) || defined(CUDA_VERSION))
#define STRATA_KQP_CUDA_HAS_RUNTIME 1
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#else
#define STRATA_KQP_CUDA_HAS_RUNTIME 0
#endif

namespace strata::core {

constexpr uint64_t kKqpCudaGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kKqpCudaMinVramBytes = 7ULL * kKqpCudaGiB;
constexpr int kKqpCudaMinSMs = 28;
constexpr int kKqpCudaMinSmemOptIn = 98304;  // 96 KiB (sm_86 / sm_89 / sm_120 provide 99 KiB)

inline bool kqp_cuda_env_truthy(const char* v) {
    if (!v || !v[0]) return false;
    return v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

struct KqpCudaRequest {
    int mode;           // 0 = off, 1 = exact, 2 = fast
    bool explicit_req;  // true if user explicitly set STRATA_KQP_CUDA or STRATA_KQP_CUDA_EXACT
};

/// Pure switch resolver (unit-testable without a GPU).
inline KqpCudaRequest kqp_cuda_resolve(const char* main_v, const char* exact_v, const char* fast_v) {
    const bool m_set = main_v != nullptr && main_v[0] != '\0';
    const bool e_set = exact_v != nullptr && exact_v[0] != '\0';
    const bool f_set = fast_v != nullptr && fast_v[0] != '\0';
    if (m_set) {
        if (!kqp_cuda_env_truthy(main_v)) return {0, true};
        if (e_set && kqp_cuda_env_truthy(exact_v)) return {1, true};
        if (f_set && kqp_cuda_env_truthy(fast_v)) return {2, true};
        return {1, true};  // STRATA_KQP_CUDA=1 defaults to exact mode
    }
    if (e_set && kqp_cuda_env_truthy(exact_v)) return {1, true};
    return {0, false};
}

inline KqpCudaRequest kqp_cuda_request() {
    static const KqpCudaRequest r = kqp_cuda_resolve(
        std::getenv("STRATA_KQP_CUDA"),
        std::getenv("STRATA_KQP_CUDA_EXACT"),
        std::getenv("STRATA_KQP_CUDA_FAST"));
    return r;
}

/// Pure per-card capability check: discrete NVIDIA sm_86, sm_89, or sm_120 with sufficient SMs, VRAM, and opt-in SMEM.
inline bool kqp_cuda_card_props_ok(int major, int minor, int integrated, uint64_t total_mem,
                                   int mp_count, int smem_optin) {
    const bool cc_ok = (major == 8 && (minor == 6 || minor == 9)) || (major == 12 && minor == 0);
    return cc_ok && integrated == 0 && mp_count >= kKqpCudaMinSMs &&
           total_mem >= kKqpCudaMinVramBytes && smem_optin >= kKqpCudaMinSmemOptIn;
}

namespace kqp_cuda_detail {

inline bool card_ok(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> cache[64]{};
    const int st = cache[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 1;
#if STRATA_KQP_CUDA_HAS_RUNTIME
    cudaDeviceProp p{};
    const bool got = (cudaGetDeviceProperties(&p, dev) == cudaSuccess);
    if (!got) (void) cudaGetLastError();
    int optin = 0;
    const bool got_smem = got && (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess);
    if (!got_smem) (void) cudaGetLastError();
    const int maj = got ? strata::cc_major_of(p.major) : 0;
    const int min = got ? strata::cc_minor_of(p.minor) : 0;
    const int eff_optin = got_smem ? strata::smem_optin_of(optin) : 0;
    const bool ok = got && got_smem &&
                    kqp_cuda_card_props_ok(maj, min, p.integrated,
                                           static_cast<uint64_t>(p.totalGlobalMem),
                                           p.multiProcessorCount, eff_optin);
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, ok ? 1 : 2, std::memory_order_acq_rel)) {
        if (!ok && kqp_cuda_request().explicit_req) {
            std::fprintf(stderr,
                         "strata: STRATA_KQP_CUDA refused on device %d (%s, sm_%d%d, %d SMs, %.1f GiB, %d B opt-in smem, %s): "
                         "requires discrete CUDA sm_86 / sm_89 / sm_120 (>=%d SMs, >=7 GiB, >=96 KiB smem)\n",
                         dev, got ? p.name : "?", maj, min, got ? p.multiProcessorCount : 0,
                         got ? static_cast<double>(p.totalGlobalMem) / static_cast<double>(kKqpCudaGiB) : 0.0,
                         eff_optin, got && p.integrated ? "integrated" : "discrete", kKqpCudaMinSMs);
        }
    }
    return ok;
#else
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, 2, std::memory_order_acq_rel)) {
        if (kqp_cuda_request().explicit_req) {
            std::fprintf(stderr, "strata: STRATA_KQP_CUDA refused on device %d: non-CUDA backend\n", dev);
        }
    }
    return false;
#endif
}

inline int current_dev() {
#if STRATA_KQP_CUDA_HAS_RUNTIME
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return dev;
#else
    return -1;
#endif
}

}  // namespace kqp_cuda_detail

inline bool kqp_cuda_active_dev(int dev) {
    return kqp_cuda_request().mode > 0 && kqp_cuda_detail::card_ok(dev);
}

inline bool kqp_cuda_active() {
    if (kqp_cuda_request().mode <= 0) return false;
    return kqp_cuda_detail::card_ok(kqp_cuda_detail::current_dev());
}

inline bool kqp_cuda_exact() {
    return kqp_cuda_request().mode == 1 && kqp_cuda_detail::card_ok(kqp_cuda_detail::current_dev());
}

inline bool kqp_cuda_fast_dev(int dev) {
    return kqp_cuda_request().mode == 2 && kqp_cuda_detail::card_ok(dev);
}

inline bool kqp_cuda_fast() {
    if (kqp_cuda_request().mode != 2) return false;
    return kqp_cuda_detail::card_ok(kqp_cuda_detail::current_dev());
}

}  // namespace strata::core
