// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// gpu/q4k_fitq_imma_plan.h - Pure C++ host-side IMMA GEMM tile planner shared by gpu/q4k_fitq_imma.h
// and cross-backend unit tests (64-bit overflow-free ceiling division).

#pragma once

#include "../q4_fitq_scratch.h"

#include <cstddef>
#include <cstdint>

constexpr int     q4k_fitq_imma_gemm_str   = 20;  // non-repacked fallback stride (80 B/row)
constexpr int32_t q4k_fitq_imma_default_cu = 32;

#ifdef Q4_HD
Q4_HD
#else
inline
#endif
size_t q4k_fitq_imma_gemm_lds(int32_t bn) {
    // Double-buffered K-loop: 2 * (128 + bn) * 80 B:
    //   bn=64:  30,720 B; epilogue c_lds[64][128] int32 = 32,768 B -> 32,768 B (32 KiB)
    //   bn=128: 40,960 B; epilogue reuses 2 passes of c_lds[64][128] (32 KiB) -> 40,960 B (40 KiB)
    // Both fit within 48 KiB default SMEM (and CPU-emu 48 KiB limit).
    const size_t kloop = 2u * (size_t) (128 + bn) * (size_t) q4k_fitq_imma_gemm_str * sizeof(uint32_t);
    const size_t epi   = 64u * 128u * sizeof(int32_t);
    return kloop > epi ? kloop : epi;
}

// Choose BN = 128 (256 threads) vs BN = 64 (128 threads) from shape, unit count, and SMEM capacities.
inline int32_t q4k_fitq_imma_plan_bn(int32_t N, int32_t tn, const q4_gpu_caps * caps) {
    if (tn <= 64) {
        return 64;
    }
    const size_t lds128     = q4k_fitq_imma_gemm_lds(128);
    const size_t avail_smem =
        (caps != nullptr) ? (caps->smem_optin > caps->smem_per_block ? caps->smem_optin : caps->smem_per_block) : 49152u;
    if (avail_smem > 0u && avail_smem < lds128) {
        return 64;
    }
    if (caps != nullptr && caps->smem_per_sm > 0u && caps->smem_per_sm < lds128) {
        return 64;
    }
    const int64_t eff_cu  = (caps != nullptr && caps->n_cu > 0) ? (int64_t) caps->n_cu : (int64_t) q4k_fitq_imma_default_cu;
    const int64_t n_slabs = q4_fitq_cdiv_i64(N, 128);
    const int64_t n_t128  = q4_fitq_cdiv_i64(tn, 128);
    if (n_slabs <= 0 || n_t128 <= 0) {
        return 64;
    }
    return (n_slabs >= eff_cu || n_slabs * n_t128 >= eff_cu) ? 128 : 64;
}
