// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// sycl/q4s_fitq_xmx_plan.h - Pure C++ host-side XMX tile planners shared by sycl/q4s_fitq_xmx.h
// and cross-backend unit tests (64-bit overflow-free ceiling division).

#pragma once

#include "../q4_fitq_scratch.h"

#include <cstdint>

constexpr int q4k_fitq_xmx_bm = 128;  // 1 full rot_out=128 slab (8 strips of 16)

inline int32_t q4s_fitq_xmx_pick_bn(int32_t N, int32_t tn, bool grouped, const q4_gpu_caps * caps) {
    if (grouped) {
        return 64;  // grouped tiles carry up to 64 slots each
    }
    if (tn <= 32) {
        return 32;
    }
    const int64_t  n_m    = q4_fitq_cdiv_i64(N, q4k_fitq_xmx_bm);
    const int64_t  n_t64  = q4_fitq_cdiv_i64(tn, 64);
    const int32_t  eff_cu = q4_fitq_eff_cu(caps);
    const uint64_t lim    = static_cast<uint64_t>(eff_cu) * 2ull;
    if (n_m <= 0 || n_t64 <= 0) {
        return 32;
    }
    if (static_cast<uint64_t>(n_m) < lim &&
        static_cast<uint64_t>(n_m) * static_cast<uint64_t>(n_t64) < lim) {
        return 32;
    }
    return 64;
}

inline int32_t q4s_fitq_xmx_dense_pick_bn(int32_t N, int32_t tn, const q4_gpu_caps * caps) {
    if (tn <= 64) {
        return 64;
    }
    const int64_t  n_m    = q4_fitq_cdiv_i64(N, q4k_fitq_xmx_bm);
    const int64_t  n_t128 = q4_fitq_cdiv_i64(tn, 128);
    const int32_t  eff_cu = q4_fitq_eff_cu(caps);
    const uint64_t lim    = static_cast<uint64_t>(eff_cu) * 2ull;
    if (n_m <= 0 || n_t128 <= 0) {
        return 64;
    }
    if (static_cast<uint64_t>(n_m) >= lim ||
        static_cast<uint64_t>(n_m) * static_cast<uint64_t>(n_t128) >= lim) {
        return 128;
    }
    return 64;
}
