// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// sycl/q4s_k2_xmx.h - SYCL Xe2+ FP16 XMX shared (non-FITQ) prompt kernels behind MAYA_Q4_GPU_KERNELS2
// (auto = on for FITQ models, off for GGUF models; never active under --repeatable):
//   1. q4s_k2_gdn_wy: C=64 chunk-form WY Gated DeltaNet prefill using 1-pass scaled FP16 XMX (8x16x16 -> FP32)
//      with L2-hot FP16 staging and direct Xe2 2D-block global loads.
// All eligibility checks use runtime capability probing (sycl::is_compatible + matrix_combinations + smem_per_block).

#pragma once

#include "../gpu/q4_gpu.h"
#include "../gpu/q4a_attn.h"
#include "../gpu/q4a_gdn.h"
#include "../q4_gpu_caps.h"
#include "q4s_ctx.h"

#include <cstddef>

#if defined(Q4_SYCL_HAS_XMX) || defined(Q4_SYCL_XMX)

bool   q4s_k2_gdn_wy_supported(sycl::queue & q, const q4a_gdn & a, const q4_gpu_caps * caps);
size_t q4s_k2_gdn_wy_bytes(const q4a_gdn & a, const q4_gpu_caps * caps);
void   q4s_k2_gdn_wy(sycl::queue & q, const q4a_gdn & a, void * scratch, size_t scratch_bytes,
                     const q4_gpu_caps * caps);

bool   q4s_k2_attn_pf_supported(sycl::queue & q, const q4a_attn & a, const q4_gpu_caps * caps);
void   q4s_k2_attn_pf(sycl::queue & q, const q4a_attn & a);

void q4s_k2_xmx_check(sycl::queue & q, const q4_gpu_caps * caps);

#else

inline bool   q4s_k2_gdn_wy_supported(sycl::queue &, const q4a_gdn &, const q4_gpu_caps *) { return false; }
inline size_t q4s_k2_gdn_wy_bytes(const q4a_gdn &, const q4_gpu_caps *) { return 0; }
inline void   q4s_k2_gdn_wy(sycl::queue &, const q4a_gdn &, void *, size_t, const q4_gpu_caps *) {
    throw q4::error("q4s_k2_gdn_wy: not built for Xe2+ XMX");
}
inline bool   q4s_k2_attn_pf_supported(sycl::queue &, const q4a_attn &, const q4_gpu_caps *) { return false; }
inline void   q4s_k2_attn_pf(sycl::queue &, const q4a_attn &) {
    throw q4::error("q4s_k2_attn_pf: not built for Xe2+ XMX");
}
inline void q4s_k2_xmx_check(sycl::queue &, const q4_gpu_caps *) {}

#endif
