// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_topp.cu - CUDA / HIP entry points and host launcher for the exact GPU
// nucleus / top-p sampler (gpu/q4k_topp.h, F31).

#include "q4_gpu.h"
#include "q4g_topp.h"

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)

#include "q4k_topp.h"

#include <cmath>

namespace {

constexpr int     q4g_topp_nt        = 256;
constexpr int32_t q4g_topp_max_vocab = 1 << 23;

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_topp_sample_entry(const q4a_topp a, double sT) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_topp_sample<NT>(q4_item(), lds, a, sT);
}

}  // namespace

void q4g_topp_check() {
    q4g_check_kernel(&q4k_topp_sample_entry<q4g_topp_nt>, q4g_topp_nt, "q4k_topp_sample");
}

bool q4g_topp_sample(void * stream, const q4a_topp & a) {
    if (a.logits == nullptr || a.out_token == nullptr || a.n_vocab < 1 || a.n_vocab > q4g_topp_max_vocab) {
        return false;
    }
    if (std::isnan(a.temperature) || std::isnan(a.top_p) || std::isnan(a.min_p)) {
        return false;
    }
    constexpr double kLog2e = 1.4426950408889634;
    const double     sT     = (a.temperature > 0.0f) ? (kLog2e / static_cast<double>(a.temperature)) : 0.0;
    q4g_stream_t     s      = static_cast<q4g_stream_t>(stream);
    void (*k)(const q4a_topp, double) = &q4k_topp_sample_entry<q4g_topp_nt>;
    Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4g_topp_nt), q4k_topp_lds_bytes(q4g_topp_nt), s, a, sT);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
}

#else

void q4g_topp_check() {}

bool q4g_topp_sample(void *, const q4a_topp &) {
    return false;
}

#endif
