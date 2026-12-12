#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
// src/kernels/cuda/glmd_had.cuh - the 128-point Walsh-Hadamard rotation of the
// glm-dsa indexer (glm-dsa B14.11).
//
// MAYA_GLM_IDX_HADAMARD=1 (read once, by the state carve:
// GlmStateLayout::ik_had) rotates every index key after its rope, before the
// cache store, and every indexer query head after its rope.  H is orthonormal
// and symmetric (H H = I), so (H q) . (H k) = q . k and the scores are those of
// the unrotated pair in exact arithmetic; what changes is the FP16 key store: a
// key whose energy sits in a few outlier channels is spread over all idx_dim
// channels, so no channel overflows FP16 (65504) or falls into its subnormal
// range, and fewer near-tie selections flip (ik_llama.cpp
// build_deepseek2.cpp:445-455 applies the same rotation, ggml_hadamard over
// head_size).
//
// The transform is ik's fast_ht (iqk_cpu_ops.cpp): in-place butterflies x' = x
// + y, y' = x - y for h = 1, 2, .., n/2, then one multiply by the float product
// of log2(n) factors 0.707106781f.  Every butterfly is the same pair of IEEE
// operations on the host and the device, so the CPU twin and the kernels write
// the same bits.
//
// Host + device, no CUDA types: the CPU twins include it too.  n is a power of
// two, 2 <= n <= 512.
#pragma once

#if defined(SYCL_LANGUAGE_VERSION) || defined(__HIPCC__)
#define GLMD_HAD_HD __dpct_inline__
#else
#define GLMD_HAD_HD inline
#endif

namespace glmd {

/// A Hadamard length the kernels serve: a power of two in [2, 512] (GLM-5.3 idx_key 128).
GLMD_HAD_HD bool had_len_ok(int n) { return n >= 2 && n <= 512 && (n & (n - 1)) == 0; }

/// The orthonormal scale of an n-point transform: 0.707106781f multiplied log2(n) times, in float (ik's order).
GLMD_HAD_HD float had_scale(int n) {
    float s = 1.0f;
#pragma unroll
    for (int h = 1; h < n; h <<= 1) s *= 0.707106781f;
    return s;
}

/// The serial transform (the CPU twins; a device thread may call it on a private row).
GLMD_HAD_HD void had_row(float* x, int n) {
#pragma unroll
    for (int h = 1; h < n; h <<= 1)
#pragma unroll
        for (int i = 0; i < n; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
    const float s = had_scale(n);
#pragma unroll
    for (int i = 0; i < n; ++i) x[i] *= s;
}

#if defined(SYCL_LANGUAGE_VERSION) || defined(__HIPCC__)
/// The block-wide transform of s[0, n) in shared memory: every thread of the block calls it (it synchronises).
/// The butterflies of one stage are independent, so a thread per pair gives the serial result exactly.
__dpct_inline__ void had_block(float *s, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    for (int h = 1; h < n; h <<= 1) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        for (int i = item_ct1.get_local_id(2); i < n / 2;
             i += item_ct1.get_local_range(2)) {
            const int j = (i / h) * 2 * h + (i % h);
            const float a = s[j], b = s[j + h];
            s[j] = a + b;
            s[j + h] = a - b;
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float sc = had_scale(n);
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < n;
         i += item_ct1.get_local_range(2)) s[i] *= sc;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
}

/// Rotate `heads` rows of n floats per token in place: row (h, t) at x + t * t_stride + h * n.  Grid (heads, T),
/// any block size; dynamic shared memory n floats.
__dpct_inline__ static void had_rows_kernel(float *__restrict__ x, int n,
                                            long long t_stride,
                                            uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto s_had = (float *)dpct_local;
    float *row = x + (long long)item_ct1.get_group(1) * t_stride +
                 (long long)item_ct1.get_group(2) * n;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < n;
         i += item_ct1.get_local_range(2)) s_had[i] = row[i];
    had_block(s_had, n);
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < n;
         i += item_ct1.get_local_range(2)) row[i] = s_had[i];
}
#endif

}  // namespace glmd

#undef GLMD_HAD_HD
