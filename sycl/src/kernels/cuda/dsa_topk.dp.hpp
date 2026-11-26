// src/kernels/cuda/dsa_topk.cuh - the DSA indexer's choice of the top pools in O(n_vis) (one block, 1024 threads).
//
// The order it writes is the one the O(n_vis^2) rank loop wrote (score descending, ties by the lower pool index), so
// the selected cells - and every result built on them - are unchanged; only the cost stops growing with the square of
// the context (at 30k tokens the old loop was ~56M comparisons per DSA layer per token, in one block).
//   1. a radix select (4 passes of 8 bits) over the scores' order-preserving uint32 keys finds the cut-off key - the
//      top-th largest - and how many of the keys equal to it are taken;
//   2. one pass in pool order (each thread a contiguous run, exclusive scans for the offsets) collects the winners:
//      every key above the cut-off and the first `need` equal to it - the lower indices, as the rank loop chose;
//   3. a bitonic sort of the <= 1024 winners, packed as (key << 32) | ~index, descending.
#pragma once

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

namespace maya::kernels::dsa {

// a float's order-preserving key: larger float, larger key (-0 is +0; the scores are never NaN)
__dpct_inline__ unsigned score_key(float f) {
    const unsigned u = sycl::bit_cast<unsigned int>(f == 0.0f ? 0.0f : f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// cells[r * kpool + m] = p * kpool + m for the top `top` pools p of sc[0, n_vis) in rank order; 1 <= top <= 1024,
// top <= n_vis, blockDim.x == 1024.  Every thread of the block must call it.  (static: each kernel file that includes
// this gets its own copy - an external symbol would be defined twice at link time)
/*
DPCT1110: The total declared local variable size in device function
select_top_pools exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
inline static void select_top_pools(const float *__restrict__ sc, int n_vis,
                                    int top, int kpool,
                                    int *__restrict__ cells) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int NT = 1024;
    /*
    DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is
    used to allocate group-local memory at the none kernel functor scope of a
    work-group data parallel kernel. You may need to adjust the code.
    */
    auto &s_hist =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned[256]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /*
    DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is
    used to allocate group-local memory at the none kernel functor scope of a
    work-group data parallel kernel. You may need to adjust the code.
    */
    auto &s_prefix =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_mask =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /*
    DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is
    used to allocate group-local memory at the none kernel functor scope of a
    work-group data parallel kernel. You may need to adjust the code.
    */
    auto &s_need = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /*
    DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is
    used to allocate group-local memory at the none kernel functor scope of a
    work-group data parallel kernel. You may need to adjust the code.
    */
    auto &s_gt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[NT]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_eq = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[NT]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /*
    DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is
    used to allocate group-local memory at the none kernel functor scope of a
    work-group data parallel kernel. You may need to adjust the code.
    */
    auto &s_win = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[NT]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2);
    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_need = top;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    // 1. the cut-off key, a byte at a time from the top
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) s_hist[tid] = 0u;
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        const unsigned prefix = s_prefix, mask = s_mask;
        for (int i = tid; i < n_vis; i += NT) {
            const unsigned k = score_key(sc[i]);
            if ((k & mask) == prefix) dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(
                &s_hist[(k >> shift) & 255u], 1u);
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (tid == 0) {
            int need = s_need;
            for (int b = 255; b >= 0; --b) {
                const int c = (int) s_hist[b];
                if (c >= need) {
                    s_prefix = prefix | ((unsigned) b << shift);
                    s_mask = mask | (255u << shift);
                    s_need = need;
                    break;
                }
                need -= c;
            }
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
    const unsigned cut = s_prefix;
    const int need_eq = s_need;
    // 2. the winners, in pool order
    const int chunk = (n_vis + NT - 1) / NT;
    const int lo = sycl::min(n_vis, tid * chunk),
              hi = sycl::min(n_vis, lo + chunk);
    int gt = 0, eq = 0;
    for (int i = lo; i < hi; ++i) {
        const unsigned k = score_key(sc[i]);
        gt += k > cut;
        eq += k == cut;
    }
    s_gt[tid] = gt;
    s_eq[tid] = eq;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int off = 1; off < NT; off <<= 1) {   // inclusive scans of both counts
        int a = 0, b = 0;
        if (tid >= off) {
            a = s_gt[tid - off];
            b = s_eq[tid - off];
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        s_gt[tid] += a;
        s_eq[tid] += b;
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
    const int n_gt = s_gt[NT - 1];   // == top - need_eq
    int og = s_gt[tid] - gt, oe = s_eq[tid] - eq;
    for (int i = lo; i < hi; ++i) {
        const unsigned k = score_key(sc[i]);
        const unsigned long long w = ((unsigned long long) k << 32) | (unsigned long long) (~(unsigned) i);
        if (k > cut) {
            s_win[og++] = w;
        } else if (k == cut) {
            if (oe < need_eq) s_win[n_gt + oe] = w;
            ++oe;
        }
    }
    // 3. descending bitonic sort, padded with the smallest value
    int n2 = 1;
    while (n2 < top) n2 <<= 1;
#pragma unroll
    for (int i = top + tid; i < n2; i += NT) s_win[i] = 0ull;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
#pragma unroll
    for (int size = 2; size <= n2; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < n2; i += NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const unsigned long long a = s_win[i], b = s_win[j];
                    if ((i & size) == 0 ? a < b : a > b) {
                        s_win[i] = b;
                        s_win[j] = a;
                    }
                }
            }
            /*
            DPCT1118: SYCL group functions and algorithms must be
            encountered in converged control flow. You may need to adjust the
            code.
            */
            /*
            DPCT1065: Consider replacing sycl::nd_item::barrier() with
            sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
            better performance if there is no access to global memory.
            */
            item_ct1.barrier();
        }
    for (int r = tid; r < top; r += NT) {
        const int p = (int) ~(unsigned) (s_win[r] & 0xffffffffull);
#pragma unroll
        for (int m = 0; m < kpool; ++m) cells[r * kpool + m] = p * kpool + m;
    }
}

}  // namespace maya::kernels::dsa
