#pragma once

#include <cstddef>

namespace maya::ds4 {

// Maximum per-block candidate capacity staged in topk_merge_kernel's dynamic shared memory
// (each entry holds one float value + one int position = 8 bytes).
constexpr int kTopkMergeCapMax = 8192;
constexpr int kTopkMergeStaticReserveBytes = 4096;

// Compute the per-block dynamic shared memory candidate capacity for topk_merge_kernel:
//   - block_slm_bytes: hardware per-block shared/local memory limit (opt-in on CUDA/HIP,
//     local_mem_size on SYCL). Reserves kTopkMergeStaticReserveBytes for static __shared__ arrays.
//   - dyn_cap_bytes: optional hard upper bound on dynamic shared memory per launch
//     (MAYA_SYCL_DYN_SHARED_BYTES on SYCL; 0 = no separate compile-time dynamic cap).
// Always returns a multiple of 32; when dyn_cap_bytes > 0, guarantees cap * 8 <= dyn_cap_bytes.
inline int topk_merge_cap_for(size_t block_slm_bytes, size_t dyn_cap_bytes = 0) {
    size_t avail = block_slm_bytes > (size_t) kTopkMergeStaticReserveBytes
                       ? block_slm_bytes - (size_t) kTopkMergeStaticReserveBytes
                       : (size_t) 0;
    if (dyn_cap_bytes > 0 && avail > dyn_cap_bytes) avail = dyn_cap_bytes;
    int cap = (int) ((avail / 8u) & ~(size_t) 31u);
    if (cap > kTopkMergeCapMax) cap = kTopkMergeCapMax;
    int min_cap = 1024;
    if (dyn_cap_bytes > 0) {
        const int max_by_dyn = (int) ((dyn_cap_bytes / 8u) & ~(size_t) 31u);
        if (min_cap > max_by_dyn) min_cap = max_by_dyn;
    }
    if (cap < min_cap) cap = min_cap;
    return cap;
}

inline size_t topk_merge_smem_bytes(int cap) { return (size_t) cap * 8u; }

}  // namespace maya::ds4
