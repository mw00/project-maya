#pragma once

#include <cstddef>

namespace maya::ds4 {

inline bool index_all_requested(const char* value) {
    return value && value[0] == '1' && value[1] == '\0';
}

// For an ordinary, unmapped row, topk_kernel writes [0, n) when k >= n.
// Return zero unless both the keys and their candidate blocks fit in full.
inline int index_all_blocks(int n, int k, int planned, int block_size, int block_limit) {
    if (n <= 0 || n > 512 || k != n || planned != n || block_size <= 0) return 0;
    const int blocks = 1 + (n - 1) / block_size;
    return blocks <= block_limit ? blocks : 0;
}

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

struct TopkMergeCapPlan {
    int cap;                // chosen dynamic shared memory candidate capacity
    size_t max_dyn_bytes;   // dynamic shared memory headroom (block_slm_bytes - static_shared)
    bool need_optin_attr;   // whether cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, ...) is needed
};

// Plan topk_merge_kernel's dynamic shared memory capacity using the hardware per-block limit and the kernel's
// actual static shared memory usage (attr.sharedSizeBytes). On AMD HIP, LDS is a unified pool without CUDA's
// L1/SMEM opt-in carveout, so skip cudaFuncSetAttribute whenever the chosen dynamic LDS fits inside max_dyn.
inline TopkMergeCapPlan plan_topk_merge_cap(size_t block_slm_bytes, size_t static_shared_bytes, bool is_hip_amd,
                                            size_t dyn_cap_bytes = 0) {
    const size_t reserve = static_shared_bytes > 0 ? static_shared_bytes : (size_t) kTopkMergeStaticReserveBytes;
    const size_t max_dyn = block_slm_bytes > reserve ? block_slm_bytes - reserve : (size_t) 0;
    size_t effective_dyn = dyn_cap_bytes;
    if (max_dyn > 0 && (effective_dyn == 0 || max_dyn < effective_dyn)) effective_dyn = max_dyn;
    const int cap = topk_merge_cap_for(block_slm_bytes, effective_dyn);
    const bool need_attr = !(is_hip_amd && max_dyn > 0 && topk_merge_smem_bytes(cap) <= max_dyn);
    return TopkMergeCapPlan{cap, max_dyn, need_attr};
}

// Compute an aligned fallback capacity from max_dyn_bytes when cudaFuncSetAttribute fails on CUDA, avoiding a
// jump straight down to 4096 when the device can still hold a larger dynamic shared memory window.
inline int topk_merge_step_down_cap(size_t max_dyn_bytes, int current_cap, int align = 256) {
    const size_t mask = align > 1 ? (size_t) (align - 1) : (size_t) 0;
    int stepped = (int) ((max_dyn_bytes / 8u) & ~mask);
    if (stepped > kTopkMergeCapMax) stepped = kTopkMergeCapMax;
    if (current_cap > 0 && stepped > current_cap) stepped = current_cap;
    if (stepped < 1024) {
        const int max_by_dyn = (int) ((max_dyn_bytes / 8u) & ~(size_t) 31u);
        stepped = max_by_dyn < 1024 ? max_by_dyn : 1024;
    }
    return stepped > 0 ? stepped : 1024;
}

}  // namespace maya::ds4
