/* SPDX-License-Identifier: MIT */
// Shared paged-KV address translation helpers (power-of-two page sizes)
#pragma once
#include <bit>
#include <cstdint>

namespace paged {

__host__ __device__ inline bool is_pow2(uint32_t x) { return x && (x & (x - 1u)) == 0; }
__host__ __device__ inline uint32_t ctz_u32(uint32_t x) {
  if (!x) return 0u;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
  return (uint32_t) (__ffs((int) x) - 1);
#else
  return (uint32_t) std::countr_zero(x);
#endif
}

__device__ inline uint64_t phys_row(uint32_t idx, const int32_t* bt, uint32_t shift) {
  return bt ? (((uint64_t) (uint32_t) bt[idx >> shift] << shift) + (idx & ((1u << shift) - 1u))) : (uint64_t) idx;
}

}  // namespace paged
