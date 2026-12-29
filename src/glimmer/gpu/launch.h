/* SPDX-License-Identifier: MIT */
// a kernel file's launch helpers, one definition for every file: an elementwise kernel's block and the grid for n
// threads' work, the stream a C caller hands over, a launch's error
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace launches {

constexpr int kThreads = 256;
// HIP/CUDA gridDim.y ceiling: keep the contiguous inner axis in blockIdx.x (avoiding power-of-2
// token-stride L2/DRAM conflicts) and grid-stride blockIdx.y when tokens exceed 65535.
constexpr uint32_t kMaxGridY = 65535u;

inline bool grid_ok(uint64_t n) { return n > 0 && (n - 1) / kThreads < 0xffffffffull; }
inline unsigned grid(uint64_t n) { return n ? (unsigned) ((n - 1) / kThreads + 1) : 0u; }
inline uint32_t grid_y(uint32_t n) { return n < kMaxGridY ? n : kMaxGridY; }
inline bool eps_ok(float eps) { return std::isfinite(eps) && eps >= 0.0f; }
inline bool pos_finite(float x) { return std::isfinite(x) && x > 0.0f; }
inline bool a16(const void* p) { return ((uintptr_t) p & 15u) == 0u; }
inline cudaStream_t st(void* s) { return (cudaStream_t) s; }
inline bool ok() { return cudaGetLastError() == cudaSuccess; }

}  // namespace launches
