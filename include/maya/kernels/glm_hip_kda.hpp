// include/maya/kernels/glm_hip_kda.hpp - HIP-only vectorized KDA prep + zero-spill multi-token KDA window.
#pragma once

#include "maya/kernels/glm_fast.hpp"

#include <cstddef>
#include <cuda_runtime.h>

namespace maya::kernels::glm_hip_kda {

#if defined(MAYA_USE_HIP)
bool enabled();
bool kda_prep(const glmf::KdaPrepArgs& a, cudaStream_t s);
bool kda_win(const glmf::KdaPrepArgs& a, const float* beta_raw, float* state, const float* norm_w, float eps,
             float* tmp, void* out_q8_1, size_t out_stride_bytes, int n_tok, cudaStream_t s);
#endif

} // namespace maya::kernels::glm_hip_kda
