// include/maya/kernels/glm_hip_hc.hpp - HIP-only 2-pass barrier-free hyper-connections (HIP-graph capturable).
#pragma once

#include "maya/kernels/glm_fast.hpp"

#include <cuda_runtime.h>

namespace maya::kernels::glm_hip_hc {

#if defined(MAYA_USE_HIP)
bool enabled();
bool hc(const glmf::HcArgs& a, cudaStream_t s);
bool hc_rows(const glmf::HcArgs* a, int n, cudaStream_t s);
#endif

} // namespace maya::kernels::glm_hip_hc
