// include/maya/kernels/glm_hip_down.hpp - HIP-only zero-idle-warp RDNA3 MoE kernels (T=1 & T=2..4 dedup).
#pragma once

#include "maya/kernels/glm_fast.hpp"

#include <cstddef>
#include <cuda_runtime.h>

namespace maya::kernels::glm_hip_down {

#if defined(MAYA_USE_HIP)
bool enabled();
bool dedup_enabled();
bool supported(int d_type, int n_embd, int n_ff);
bool moe_down(int d_type, const glmf::MoeDev& d, int k, int n_embd, int n_ff, size_t down_off,
              const void* hq, const float* sh_out, float* out, cudaStream_t s);
bool moe_down_multi(int d_type, const glmf::MoeDev& d, int k, int n_embd, int n_ff, size_t down_off,
                    const void* hq, const float* sh_out, float* out, cudaStream_t s);
// Deduped IQ2_XXS gate/up for multi-token verify windows (T=2..4, sh_down==nullptr, e.g. Halo helper).
bool moe_gate_up_dedup(int gu_type, const glmf::MoeDev& d, int k, int n_embd, int n_ff, float limit,
                       const void* xq, void* hq, cudaStream_t s);
#endif

} // namespace maya::kernels::glm_hip_down
