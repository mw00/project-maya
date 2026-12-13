// include/maya/core/glm_ampere_safety.hpp - pure C++17 opt-out policies for GLM CUDA paths
// investigated in issue #1688 (default behavior unchanged on all GPUs).
#pragma once

#include <cstddef>
#include <cstdlib>

namespace maya::core {

// MAYA_GLM_PROMPT_DSA_HALF: allow the 16-pool 84,992 B shared-memory prompt DSA score kernel
// (HALF=true) on sm_80+ cards whose opt-in shared memory is below the 32-pool 117,760 B tile
// (RTX 30 / 40 / 50 with 99 KB opt-in smem). Default on; 0 keeps 99 KB cards on dsa_score +
// dsa_select while 164 KB data-centre cards still take the 32-pool kernel.
inline bool glm_prompt_dsa_half_allowed(const char* env_val) {
    if (env_val == nullptr || env_val[0] == '\0') return true;
    return std::atoi(env_val) != 0;
}

inline bool glm_prompt_dsa_device_ok(int major, size_t optin_smem, size_t full_need, size_t half_need,
                                     bool half_allowed) {
    if (major < 8) return false;
    const size_t need = half_allowed ? half_need : full_need;
    return optin_smem >= need;
}

// MAYA_GLM_HC_COOP_GRAPH: allow cudaLaunchCooperativeKernel(hc2/hc3) while a stream is being
// captured into a CUDA/HIP graph. Default unchanged: false on HIP (graph capture does not
// reliably support cooperative launches there), true on CUDA. Setting 0 on CUDA routes graph
// capture through the barrier-free hc_kernel while keeping KDA graphs and cooperative launches
// outside graph capture enabled.
inline bool glm_hc_coop_graph_allowed(bool is_hip, const char* env_val) {
    if (is_hip) return false;
    if (env_val == nullptr || env_val[0] == '\0') return true;
    return std::atoi(env_val) != 0;
}

}  // namespace maya::core
