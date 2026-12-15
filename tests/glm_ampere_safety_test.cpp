// tests/glm_ampere_safety_test.cpp - host-only tests for GLM Ampere safety opt-out policies (#1688).
#include "maya/core/glm_ampere_safety.hpp"

#include <cstdio>
#include <cstdlib>

using maya::core::glm_hc_coop_graph_allowed;
using maya::core::glm_prompt_dsa_device_ok;
using maya::core::glm_prompt_dsa_half_allowed;

static int fails = 0;

static void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++fails;
    }
}

int main() {
    // 1. MAYA_GLM_PROMPT_DSA_HALF parsing (default unchanged: true)
    check(glm_prompt_dsa_half_allowed(nullptr) == true, "half_allowed unset -> true");
    check(glm_prompt_dsa_half_allowed("") == true, "half_allowed empty -> true");
    check(glm_prompt_dsa_half_allowed("1") == true, "half_allowed 1 -> true");
    check(glm_prompt_dsa_half_allowed("0") == false, "half_allowed 0 -> false");

    // 2. Prompt DSA device_ok gate (99 KB sm_86 vs 164 KB sm_80 vs sm_70)
    constexpr size_t kFullNeed = 117760;   // score_smem(false)
    constexpr size_t kHalfNeed = 84992;    // score_smem(true)
    constexpr size_t kSmem99K = 101376;    // RTX 3090 Ti / sm_86 opt-in
    constexpr size_t kSmem164K = 166912;   // A100 / sm_80 opt-in

    check(glm_prompt_dsa_device_ok(7, kSmem99K, kFullNeed, kHalfNeed, true) == false, "sm_70 always rejected");
    check(glm_prompt_dsa_device_ok(8, kSmem99K, kFullNeed, kHalfNeed, true) == true,
          "sm_86 99KB accepted when half allowed");
    check(glm_prompt_dsa_device_ok(8, kSmem99K, kFullNeed, kHalfNeed, false) == false,
          "sm_86 99KB rejected when MAYA_GLM_PROMPT_DSA_HALF=0");
    check(glm_prompt_dsa_device_ok(8, kSmem164K, kFullNeed, kHalfNeed, false) == true,
          "sm_80 164KB still accepted when MAYA_GLM_PROMPT_DSA_HALF=0");
    check(glm_prompt_dsa_device_ok(8, kSmem164K, kFullNeed, kHalfNeed, true) == true,
          "sm_80 164KB accepted when half allowed");
    check(glm_prompt_dsa_device_ok(8, 49152, kFullNeed, kHalfNeed, true) == false,
          "sm_8x 48KB rejected even when half allowed");

    // 3. MAYA_GLM_HC_COOP_GRAPH parsing (default unchanged: true on CUDA, false on HIP)
    check(glm_hc_coop_graph_allowed(false, nullptr) == true, "CUDA unset -> true");
    check(glm_hc_coop_graph_allowed(false, "") == true, "CUDA empty -> true");
    check(glm_hc_coop_graph_allowed(false, "1") == true, "CUDA 1 -> true");
    check(glm_hc_coop_graph_allowed(false, "0") == false, "CUDA 0 -> false");
    check(glm_hc_coop_graph_allowed(true, nullptr) == false, "HIP unset -> false");
    check(glm_hc_coop_graph_allowed(true, "1") == false, "HIP 1 -> still false");
    check(glm_hc_coop_graph_allowed(true, "0") == false, "HIP 0 -> false");

    if (fails != 0) {
        std::fprintf(stderr, "glm_ampere_safety_test: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("glm_ampere_safety_test: PASS\n");
    return 0;
}
