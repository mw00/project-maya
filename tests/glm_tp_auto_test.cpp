// Host-only unit test for automatic Volta sm_70 TP=3 selection (glm_auto_tp_select).
#include "maya/core/glm_tp_auto.hpp"

#include <cstdio>
#include <vector>

using maya::core::GlmAutoTpDecision;
using maya::core::GlmAutoTpDev;
using maya::core::GlmAutoTpInput;
using maya::core::glm_auto_tp_select;

static int fails = 0;

static void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

static GlmAutoTpInput base_3xv100_off() {
    GlmAutoTpInput in;
    in.no_mtp = true;
    in.no_spec = true;
    in.model_has_mtp = true;
    in.v100_compiled = true;
    in.model_tp_eligible = true;
    in.p2p_ok = true;
    in.plan_fits = true;
    const uint64_t gb32 = 32ull * 1024ull * 1024ull * 1024ull;
    in.devs = {
        {0, 7, 0, gb32, gb32, "Tesla V100-PCIE-32GB"},
        {1, 7, 0, gb32, gb32, "Tesla V100-PCIE-32GB"},
        {2, 7, 0, gb32, gb32, "Tesla V100-PCIE-32GB"},
    };
    return in;
}

int main() {
    // 1. Auto-selects TP=3 on 3x V100 when drafting is off and model fits
    {
        auto in = base_3xv100_off();
        auto d = glm_auto_tp_select(in);
        expect(d.use_tp && !d.forced && d.devs == std::vector<int>{0, 1, 2}, "3x V100 drafting off -> auto TP=3");
    }
    // 2. Also auto-selects when only NO_SPEC is set, or model has no MTP
    {
        auto in = base_3xv100_off();
        in.no_mtp = false;
        in.no_spec = true;
        expect(glm_auto_tp_select(in).use_tp, "3x V100 NO_SPEC=1 -> auto TP=3");
        in.no_spec = false;
        in.model_has_mtp = false;
        expect(glm_auto_tp_select(in).use_tp, "3x V100 model without MTP -> auto TP=3");
    }
    // 3. 4x V100 drafting off -> auto TP=4
    {
        auto in = base_3xv100_off();
        in.devs.push_back({3, 7, 0, in.devs[0].total_bytes, in.devs[0].free_bytes, "Tesla V100-PCIE-32GB"});
        auto d = glm_auto_tp_select(in);
        expect(d.use_tp && !d.forced && d.devs == std::vector<int>{0, 1, 2, 3}, "4x V100 drafting off -> auto TP=4");
    }
    // 4. Drafting ON (MTP default) stays on layer split
    {
        auto in = base_3xv100_off();
        in.no_mtp = false;
        in.no_spec = false;
        in.model_has_mtp = true;
        expect(!glm_auto_tp_select(in).use_tp, "3x V100 MTP drafting on -> layer split");
    }
    // 5. DFlash2 drafting ON stays on layer split (even though DFlash sets NO_MTP=1)
    {
        auto in = base_3xv100_off();
        in.has_dflash = true;
        expect(!glm_auto_tp_select(in).use_tp, "3x V100 DFlash2 on -> layer split");
    }
    // 6. MAYA_GLM_TP=1 or 0 disables auto TP
    {
        auto in = base_3xv100_off();
        in.env_tp = "1";
        expect(!glm_auto_tp_select(in).use_tp, "MAYA_GLM_TP=1 disables auto TP");
        in.env_tp = "0";
        expect(!glm_auto_tp_select(in).use_tp, "MAYA_GLM_TP=0 disables auto TP");
    }
    // 7. MAYA_GLM_TP=3 still forces TP=3 even with drafting on or non-Volta GPUs
    {
        auto in = base_3xv100_off();
        in.no_mtp = false;
        in.no_spec = false;
        in.v100_compiled = false;
        in.devs[0].major = 8; in.devs[0].minor = 9;
        in.env_tp = "3";
        auto d = glm_auto_tp_select(in);
        expect(d.use_tp && d.forced && d.devs == std::vector<int>{0, 1, 2}, "MAYA_GLM_TP=3 still forces TP=3");
    }
    // 8. Fewer than 3 V100s stays on layer split
    {
        auto in = base_3xv100_off();
        in.devs.pop_back();
        expect(!glm_auto_tp_select(in).use_tp, "2x V100 stays on layer split");
    }
    // 9. Non-Volta GPUs (Turing sm_75, Ampere sm_86, Ada sm_89, Blackwell sm_120, Pascal sm_60) stay unchanged
    for (const auto cc : std::vector<std::pair<int, int>>{{7, 5}, {8, 0}, {8, 6}, {8, 9}, {9, 0}, {12, 0}, {6, 0}}) {
        auto in = base_3xv100_off();
        for (auto& d : in.devs) { d.major = cc.first; d.minor = cc.second; d.name = "RTX"; }
        expect(!glm_auto_tp_select(in).use_tp, "non-Volta GPU stays on layer split");
    }
    // 10. Mixed 3x V100 + 1x Quadro P400 (sm_61) stays unchanged
    {
        auto in = base_3xv100_off();
        in.devs.push_back({3, 6, 1, 2ull << 30, 2ull << 30, "Quadro P400"});
        expect(!glm_auto_tp_select(in).use_tp, "mixed V100 + P400 stays on layer split");
    }
    // 11. Non-Volta build (v100_compiled=false, e.g., RTX-only/HIP/SYCL) stays unchanged
    {
        auto in = base_3xv100_off();
        in.v100_compiled = false;
        expect(!glm_auto_tp_select(in).use_tp, "non-Volta build stays on layer split");
    }
    // 12. Explicit layer split, helper, ineligible model, no P2P, or does not fit -> stays on layer split
    {
        auto in = base_3xv100_off();
        in.env_split = "17,31";
        expect(!glm_auto_tp_select(in).use_tp, "explicit MAYA_GLM_SPLIT stays on layer split");
        in.env_split = "0";
        expect(!glm_auto_tp_select(in).use_tp, "MAYA_GLM_SPLIT=0 stays on 1 GPU");
        in.env_split = "auto";
        expect(glm_auto_tp_select(in).use_tp, "MAYA_GLM_SPLIT=auto allows auto TP");
        in.has_helper = true;
        expect(!glm_auto_tp_select(in).use_tp, "expert helper disables auto TP");
        in.has_helper = false;
        in.model_tp_eligible = false;
        expect(!glm_auto_tp_select(in).use_tp, "ineligible model disables auto TP");
        in.model_tp_eligible = true;
        in.p2p_ok = false;
        expect(!glm_auto_tp_select(in).use_tp, "no P2P disables auto TP");
        in.p2p_ok = true;
        in.plan_fits = false;
        expect(!glm_auto_tp_select(in).use_tp, "does not fit disables auto TP");
    }
    if (fails == 0) std::puts("glm_tp_auto_test: PASS (all 12 groups)");
    return fails == 0 ? 0 : 1;
}
