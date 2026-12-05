// own_only_switches (include/strata/prefill/own_only_switches.hpp): the opt-in fused-kernel switches a build without MMQ turns on by default.  No GPU, no model.
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "maya/qwen/prefill/own_only_switches.hpp"

using maya::qwen::prefill::own_only_default_switches;
using maya::qwen::prefill::own_only_switch_on;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // CUDA: the list the build had before the Q2_0 kernel joined, in its order, then the Q2_0 / Q2_0 switch last
    const std::vector<std::string> cuda_before = {"MAYA_PF_FUSED", "MAYA_PF_FUSED_Q50", "MAYA_PF_FUSED_Q8D", "MAYA_PF_FUSED_Q8GU",
                                                  "MAYA_PF_FUSED_Q6K", "MAYA_PF_FUSED_KQ", "MAYA_PF_FUSED_TQ", "MAYA_PF_FUSED_SM75"};
    const auto cuda = own_only_default_switches(false);
    CHECK(cuda.size() == cuda_before.size() + 1);
    for (size_t i = 0; i < cuda_before.size() && i < cuda.size(); ++i) CHECK(cuda_before[i] == cuda[i]);
    CHECK(own_only_switch_on("MAYA_PF_FUSED_Q2N", false));
    // HIP: unchanged (the gfx12 Q2_0 kernel is a default of its own there); no Turing switch, no Q2N
    const std::vector<std::string> hip_before = {"MAYA_PF_FUSED", "MAYA_PF_FUSED_Q50", "MAYA_PF_FUSED_Q8D", "MAYA_PF_FUSED_Q8GU",
                                                 "MAYA_PF_FUSED_Q6K", "MAYA_PF_FUSED_KQ", "MAYA_PF_FUSED_TQ"};
    const auto hip = own_only_default_switches(true);
    CHECK(hip.size() == hip_before.size());
    for (size_t i = 0; i < hip_before.size() && i < hip.size(); ++i) CHECK(hip_before[i] == hip[i]);
    CHECK(!own_only_switch_on("MAYA_PF_FUSED_Q2N", true));
    CHECK(!own_only_switch_on("MAYA_PF_FUSED_SM75", true));
    CHECK(own_only_switch_on("MAYA_PF_FUSED_SM75", false));
    // names that are not in the list stay off (the other opt-ins of the kernels are not defaults)
    CHECK(!own_only_switch_on("MAYA_PF_FUSED_SM86", false));
    CHECK(!own_only_switch_on("MAYA_PF_FUSED_IQ2S", false));
    CHECK(!own_only_switch_on("", false));
    // no name twice
    for (size_t i = 0; i < cuda.size(); ++i)
        for (size_t j = i + 1; j < cuda.size(); ++j) CHECK(std::strcmp(cuda[i], cuda[j]) != 0);
    // the recorder: a fake environment; a name that was there before the initialiser ran is the user's and is not recorded, the others are set and recorded in list order
    {
        std::vector<std::pair<std::string, std::string>> env;   // name -> value
        const auto get = [&](const char* k) -> const char* {
            for (const auto& kv : env)
                if (kv.first == k) return kv.second.c_str();
            return nullptr;
        };
        const auto set = [&](const char* k) { env.emplace_back(k, "1"); };
        std::vector<std::string> rec;
        env.emplace_back("MAYA_PF_FUSED_Q8D", "0");   // the user named one of them (their way back)
        maya::qwen::prefill::own_only_apply_defaults(false, get, set, rec);
        CHECK(rec.size() == cuda.size() - 1);
        CHECK(!maya::qwen::prefill::own_only_set_by_build("MAYA_PF_FUSED_Q8D", rec));
        CHECK(std::string(get("MAYA_PF_FUSED_Q8D")) == "0");        // kept
        CHECK(maya::qwen::prefill::own_only_set_by_build("MAYA_PF_FUSED", rec));
        CHECK(std::string(get("MAYA_PF_FUSED")) == "1");
        CHECK(maya::qwen::prefill::own_only_set_by_build("MAYA_PF_FUSED_Q2N", rec));
        // "named by the user" (what the small-card rule reads): the build's own STRATA_PF_FUSED=1 is not, the same text from the user is, "" is neither
        CHECK(!maya::qwen::prefill::own_only_user_named("MAYA_PF_FUSED", get("MAYA_PF_FUSED"), rec));
        CHECK(maya::qwen::prefill::own_only_user_named("MAYA_PF_FUSED_Q8D", get("MAYA_PF_FUSED_Q8D"), rec));
        CHECK(!maya::qwen::prefill::own_only_user_named("MAYA_PF_FUSED", nullptr, rec));
        CHECK(!maya::qwen::prefill::own_only_user_named("MAYA_PF_FUSED_Q8D", "", rec));
        // a user who set STRATA_PF_FUSED itself (either value) before the initialiser: not recorded, so still the user's
        for (const char* v : {"1", "0"}) {
            env.clear();
            rec.clear();
            env.emplace_back("MAYA_PF_FUSED", v);
            maya::qwen::prefill::own_only_apply_defaults(false, get, set, rec);
            CHECK(!maya::qwen::prefill::own_only_set_by_build("MAYA_PF_FUSED", rec));
            CHECK(maya::qwen::prefill::own_only_user_named("MAYA_PF_FUSED", get("MAYA_PF_FUSED"), rec));
            CHECK(std::string(get("MAYA_PF_FUSED")) == v);
        }
        // nothing set: every name of the list is the build's; the HIP list is shorter
        env.clear();
        rec.clear();
        maya::qwen::prefill::own_only_apply_defaults(true, get, set, rec);
        CHECK(rec.size() == hip.size());
        CHECK(maya::qwen::prefill::own_only_set_by_build("MAYA_PF_FUSED", rec));
        CHECK(!maya::qwen::prefill::own_only_set_by_build("MAYA_PF_FUSED_SM75", rec));
        // the process-wide list is empty until the engine's initialiser (a binary that does not link prefill.cpp) runs
        CHECK(maya::qwen::prefill::own_only_recorded().empty());
        CHECK(!maya::qwen::prefill::own_only_user_named("MAYA_PF_FUSED", nullptr));
        CHECK(maya::qwen::prefill::own_only_user_named("MAYA_PF_FUSED", "1"));   // no record: the user's
        CHECK(!maya::qwen::prefill::own_only_build());                              // not an engine without MMQ until its initialiser says so
        maya::qwen::prefill::own_only_build_flag() = true;
        CHECK(maya::qwen::prefill::own_only_build());
    }
    // TUNE-0216: the Qwen3.6 engine's two entries see the same fused switches on a CUDA card.  `strata --model`: prefill.cpp's start-up list
    // (own_only_apply_defaults), then run()'s own (q36_entry_switches, set when unset); the standalone strata-q36: run()'s only.  Every switch the
    // fused decision of a Turing (and any CUDA) card reads must end up with the same value on both, in a build without MMQ and with it.
    {
        auto entry_env = [](bool via_strata, bool mmq_built) {
            std::vector<std::pair<std::string, std::string>> env;
            auto get = [&](const char* k) -> const char* {
                for (const auto& kv : env) if (kv.first == k) return kv.second.c_str();
                return nullptr;
            };
            auto set1 = [&](const char* k) { if (!get(k)) env.push_back({k, "1"}); };
            std::vector<std::string> rec;
            if (via_strata && !mmq_built) maya::qwen::prefill::own_only_apply_defaults(false, get, set1, rec);
            for (const char* k : maya::qwen::prefill::q36_entry_switches(mmq_built)) set1(k);
            return env;
        };
        const char* const turing_reads[] = {"MAYA_PF_FUSED_SM75", "MAYA_PF_FUSED_KQ", "MAYA_PF_FUSED_Q6K", "MAYA_PF_FUSED_Q8GU"};
        for (bool mmq_built : {false, true}) {
            const auto a = entry_env(true, mmq_built), b = entry_env(false, mmq_built);
            for (const char* k : turing_reads) {
                auto val = [&](const std::vector<std::pair<std::string, std::string>>& e) -> std::string {
                    for (const auto& kv : e) if (kv.first == k) return kv.second;
                    return "(unset)";
                };
                if (val(a) != val(b)) {
                    std::fprintf(stderr, "FAIL q36 entries differ on %s (MMQ %d): strata --model %s, strata-q36 %s\n", k, (int) mmq_built, val(a).c_str(), val(b).c_str());
                    ++failed;
                }
            }
        }
        // the Turing set-up in a build without MMQ on both, and only there
        auto has = [](const std::vector<const char*>& v, const char* k) { for (const char* x : v) if (std::strcmp(x, k) == 0) return true; return false; };
        CHECK(has(maya::qwen::prefill::q36_entry_switches(false), "MAYA_PF_FUSED_SM75"));
        CHECK(!has(maya::qwen::prefill::q36_entry_switches(true), "MAYA_PF_FUSED_SM75"));
    }
    if (failed) {
        std::fprintf(stderr, "own_only_switches_test: %d check(s) failed\n", failed);
        return 1;
    }
    std::printf("own_only_switches_test: OK\n");
    return 0;
}
