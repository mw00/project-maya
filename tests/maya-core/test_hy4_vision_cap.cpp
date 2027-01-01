// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "src/exec/hy4_vision_cap.h"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
        return 1; \
    } \
} while (false)

struct ModuleInfo {
    std::string module_id;
    bool vision_supported = true;
    std::shared_ptr<int> mmproj = std::make_shared<int>(1);
    bool mmproj_loaded = true;
    std::string mmproj_projector = "clip";
    std::size_t vision_lend_cap = 4096;
    std::string mmproj_error;
};

}  // namespace

int main() {
    using namespace maya::exec;
    // Only hy_v4_flash currently probes as vision-capable. Exercise the veto
    // even with an optimistic probe for each spelling in the HY4 manifest.
    for (const char *id : {"hy4", "hy4_flash", "hy_v4_flash"}) {
        for (std::size_t stages : {1u, 2u, 4u, 9u}) {
            ModuleInfo info;
            info.module_id = id;
            for (int call = 0; call < 2; ++call) {
                CHECK(staged_hy4(id, stages));
                CHECK(!resolve_hy4_vision(info, stages, true));
                CHECK(!info.vision_supported && !info.mmproj && !info.mmproj_loaded);
                CHECK(info.mmproj_projector.empty() && info.vision_lend_cap == 0);
                CHECK(info.mmproj_error == hy4_staged_vision_reason);
                CHECK(info.mmproj_error.find("text-only") != std::string::npos);
            }
        }

        // No --mmproj still requires refusing direct embedding input.
        ModuleInfo bare;
        bare.module_id = id;
        bare.mmproj.reset();
        bare.mmproj_loaded = false;
        bare.mmproj_projector.clear();
        bare.vision_lend_cap = 0;
        CHECK(!resolve_hy4_vision(bare, 4, false));
        CHECK(!bare.vision_supported && bare.mmproj_error.empty());
        bare.mmproj_error = "bad projector header";
        CHECK(!resolve_hy4_vision(bare, 4, true));
        CHECK(bare.mmproj_error == "bad projector header");

        // The same four-device request may instead use a single unstaged GPU.
        // Start each resolution from the model probe, as make_module_backend does.
        ModuleInfo probe;
        probe.module_id = id;
        std::vector<int> stages{0, 1, 2, 3};
        auto resolved = probe;
        CHECK(!resolve_hy4_vision(resolved, stages.size(), true));
        stages.clear();
        resolved = probe;
        CHECK(!staged_hy4(id, stages.size()));
        CHECK(resolve_hy4_vision(resolved, stages.size(), true));
        CHECK(resolved.vision_supported && resolved.mmproj == probe.mmproj);
        CHECK(resolved.mmproj_loaded && resolved.mmproj_projector == "clip");
        CHECK(resolved.mmproj_error.empty() && resolved.vision_lend_cap == 4096);

        // CPU and single GPU both have no stages. The original architecture
        // check still determines whether they accept embedding inputs.
        bare.mmproj_error.clear();
        bare.vision_supported = true;
        CHECK(resolve_hy4_vision(bare, 0, false));
        CHECK(!bare.mmproj && !bare.mmproj_loaded && bare.mmproj_error.empty());
        bare.vision_supported = false;
        CHECK(!resolve_hy4_vision(bare, 0, false));
    }

    for (const char *id : {"ik2", "nemochonk", "glm53", "ds4", "qwen4moe", "hy4_other", ""}) {
        for (std::size_t stages : {0u, 1u, 4u}) {
            ModuleInfo info;
            info.module_id = id;
            info.mmproj_error = "previous error";
            const auto projector = info.mmproj;
            CHECK(!staged_hy4(id, stages));
            CHECK(resolve_hy4_vision(info, stages, true));
            CHECK(info.mmproj_loaded && info.mmproj == projector);
            CHECK(info.mmproj_projector == "clip" && info.vision_lend_cap == 4096);
            CHECK(info.mmproj_error == "previous error");
            info.vision_supported = false;
            CHECK(!resolve_hy4_vision(info, stages, false));
        }
    }
    std::puts("HY4 vision capability checks passed");
    return 0;
}
