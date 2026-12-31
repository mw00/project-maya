// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "mod.hpp"
#include <cstring>
#include <stdexcept>

namespace {
struct Sample {
    static constexpr auto version = "1.0";
    static constexpr auto build_info = MODULE_BUILD_INFO;
    static int probe(const maya_file_view &file, maya_probe_result &out) {
        out.score = std::strcmp(file.format, "gguf") == 0 ? 9 : 4;
        return 0;
    }
    Sample(const maya_core_v1 *, const maya_model_files *files) {
        if (files) throw std::runtime_error("sample expects no files");
    }
    int geometry(maya_geometry *) { return 0; }
    int bind(maya_binder *) { bound = true; return 0; }
    int state(maya_state_layout *) { return 0; }
    int forward(maya::mod::Step *, const maya::mod::Ops &) const { return bound ? 0 : -1; }

    bool bound = false;
};
} // namespace

MAYA_MODULE(Sample, "sample")
