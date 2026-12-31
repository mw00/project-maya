// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "program.h"
#include "gpu_model.h"
#include "src/loader/modules.h"

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace q4 {
bool backend_supports_gpu_modules(const maya_backend_ops_v1 *ops) {
    return maya::e2e::gpu_backend_has_all_ext_ops(ops);
}

model_program::model_program(const hparams &hp, bool fitq)
    : kv(hp.n_layer), recurrent(hp.n_layer), side(hp.n_layer) {
    static const auto registry = maya::loader::builtin_registry({});
    const maya_file_view view{sizeof view, fitq ? "fitq" : "gguf", hp.arch.c_str(), nullptr, nullptr};
    maya_model_files files{sizeof files, hp.n_layer, hp.is_recr.data(), hp.is_ple.data(), nullptr};
    try {
        module = registry.select(view);
        instance = maya::loader::create(module, nullptr, &files);
    } catch (const std::exception &e) {
        throw error(e.what());
    }
    geometry.struct_size = sizeof geometry;
    maya_state_layout state{sizeof state, hp.n_layer, kv.data(), recurrent.data(), side.data()};
    if (module->geometry(instance.get(), &geometry) || geometry.layers != hp.n_layer ||
        geometry.attention_layers + geometry.recurrent_layers != geometry.layers ||
        module->state(instance.get(), &state)) throw error("invalid module geometry or state");
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        if (kv[i] == recurrent[i] || recurrent[i] != hp.is_recr[i] || side[i] != hp.is_ple[i])
            throw error("inconsistent module state layout");
    }
}
} // namespace q4
