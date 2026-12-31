// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "mod.hpp"
#include "model_recipe.h"
#include "module_hooks.h"
#include "config.h"
#include "tensor_map.h"

#include <cstring>

namespace {
struct Network {
    static constexpr auto version = "1.0";
    static constexpr auto build_info = MODULE_BUILD_INFO;

    static int probe(const maya_file_view &view, maya_probe_result &out) {
        if (!view.architecture) {
            out.score = 0;
            out.reason = "missing architecture";
            return 0;
        }
        const bool match = std::strcmp(view.architecture, cfg::architecture) == 0 ||
                           std::strcmp(view.architecture, "bailingmoe3") == 0 ||
                           std::strcmp(view.architecture, "bailing_moe_v3_vl") == 0;
        out.score = match ? 10 : 0;
        if (out.score == 0) out.reason = "architecture does not match";
        return 0;
    }

    Network(const maya_core_v1 *, const maya_model_files *files) {
        constexpr size_t kV10FilesSize = offsetof(maya_model_files, gguf);
        const bool has_gguf = files && files->struct_size >= offsetof(maya_model_files, gguf) + sizeof(files->gguf) &&
                              files->gguf && files->gguf->struct_size >= sizeof(maya_gguf_view) &&
                              files->gguf->meta_u64;
        if (has_gguf && w2::detect_real_gguf(*files->gguf)) {
            if (files->struct_size < kV10FilesSize || !files->is_recr || !files->is_ple || files->n_layer == 0)
                throw std::invalid_argument("incomplete layer geometry");
            w2::load_real_gguf(files, cfg::view, config_, cfg::metadata_prefix);
            config_.verify_files(files);
        } else {
            config_.load(files, cfg::view, cfg::layers, sizeof(cfg::layers) / sizeof(cfg::layers[0]),
                         cfg::metadata_prefix);
        }
    }

    int geometry(maya_geometry *g) const { return maya::recipe::geometry_of(config_.view, g); }
    int bind(maya_binder *b) const {
        if (config_.real_gguf_layout) return w2::bind_real_gguf(config_, b);
        return maya::recipe::bind_tensors(config_.view, b);
    }
    int state(maya_state_layout *s) const { return maya::recipe::state_of(config_.view, s); }
    int forward(maya_step *s, const maya_ops_v1 &ops) const {
        if (config_.real_gguf_layout)
            return maya::recipe::forward_graph_ext(config_.view, s, ops, config_.ff_exp, config_.kv_lora_rank,
                                                   config_.clamp_limit);
        return maya::recipe::forward_graph(config_.view, s, ops);
    }

    static void extensions(maya_module_v1 &m) noexcept {
        m.cost_override = [](maya_arch *a, const maya_plan_req *req, maya_cost_model *out) -> int {
            if (!a) return -1;
            return w2::cost_override(reinterpret_cast<const Network *>(a)->config_, req, out);
        };
        m.info = [](maya_arch *a, maya_kv_sink *sink) -> int {
            if (!a) return -1;
            return w2::emit_info(reinterpret_cast<const Network *>(a)->config_, sink);
        };
        m.vision = w2::vision_hooks();
        m.drafter = w2::drafter_hooks();
    }

    maya::recipe::model_config_state config_;
};
}  // namespace

MAYA_MODULE(Network, "ling")
