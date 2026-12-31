// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "mod.hpp"
#include "model_recipe.h"
#include "config.h"
#include "tensor_map.h"

#include <cstring>
#include <stdexcept>

namespace {
struct Network {
    static constexpr auto version = "1.0";
    static constexpr auto build_info = MODULE_BUILD_INFO;

    static int probe(const maya_file_view & view, maya_probe_result & out) {
        if (!view.format || !view.architecture) {
            out.score = 0;
            out.reason = "missing format or architecture";
            return 0;
        }
        if (std::strcmp(view.format, "gguf") == 0) {
            out.score = maya::glm53::is_arch_name(view.architecture) ? 10 : 0;
        } else if (std::strcmp(view.format, "exl3") == 0) {
            out.score = std::strcmp(view.architecture, "glm5_3") == 0 ? 10 : 0;
        } else {
            out.score = 0;
            out.reason = "unsupported format";
            return 0;
        }
        if (out.score == 0) out.reason = "architecture does not match";
        return 0;
    }

    Network(const maya_core_v1 *, const maya_model_files * files) {
        constexpr size_t kV10FilesSize = offsetof(maya_model_files, gguf);
        const bool has_gguf = files && files->struct_size >= offsetof(maya_model_files, gguf) + sizeof(files->gguf) &&
                              files->gguf && files->gguf->struct_size >= MAYA_GGUF_VIEW_V1_REQUIRED_SIZE;
#ifndef Q4_UNIT_TEST_FIXTURE_MODULE
        if (!has_gguf || !maya::glm53::is_real_gguf(*files->gguf)) {
            throw std::invalid_argument(
                "glm53: production module requires a verified GLM-5.3-Flash GGUF (recipe-only fallback is disabled)");
        }
        if (files->struct_size < kV10FilesSize || !files->is_recr || !files->is_ple)
            throw std::invalid_argument("incomplete layer geometry");
        const maya::glm53::real_config parsed = maya::glm53::parse_real_metadata(*files->gguf);
        const std::string verr = maya::glm53::validate_production_flash_geometry(parsed, *files->gguf);
        if (!verr.empty()) {
            throw std::invalid_argument(verr);
        }
        if (files->n_layer != parsed.n_layer)
            throw std::invalid_argument("glm53: file layer count does not match block_count");
        bool any_recr = false;
        for (uint32_t i = 0; i < parsed.n_layer; ++i) {
            if (files->is_recr[i] != 0) any_recr = true;
            if (files->is_ple[i] != 0)
                throw std::invalid_argument("glm53: unexpected PLE flag");
        }
        if (any_recr) {
            for (uint32_t i = 0; i < parsed.n_layer; ++i) {
                if ((files->is_recr[i] != 0) != parsed.layer_is_kda(i))
                    throw std::invalid_argument("glm53: recurrent KDA layer mask mismatch");
            }
        }
        real_cfg_ = parsed;
        real_mode_ = true;
        return;
#else
        if (has_gguf && maya::glm53::is_real_gguf(*files->gguf)) {
            if (files->struct_size < kV10FilesSize || !files->is_recr || !files->is_ple)
                throw std::invalid_argument("incomplete layer geometry");
            real_cfg_ = maya::glm53::parse_real_metadata(*files->gguf);
            if (files->n_layer != real_cfg_.n_layer)
                throw std::invalid_argument("glm53: file layer count does not match block_count");
            bool any_recr = false;
            for (uint32_t i = 0; i < real_cfg_.n_layer; ++i) {
                if (files->is_recr[i] != 0) any_recr = true;
                if (files->is_ple[i] != 0)
                    throw std::invalid_argument("glm53: unexpected PLE flag");
            }
            if (any_recr) {
                for (uint32_t i = 0; i < real_cfg_.n_layer; ++i) {
                    if ((files->is_recr[i] != 0) != real_cfg_.layer_is_kda(i))
                        throw std::invalid_argument("glm53: recurrent KDA layer mask mismatch");
                }
            }
            real_mode_ = true;
            return;
        }
        config_.load(files, cfg::view, cfg::layers, sizeof(cfg::layers) / sizeof(cfg::layers[0]),
                     cfg::metadata_prefix);
#endif
    }

    int geometry(maya_geometry * g) const {
        if (!real_mode_) return maya::recipe::geometry_of(config_.view, g);
        if (!g || g->struct_size < sizeof(*g)) return -1;
        *g = {sizeof(*g), real_cfg_.n_layer, real_cfg_.mla_layer_count(), real_cfg_.kda_layer_count(), 0};
        return 0;
    }

    int bind(maya_binder * b) const {
        if (!real_mode_) return maya::recipe::bind_tensors(config_.view, b);
        if (!b || b->struct_size < sizeof(*b)) return -1;
        return maya::glm53::bind_real_layer(real_cfg_, *b);
    }

    int state(maya_state_layout * s) const {
        if (!real_mode_) return maya::recipe::state_of(config_.view, s);
        if (!s || s->struct_size < sizeof(*s) || s->capacity < real_cfg_.n_layer || !s->cuttable_kv ||
            !s->fixed_recurrence || !s->fixed_side)
            return -1;
        for (uint32_t i = 0; i < real_cfg_.n_layer; ++i) {
            const bool kda = real_cfg_.layer_is_kda(i);
            const bool nextn = real_cfg_.is_nextn_layer(i);
            s->cuttable_kv[i] = (!kda && !nextn) ? 1 : 0;
            s->fixed_recurrence[i] = kda ? 1 : 0;
            s->fixed_side[i] = 0;
        }
        return 0;
    }

    int forward(maya_step * s, const maya_ops_v1 & ops) const {
        if (!real_mode_) return maya::recipe::forward_graph(config_.view, s, ops);
        return maya::glm53::forward_real_graph(real_cfg_, s, ops);
    }

    bool real_mode_ = false;
    maya::glm53::real_config real_cfg_{};
    maya::recipe::model_config_state config_;
};
}  // namespace

MAYA_MODULE(Network, "glm53")
