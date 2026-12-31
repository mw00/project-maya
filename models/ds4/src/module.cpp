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
        if (!view.format || (std::strcmp(view.format, "gguf") != 0 && std::strcmp(view.format, "exl3") != 0)) {
            out.score = 0;
            out.reason = "unsupported format";
            return 0;
        }
        out.score = maya::ds4::is_arch_name(view.architecture) ? 10 : 0;
        if (out.score == 0) out.reason = "architecture does not match";
        return 0;
    }

    Network(const maya_core_v1 *, const maya_model_files * files) {
        constexpr size_t kV10FilesSize = offsetof(maya_model_files, gguf);
        const bool has_gguf = files && files->struct_size >= offsetof(maya_model_files, gguf) + sizeof(files->gguf) &&
                              files->gguf && files->gguf->struct_size >= MAYA_GGUF_VIEW_V1_REQUIRED_SIZE;
        if (has_gguf && maya::ds4::is_real_gguf(*files->gguf)) {
            if (files->struct_size < kV10FilesSize || !files->is_recr || !files->is_ple)
                throw std::invalid_argument("incomplete layer geometry");
            real_cfg_ = maya::ds4::parse_real_metadata(*files->gguf);
            if (files->n_layer != real_cfg_.n_layer)
                throw std::invalid_argument("deepseek41: file layer count does not match block_count");
            uint32_t side_meta_cnt = 0;
            const bool has_side_meta = files->gguf->meta_array &&
                                       files->gguf->meta_array(files->gguf->context, "maya.layer_is_side", nullptr, 0,
                                                               &side_meta_cnt) == 1 &&
                                       side_meta_cnt == real_cfg_.n_layer;
            for (uint32_t i = 0; i < real_cfg_.n_layer; ++i) {
                if (files->is_recr[i] != 0)
                    throw std::invalid_argument("deepseek41: unexpected recurrent flag");
                if (has_side_meta && (files->is_ple[i] != 0) != real_cfg_.has_engram(i))
                    throw std::invalid_argument("deepseek41: engram layer mask mismatch");
            }
            real_mode_ = true;
            return;
        }
#ifdef Q4_UNIT_TEST_FIXTURE_MODULE
        config_.load(files, cfg::view, cfg::layers, sizeof(cfg::layers) / sizeof(cfg::layers[0]),
                     cfg::metadata_prefix);
#else
        throw std::invalid_argument(
            "ds4: production module requires a verified DeepSeek-V4.1-Flash GGUF/EXL3 (recipe-only fallback is disabled)");
#endif
    }

    int geometry(maya_geometry * g) const {
        if (!real_mode_) return maya::recipe::geometry_of(config_.view, g);
        if (!g || g->struct_size < sizeof(*g)) return -1;
        const uint32_t n_side = static_cast<uint32_t>(real_cfg_.engram_layers.size());
        *g = {sizeof(*g), real_cfg_.n_layer, real_cfg_.n_layer, 0, n_side};
        return 0;
    }

    int bind(maya_binder * b) const {
        if (!real_mode_) return maya::recipe::bind_tensors(config_.view, b);
        if (!b || b->struct_size < sizeof(*b)) return -1;
        return maya::ds4::bind_real_layer(real_cfg_, *b);
    }

    int state(maya_state_layout * s) const {
        if (!real_mode_) return maya::recipe::state_of(config_.view, s);
        if (!s || s->struct_size < sizeof(*s) || s->capacity < real_cfg_.n_layer || !s->cuttable_kv ||
            !s->fixed_recurrence || !s->fixed_side)
            return -1;
        for (uint32_t i = 0; i < real_cfg_.n_layer; ++i) {
            s->cuttable_kv[i] = 1;
            s->fixed_recurrence[i] = 0;
            s->fixed_side[i] = real_cfg_.has_engram(i) ? 1 : 0;
        }
        return 0;
    }

    int forward(maya_step * s, const maya_ops_v1 & ops) const {
        if (!real_mode_) return maya::recipe::forward_graph(config_.view, s, ops);
        return maya::ds4::forward_real_graph(real_cfg_, s, ops);
    }

    bool real_mode_ = false;
    maya::ds4::real_config real_cfg_{};
    maya::recipe::model_config_state config_;
};
}  // namespace

MAYA_MODULE(Network, "ds4")
