// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "mod.hpp"
#include "weights.h"
#include <cstring>
#include <vector>

namespace {
struct Network {
    static constexpr auto version = "1.0";
    static constexpr auto build_info = MODULE_BUILD_INFO;

    static int probe(const maya_file_view &view, maya_probe_result &out) {
        if (!view.architecture || !view.format) {
            out.score = 0;
            out.reason = "missing format or architecture";
            return 0;
        }
        if (std::strcmp(view.format, "gguf") == 0) {
            out.score = std::strcmp(view.architecture, "qwen4exp") == 0 ? 10 : 0;
        } else if (std::strcmp(view.format, "fitq") == 0) {
            out.score = std::strcmp(view.architecture, "qwen4exp") == 0 ||
                        std::strcmp(view.architecture, "qwen4_moe") == 0 ? 10 : 0;
        } else {
            out.score = 0;
            out.reason = "unsupported format";
            return 0;
        }
        if (out.score == 0) out.reason = "architecture does not match";
        return 0;
    }

    Network(const maya_core_v1 *, const maya_model_files *files) {
        if (!files || files->struct_size < offsetof(maya_model_files, gguf) || !files->is_recr || !files->is_ple)
            throw std::invalid_argument("incomplete layer geometry");
        const bool has_gguf =
            files->struct_size >= offsetof(maya_model_files, gguf) + sizeof(files->gguf) &&
            files->gguf && files->gguf->struct_size >= MAYA_GGUF_VIEW_V1_REQUIRED_SIZE;
        if (has_gguf && files->gguf->meta_u64) {
            const maya_gguf_view &gv = *files->gguf;
            const bool has_int_arr =
                gv.struct_size >= offsetof(maya_gguf_view, meta_int_array) + sizeof(gv.meta_int_array) &&
                gv.meta_int_array != nullptr;
            const bool has_bool_arr =
                gv.struct_size >= offsetof(maya_gguf_view, meta_bool_array) + sizeof(gv.meta_bool_array) &&
                gv.meta_bool_array != nullptr;
            auto check_strict_int = [&](const char *key, bool allow_array) {
                uint64_t v = 0;
                const int rc = gv.meta_u64(gv.context, key, &v);
                if (rc == 1 || rc == 0) return;
                if (allow_array) {
                    if (has_bool_arr) {
                        uint32_t bn = 0;
                        if (gv.meta_bool_array(gv.context, key, nullptr, 0, &bn) == 1) {
                            throw std::invalid_argument(std::string("qwen4moe: boolean array rejected for integer geometry key ") + key);
                        }
                    }
                    if (has_int_arr) {
                        uint32_t in = 0;
                        if (gv.meta_int_array(gv.context, key, nullptr, 0, &in) == 1 && in > 0) return;
                    } else if (gv.meta_array) {
                        uint32_t an = 0;
                        if (gv.meta_array(gv.context, key, nullptr, 0, &an) == 1 && an > 0) return;
                    }
                }
                throw std::invalid_argument(std::string("qwen4moe: boolean or non-integer geometry key rejected: ") + key);
            };
            static const char *const kScalarOrArrKeys[] = {
                "qwen4exp.attention.head_count",
                "qwen4exp.attention.head_count_kv",
                "qwen4exp.expert_used_count",
                "qwen4exp.feed_forward_length",
                "qwen4exp.expert_feed_forward_length",
                "qwen4exp.rope.dimension_sections",
                "qwen4exp.attention.compress_ratios",
                "qwen4exp.ple.layers",
                "qwen4exp.ple.layer_multipliers",
                "qwen4exp.ple.head_offsets",
                "qwen4exp.ple.head_vocab_sizes",
            };
            static const char *const kScalarOnlyKeys[] = {
                "qwen4exp.context_length",
                "qwen4exp.embedding_length",
                "qwen4exp.block_count",
                "qwen4exp.nextn_predict_layers",
                "qwen4exp.expert_count",
                "qwen4exp.expert_shared_feed_forward_length",
                "qwen4exp.expert_group_count",
                "qwen4exp.expert_group_used_count",
                "qwen4exp.attention.key_length",
                "qwen4exp.attention.value_length",
                "qwen4exp.rope.dimension_count",
                "qwen4exp.rope.scaling.original_context_length",
                "qwen4exp.ssm.conv_kernel",
                "qwen4exp.ssm.inner_size",
                "qwen4exp.ssm.state_size",
                "qwen4exp.ssm.time_step_rank",
                "qwen4exp.ssm.group_count",
                "qwen4exp.hyper_connection.count",
                "qwen4exp.hyper_connection.low_rank",
                "qwen4exp.attention.indexer.head_count",
                "qwen4exp.attention.indexer.key_length",
                "qwen4exp.attention.indexer.top_k",
                "qwen4exp.full_attention_interval",
                "qwen4exp.ple.ngram_size",
                "qwen4exp.ple.heads_per_ngram",
                "qwen4exp.ple.conv_kernel",
                "qwen4exp.ple.eos_token_id",
                "qwen4exp.ple.image_token_id",
                "qwen4exp.embedding_length_per_layer_input",
            };
            for (const char *k : kScalarOrArrKeys) check_strict_int(k, true);
            for (const char *k : kScalarOnlyKeys) check_strict_int(k, false);
        }
        recurrent.assign(files->is_recr, files->is_recr + files->n_layer);
        side.assign(files->is_ple, files->is_ple + files->n_layer);
    }

    int geometry(maya_geometry *g) const {
        if (!g || g->struct_size < sizeof *g) return -1;
        *g = {sizeof *g, static_cast<uint32_t>(side.size()), 0, 0, 0};
        for (size_t i = 0; i < side.size(); ++i) {
            if (recurrent[i]) ++g->recurrent_layers;
            else ++g->attention_layers;
            if (side[i]) ++g->side_layers;
        }
        return 0;
    }

    int bind(maya_binder *b) const {
        if (!b || b->struct_size < sizeof *b || !b->tensor) return -1;
        bind_layer(*b);
        return 0;
    }

    int state(maya_state_layout *s) const {
        if (!s || s->struct_size < sizeof *s || s->capacity < side.size() ||
            !s->cuttable_kv || !s->fixed_recurrence || !s->fixed_side) return -1;
        for (size_t i = 0; i < side.size(); ++i) {
            s->cuttable_kv[i] = !recurrent[i];
            s->fixed_recurrence[i] = recurrent[i];
            s->fixed_side[i] = side[i];
        }
        return 0;
    }

    int forward(maya_step *s, const maya_ops_v1 &ops) const {
        if (!s || s->struct_size < sizeof *s || !ops.block || !ops.mm_multi || !s->rows ||
            s->first > s->end || s->end > side.size()) return -1;
        for (uint32_t i = s->first; i < s->end; ++i) {
            auto emit = [&](maya_block_kind kind, bool ffn = false, maya_next_norm norm = MAYA_NO_NORM) {
                const bool combine = kind == MAYA_RESIDUAL_STEER_TAP || kind == MAYA_MOE ||
                                     kind == MAYA_GDN || kind == MAYA_ATTENTION;
                const auto epilogue = combine ? MAYA_HC_COMBINE : MAYA_NO_COMBINE;
                const maya_block_desc desc{i, static_cast<uint32_t>(kind), ffn,
                                           static_cast<uint32_t>(epilogue), static_cast<uint32_t>(norm)};
                return ops.block(s, &desc);
            };
            const auto next = i + 1 < s->end && !side[i + 1] ? MAYA_NEXT_LAYER_NORM : MAYA_NO_NORM;
            if (emit(MAYA_LAYER_BEGIN)) return -1;
            if (side[i]) {
                constexpr uint32_t pair[] = {MAYA_W_ple_key, MAYA_W_ple_value};
                const maya_mm_multi projections{i, MAYA_SIDE_EMBEDDING, 2, pair};
                if (ops.mm_multi(s, &projections) || emit(MAYA_PLE)) return -1;
            }
            if (emit(MAYA_HC_MIX) ||
                emit(recurrent[i] ? MAYA_GDN : MAYA_ATTENTION) ||
                emit(MAYA_RESIDUAL_STEER_TAP, false, MAYA_FFN_NORM) || emit(MAYA_HC_MIX, true) ||
                emit(MAYA_MOE, true, next) || emit(MAYA_RESIDUAL_STEER_TAP, true, next)) return -1;
        }
        return 0;
    }

    std::vector<uint8_t> recurrent, side;
};
} // namespace

MAYA_MODULE(Network, "qwen4moe")
