// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#pragma once
#include "include/maya/blocks.h"
#include "q4_model.h"
#include <exception>

struct maya_backend_ops_v1;

namespace q4 {
const char *legacy_module_id();
bool backend_supports_gpu_modules(const maya_backend_ops_v1 *ops);

class model_program {
    std::shared_ptr<const maya_module_v1> module;
    std::shared_ptr<maya_arch> instance;
    maya_geometry geometry{};
    std::vector<uint8_t> kv, recurrent, side;

public:
    model_program(const hparams &hp, bool fitq);
    int bind(maya_binder &weights) const { return module->bind(instance.get(), &weights); }
    const char *id() const { return module->id; }
    bool uses_kv(uint32_t layer) const { return kv.at(layer) != 0; }
    bool uses_side(uint32_t layer) const { return side.at(layer) != 0; }

    template<class F>
    void forward(uint32_t first, uint32_t end, uint32_t rows, F emit) const {
        struct sink {
            F &emit_block;
            std::exception_ptr failure;
            static int submit(maya_step *s, const maya_block_desc *desc) noexcept {
                auto &out = *static_cast<sink *>(s->context);
                if (!desc || desc->layer < s->first || desc->layer >= s->end || out.failure) return -1;
                try {
                    out.emit_block(*desc);
                    return 0;
                } catch (...) {
                    out.failure = std::current_exception();
                    return -1;
                }
            }
            static int project(maya_step *s, const maya_mm_multi *group) noexcept {
                if (!group || group->input != MAYA_SIDE_EMBEDDING || group->projections != 2 ||
                    !group->weights || group->weights[0] != MAYA_W_ple_key ||
                    group->weights[1] != MAYA_W_ple_value) return -1;
                const maya_block_desc op{group->layer, MAYA_MM_MULTI, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
                return submit(s, &op);
            }
            static int norm_rope(maya_step *s, const maya_block_desc *b, const maya_norm_rope_desc *d) noexcept {
                return b && d && b->kind == MAYA_NORM_ROPE && d->struct_size >= sizeof *d && d->layer == b->layer ?
                           submit(s, b) : -1;
            }
            static int epilogue(maya_step *s, const maya_block_desc *b, const maya_epilogue_desc *d) noexcept {
                return b && d && b->kind == MAYA_EPILOGUE && d->struct_size >= sizeof *d && d->layer == b->layer ?
                           submit(s, b) : -1;
            }
            static int kda(maya_step *s, const maya_block_desc *b, const maya_kda_desc *d) noexcept {
                return b && d && b->kind == MAYA_KDA && d->struct_size >= sizeof *d && d->layer == b->layer ?
                           submit(s, b) : -1;
            }
            static int mla(maya_step *s, const maya_block_desc *b, const maya_mla_desc *d) noexcept {
                return b && d && b->kind == MAYA_MLA && d->struct_size >= sizeof *d && d->layer == b->layer ?
                           submit(s, b) : -1;
            }
            static int msa(maya_step *s, const maya_block_desc *b, const maya_msa_desc *d) noexcept {
                return b && d && b->kind == MAYA_MSA && d->struct_size >= sizeof *d && d->layer == b->layer ?
                           submit(s, b) : -1;
            }
            static int swa(maya_step *s, const maya_block_desc *b, const maya_swa_desc *d) noexcept {
                return b && d && b->kind == MAYA_SWA && d->struct_size >= sizeof *d && d->layer == b->layer ?
                           submit(s, b) : -1;
            }
            static int hc_stream(maya_step *s, const maya_block_desc *b, const maya_hc_stream_desc *d) noexcept {
                return b && d && b->kind == MAYA_HC_STREAM && d->struct_size >= sizeof *d && d->layer == b->layer ?
                           submit(s, b) : -1;
            }
            static int kv_step(maya_step *s, const maya_block_desc *b, const maya_kv_step_desc *d) noexcept {
                return b && d && b->kind == MAYA_KV_STEP && d->struct_size >= sizeof *d && d->layer == b->layer ?
                           submit(s, b) : -1;
            }
        } target{emit, {}};
        maya_step step{sizeof step, first, end, rows, &target};
        static const maya_ops_v1 ops = []() {
            maya_ops_v1 t{};
            t.abi_major = MAYA_OPS_ABI_MAJOR;
            t.abi_minor = MAYA_OPS_ABI_MINOR;
            t.struct_size = sizeof t;
            t.block = sink::submit;
            t.mm_multi = sink::project;
            t.norm_rope = sink::norm_rope;
            t.epilogue = sink::epilogue;
            t.kda = sink::kda;
            t.mla = sink::mla;
            t.msa = sink::msa;
            t.swa = sink::swa;
            t.hc_stream = sink::hc_stream;
            t.kv_step = sink::kv_step;
            return t;
        }();
        const int rc = module->forward(instance.get(), &step, &ops);
        if (target.failure) std::rethrow_exception(target.failure);
        if (rc) throw error("module forward failed");
    }
};
} // namespace q4
