// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "include/maya/model_recipe.h"
#include "include/maya/ops.h"
#include "src/loader/modules.h"

#include <cstring>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_ds4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_hy4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_nemochonk_entry(uint32_t);

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {
using namespace maya::recipe;

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("model module test failed: ") + what);
}

template<class F>
void refuses(F action) {
    try {
        action();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected model module refusal");
}

struct LayerExp {
    uint8_t mixer;
    uint8_t norm;
    uint8_t epi;
    uint8_t kv;
    uint8_t flags;
};

struct ModelCase {
    const char *id;
    const char *arch;
    uint32_t window;
    uint32_t caps;
    LayerExp layers[4];
};

const ModelCase cases[] = {
    {"qwen38", "qwen38", 128, cap_vision | cap_mtp | cap_parallel,
     {{mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8, flag_moe | flag_drafter_tap},
      {mixer_gqa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8, flag_moe | flag_ple},
      {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8, flag_moe},
      {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8, flag_moe}}},
    {"ling", "ling3_2", 128, cap_vision | cap_parallel,
     {{mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16, flag_moe},
      {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16, flag_moe},
      {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16, flag_moe},
      {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16, flag_moe}}},
    {"hy4", "hy4_flash", 64, cap_vision | cap_mtp | cap_parallel,
     {{mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       flag_moe | flag_engram | flag_hc | flag_swa_sinks | flag_rel_bias},
      {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, flag_moe | flag_hc},
      {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       flag_moe | flag_engram | flag_hc | flag_swa_sinks | flag_rel_bias | flag_l2_clip},
      {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, flag_moe | flag_hc | flag_drafter_tap}}},
    {"ik2", "inkling2", 64, cap_vision | cap_parallel,
     {{mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, flag_moe | flag_swa_sinks | flag_rel_bias},
      {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       flag_moe | flag_swa_sinks | flag_rel_bias | flag_l2_clip},
      {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, flag_moe | flag_drafter_tap},
      {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, flag_moe | flag_swa_sinks}}},
    {"mm3", "minimax_m3", 128, cap_vision | cap_parallel,
     {{mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD, flag_moe},
      {mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD, flag_moe},
      {mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD, flag_moe},
      {mixer_gqa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD, flag_moe | flag_drafter_tap}}},
    {"ds4", "deepseek4", 128, cap_vision | cap_parallel,
     {{mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, flag_moe | flag_engram},
      {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, flag_moe},
      {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, flag_moe | flag_engram},
      {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, flag_moe | flag_drafter_tap}}},
    {"glm53", "glm53", 64, cap_vision | cap_mtp | cap_parallel,
     {{mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8, flag_moe | flag_hc},
      {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8, flag_moe | flag_hc},
      {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8, flag_moe | flag_hc | flag_drafter_tap},
      {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8, flag_moe | flag_hc | flag_drafter_tap}}},
    {"nemochonk", "nemochonk", 128, cap_vision | cap_mtp | cap_parallel,
     {{mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, flag_moe | flag_hc},
      {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, flag_moe | flag_hc},
      {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, flag_moe | flag_hc},
      {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, flag_moe | flag_hc | flag_drafter_tap}}},
};

struct BindCall {
    uint32_t role;
    std::string name;
    int needed;
    int flat;
    std::vector<int64_t> dims;
};

struct BindCtx {
    std::vector<BindCall> calls;
    int fail_at = -1;
};

int bind_tensor_cb(void *ctx, uint32_t role, const char *name, const int64_t *dims, size_t rank, int required,
                   int flat) {
    auto &c = *static_cast<BindCtx *>(ctx);
    if (c.fail_at >= 0 && static_cast<int>(c.calls.size()) == c.fail_at) return -1;
    c.calls.push_back({role, name ? name : "", required, flat, std::vector<int64_t>(dims, dims + rank)});
    return 1;
}

maya_binder make_binder(BindCtx *ctx, uint32_t layer, int required) {
    maya_binder b{};
    b.struct_size = sizeof b;
    b.layer = layer;
    b.required = required;
    b.recurrent = 0;
    b.side = 0;
    b.n_embd = 256;
    b.hc_mult = 4;
    b.hc_low_rank = 2;
    b.ff_exp = 128;
    b.n_ff_shexp = 64;
    b.head_dim = 64;
    b.heads = 4;
    b.kv_heads = 2;
    b.n_expert = 16;
    b.context = ctx;
    b.tensor = bind_tensor_cb;
    return b;
}

struct Event {
    uint32_t kind;
    uint32_t layer;
    uint32_t v[8];
};

struct OpCtx {
    std::vector<Event> events;
    int fail_kind = -1;
};

int record_block(maya_step *s, const maya_block_desc *b) {
    auto &ctx = *static_cast<OpCtx *>(s->context);
    if (!b || b->layer < s->first || b->layer >= s->end) return -1;
    if (ctx.fail_kind >= 0 && static_cast<int>(b->kind) == ctx.fail_kind) return -1;
    Event e{};
    e.kind = b->kind;
    e.layer = b->layer;
    e.v[0] = b->ffn;
    e.v[1] = b->combine;
    e.v[2] = b->next_norm;
    ctx.events.push_back(e);
    return 0;
}

#define REC_CALL(name, desc_type, kind_enum, fill)                                             \
    int record_##name(maya_step *s, const maya_block_desc *b, const desc_type *d) {           \
        auto &ctx = *static_cast<OpCtx *>(s->context);                                         \
        if (!b || !d || b->kind != kind_enum || b->layer < s->first || b->layer >= s->end ||  \
            d->layer != b->layer || d->struct_size < sizeof(*d))                              \
            return -1;                                                                         \
        if (ctx.fail_kind >= 0 && static_cast<int>(kind_enum) == ctx.fail_kind) return -1;    \
        Event e{};                                                                             \
        e.kind = kind_enum;                                                                    \
        e.layer = b->layer;                                                                    \
        fill;                                                                                  \
        ctx.events.push_back(e);                                                               \
        return 0;                                                                              \
    }

REC_CALL(norm_rope, maya_norm_rope_desc, MAYA_NORM_ROPE, {
    e.v[0] = d->norm_kind;
    e.v[1] = d->rope_kind;
    e.v[2] = d->partial_rotary_dim;
    e.v[3] = d->hc_streams;
    e.v[4] = d->rows;
    e.v[5] = d->cols;
})
REC_CALL(kda, maya_kda_desc, MAYA_KDA, {
    e.v[0] = d->tokens;
    e.v[1] = d->n_embd;
    e.v[2] = d->n_head;
    e.v[3] = d->head_dim;
    e.v[4] = d->conv_kernel;
    e.v[5] = d->causal;
    e.v[6] = d->l2_clip > 0 ? 1u : 0u;
})
REC_CALL(mla, maya_mla_desc, MAYA_MLA, {
    e.v[0] = d->tokens;
    e.v[1] = d->n_head;
    e.v[2] = d->qk_nope_dim;
    e.v[3] = d->qk_rope_dim;
    e.v[4] = d->v_head_dim;
    e.v[5] = d->kv_lora_rank;
    e.v[6] = d->l2_clip;
})
REC_CALL(msa, maya_msa_desc, MAYA_MSA, {
    e.v[0] = d->tokens;
    e.v[1] = d->n_head;
    e.v[2] = d->head_dim;
    e.v[3] = d->block_size;
    e.v[4] = d->top_k;
    e.v[5] = d->indexer_dim;
})
REC_CALL(swa, maya_swa_desc, MAYA_SWA, {
    e.v[0] = d->tokens;
    e.v[1] = d->n_head;
    e.v[2] = d->n_kv_head;
    e.v[3] = d->head_dim;
    e.v[4] = d->window;
    e.v[5] = d->n_sinks;
    e.v[6] = d->l2_clip > 0 ? 1u : 0u;
})
REC_CALL(hc_stream, maya_hc_stream_desc, MAYA_HC_STREAM, {
    e.v[0] = d->rows;
    e.v[1] = d->n_embd;
    e.v[2] = d->streams;
    e.v[3] = d->kind;
    e.v[4] = d->target_stream;
})
REC_CALL(epilogue, maya_epilogue_desc, MAYA_EPILOGUE, {
    e.v[0] = d->rows;
    e.v[1] = d->cols;
    e.v[2] = d->variant;
})
REC_CALL(kv_step, maya_kv_step_desc, MAYA_KV_STEP, {
    e.v[0] = d->op;
    e.v[1] = d->format;
    e.v[2] = d->values;
})
#undef REC_CALL

maya_ops_v1 make_ops() {
    maya_ops_v1 ops{};
    ops.abi_major = MAYA_OPS_ABI_MAJOR;
    ops.abi_minor = MAYA_OPS_ABI_MINOR;
    ops.struct_size = sizeof ops;
    ops.block = record_block;
    ops.norm_rope = record_norm_rope;
    ops.kda = record_kda;
    ops.mla = record_mla;
    ops.msa = record_msa;
    ops.swa = record_swa;
    ops.hc_stream = record_hc_stream;
    ops.epilogue = record_epilogue;
    ops.kv_step = record_kv_step;
    return ops;
}

uint32_t expected_mixer_kind(uint8_t mixer) {
    switch (mixer) {
    case mixer_kda:
        return MAYA_KDA;
    case mixer_mla:
        return MAYA_MLA;
    case mixer_msa:
        return MAYA_MSA;
    case mixer_swa:
        return MAYA_SWA;
    case mixer_gqa:
        return MAYA_ATTENTION;
    }
    return UINT32_MAX;
}

void check_manifest(const maya::loader::Registry &registry, const ModelCase &c) {
    const auto &m = registry.manifest(c.id);
    require(m.id == c.id && !m.display_name.empty(), "manifest identity");
    require(m.major == 1 && m.minor == 0, "manifest module ABI");
    require(!m.architectures.empty() && m.architectures[0] == c.arch, "manifest architecture");
    require(!m.formats.empty() && !m.model_types.empty(), "manifest formats and model types");
    const auto *caps = m.fields.get("capabilities");
    require(caps && caps->is_obj(), "manifest capabilities");
    const auto *vision = caps->get("vision");
    const auto *mtp = caps->get("mtp");
    const auto *parallel = caps->get("parallel");
    require(vision && vision->b == ((c.caps & cap_vision) != 0), "capability vision");
    require(mtp && mtp->b == ((c.caps & cap_mtp) != 0), "capability mtp");
    require(parallel && parallel->b == ((c.caps & cap_parallel) != 0), "capability parallel");
    const auto *keys = m.fields.get("metadata_keys");
    require(keys && keys->is_arr() && keys->arr.size() >= 4, "manifest metadata keys");
    const auto *schema = m.fields.get("config_schema");
    require(schema && schema->is_obj(), "manifest config schema");
}

void check_module(const ModelCase &c, const maya::loader::Registry &registry) {
    maya_file_view view{sizeof view, "gguf", c.arch, nullptr, nullptr};
    auto module = registry.select(view);
    require(module && std::strcmp(module->id, c.id) == 0, "module selection");
    maya_probe_result pr{sizeof pr, 0, nullptr};
    require(module->probe(&view, &pr) == 0 && pr.score == 10, "probe accepts own arch");
    maya_file_view other{sizeof other, "gguf", "not_a_model", nullptr, nullptr};
    pr = {sizeof pr, -1, nullptr};
    require(module->probe(&other, &pr) == 0 && pr.score == 0, "probe declines other arch");
    refuses([&] { registry.select(other); });

    uint8_t is_recr[4] = {}, is_ple[4] = {};
    for (uint32_t i = 0; i < 4; ++i) {
        is_recr[i] = c.layers[i].mixer == mixer_kda ? 1 : 0;
        is_ple[i] = (c.layers[i].flags & (flag_ple | flag_engram)) != 0 ? 1 : 0;
    }
    maya_model_files files{sizeof files, 4, is_recr, is_ple};
    auto instance = maya::loader::create(module, nullptr, &files);
    require(instance != nullptr, "module create");
    refuses([&] { maya::loader::create(module, nullptr, nullptr); });
    maya_model_files bad_files = files;
    bad_files.n_layer = 3;
    refuses([&] { maya::loader::create(module, nullptr, &bad_files); });
    uint8_t flipped[4];
    std::memcpy(flipped, is_recr, sizeof flipped);
    flipped[0] ^= 1;
    bad_files = files;
    bad_files.is_recr = flipped;
    refuses([&] { maya::loader::create(module, nullptr, &bad_files); });
    bad_files = files;
    bad_files.is_ple = nullptr;
    refuses([&] { maya::loader::create(module, nullptr, &bad_files); });

    maya_geometry g{};
    g.struct_size = sizeof g;
    require(module->geometry(instance.get(), &g) == 0, "module geometry");
    uint32_t att = 0, rec = 0, side = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        if (is_recr[i]) ++rec;
        else ++att;
        if (is_ple[i]) ++side;
    }
    require(g.layers == 4 && g.recurrent_layers == rec && g.attention_layers == att && g.side_layers == side,
            "geometry counts");

    maya_state_layout st{};
    st.struct_size = sizeof st;
    st.capacity = 4;
    uint8_t cut[4] = {}, fixed_rec[4] = {}, fixed_side[4] = {};
    st.cuttable_kv = cut;
    st.fixed_recurrence = fixed_rec;
    st.fixed_side = fixed_side;
    require(module->state(instance.get(), &st) == 0, "module state");
    for (uint32_t i = 0; i < 4; ++i) {
        require(cut[i] == (is_recr[i] ? 0 : 1), "cuttable layout");
        require(fixed_rec[i] == is_recr[i], "recurrent layout");
        require(fixed_side[i] == is_ple[i], "side layout");
    }
    maya_state_layout short_state = st;
    short_state.capacity = 3;
    require(module->state(instance.get(), &short_state) == -1, "state capacity checked");

    // Binding: every layer calls the binder with roles matching its recipe.
    for (uint32_t il = 0; il < 4; ++il) {
        BindCtx bc;
        auto b = make_binder(&bc, il, 1);
        require(module->bind(instance.get(), &b) == 0, "module bind");
        require(!bc.calls.empty(), "bind made calls");
        bool norm = false, mixer = false, moe = false, hc_norm = false, hc_mix = false;
        bool side_role = false, sink = false, rel_bias = false, drafter = false, vision = false;
        const std::string prefix = "blk." + std::to_string(il) + ".";
        for (const auto &call : bc.calls) {
            const bool global = il == 0 && (call.name == "token_embd.weight" || call.name == "output_norm.weight" ||
                                            call.name == "output.weight");
            require((global || call.name.rfind(prefix, 0) == 0) && !call.dims.empty(), "bind tensor name");
            if (call.role == role_block_norm) norm = true;
            if (call.role == role_moe_router || call.role == role_moe_gate_up || call.role == role_moe_down ||
                call.role == role_moe_shared)
                moe = true;
            if (call.role == role_hc_norm) hc_norm = true;
            if (call.role == role_hc_mix) hc_mix = true;
            if (call.role == role_ple_key || call.role == role_ple_value || call.role == role_engram_key ||
                call.role == role_engram_value || call.role == role_side_table)
                side_role = true;
            if (call.role == role_swa_sink) sink = true;
            if (call.role == role_swa_rel_bias) rel_bias = true;
            if (call.role == role_drafter_proj) drafter = true;
            if (call.role == role_vision_proj) vision = true;
            switch (c.layers[il].mixer) {
            case mixer_kda:
                if (call.role == role_kda_q || call.role == role_kda_out) mixer = true;
                break;
            case mixer_mla:
                if (call.role == role_mla_kv_a || call.role == role_mla_o) mixer = true;
                break;
            case mixer_msa:
                if (call.role == role_msa_q || call.role == role_msa_index_k) mixer = true;
                break;
            case mixer_swa:
                if (call.role == role_swa_q || call.role == role_swa_o) mixer = true;
                break;
            case mixer_gqa:
                if (call.role == role_gqa_q || call.role == role_gqa_o) mixer = true;
                break;
            }
        }
        require(norm && mixer && moe, "bind core roles");
        const uint8_t flags = c.layers[il].flags;
        require(hc_norm == ((flags & flag_hc) != 0) && hc_mix == ((flags & flag_hc) != 0), "bind HC roles");
        require(side_role == ((flags & (flag_ple | flag_engram)) != 0), "bind side roles");
        require(sink == ((flags & flag_swa_sinks) != 0), "bind sink role");
        require(rel_bias == ((flags & flag_rel_bias) != 0), "bind rel bias role");
        require(drafter == ((flags & flag_drafter_tap) != 0), "bind drafter role");
        require(vision == ((c.caps & cap_vision) != 0 && il == 0), "bind vision role");
    }
    BindCtx fail_ctx;
    fail_ctx.fail_at = 0;
    auto fb = make_binder(&fail_ctx, 1, 1);
    require(module->bind(instance.get(), &fb) == -1, "bind failure propagated");
    auto ob = make_binder(&fail_ctx, 4, 1);
    require(module->bind(instance.get(), &ob) == -1, "bind layer range");
    require(module->bind(instance.get(), nullptr) == -1, "bind null");

    // Forward graph: every block callback sees the expected descriptors in order.
    auto ops = make_ops();
    OpCtx oc;
    maya_step step{};
    step.struct_size = sizeof step;
    step.first = 0;
    step.end = 4;
    step.rows = 3;
    step.context = &oc;
    require(module->forward(instance.get(), &step, &ops) == 0, "forward graph");
    size_t cursor = 0;
    for (uint32_t il = 0; il < 4; ++il) {
        const LayerExp &L = c.layers[il];
        const bool side = (L.flags & (flag_ple | flag_engram)) != 0;
        const bool hc = (L.flags & flag_hc) != 0;
        auto next = [&]() -> Event {
            require(cursor < oc.events.size(), "enough forward events");
            return oc.events[cursor++];
        };
        Event e = next();
        require(e.kind == MAYA_LAYER_BEGIN && e.layer == il, "layer begin event");
        if (side) {
            e = next();
            require(e.kind == MAYA_PLE && e.layer == il, "side block event");
        }
        e = next();
        require(e.kind == MAYA_NORM_ROPE && e.layer == il && e.v[0] == L.norm, "norm rope event");
        require(e.v[1] == (L.mixer == mixer_gqa ? MAYA_ROPE_FULL : MAYA_ROPE_PARTIAL) && e.v[2] == 32, "rope kind");
        require(e.v[3] == (hc ? 4u : 0u) && e.v[4] == 3 && e.v[5] == 256, "norm shape");
        if (hc) {
            e = next();
            require(e.kind == MAYA_HC_STREAM && e.layer == il && e.v[0] == 3 && e.v[1] == 256 && e.v[2] == 4 &&
                        e.v[3] == MAYA_HC_STREAM_COMBINE && e.v[4] == 0,
                    "hc stream event");
        }
        e = next();
        require(e.kind == expected_mixer_kind(L.mixer) && e.layer == il, "mixer event");
        if (L.mixer == mixer_kda) {
            require(e.v[0] == 3 && e.v[1] == 256 && e.v[2] == 4 && e.v[3] == 64 && e.v[4] == 4 && e.v[5] == 1 &&
                        e.v[6] == ((L.flags & flag_l2_clip) != 0 ? 1u : 0u),
                    "kda descriptor");
        } else if (L.mixer == mixer_mla) {
            require(e.v[0] == 3 && e.v[1] == 4 && e.v[2] == 64 && e.v[3] == 32 && e.v[4] == 64 && e.v[5] == 64 &&
                        e.v[6] == ((L.flags & flag_l2_clip) != 0 ? 1u : 0u),
                    "mla descriptor");
        } else if (L.mixer == mixer_msa) {
            require(e.v[0] == 3 && e.v[1] == 4 && e.v[2] == 64 && e.v[3] == 16 && e.v[4] == 4 && e.v[5] == 32,
                    "msa descriptor");
        } else if (L.mixer == mixer_swa) {
            require(e.v[0] == 3 && e.v[1] == 4 && e.v[2] == 2 && e.v[3] == 64 && e.v[4] == c.window &&
                        e.v[5] == ((L.flags & flag_swa_sinks) != 0 ? 4u : 0u) &&
                        e.v[6] == ((L.flags & flag_l2_clip) != 0 ? 1u : 0u),
                    "swa descriptor");
        } else {
            require(e.v[0] == 0, "gqa attention block");
        }
        e = next();
        require(e.kind == MAYA_KV_STEP && e.layer == il && e.v[0] == 0 && e.v[1] == L.kv && e.v[2] == 128,
                "kv step event");
        e = next();
        require(e.kind == MAYA_EPILOGUE && e.layer == il && e.v[0] == 3 && e.v[1] == 128 && e.v[2] == L.epi,
                "epilogue event");
        e = next();
        require(e.kind == MAYA_RESIDUAL_STEER_TAP && e.layer == il && e.v[0] == 1, "residual event");
        e = next();
        require(e.kind == MAYA_MOE && e.layer == il && e.v[0] == 1, "moe event");
    }
    require(cursor == oc.events.size(), "no unexpected forward events");

    OpCtx sub;
    step.first = 1;
    step.end = 3;
    step.rows = 7;
    step.context = &sub;
    require(module->forward(instance.get(), &step, &ops) == 0, "subrange forward");
    require(!sub.events.empty(), "subrange events");
    for (const auto &e : sub.events) require(e.layer == 1 || e.layer == 2, "subrange layer filter");
    for (const auto &e : sub.events) {
        if (e.kind == MAYA_NORM_ROPE) require(e.v[4] == 7 && e.v[5] == 256, "rows propagate to norm");
        if (e.kind == MAYA_EPILOGUE) require(e.v[0] == 7, "rows propagate to epilogue");
    }

    OpCtx bad;
    step.first = 0;
    step.end = 5;
    step.rows = 2;
    step.context = &bad;
    require(module->forward(instance.get(), &step, &ops) == -1, "layer range refused");
    step.end = 4;
    require(module->forward(instance.get(), nullptr, &ops) == -1, "null step refused");
    step.rows = 0;
    require(module->forward(instance.get(), &step, &ops) == -1, "zero rows refused");
    step.rows = 2;
    OpCtx fail;
    fail.fail_kind = MAYA_KV_STEP;
    step.context = &fail;
    require(module->forward(instance.get(), &step, &ops) == -1, "callback failure propagated");
    maya_ops_v1 missing = ops;
    missing.norm_rope = nullptr;
    step.context = &bad;
    require(module->forward(instance.get(), &step, &missing) == -1, "missing callback refused");
    missing = ops;
    missing.kv_step = nullptr;
    require(module->forward(instance.get(), &step, &missing) == -1, "missing kv callback refused");
}
}  // namespace

int main() {
    try {
        auto registry = maya::loader::builtin_registry({});
        require(registry.manifest("qwen4moe").id == "qwen4moe", "existing module remains");
        // Phase 5B H1/P0-01: Production registry contains ONLY the 6 reviewed models
        // and strictly refuses retired modules (qwen38, ling, mm3).
        const auto prod_ids = registry.installed_ids();
        const std::set<std::string> prod_set(prod_ids.begin(), prod_ids.end());
        const std::set<std::string> expected_prod = {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"};
        require(prod_set == expected_prod, "production registry must contain exact 6 models");
        for (const char *retired : {"qwen38", "ling", "mm3"}) {
            refuses([&] { (void) registry.manifest(retired); });
            refuses([&] { (void) registry.open(retired); });
        }

        // Test-only fixture registry for synthetic 4-layer recipe checks across ALL 5 plug-in
        // models (production constructors strictly refuse non-real recipe fixtures per P0-02).
        maya::loader::Registry fixture_reg;
        fixture_reg.builtin(
            R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
            q4_test_fixture_ik2_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next"]})",
            q4_test_fixture_glm53_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"ds4","display_name":"DS4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["deepseek4","deepseek41"]})",
            q4_test_fixture_ds4_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"hy4","display_name":"Hy4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["hy4_flash","hy_v4_flash","hy4"]})",
            q4_test_fixture_hy4_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"nemochonk","display_name":"NemoChonk Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["nemochonk"]})",
            q4_test_fixture_nemochonk_entry);

        std::set<std::string> ids;
        for (const auto &c : cases) {
            const std::string cid(c.id);
            if (cid == "qwen38" || cid == "ling" || cid == "mm3") {
                continue;
            }
            check_manifest(registry, c);
            // P0-02: Verify EVERY production plug-in constructor refuses synthetic 4-layer recipes!
            {
                auto prod_mod = registry.open(cid);
                uint8_t is_recr[4] = {}, is_ple[4] = {};
                maya_model_files synth{sizeof synth, 4, is_recr, is_ple};
                refuses([&] { (void) maya::loader::create(prod_mod, nullptr, &synth); });
            }
            // Verify recipe layer-graph mechanics explicitly through the isolated fixture registry.
            check_module(c, fixture_reg);
            require(ids.insert(cid).second, "distinct module ids");
        }
        require(ids.size() == 5, "five production plug-in modules checked (+ qwen4moe = 6)");
        std::cout << "Model module checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
