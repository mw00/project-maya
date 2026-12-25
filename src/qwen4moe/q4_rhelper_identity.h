// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
#pragma once
#include "q4_dev.h"
#include "q4_model.h"
#include <array>
#include <cstdlib>
#include <cstdio>

namespace q4 {
// Negotiated semantics, not executable attestation. The peers and kernel are
// trusted. A measured digest proves immutable asset equality, not provenance.
// v1: canonical fused gate/up F32 routed experts, FP32 inputs/outputs, SwiGLU, weighted slot
// sum; trunk only, one device and sequence, no RAM tier or weight conversion.
// Selection indices are 1-based in this exact GGUF's tensor directory.
struct Q4RhIdentity {
    static constexpr uint32_t max_layers = 256;
    uint32_t schema = 0, execution = 0;
    gguf_verity_identity asset;
    uint32_t layers = 0, experts = 0, width = 0, top_k = 0, n_ff = 0;
    uint32_t mtp = 0, canonical_f32 = 0, reserved = 0;
    std::array<std::array<uint32_t, 4>, max_layers> selected{};
    bool valid() const {
        return schema == 1 && execution == 1 && asset.valid() && layers > 0 && layers <= max_layers &&
               experts > 0 && width > 0 && top_k > 0 && top_k <= experts && n_ff > 0 &&
               mtp == 0 && canonical_f32 == 1 && reserved == 0;
    }
    bool operator==(const Q4RhIdentity & b) const {
        return valid() && b.valid() && schema == b.schema && execution == b.execution && asset == b.asset &&
               layers == b.layers && experts == b.experts && width == b.width && top_k == b.top_k &&
               n_ff == b.n_ff && mtp == b.mtp && canonical_f32 == b.canonical_f32 && reserved == b.reserved &&
               selected == b.selected;
    }
};

inline Q4RhIdentity q4_rh_identity(const model & m, const gpu_backend_options & opt) {
    const auto refuse = [](const char * why) { throw error(std::string("helper identity: ") + why); };
    if (!opt.rhelper_verity) refuse("explicit immutable GGUF opt-in is absent (MAYA_Q4_RHELPER_VERITY=1)");
    if (m.file().is_fitq() || !m.file().verity_identity().valid() || m.files().size() != 1 || m.mtp_file())
        refuse("one exact-FD measured fs-verity GGUF with embedded assets is required; FITQ/external assets excluded");
    if (!opt.repeatable || opt.mtp || opt.n_seq_max != 1 || opt.rhelper_mode != 0 || opt.experts_ram_pct != 0 ||
        !opt.expert_hot.empty() || !opt.split.empty() || !opt.layer_counts.empty() || opt.ram_experts != 0 ||
        opt.devices.size() > 1 || (!opt.devices.empty() && opt.devices[0] < 0))
        refuse("v1 requires repeatable trunk-only cold execution, one device/sequence, explicit zero RAM tier, no hot order");
    const auto & h = m.hp();
    if (h.arch != "qwen4exp" || !h.n_layer || h.n_layer > Q4RhIdentity::max_layers ||
        h.n_expert_used.size() < h.n_layer || h.n_ff_exp.size() < h.n_layer || m.w().layers.size() < h.n_layer)
        refuse("unsupported model geometry");
    Q4RhIdentity id;
    id.schema = id.execution = id.canonical_f32 = 1;
    id.asset = m.file().verity_identity();
    id.layers = h.n_layer; id.experts = h.n_expert; id.width = h.n_embd;
    id.top_k = h.n_expert_used[0]; id.n_ff = h.n_ff_exp[0];
    const auto index = [&](const gguf_tensor * t) -> uint32_t {
        if (!t) return 0;
        const auto & tensors = m.file().tensors();
        for (size_t i = 0; i < tensors.size(); ++i) if (&tensors[i] == t) {
            if (t->type != T_F32 || t->part != 0 || !t->data || i >= UINT32_MAX)
                refuse("v1 routed expert tensors must be original F32 tensors in the retained GGUF");
            return uint32_t(i + 1);
        }
        refuse("resolved expert tensor is not in the measured asset");
        return 0;
    };
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (h.n_expert_used[l] != id.top_k || h.n_ff_exp[l] != id.n_ff)
            refuse("varying layer geometry is unsupported");
        const auto & w = m.w().layers[l];
        if (!w.ffn_gate_up_exps)
            refuse("v1 requires fused gate/up routed expert tensors; separate gate/up is unsupported");
        id.selected[l] = {index(w.ffn_gate_up_exps), index(w.ffn_gate_exps), index(w.ffn_up_exps),
                          index(w.ffn_down_exps)};
        if (!id.selected[l][3])
            refuse("resolved routed expert selection is incomplete");
    }
    if (!id.valid()) refuse("invalid resolved manifest");
    return id;
}

inline gpu_backend_options q4_rh_lead_options(const model & m, const gpu_backend_options & opt, int actual_devices = 1) {
    if (opt.rhelper.empty()) return opt; // feature-off: no new policy or environment reads
    try {
        (void) q4_rh_identity(m, opt);
        if (actual_devices != 1) throw error("helper identity: actual resolved lead device count must be one");
        return opt;
    }
    catch (const error & e) {
        const char * strict = std::getenv("MAYA_Q4_RHELPER_STRICT");
        if (strict && std::string(strict) == "1") throw;
        std::fprintf(stderr, "maya-qwen4moe: WARNING - %s; ordinary local fallback (helper disabled)\n", e.what());
        auto local = opt;
        local.rhelper.clear(); // keep all ordinary local placement/numerical options unchanged
        return local;
    }
}
} // namespace q4