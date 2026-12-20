// 0.2.32: the kquants' routed-expert layers on the grouped XMX product (SYCL, Battlemage).  See sycl/src/prefill/prefill.cpp.
//
// ISTA-DASLab's GSQ-RCO "kquants" (GSQ-RCO-Q3_K_XXS / Q3_K / Q3_K_XL / Q4_K_S) carry Q2_K and Q3_K expert matrices and Q2_0 gate/up, which the
// int8 DPAS chain (esimd_moe) does not take.  On Battlemage those layers ran the FP16 chain one expert at a time: dequantize, then one oneMKL GEMM
// per product per expert (10,240 small GEMMs per chunk).  This rule sends exactly those layers to the existing grouped path of STRATA_PF_XMX=1: the
// same dequantize kernel fills a group of up to 16 slots, then one XMX launch per product (gate/up while the group's mean rows per expert stay
// under xmx::gu_max_mean(), above it oneMKL per expert as before).  The weights and activations are the same FP16 values; only the GEMM's
// accumulation order differs.  Every other layer, and every other model, keeps its path: Unsloth's UD builds, ISTA's IQ GSQ-RCO builds,
// UkisAI's and SC117's, the Qwen4 tiers and every Flash-Next build have no Q2_K / Q3_K expert matrix, and Flash-Next's Q2_0 gate/up is
// 2560 wide (its own path, untouched).  STRATA_PF_KQ_GROUP=0 turns the rule off; STRATA_PF_XMX, when set, decides alone as before.
// On by default only in a build without oneMKL (gate(): the Windows build, the one measured); a oneMKL build needs STRATA_PF_KQ_GROUP=1.
#pragma once
#include <cstdint>

namespace strata::prefill::kq_group {

constexpr int kQ2_K = 10, kQ3_K = 11, kQ2_0 = 42;
constexpr int64_t kFlashNextEmbd = 2560;

/// A routed-expert layer of the kquants that this rule covers: a Q2_K or Q3_K gate/up or down matrix, or Q2_0 gate/up outside the
/// 2560-wide Flash-Next shape.
constexpr bool layer_in_scope(int gu_type, int d_type, int64_t n_embd) noexcept {
    return gu_type == kQ2_K || gu_type == kQ3_K || d_type == kQ2_K || d_type == kQ3_K ||
           (gu_type == kQ2_0 && n_embd != kFlashNextEmbd);
}

/// Does any layer of `fmt` (a container of objects with gu_type, d_type, n_embd: ExpertLayout::fmt) fall in the scope.
template <class Fmts>
bool any_layer_in_scope(const Fmts& fmt) {
    for (const auto& f : fmt)
        if (layer_in_scope((int) f.gu_type, (int) f.d_type, (int64_t) f.n_embd)) return true;
    return false;
}

/// STRATA_PF_KQ_GROUP as the gate reads it: -1 unset (or any other value: the build's default), 0 off ("0..."), 1 on ("1...").
constexpr int env_value(const char* v) noexcept {
    return v == nullptr ? -1 : v[0] == '0' ? 0 : v[0] == '1' ? 1 : -1;
}

/// The run-time gate, pure: a Battlemage device, the sub-group 16 XMX kernels in this binary, STRATA_PF_XMX unset (mode 0), and
/// STRATA_PF_KQ_GROUP: 1 = on, 0 = off, unset = the build's default.  The default is on only where the per-expert FP16 GEMM it replaces
/// (Gemm::f16) is the engine's own XMX dense kernel (`gemm_own_xmx`: a build without oneMKL, STRATA_SYCL_NO_ONEMKL - every Windows build):
/// that is the build measured on the B70 (bitwise-equal products, identical greedy ids and golden).  A oneMKL build (Linux by default) has
/// a different per-expert GEMM, not measured against the grouped one: it keeps its path unless STRATA_PF_KQ_GROUP=1.
constexpr bool gate(bool battlemage, bool xmx_sg16_built, int xmx_mode, int kq_env, bool gemm_own_xmx) noexcept {
    return battlemage && xmx_sg16_built && xmx_mode == 0 && (kq_env == 1 || (kq_env < 0 && gemm_own_xmx));
}

/// This build's per-expert FP16 GEMM is the engine's own XMX kernel (compiled without oneMKL).
constexpr bool gemm_own_xmx_build() noexcept {
#if defined(STRATA_SYCL_NO_ONEMKL)
    return true;
#else
    return false;
#endif
}

/// The whole decision for one layer: the grouped XMX product (true) or the path the layer had before (false).
constexpr bool grouped(bool gate_on, int gu_type, int d_type, int64_t n_embd) noexcept {
    return gate_on && layer_in_scope(gu_type, d_type, n_embd);
}

/// The dequantized-expert slots the prompt path carves: 16 (a group) when STRATA_PF_XMX=1 or when the gate is on and the pack has a layer
/// in scope, else the 2 of the one-expert ring.
constexpr int slots(int xmx_mode, bool gate_on, bool pack_in_scope, int group_max, int ring) noexcept {
    return (xmx_mode == 1 || (gate_on && pack_in_scope)) ? group_max : ring;
}

}  // namespace strata::prefill::kq_group
