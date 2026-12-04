#pragma once

#include "maya/core/weights.hpp"
#include "maya/kernels/bf16_gemv.hpp"
#include "maya/kernels/native_router.hpp"
#include "maya/kernels/router_top10.hpp"
#include "maya/kernels/shared_expert.hpp"

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace maya::core::detail {

enum class VerifyRouterPath { PerToken, Batch, BatchWithSharedGate };

inline const uint16_t* checked_shared_gate_row(const WeightRef& gate, int64_t hidden) {
    if (!gate.data || gate.kind != WeightKind::Bf16InF32 ||
        reinterpret_cast<std::uintptr_t>(gate.data) % alignof(uint32_t) != 0)
        throw std::invalid_argument("ffn_gate_inp_shexp.weight requires 4-byte aligned BF16 data");
    // Both packers encode a 1-D vector as ne1 == 0. A one-row matrix has the same layout.
    if (gate.ne0 != hidden || (gate.ne1 != 0 && gate.ne1 != 1) || gate.elements != hidden ||
        gate.bytes / sizeof(uint16_t) < static_cast<uint64_t>(hidden))
        throw std::invalid_argument("ffn_gate_inp_shexp.weight must hold one complete BF16 row of hidden width");
    return static_cast<const uint16_t*>(gate.data);
}

// The verifier validates native BF16 mode before recording. The input here stays FP32.
inline VerifyRouterPath try_batch_verify_router(const WeightRef* router, const float* x, float* logits, int* ids,
                                                float* weights, int64_t hidden, int64_t experts, int64_t k,
                                                int tokens, bool dec_batch, void* stream,
                                                const WeightRef* shared_gate = nullptr, float* raw_gate = nullptr) {
    using namespace maya::kernels;
    const bool qwen4 = experts == 256 && k == 8;
    // Both the batch and scalar paths read this weight as BF16.
    if (qwen4) {
        if (router == nullptr || router->data == nullptr)
            throw std::invalid_argument("missing router weight data");
        if (router->kind != WeightKind::Bf16InF32)
            throw std::invalid_argument("router weight must be BF16");
        if (reinterpret_cast<std::uintptr_t>(router->data) % alignof(uint32_t) != 0)
            throw std::invalid_argument("BF16 router weight data must be 4-byte aligned");
        if (hidden <= 0 || hidden % 2 != 0 || hidden > INT_MAX)
            throw std::invalid_argument("BF16 router requires a positive even hidden width <= INT_MAX");
        if (router->ne0 != hidden || router->ne1 != experts)
            throw std::invalid_argument("router weight dimensions must match hidden width and expert count");
        // Divide the declared span instead of multiplying the dimensions.
        if (router->bytes / sizeof(uint16_t) / static_cast<uint64_t>(experts) < static_cast<uint64_t>(hidden))
            throw std::invalid_argument("BF16 router weight span is too short for its dimensions");
    }

    if (!dec_batch || tokens < 2 || tokens > 8 || router == nullptr) return VerifyRouterPath::PerToken;
    const bool native_top10 = experts == 512 && k == 10 && native_router_enabled();
    if (!native_top10 && !qwen4) return VerifyRouterPath::PerToken;

    static const bool gate_opt_in = [] {
        const char* value = std::getenv("MAYA_QWEN4_ROUTER_SHARED_GATE");
        return value && std::strcmp(value, "1") == 0;
    }();
    const auto* router_data = static_cast<const uint16_t*>(router->data);
    const bool with_gate = qwen4 && gate_opt_in && shared_gate && raw_gate && shared_expert_uses_batched_native_gate(tokens);
    if (with_gate)
        bf16_router_256_shared_gate(x, hidden, router_data, logits, experts, checked_shared_gate_row(*shared_gate, hidden),
                                    raw_gate, 1, hidden, tokens, stream);
    else
        bf16_gemv_fp32_mmvf_multi(x, hidden, router_data, logits, experts, hidden, experts, tokens, stream);
    if (native_top10) native_router_top10_multi(logits, ids, weights, tokens, stream);
    else router_top10(logits, tokens, static_cast<int>(experts), static_cast<int>(k), ids, weights, stream);
    return with_gate ? VerifyRouterPath::BatchWithSharedGate : VerifyRouterPath::Batch;
}

}  // namespace maya::core::detail
