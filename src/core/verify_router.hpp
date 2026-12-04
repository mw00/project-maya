#pragma once

#include "maya/core/weights.hpp"
#include "maya/kernels/bf16_gemv.hpp"
#include "maya/kernels/native_router.hpp"
#include "maya/kernels/router_top10.hpp"

#include <climits>
#include <cstdint>
#include <stdexcept>

namespace maya::core::detail {

// The verifier validates native BF16 mode before recording. The input here stays FP32.
inline bool try_batch_verify_router(const WeightRef* router, const float* x, float* logits, int* ids,
                                    float* weights, int64_t hidden, int64_t experts, int64_t k,
                                    int tokens, bool dec_batch, void* stream) {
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

    if (!dec_batch || tokens < 2 || tokens > 8 || router == nullptr) return false;
    const bool native_top10 = experts == 512 && k == 10 && native_router_enabled();
    if (!native_top10 && !qwen4) return false;

    bf16_gemv_fp32_mmvf_multi(x, hidden, static_cast<const uint16_t*>(router->data), logits, experts,
                             hidden, experts, tokens, stream);
    if (native_top10) native_router_top10_multi(logits, ids, weights, tokens, stream);
    else router_top10(logits, tokens, static_cast<int>(experts), static_cast<int>(k), ids, weights, stream);
    return true;
}

}  // namespace maya::core::detail
