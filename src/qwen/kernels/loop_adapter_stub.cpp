// src/kernels/loop_adapter_stub.cpp - Unloaded no-op implementation of loop_adapter.hpp for backends that do not
// compile src/kernels/cuda/loop_adapter.cu (Metal, SYCL, CPU-only builds).
#include "maya/qwen/kernels/loop_adapter.hpp"

#include <stdexcept>

namespace maya::qwen::kernels {

const LoopLoraPair* LoopAdapter::lora(int, int64_t, LoopTarget) const { return nullptr; }

const LoopAdapter& loop_adapter() {
    static const LoopAdapter none{};
    return none;
}

bool loop_adapter_load(const std::string&, int, float, int64_t, int64_t, int64_t, std::string&, std::string& err, bool,
                       int32_t, int32_t) {
    err = "loop_adapter: --loop-adapter is only supported on CUDA/HIP builds";
    return false;
}

bool loop_adapter_replicate(std::string&) { return true; }

void loop_adapter_free() {}

int64_t loop_extra_gdn_slots(int64_t, int64_t, int64_t) { return 0; }

int64_t loop_extra_qsa_slots(int64_t, int64_t, int64_t) { return 0; }

std::vector<LoopStep> build_loop_schedule(int64_t, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi, bool) {
    const int64_t I = qsa_interval > 0 ? qsa_interval : 4;
    std::vector<LoopStep> out;
    out.reserve((size_t) (layer_hi > layer_lo ? layer_hi - layer_lo : 0));
    for (int64_t l = layer_lo; l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.core_step = -1;
        if (l % I == I - 1) s.qsa_slot = l / I;
        else s.gdn_slot = l - l / I;
        out.push_back(s);
    }
    return out;
}

bool loop_split_cyclic(const std::vector<int64_t>&) { return false; }

std::vector<LoopVisit> build_loop_itinerary(int64_t, int64_t, const std::vector<int64_t>&) { return {}; }

void loop_workspace_entry(const float*, const float*, float*, int, int, void*) {
    throw std::runtime_error("loop_workspace_entry: --loop-adapter is only supported on CUDA/HIP builds");
}

void loop_cross_pass_mixer(const float*, const float*, float*, int, int, int, void*) {
    throw std::runtime_error("loop_cross_pass_mixer: --loop-adapter is only supported on CUDA/HIP builds");
}

void loop_lora_add(const float*, int, float*, int, int, int64_t, LoopTarget, int, void*) {
    throw std::runtime_error("loop_lora_add: --loop-adapter is only supported on CUDA/HIP builds");
}

void loop_adapter_set_coda(const std::string&) {}

void loop_lora_add_gated(const float*, int, float*, int, int, int64_t, LoopTarget, int, void*, const float*) {
    throw std::runtime_error("loop_lora_add_gated: --loop-adapter is only supported on CUDA/HIP builds");
}

void loop_lora_add_f16(const uint16_t*, int, float*, int, int, int64_t, LoopTarget, int, void*) {
    throw std::runtime_error("loop_lora_add_f16: --loop-adapter is only supported on CUDA/HIP builds");
}

void loop_gdn_ab_epilogue(const float*, const float*, const float*, const float*, float*, float*, int, int, void*) {
    throw std::runtime_error("loop_gdn_ab_epilogue: --loop-adapter is only supported on CUDA/HIP builds");
}

void loop_cd_hidden(const float*, const float*, float*, float, int, void*) {
    throw std::runtime_error("loop_cd_hidden: --loop-adapter is only supported on CUDA/HIP builds");
}

void loop_cd_hidden_per_tok(const float*, const float*, float*, const float*, int, void*) {
    throw std::runtime_error("loop_cd_hidden_per_tok: --loop-adapter is only supported on CUDA/HIP builds");
}

}  // namespace strata::kernels
