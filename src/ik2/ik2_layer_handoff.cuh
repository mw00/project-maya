#pragma once

#include "ik2_pfx_copy.cuh"

namespace ik2::layer_handoff {

inline constexpr int kBanks = 4;
inline constexpr int kSpans = kBanks + 2;

struct State {
    float* hidden;
    float* banks;
    int* positions;
    size_t bank_stride;
};

inline size_t bytes(size_t rows, size_t width) {
    return rows * ((1 + kBanks) * width * sizeof(float) + sizeof(int));
}

// All source work is on stream 0 of the pair and all consumers on stream 1.
// The caller waits for those consumers before reusing this pinned slab.
inline cudaError_t copy(const State& from, const State& to, size_t rows, size_t width, void* host,
                        const cudaEvent_t (&ready)[kSpans][pfx_copy::kPipelinePieces],
                        cudaStream_t send, cudaStream_t receive) {
    auto* slab = static_cast<uint8_t*>(host);
    const size_t hidden_bytes = rows * width * sizeof(float);
    for (int leg = 0; leg < 2; ++leg) {
        cudaError_t err = cudaSetDevice(leg);
        if (err != cudaSuccess) return err;
        const State& state = leg == 0 ? from : to;
        for (int i = 0; i < kSpans; ++i) {
            void* buffer = i == 0 ? static_cast<void*>(state.hidden)
                : i == kSpans - 1 ? static_cast<void*>(state.positions)
                : static_cast<void*>(state.banks + (i - 1) * state.bank_stride);
            const size_t span = i == kSpans - 1 ? rows * sizeof(int) : hidden_bytes;
            const int pieces = pfx_copy::pieces(span, true);
            if (leg == 0)
                err = pfx_copy::download(slab + i * hidden_bytes, buffer, span, pieces, ready[i], send);
            else
                err = pfx_copy::upload(buffer, slab + i * hidden_bytes, span, pieces, ready[i], receive);
            if (err != cudaSuccess) return err;
        }
    }
    return cudaSuccess;
}

}  // namespace ik2::layer_handoff
