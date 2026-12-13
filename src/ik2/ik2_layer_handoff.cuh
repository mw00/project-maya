#pragma once

#include "ik2_pfx_copy.cuh"
#include "ik2_pfx_half.cuh"

#include <bit>

namespace ik2::layer_handoff {

inline constexpr int kBanks = 4;
inline constexpr int kSpans = kBanks + 2;
inline constexpr int kPackedMinRows = 128;

struct Packing {
    void* buffers[2] = {};
    unsigned banks = 0;
};

struct State {
    float* hidden;
    float* banks;
    int* positions;
    size_t bank_stride;
};

inline size_t bytes(size_t rows, size_t width, unsigned packed_banks = 0) {
    const int packed = std::popcount(packed_banks);
    return rows * ((1 + kBanks - packed) * width * sizeof(float) + sizeof(int)) +
           packed * pfx_half::bytes(rows, width);
}

inline int tile_count(int rows, int tile) {
    const int tail = rows % tile;
    // Keep the final rows in the same wire format as the rest of the pass.
    return rows / tile + (tail >= kPackedMinRows);
}

// All source work is on stream 0 of the pair and all consumers on stream 1.
// The caller waits for those consumers before reusing this pinned slab.
inline cudaError_t copy(const State& from, const State& to, size_t rows, size_t width, void* host,
                        const cudaEvent_t (&ready)[kSpans][pfx_copy::kPipelinePieces],
                        cudaStream_t send, cudaStream_t receive, Packing packing = {}, bool split_spans = true) {
    auto* slab = static_cast<uint8_t*>(host);
    const size_t hidden_bytes = rows * width * sizeof(float);
    const size_t packed_bytes = pfx_half::bytes(rows, width);
    if (rows < kPackedMinRows) packing.banks = 0;
    for (int leg = 0; leg < 2; ++leg) {
        cudaError_t err = cudaSetDevice(leg);
        if (err != cudaSuccess) return err;
        const State& state = leg == 0 ? from : to;
        size_t offset = 0;
        for (int i = 0; i < kSpans; ++i) {
            void* buffer = i == 0 ? static_cast<void*>(state.hidden)
                : i == kSpans - 1 ? static_cast<void*>(state.positions)
                : static_cast<void*>(state.banks + (i - 1) * state.bank_stride);
            const bool bank = i > 0 && i < kSpans - 1 && (packing.banks & (1u << (i - 1)));
            void* wire = buffer;
            size_t span = i == kSpans - 1 ? rows * sizeof(int) : hidden_bytes;
            if (bank) {
                // Each stream finishes using the buffer before packing or receiving the next bank.
                wire = packing.buffers[leg];
                span = packed_bytes;
                if (leg == 0) {
                    pfx_half::pack<<<rows, pfx_half::kBlock, 0, send>>>(static_cast<const float*>(buffer), wire, rows, width);
                    err = cudaGetLastError();
                    if (err != cudaSuccess) return err;
                }
            }
            const int pieces = pfx_copy::pieces(span, split_spans);
            if (leg == 0)
                err = pfx_copy::download(slab + offset, wire, span, pieces, ready[i], send);
            else
                err = pfx_copy::upload(wire, slab + offset, span, pieces, ready[i], receive);
            if (err != cudaSuccess) return err;
            if (leg == 1 && bank) {
                pfx_half::unpack<<<rows, pfx_half::kBlock, 0, receive>>>(wire, static_cast<float*>(buffer), rows, width);
                err = cudaGetLastError();
                if (err != cudaSuccess) return err;
            }
            offset += span;
        }
    }
    return cudaSuccess;
}

}  // namespace ik2::layer_handoff
