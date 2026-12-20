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

inline void* span_data(const State& state, int span) {
    if (span == 0) return state.hidden;
    if (span == kSpans - 1) return state.positions;
    return state.banks + (span - 1) * state.bank_stride;
}

inline size_t bytes(size_t rows, size_t width, unsigned packed_banks = 0) {
    const int packed = std::popcount(packed_banks);
    return rows * ((1 + kBanks - packed) * width * sizeof(float) + sizeof(int)) +
           packed * pfx_half::bytes(rows, width);
}

// Preserve the FP32 bits and position while putting all six spans on one peer copy.
template<bool Pack>
static __global__ void decode_boundary(State state, uint8_t* wire, int width) {
    const int span = blockIdx.y;
    const int vector = blockIdx.x * blockDim.x + threadIdx.x;
    if (vector < width / 4) {
        float* row = span == 0 ? state.hidden : state.banks + (span - 1) * state.bank_stride;
        auto* live = reinterpret_cast<uint4*>(row);
        auto* packed = reinterpret_cast<uint4*>(wire) + span * (width / 4);
        if constexpr (Pack) packed[vector] = live[vector];
        else live[vector] = packed[vector];
    }
    if (span == 0 && vector == 0) {
        auto* position = reinterpret_cast<int*>(wire + (1 + kBanks) * (size_t) width * sizeof(float));
        if constexpr (Pack) *position = *state.positions;
        else *state.positions = *position;
    }
}

inline cudaError_t pack_decode(State state, uint8_t* wire, int width, cudaStream_t stream) {
    constexpr int threads = 128;
    decode_boundary<true><<<dim3((width / 4 + threads - 1) / threads, 1 + kBanks), threads, 0, stream>>>(
        state, wire, width);
    return cudaGetLastError();
}

inline cudaError_t receive_packed_decode(State state, const uint8_t* source, uint8_t* scratch, int width,
                                        cudaStream_t stream) {
    const auto error = cudaMemcpyPeerAsync(scratch, 1, source, 0, bytes(1, width), stream);
    if (error != cudaSuccess) return error;
    constexpr int threads = 128;
    decode_boundary<false><<<dim3((width / 4 + threads - 1) / threads, 1 + kBanks), threads, 0, stream>>>(
        state, scratch, width);
    return cudaGetLastError();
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
            void* buffer = span_data(state, i);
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

// Called only after the driver has enabled and verified peer access. Copies
// run on the destination stream, as in the startup link test. Keep the same
// packing as the host route, including its rule for small tails.
inline cudaError_t copy_peer(const State& from, const State& to, size_t rows, size_t width,
                             cudaEvent_t sent, cudaEvent_t received, cudaStream_t send,
                             cudaStream_t receive, Packing packing = {}) {
    const size_t hidden_bytes = rows * width * sizeof(float);
    const size_t packed_bytes = pfx_half::bytes(rows, width);
    if (rows < kPackedMinRows) packing.banks = 0;

    auto source_ready = [&] {
        cudaError_t err = cudaEventRecord(sent, send);
        if (err != cudaSuccess) return err;
        if ((err = cudaSetDevice(1)) != cudaSuccess) return err;
        return cudaStreamWaitEvent(receive, sent, 0);
    };
    auto destination_read = [&] {
        cudaError_t err = cudaEventRecord(received, receive);
        if (err != cudaSuccess) return err;
        if ((err = cudaSetDevice(0)) != cudaSuccess) return err;
        return cudaStreamWaitEvent(send, received, 0);
    };

    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) return err;
    if ((err = source_ready()) != cudaSuccess) return err;
    for (int i = 0; i < kSpans; ++i) {
        const void* source = span_data(from, i);
        void* destination = span_data(to, i);
        const bool pack = i > 0 && i < kSpans - 1 && (packing.banks & (1u << (i - 1)));
        if (!pack) {
            const size_t span = i == kSpans - 1 ? rows * sizeof(int) : hidden_bytes;
            if ((err = cudaMemcpyPeerAsync(destination, 1, source, 0, span, receive)) != cudaSuccess) return err;
            continue;
        }
        if ((err = cudaSetDevice(0)) != cudaSuccess) return err;
        pfx_half::pack<<<rows, pfx_half::kBlock, 0, send>>>(static_cast<const float*>(source), packing.buffers[0], rows, width);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        if ((err = source_ready()) != cudaSuccess) return err;
        err = cudaMemcpyPeerAsync(packing.buffers[1], 1, packing.buffers[0], 0, packed_bytes, receive);
        if (err != cudaSuccess) return err;
        // GPU 0 can repack as soon as the copy stops reading its scratch.
        if ((err = destination_read()) != cudaSuccess) return err;
        if ((err = cudaSetDevice(1)) != cudaSuccess) return err;
        pfx_half::unpack<<<rows, pfx_half::kBlock, 0, receive>>>(packing.buffers[1], static_cast<float*>(destination), rows, width);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
    }
    // A following prompt chunk may replace the sender's boundary rows.
    if ((err = destination_read()) != cudaSuccess) return err;
    return cudaSetDevice(1);
}

}  // namespace ik2::layer_handoff
