#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ik2::snapshot_copy {

struct Buffers {
    uint8_t* conv[4]{};
    uint8_t* kv[2]{};
};

struct Table {
    const Buffers* live = nullptr;
    const Buffers* saved = nullptr;
    const int* ring_rows = nullptr;
    int layers = 0;
};

inline constexpr size_t kTileBytes = 32 * 1024;

template<bool Save>
static __device__ void copy_bytes(uint8_t* live, uint8_t* saved, size_t bytes) {
    const auto* from = reinterpret_cast<const uint4*>(Save ? live : saved);
    auto* to = reinterpret_cast<uint4*>(Save ? saved : live);
    for (size_t i = threadIdx.x; i < bytes / sizeof(uint4); i += blockDim.x)
        to[i] = from[i];
}

template<bool Save>
static __global__ void copy(Table table, int slot, int snapshot, int pos, int window_rows,
                            size_t row_bytes, size_t conv_kv_bytes, size_t hidden_bytes, unsigned tiles) {
    const int layer = blockIdx.y;
    const auto& live = table.live[slot * table.layers + layer];
    const auto& saved = table.saved[snapshot * table.layers + layer];
    const unsigned part = blockIdx.x;
    if (part < 4) {
        copy_bytes<Save>(live.conv[part], saved.conv[part], 3 * (part < 2 ? conv_kv_bytes : hidden_bytes));
        return;
    }

    const int ring_rows = table.ring_rows[layer];
    if (!ring_rows) return;
    const int start = (pos - window_rows) % ring_rows;
    const size_t start_byte = start * row_bytes;
    const size_t first_bytes = min(window_rows, ring_rows - start) * row_bytes;
    const size_t total = window_rows * row_bytes;
    const unsigned bank = (part - 4) / tiles;
    const size_t offset = ((part - 4) % tiles) * kTileBytes;
    const size_t length = min(kTileBytes, total - offset);
    // A tile spanning the end of a live ring copies one range on each side.
    const size_t first = offset < first_bytes ? min(length, first_bytes - offset) : 0;
    if (first)
        copy_bytes<Save>(live.kv[bank] + start_byte + offset, saved.kv[bank] + offset, first);
    if (first < length) {
        const size_t tail = offset + first;
        copy_bytes<Save>(live.kv[bank] + (tail - first_bytes), saved.kv[bank] + tail, length - first);
    }
}

inline cudaError_t run(Table table, int slot, int snapshot, int pos, int window, size_t kv_row_bytes,
                       size_t conv_kv_bytes, size_t hidden_bytes, bool save, cudaStream_t stream) {
    const int rows = pos <= 0 ? 0 : (pos < window ? pos : window);
    const unsigned tiles = (rows * kv_row_bytes + kTileBytes - 1) / kTileBytes;
    const dim3 grid(4 + tiles * 2, table.layers);
    if (save)
        copy<true><<<grid, 128, 0, stream>>>(table, slot, snapshot, pos, rows, kv_row_bytes,
                                            conv_kv_bytes, hidden_bytes, tiles);
    else
        copy<false><<<grid, 128, 0, stream>>>(table, slot, snapshot, pos, rows, kv_row_bytes,
                                             conv_kv_bytes, hidden_bytes, tiles);
    return cudaGetLastError();
}

}  // namespace ik2::snapshot_copy
