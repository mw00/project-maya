#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ik2::pfx_copy {

// On the dual Blackwell system four pieces are within 5% of the fastest 36/72 MiB copies. At 2 MiB the
// pipeline begins to save at least 10% in both directions.
inline constexpr int kPipelinePieces = 4;
inline constexpr size_t kPipelineMinBytes = 2u << 20;

inline int pieces(size_t bytes, bool enabled) {
    return enabled && bytes >= kPipelineMinBytes ? kPipelinePieces : 1;
}

inline size_t piece_offset(size_t bytes, int pieces, int index) {
    const size_t extra = bytes % pieces;
    const size_t i = index;
    return i * (bytes / pieces) + (i < extra ? i : extra);
}

// The events belong to the download device. Queue every piece before submitting any cross-device waits.
inline cudaError_t download(void* host, const void* source, size_t bytes, int pieces, const cudaEvent_t* ready,
                            cudaStream_t stream) {
    auto* dst = static_cast<uint8_t*>(host);
    auto* src = static_cast<const uint8_t*>(source);
    size_t offset = 0;
    for (int i = 0; i < pieces; ++i) {
        const size_t end = piece_offset(bytes, pieces, i + 1);
        cudaError_t err = cudaMemcpyAsync(dst + offset, src + offset, end - offset, cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        err = cudaEventRecord(ready[i], stream);
        if (err != cudaSuccess) return err;
        offset = end;
    }
    return cudaSuccess;
}

inline cudaError_t upload(void* destination, const void* host, size_t bytes, int pieces, const cudaEvent_t* ready,
                          cudaStream_t stream, cudaEvent_t start = nullptr) {
    auto* dst = static_cast<uint8_t*>(destination);
    auto* src = static_cast<const uint8_t*>(host);
    size_t offset = 0;
    for (int i = 0; i < pieces; ++i) {
        cudaError_t err = cudaStreamWaitEvent(stream, ready[i], 0);
        if (err != cudaSuccess) return err;
        if (i == 0 && start) {
            err = cudaEventRecord(start, stream);
            if (err != cudaSuccess) return err;
        }
        const size_t end = piece_offset(bytes, pieces, i + 1);
        err = cudaMemcpyAsync(dst + offset, src + offset, end - offset, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return err;
        offset = end;
    }
    return cudaSuccess;
}

} // namespace ik2::pfx_copy
