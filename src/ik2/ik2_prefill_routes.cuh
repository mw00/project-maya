#pragma once

#include <cub/device/device_radix_sort.cuh>

#include <bit>
#include <cstdint>

namespace ik2::prefill_routes {

struct Scratch {
    uint32_t* keys = nullptr;
    uint32_t* sorted = nullptr;
    int* starts = nullptr;
    int* tiles = nullptr;    // (opt-in: the grouped MMA launch consumes these device offsets)
    bool small_tiles = false;
    cudaEvent_t host_ready = nullptr;   // (hybrid: only the expert-offset readback, not the layer's compute)
    void* temporary = nullptr;
    size_t bytes = 0;
};

inline int slot_bits(unsigned slots) {
    return std::bit_width(slots - 1);
}

inline cudaError_t sort(Scratch& scratch, int slots, int experts, cudaStream_t stream) {
    const int bits = slot_bits(slots);
    size_t bytes = scratch.bytes;
    const cudaError_t error = cub::DeviceRadixSort::SortKeys(
        scratch.temporary, bytes, scratch.keys, scratch.sorted, slots, bits,
        bits + std::bit_width((unsigned) experts - 1), stream);
    if (!scratch.temporary) scratch.bytes = bytes;
    return error;
}

__global__ void keys(const int* top, uint32_t* out, int slots, int bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < slots) out[i] = ((uint32_t) top[i] << bits) | i;
}

__global__ void starts(const uint32_t* sorted, int* out, int slots, int experts, int bits) {
    const int expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert > experts) return;
    int lo = 0, hi = slots;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (sorted[mid] >> bits < (unsigned) expert) lo = mid + 1;
        else hi = mid;
    }
    out[expert] = lo;
}

__global__ void rows(const uint32_t* sorted, const float* weights, int slots, int bits, int picks,
                     const float* gate, const float* up, const float* down, int* tokens, int* inverse,
                     float* sg, float* su, float* wtr) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= slots) return;
    const uint32_t key = sorted[row];
    const int expert = key >> bits, pick = key & ((1u << bits) - 1);
    tokens[row] = pick / picks;
    inverse[pick] = row;
    sg[row] = gate ? gate[expert] : 1.0f;
    su[row] = up ? up[expert] : 1.0f;
    wtr[row] = __fmul_rn(weights[pick], down ? down[expert] : 1.0f);
}

}  // namespace ik2::prefill_routes
