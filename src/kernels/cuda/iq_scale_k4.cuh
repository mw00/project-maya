// src/kernels/cuda/iq_scale_k4.cuh - the 6-bit scale/min unpacking shared by the K-quant dequantizers
// (ggml's get_scale_min_k4).
#pragma once

#include <cstdint>

namespace maya::kernels {

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

}  // namespace maya::kernels
