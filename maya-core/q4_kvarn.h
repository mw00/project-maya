// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
//
// One K or V tile spans 128 consecutive tokens and one slice of 128 channels.
// All bit widths use the same little-endian metadata and address arithmetic.
// Four 32-lane ballots per plane let a device write codes without byte races.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIP__)
#    define Q4_KVARN_HD __host__ __device__ inline
#else
#    define Q4_KVARN_HD inline
#endif

namespace q4::kvarn {

constexpr int width = 128;
constexpr int elements = width * width;
constexpr int channel_offset = 0;
constexpr int minimum_offset = 2 * width;
constexpr int step_offset = 4 * width;
constexpr int codes_offset = 6 * width;
constexpr float inv_sqrt_width = 0.08838834764831844f;

Q4_KVARN_HD constexpr int tile_bytes(int bits) {
    return bits >= 2 && bits <= 8 ? codes_offset + bits * (elements / 8) : 0;
}

// Inner-loop primitives. The caller validates the tile, bit width and coordinates.
Q4_KVARN_HD constexpr int plane_offset(int bits, int row, int plane) {
    return codes_offset + (row * bits + plane) * (width / 8);
}

Q4_KVARN_HD int read_code(const uint8_t * tile, int bits, int row, int column) {
    int code = 0;
    for (int p = 0; p < bits; ++p) {
        const int byte = tile[plane_offset(bits, row, p) + column / 8];
        code |= ((byte >> (column % 8)) & 1) << p;
    }
    return code;
}

// Result in the rotated basis. Rotate Q after RoPE for the dot product,
// then apply the same orthonormal transform once to the attention output.
Q4_KVARN_HD float reconstruct(int code, float channel, float minimum, float step) {
    return channel * (minimum + code * step);
}

}  // namespace q4::kvarn

#undef Q4_KVARN_HD
