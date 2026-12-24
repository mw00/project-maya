// Project Maya - nemochonk
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
#pragma once

#include "../../qwen4moe/gpu/q4k_kvarn.h"

namespace nc::kvarn {

static __global__ void append_ring(uint16_t * rk, uint16_t * rv, int64_t rows,
                                   const float * k, const float * v, int64_t pos, const int64_t * d_pos, int skip) {
    const int64_t row = (d_pos ? *d_pos : pos) + skip + blockIdx.x;
    const size_t src = size_t(skip + blockIdx.x) * 256 + threadIdx.x;
    const size_t dst = (row % rows) * 256 + threadIdx.x;
    rk[dst] = q4_f32_to_f16(k[src]);
    rv[dst] = q4_f32_to_f16(v[src]);
}

// Only the first closed group can straddle the append boundary.
// The ring wraps at whole groups unless it covers the entire context.
struct GroupInput {
    const uint16_t * old;
    const float * current;
    int64_t offset;

    Q4_DEV uint16_t operator[](int i) const {
        return offset + i < 0 ? old[i] : q4_f32_to_f16(current[offset + i]);
    }
};

// Each CTA owns a channel slice of a newly completed group. Rewriting a
// suffix automatically replaces its fit when the group closes again.
static __global__ Q4_LAUNCH_BOUNDS(q4::kvarn::seal_threads)
void seal_groups(const uint16_t * rk, const uint16_t * rv, int64_t rows,
                 const float * current_k, const float * current_v,
                 int64_t pos, const int64_t * d_pos, int count,
                 uint8_t * k, uint8_t * v, int kb, int vb, int passes,
                 uint8_t * host_k, uint8_t * host_v, int64_t resident_groups) {
    Q4_DYNAMIC_SMEM(unsigned char, scratch);
    const int64_t start = d_pos ? *d_pos : pos;
    const int64_t group = start / 128 + blockIdx.x;
    const int64_t end = (start + count) / 128;
    if (group >= end) return;

    const bool value = blockIdx.y >= 2;
    const int slice = blockIdx.y % 2;
    const int bits = value ? vb : kb;
    const int bytes = q4::kvarn::tile_bytes(bits);
    const auto * src = (value ? rv : rk) + ((group * 128) % rows) * 256 + slice * 128;
    const GroupInput input{src, (value ? current_v : current_k) + slice * 128, (group * 128 - start) * 256};
    auto * mapped = value ? host_v : host_k;
    if (mapped) mapped += (2 * group + slice) * bytes;
    // Large appends can wrap the resident buffer repeatedly. Only the last
    // resident_groups closed groups may write their slots.
    const bool resident = !mapped || group >= end - resident_groups;
    const int64_t slot = mapped ? group % resident_groups : group;
    auto * tile = resident ? (value ? v : k) + (2 * slot + slice) * bytes : mapped;
    q4::kvarn::seal_indexed(q4_item{}, scratch, input, 256, tile, bits, passes);
    if (mapped && resident) {
        __syncthreads();
        for (int i = threadIdx.x; i < bytes / int(sizeof(uint4)); i += blockDim.x) {
            reinterpret_cast<uint4 *>(mapped)[i] = reinterpret_cast<const uint4 *>(tile)[i];
        }
    }
}

// Seal before attention. Preserve the previous tail through all sub-batches.
// For Q8+PT the existing Q8 writer handles the base, so both bits are zero.
inline cudaError_t prepare(uint16_t * ring_k, uint16_t * ring_v, int64_t ring_rows,
                          const float * k, const float * v, int64_t pos0, const int64_t * d_pos0, int T,
                          uint8_t * dst_k, uint8_t * dst_v, int k_bits, int v_bits, int passes,
                          uint8_t * mapped_k, uint8_t * mapped_v, int64_t resident_rows, cudaStream_t st) {
    const bool packed = k_bits || v_bits;
    if (!ring_k || !ring_v || !k || !v || T <= 0 || ring_rows <= 0 ||
        (packed && (!dst_k || !dst_v || !q4::kvarn::tile_bytes(k_bits) || !q4::kvarn::tile_bytes(v_bits) ||
                    (passes != 8 && passes != 16) ||
                    ((mapped_k || mapped_v) && (!mapped_k || !mapped_v || resident_rows <= 0 || resident_rows % 128))))) {
        return cudaErrorInvalidValue;
    }
    if (!packed) return cudaSuccess;
    const int groups = d_pos0 ? 1 + (T - 1) / 128 : int((pos0 % 128 + T) / 128);
    if (!groups) return cudaSuccess;
    seal_groups<<<dim3(groups, 4), q4::kvarn::seal_threads, q4::kvarn::seal_lds_bytes, st>>>(
        ring_k, ring_v, ring_rows, k, v, pos0, d_pos0, T, dst_k, dst_v, k_bits, v_bits, passes,
        mapped_k, mapped_v, resident_rows / 128);
    return cudaGetLastError();
}

// Each retained row has a unique destination even for multi-wrap appends.
inline cudaError_t retain(uint16_t * ring_k, uint16_t * ring_v, int64_t ring_rows,
                          const float * k, const float * v, int64_t pos0, const int64_t * d_pos0,
                          int T, cudaStream_t st) {
    if (!ring_k || !ring_v || !k || !v || T <= 0 || ring_rows <= 0) return cudaErrorInvalidValue;
    const int skip = T > ring_rows ? T - int(ring_rows) : 0;
    append_ring<<<T - skip, 256, 0, st>>>(ring_k, ring_v, ring_rows, k, v, pos0, d_pos0, skip);
    return cudaGetLastError();
}

// Convenience path when the ring can stage the whole append.
inline cudaError_t append(uint16_t * ring_k, uint16_t * ring_v, int64_t ring_rows,
                          const float * k, const float * v, int64_t pos0, const int64_t * d_pos0, int T,
                          uint8_t * dst_k, uint8_t * dst_v, int k_bits, int v_bits, int passes,
                          uint8_t * mapped_k, uint8_t * mapped_v, int64_t resident_rows, cudaStream_t st) {
    if (T > ring_rows) return cudaErrorInvalidValue;
    const auto status = prepare(ring_k, ring_v, ring_rows, k, v, pos0, d_pos0, T, dst_k, dst_v,
                                k_bits, v_bits, passes, mapped_k, mapped_v, resident_rows, st);
    if (status != cudaSuccess) return status;
    return retain(ring_k, ring_v, ring_rows, k, v, pos0, d_pos0, T, st);
}

}  // namespace nc::kvarn
