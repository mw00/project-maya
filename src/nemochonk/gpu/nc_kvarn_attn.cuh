// Project Maya - nemochonk
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
#pragma once

#include <math_constants.h>

#include "../../qwen4moe/gpu/q4_gpu.h"
#include "../../qwen4moe/q4_kvarn.h"

namespace nc::kvarn {
namespace attn {

constexpr int splits = 16;
struct Source {
    const uint8_t * device;
    const uint8_t * mapped;
    const uint16_t * ring;
    int bits;
    const float * current;
};

// Register order is lane + 32*j. Each 128-channel slice uses its own
// orthonormal Walsh-Hadamard transform, which is also its inverse.
Q4_DEV void rotate(float * x) {
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        Q4_UNROLL
        for (int s = 1; s < 32; s *= 2) {
            const float y = __shfl_xor_sync(0xffffffffu, x[i], s);
            x[i] = threadIdx.x & s ? y - x[i] : x[i] + y;
        }
    }
    const float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
    x[0] = (a + c) * q4::kvarn::inv_sqrt_width;
    x[1] = (b + d) * q4::kvarn::inv_sqrt_width;
    x[2] = (a - c) * q4::kvarn::inv_sqrt_width;
    x[3] = (b - d) * q4::kvarn::inv_sqrt_width;
}

template<bool Packed>
Q4_DEV void load(Source src, bool tail, bool mapped, size_t slot, int row, int lane, float * x) {
    if (tail) {
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) x[j] = q4_f16_to_f32(src.ring[slot * 256 + j * 32 + lane]);
        return;
    }
    const auto * base = mapped ? src.mapped : src.device;
    if constexpr (Packed) {
        const int r = row % 128, bytes = q4::kvarn::tile_bytes(src.bits);
        Q4_UNROLL
        for (int i = 0; i < 2; ++i) {
            const auto * tile = base + (2 * slot + i) * bytes;
            const auto * meta = reinterpret_cast<const uint16_t *>(tile);
            const float lo = q4_f16_to_f32(meta[128 + r]), step = q4_f16_to_f32(meta[256 + r]);
            const auto * planes = reinterpret_cast<const uint32_t *>(tile + q4::kvarn::plane_offset(src.bits, r, 0));
            // One coalesced load covers all four words of every plane.
            const unsigned word = lane < 4 * src.bits ? planes[lane] : 0;
            // Each group of eight lanes unpacks one word per plane. A lane
            // gathers the same bit from each byte into four independent codes.
            unsigned codes = 0;
            Q4_UNROLL
            for (int p = 0; p < 8; ++p) {
                const unsigned bits = __shfl_sync(0xffffffffu, word, 4 * p + (lane >> 3));
                codes |= ((bits >> (lane & 7)) & 0x01010101u) << p;
            }
            // Read one byte from each group to restore lane + 32*j order.
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const unsigned group = __shfl_sync(0xffffffffu, codes, 8 * j + (lane & 7));
                const int code = (group >> (8 * (lane >> 3))) & 255u;
                x[4 * i + j] = q4::kvarn::reconstruct(code, q4_f16_to_f32(meta[j * 32 + lane]), lo, step);
            }
        }
    } else {
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            const auto * b = base + slot * 272 + j * 34;
            x[j] = q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(b)) * reinterpret_cast<const int8_t *>(b+2)[lane];
        }
    }
}

template<bool Packed>
Q4_DEV void load_pair(Source k, Source v, int64_t resident, int64_t ring, int64_t first, int64_t end, bool tail,
                      int row, int lane, float * key, float * value) {
    if (tail && k.current && row >= first) {
        const size_t offset = size_t(row - first) * 256 + lane;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            key[j] = q4_f16_to_f32(q4_f32_to_f16(k.current[offset + j * 32]));
            value[j] = q4_f16_to_f32(q4_f32_to_f16(v.current[offset + j * 32]));
        }
        return;
    }
    const bool mapped = resident && row < end - resident;
    const int64_t local = tail ? row % ring : resident && !mapped ? row % resident : row;
    const size_t slot = Packed && !tail ? local / 128 : local;
    load<Packed>(k, tail, mapped, slot, row, lane, key);
    load<Packed>(v, tail, mapped, slot, row, lane, value);
}

struct State {
    float q[8], rotated[8], raw[8], packed[8];
    float m, sum;
};

template<bool Packed>
Q4_DEV void initialize(State & z, const float * q, int head, int lane) {
    z.m = -CUDART_INF_F;
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) z.rotated[j] = z.q[j] = q[head * 256 + j * 32 + lane];
    if constexpr (Packed) {
        rotate(z.rotated);
        rotate(z.rotated + 4);
    }
}

template<bool Packed>
Q4_DEV void consume(State & z, const float * key, const float * value, bool tail, float scale) {
    float dot = 0;
    Q4_UNROLL
    for (int j = 0; j < 8; ++j)
        dot = fmaf(key[j], Packed && !tail ? z.rotated[j] : z.q[j], dot);
    Q4_UNROLL
    for (int d = 16; d; d /= 2) dot += __shfl_xor_sync(0xffffffffu, dot, d);
    const float score = dot * scale, m = fmaxf(z.m, score);
    // Only the smaller score needs an exponential. Keep m - m so an
    // infinite maximum still gives NaN, as in exp(infinity - infinity).
    const float factor = __expf(-fabsf(z.m - score)), unit = 1.f + (m - m);
    const float old = z.m == m ? unit : factor, w = score == m ? unit : factor;
    z.m = m;
    z.sum = fmaf(old, z.sum, w);
    // Both bases share the running maximum and normalization.
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) {
        z.raw[j] = fmaf(Packed && !tail ? 0.f : w, value[j], old * z.raw[j]);
        if constexpr (Packed) z.packed[j] = fmaf(tail ? 0.f : w, value[j], old * z.packed[j]);
    }
}

template<bool Packed>
Q4_DEV void finish(State & z, float * part, float * ml, int idx, int lane) {
    if constexpr (Packed) {
        rotate(z.packed);
        rotate(z.packed + 4);
    }
    if (!lane) {
        ml[2 * idx] = z.m;
        ml[2 * idx + 1] = z.sum;
    }
    Q4_UNROLL
    for (int j = 0; j < 8; ++j)
        part[idx * 256 + j * 32 + lane] = z.raw[j] + z.packed[j];
}

// One warp shares each decoded row between two local MQA heads. Keep the
// same partition and reduction order in prefill, verification and decode.
template<bool Packed>
static __global__ void partial(Source k, Source v, int64_t resident, int64_t ring, int pt,
                               const float * q, const int32_t * selected, int topk, float * part, float * ml,
                               int heads, int64_t pos0, const int64_t * d_pos, int T, int t0, float scale) {
    const int lane = threadIdx.x % 32, t = blockIdx.y, h = blockIdx.z * 2;
    const int s = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int64_t first = d_pos ? *d_pos : pos0;
    const int64_t pos = first + t0 + t, end = first + T;
    const int64_t cutoff = (Packed ? pos - pos % 128 : pos + 1) - pt;
    const int n = selected ? topk : int(pos + 1);
    const int base = t * heads + h;
    State acc[2] = {};
    Q4_UNROLL
    for (int a = 0; a < 2; ++a)
        initialize<Packed>(acc[a], q, base + (h + a < heads ? a : 0), lane);
    for (int i = s * n / splits; i < (s + 1) * n / splits; ++i) {
        const int row = selected ? selected[t * topk + i] : i;
        if (row < 0 || row > pos) continue;
        const bool tail = row >= cutoff;
        float key[8], value[8];
        load_pair<Packed>(k, v, resident, ring, first, end, tail, row, lane, key, value);
        Q4_UNROLL
        for (int a = 0; a < 2; ++a) consume<Packed>(acc[a], key, value, tail, scale);
    }
    Q4_UNROLL
    for (int a = 0; a < 2; ++a) {
        if (h + a < heads) finish<Packed>(acc[a], part, ml, (base + a) * splits + s, lane);
    }
}

static __global__ void merge(const float * part, const float * ml, float * out) {
    const int base = blockIdx.x * splits;
    float m = -CUDART_INF_F;
    Q4_UNROLL
    for (int i = 0; i < splits; ++i) m = fmaxf(m, ml[2 * (base + i)]);
    float sum = 0, x = 0;
    Q4_UNROLL
    for (int i = 0; i < splits; ++i) {
        const float den = ml[2 * (base + i) + 1];
        const float w = den ? __expf(ml[2 * (base + i)] - m) : 0.f;
        sum += w * den;
        x += w * part[(base + i) * 256 + threadIdx.x];
    }
    out[blockIdx.x * 256 + threadIdx.x] = sum ? x / sum : 0.f;
}
}  // namespace attn
}  // namespace nc::kvarn

#include "nc_kvarn_prefill.cuh"

namespace nc::kvarn {

// q, selected, out and scratch begin at this sub-batch. T covers the
// entire append, as do optional current_k/current_v, so residency is independent of sub-batch partitioning.
// Scratch uses the backend's [tb, heads, 16, 256 or 2] float buffers.
inline cudaError_t attention(const uint8_t * k, const uint8_t * v, const uint8_t * mapped_k,
                             const uint8_t * mapped_v, int64_t resident, const uint16_t * ring_k,
                             const uint16_t * ring_v, int64_t ring, int kb, int vb, int pt,
                             const float * q, const int32_t * selected, int topk, float * out,
                             float * part, float * ml, int heads, int64_t pos0, const int64_t * d_pos,
                             int T, int t0, int tb, float scale, cudaStream_t stream,
                             const float * current_k = nullptr, const float * current_v = nullptr) {
    const bool packed = kb || vb;
    if (!k || !v || !q || !out || !part || !ml || !ring_k || !ring_v || ring <= 0 ||
        (!!current_k != !!current_v) ||
        heads <= 0 || pt < 0 || pt % 128 || t0 < 0 || tb <= 0 || T < t0 + tb ||
        (selected && topk <= 0) || resident < 0 || (resident && (!mapped_k || !mapped_v)) ||
        (packed && (!q4::kvarn::tile_bytes(kb) || !q4::kvarn::tile_bytes(vb) || resident % 128)))
        return cudaErrorInvalidValue;
    const int warps = tb <= 8 ? 1 : 4;
    const dim3 grid(attn::splits / warps, tb, (heads + 1) / 2);
    const attn::Source keys{k, mapped_k, ring_k, kb, current_k}, values{v, mapped_v, ring_v, vb, current_v};
    if (heads == 8 || heads == 16) {
        // Small decode batches benefit from two independent groups of eight
        // heads. Larger batches have enough tiles to share rows across all 16.
        const bool paired = heads == 16 && tb > 2;
        const dim3 tiles(attn::splits, tb, paired ? 1 : heads / 8);
        if (packed && paired)
            attn::prefill<true, 2><<<tiles, 256, 0, stream>>>(
                keys, values, resident, ring, pt, q, selected, topk, part, ml, pos0, d_pos, T, t0, scale);
        else if (packed)
            attn::prefill<true, 1><<<tiles, 256, 0, stream>>>(
                keys, values, resident, ring, pt, q, selected, topk, part, ml, pos0, d_pos, T, t0, scale);
        else if (paired)
            attn::prefill<false, 2><<<tiles, 256, 0, stream>>>(
                keys, values, resident, ring, pt, q, selected, topk, part, ml, pos0, d_pos, T, t0, scale);
        else
            attn::prefill<false, 1><<<tiles, 256, 0, stream>>>(
                keys, values, resident, ring, pt, q, selected, topk, part, ml, pos0, d_pos, T, t0, scale);
    } else if (packed) {
        attn::partial<true><<<grid, warps * 32, 0, stream>>>(
            keys, values, resident, ring, pt, q, selected, topk, part, ml, heads, pos0, d_pos, T, t0, scale);
    } else {
        attn::partial<false><<<grid, warps * 32, 0, stream>>>(
            keys, values, resident, ring, pt, q, selected, topk, part, ml, heads, pos0, d_pos, T, t0, scale);
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    attn::merge<<<tb * heads, 256, 0, stream>>>(part, ml, out);
    return cudaGetLastError();
}
}  // namespace nc::kvarn
