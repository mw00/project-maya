// Project Maya - nemochonk
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
#pragma once

// Included by nc_kvarn_attn.cuh after the warp primitives.
namespace nc::kvarn::attn {

// Each warp decodes one row, then reads all eight rows for its own
// heads. Lane-major vectors keep the original channel and dot order.
struct Row {
    float4 slice[2][32];

    Q4_DEV void store(int lane, const float * x) {
        Q4_UNROLL
        for (int i = 0; i < 2; ++i)
            slice[i][lane] = make_float4(x[i*4], x[i*4+1], x[i*4+2], x[i*4+3]);
    }

    Q4_DEV void read(int lane, float * x) const {
        Q4_UNROLL
        for (int i = 0; i < 2; ++i) {
            const float4 a = slice[i][lane];
            x[4*i] = a.x;
            x[4*i+1] = a.y;
            x[4*i+2] = a.z;
            x[4*i+3] = a.w;
        }
    }
};

constexpr int tile_rows = 8;

template<bool Packed, int HeadsPerWarp, bool Full>
Q4_DEV void consume_tile(State * acc, const Row * keys, const Row * values,
                         const int * kinds, int lane, float scale) {
    #pragma unroll 4
    for (int r = 0; r < tile_rows; ++r) {
        if (!Full && kinds[r] < 0) continue;
        float key[8], value[8];
        keys[r].read(lane, key);
        values[r].read(lane, value);
        Q4_UNROLL
        for (int a = 0; a < HeadsPerWarp; ++a)
            consume<Packed>(acc[a], key, value, (!Full || HeadsPerWarp == 1) && kinds[r] != 0, scale);
    }
}

template<bool Packed, int HeadsPerWarp>
static __global__ __launch_bounds__(256, 2)
void prefill(Source k, Source v, int64_t resident, int64_t ring, int pt,
             const float * q, const int32_t * selected, int topk, float * part, float * ml,
             int64_t pos0, const int64_t * d_pos, int T, int t0, float scale) {
    constexpr int warps = tile_rows;
    __shared__ Row keys[warps], values[warps];
    __shared__ int kinds[warps];  // -1 skipped, 0 quantized, 1 raw tail
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int t = blockIdx.y, s = blockIdx.x;
    const int base = ((t * gridDim.z + blockIdx.z) * warps + warp) * HeadsPerWarp;
    const int64_t first = d_pos ? *d_pos : pos0;
    const int64_t pos = first + t0 + t, end = first + T;
    const int64_t cutoff = (Packed ? pos - pos % 128 : pos + 1) - pt;
    const int n = selected ? topk : int(pos + 1), stop = (s + 1) * n / splits;
    const int begin = s * n / splits;
    // When the split fits in one index per thread, inspect every selection.
    // Lane j of each warp holds that warp's row for tile j, in original order.
    if (Packed && HeadsPerWarp == 2 && stop - begin <= warps * 32) {
        const int idx = begin + warp + warps * lane;
        const int pick = selected && idx < stop ? selected[t * topk + idx] : idx;
        const bool valid = pick >= 0 && pick <= pos;
        const int other = __syncthreads_count(idx < stop && (!valid || pick >= cutoff));
        const bool raw = other != 0;
        // Invalid or mixed splits need the general path below.
        if (!raw || (other == stop - begin && __syncthreads_and(idx >= stop || (valid && pick >= cutoff)))) {
            // A single basis needs only one query and one running accumulator.
            // Quantized rows rotate at the split boundaries, raw rows never do.
            State acc[HeadsPerWarp] = {};
            Q4_UNROLL
            for (int a = 0; a < HeadsPerWarp; ++a) {
                initialize<false>(acc[a], q, base + a, lane);
                if (!raw) {
                    rotate(acc[a].q);
                    rotate(acc[a].q + 4);
                }
            }
            for (int start = begin; start < stop; start += warps) {
                const int row = __shfl_sync(0xffffffffu, pick, (start - begin) / warps);
                if (start + warp < stop) {
                    float key[8], value[8];
                    load_pair<true>(k, v, resident, ring, first, end, raw, row, lane, key, value);
                    keys[warp].store(lane, key);
                    values[warp].store(lane, value);
                }
                __syncthreads();
                if (start + warps <= stop) {
                    consume_tile<false, HeadsPerWarp, true>(acc, keys, values, kinds, lane, scale);
                } else {
                    for (int r = 0; r < stop - start; ++r) {
                        float key[8], value[8];
                        keys[r].read(lane, key);
                        values[r].read(lane, value);
                        Q4_UNROLL
                        for (int a = 0; a < HeadsPerWarp; ++a)
                            consume<false>(acc[a], key, value, false, scale);
                    }
                }
                __syncthreads();
            }
            Q4_UNROLL
            for (int a = 0; a < HeadsPerWarp; ++a) {
                if (!raw) {
                    rotate(acc[a].raw);
                    rotate(acc[a].raw + 4);
                }
                finish<false>(acc[a], part, ml, (base + a) * splits + s, lane);
            }
            return;
        }
    }
    State acc[HeadsPerWarp] = {};
    Q4_UNROLL
    for (int a = 0; a < HeadsPerWarp; ++a)
        initialize<Packed>(acc[a], q, base + a, lane);

    for (int start = begin; start < stop; start += warps) {
        const int i = start + warp;
        const int row = i >= stop ? -1 : selected ? selected[t * topk + i] : i;
        const bool valid = row >= 0 && row <= pos;
        const bool tail = row >= cutoff;
        if (!lane) kinds[warp] = valid ? int(tail) : -1;
        if (valid) {
            float key[8], value[8];
            load_pair<Packed>(k, v, resident, ring, first, end, tail, row, lane, key, value);
            keys[warp].store(lane, key);
            values[warp].store(lane, value);
        }
        // Paired heads reuse rotated queries across full quantized tiles.
        // Single-head warps keep mixed tiles on the unrolled path for decode.
        if (__syncthreads_and(valid && (HeadsPerWarp == 1 || !Packed || !tail)))
            consume_tile<Packed, HeadsPerWarp, true>(acc, keys, values, kinds, lane, scale);
        else
            consume_tile<Packed, HeadsPerWarp, false>(acc, keys, values, kinds, lane, scale);
        __syncthreads();
    }
    Q4_UNROLL
    for (int a = 0; a < HeadsPerWarp; ++a)
        finish<Packed>(acc[a], part, ml, (base + a) * splits + s, lane);
}
}  // namespace nc::kvarn::attn
