// src/kernels/cuda/qsa_ext_decode_attn.cu - Clean-room MIT grouped-head split-K QSA KVarN + PT decode attention.
//
// SPDX-License-Identifier: MIT
//
// Architecture (Qwen 3.8: n_head=24, n_head_kv=2, G=12, head_dim=256):
//   - Chunk kernel: grid(n_chunks, n_head_kv, n_q), block = 384 (12 warps, 1 warp per Q head).
//       * CHUNK = 32 cells per CTA (~130 CTAs at top_k=2048 -> high SM occupancy on RTX 3090).
//       * Q stays in registers across all 32 lanes (strided-by-32: d = k*32 + lane, k=0..7), so both
//         2x128-pt slice WHT and 256-pt FWHT execute purely in registers with full-mask warp shuffles.
//       * Cooperative TILE = 12 row staging in static shared memory (~15 KB total, well under 32 KB for
//         HIP/SYCL and >= 2 CTAs/SM with __launch_bounds__(384, 2) and <= 80 regs/thread).
//       * Separate rotated-body (acc_rot) and exact-ring (acc_exact) accumulators share one online softmax.
//       * All-cold fast path skips exact-ring Q selection, acc_exact updates, and exact scratch writes.
//   - Merge kernel: grid(n_head, n_q), block = 256.
//       * Combines active chunks (skipping unread exact/rot partials) and applies the mode-matched inverse
//         WHT ONCE to the merged acc_rot (2x128-pt for KVarN, 256-pt for q4_0+PT/k8v4+PT, none for int8+PT).
//   - HIP/SYCL clean: alignas(16) __shared__, full warp mask 0xffffffffu, only mapped CUDA runtime calls.

#include "maya/kernels/qsa_ext_attn.hpp"
#include "maya/kernels/kv_q4.hpp"
#include "maya/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace maya::kernels {
namespace {

constexpr int HD = 256;
constexpr int G = 12;
constexpr int CHUNK = 32;
constexpr int TILE = 12;
constexpr int THREADS = G * 32;  // 384 (1 warp per Q head)

// EXT_MODE values:
//   0 = KVarN (2x128-pt slice WHT on Q and acc_rot)
//   1 = int8 + PT (unrotated Q and V)
//   2 = q4_0 + PT (256-pt FWHT on Q and acc_rot)
//   3 = k8v4 + PT (unrotated Q, 256-pt FWHT on acc_rot)
constexpr int kExtKVarN = 0;
constexpr int kExtInt8 = 1;
constexpr int kExtQ4 = 2;
constexpr int kExtK8V4 = 3;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Orthonormal 128-pt WHT on 4 elements held strided-by-32 in one warp (lane + 0/32/64/96).
__device__ __forceinline__ void wht128_warp(float& x0, float& x1, float& x2, float& x3, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, x0, s);
        const float p1 = __shfl_xor_sync(0xffffffffu, x1, s);
        const float p2 = __shfl_xor_sync(0xffffffffu, x2, s);
        const float p3 = __shfl_xor_sync(0xffffffffu, x3, s);
        const bool lo = (lane & s) == 0;
        x0 = lo ? (x0 + p0) : (p0 - x0);
        x1 = lo ? (x1 + p1) : (p1 - x1);
        x2 = lo ? (x2 + p2) : (p2 - x2);
        x3 = lo ? (x3 + p3) : (p3 - x3);
    }
    float t0 = x0 + x1, t1 = x0 - x1, t2 = x2 + x3, t3 = x2 - x3;
    x0 = (t0 + t2) * kKvarnInvSqrt128;
    x2 = (t0 - t2) * kKvarnInvSqrt128;
    x1 = (t1 + t3) * kKvarnInvSqrt128;
    x3 = (t1 - t3) * kKvarnInvSqrt128;
}

// Orthonormal 256-pt FWHT on 8 elements held strided-by-32 in one warp (lane + k*32, k=0..7).
__device__ __forceinline__ void fwht256_warp(float r[8], int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float p = __shfl_xor_sync(0xffffffffu, r[k], s);
            r[k] = (lane & s) == 0 ? (r[k] + p) : (p - r[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const float a = r[k], b = r[k + 1];
        r[k] = a + b;
        r[k + 1] = a - b;
    }
#pragma unroll
    for (int k = 0; k < 8; k += 4) {
        const float a0 = r[k], b0 = r[k + 2];
        const float a1 = r[k + 1], b1 = r[k + 3];
        r[k] = a0 + b0; r[k + 2] = a0 - b0;
        r[k + 1] = a1 + b1; r[k + 3] = a1 - b1;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = r[k], b = r[k + 4];
        r[k] = (a + b) * 0.0625f;
        r[k + 4] = (a - b) * 0.0625f;
    }
}

__device__ __forceinline__ float rcp_fast(float x) {
#if defined(__CUDA_ARCH__) && !defined(MAYA_USE_HIP) && !defined(SYCL_LANGUAGE_VERSION)
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return 1.0f / x;
#endif
}

// Extract one 128-element KVarN slice row in the WHT128-rotated basis directly into dst as float4
// (4 contiguous elements per lane -> uint8/uint16/uint32 zero-shuffle paths for 2/4/8 bits,
// 2-shuffle __funnelshift_r for 3/5/6/7 bits, single coalesced uint2 col_scale load, sts.128 write).
template <int BITS>
__device__ __forceinline__ void unpack_kvarn_slice_contig_f32(const uint8_t* __restrict__ slice_ptr,
                                                              int tok, int lane, float* __restrict__ dst) {
    constexpr uint32_t kMask = (1u << BITS) - 1u;
    constexpr int kWords = 4 * BITS;

    const uint16_t* row_min_h = reinterpret_cast<const uint16_t*>(slice_ptr + kKvarnRowMinOffset);
    const uint16_t* row_step_h = reinterpret_cast<const uint16_t*>(slice_ptr + kKvarnRowStepOffset);
    const uint16_t rmin_bits = __ldg(row_min_h + tok);
    const uint16_t rstep_bits = __ldg(row_step_h + tok);
    const uint2 cs_u2 = __ldg(reinterpret_cast<const uint2*>(slice_ptr + kKvarnColScaleOffset) + lane);

    const uint8_t* row_bytes = slice_ptr + kKvarnHeaderBytes + (size_t) tok * (size_t) (16 * BITS);
    uint32_t raw_p;
    if constexpr (BITS == 2) {
        raw_p = (uint32_t) __ldg(row_bytes + lane);
    } else if constexpr (BITS == 4) {
        raw_p = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(row_bytes) + lane);
    } else if constexpr (BITS == 8) {
        raw_p = __ldg(reinterpret_cast<const uint32_t*>(row_bytes) + lane);
    } else {
        const uint32_t* row_words = reinterpret_cast<const uint32_t*>(row_bytes);
        raw_p = (lane < kWords) ? __ldg(row_words + lane) : 0u;
    }

    const __half2* cs_h2 = reinterpret_cast<const __half2*>(&cs_u2);
    const float2 f0 = __half22float2(cs_h2[0]);
    const float2 f1 = __half22float2(cs_h2[1]);
    // FP16 max finite value is 65504.0f, so (0 < f < 65536) is exact for positive finite FP16.
    const float ic0 = (f0.x > 0.0f && f0.x < 65536.0f) ? rcp_fast(f0.x) : 0.0f;
    const float ic1 = (f0.y > 0.0f && f0.y < 65536.0f) ? rcp_fast(f0.y) : 0.0f;
    const float ic2 = (f1.x > 0.0f && f1.x < 65536.0f) ? rcp_fast(f1.x) : 0.0f;
    const float ic3 = (f1.y > 0.0f && f1.y < 65536.0f) ? rcp_fast(f1.y) : 0.0f;

    const float rmin = __half2float(__ushort_as_half(rmin_bits));
    const float rstep = __half2float(__ushort_as_half(rstep_bits));

    uint32_t q0, q1, q2, q3;
    if constexpr (BITS == 2) {
        q0 = raw_p & 0x3u;
        q1 = (raw_p >> 2) & 0x3u;
        q2 = (raw_p >> 4) & 0x3u;
        q3 = (raw_p >> 6) & 0x3u;
    } else if constexpr (BITS == 4) {
        q0 = raw_p & 0xFu;
        q1 = (raw_p >> 4) & 0xFu;
        q2 = (raw_p >> 8) & 0xFu;
        q3 = (raw_p >> 12) & 0xFu;
    } else if constexpr (BITS == 8) {
        q0 = raw_p & 0xFFu;
        q1 = (raw_p >> 8) & 0xFFu;
        q2 = (raw_p >> 16) & 0xFFu;
        q3 = raw_p >> 24;
    } else {
        const int bit_pos = lane * (4 * BITS);
        const int wi = bit_pos >> 5;
        const int bo = bit_pos & 31;
        const uint32_t lo = __shfl_sync(0xffffffffu, raw_p, wi);
        const int next_wi = (wi + 1 < kWords) ? (wi + 1) : (kWords - 1);
        const uint32_t hi = __shfl_sync(0xffffffffu, raw_p, next_wi);
        const uint32_t p = __funnelshift_r(lo, hi, bo);
        q0 = p & kMask;
        q1 = (p >> BITS) & kMask;
        q2 = (p >> (2 * BITS)) & kMask;
        q3 = (p >> (3 * BITS)) & kMask;
    }

    *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(
        fmaf((float) q0, rstep, rmin) * ic0,
        fmaf((float) q1, rstep, rmin) * ic1,
        fmaf((float) q2, rstep, rmin) * ic2,
        fmaf((float) q3, rstep, rmin) * ic3);
}

__device__ __forceinline__ void load_kvarn_row_f32(const uint8_t* __restrict__ side_pool,
                                                   int cell, int kvh, int n_head_kv, int bits,
                                                   int lane, float* __restrict__ dst) {
    const int slices_per_side = n_head_kv * kKvarnSlicesPerHead;
    const size_t sbytes = (size_t) kvarn_slice_bytes(bits);
    const int group = cell / kKvarnTileTokens;
    const int tok = cell & (kKvarnTileTokens - 1);
    const size_t base_slice = (size_t) group * (size_t) slices_per_side + (size_t) kvh * kKvarnSlicesPerHead;

    const uint8_t* p0 = side_pool + base_slice * sbytes;
    const uint8_t* p1 = p0 + sbytes;
    switch (bits) {
        case 2: unpack_kvarn_slice_contig_f32<2>(p0, tok, lane, dst); unpack_kvarn_slice_contig_f32<2>(p1, tok, lane, dst + 128); break;
        case 3: unpack_kvarn_slice_contig_f32<3>(p0, tok, lane, dst); unpack_kvarn_slice_contig_f32<3>(p1, tok, lane, dst + 128); break;
        case 4: unpack_kvarn_slice_contig_f32<4>(p0, tok, lane, dst); unpack_kvarn_slice_contig_f32<4>(p1, tok, lane, dst + 128); break;
        case 5: unpack_kvarn_slice_contig_f32<5>(p0, tok, lane, dst); unpack_kvarn_slice_contig_f32<5>(p1, tok, lane, dst + 128); break;
        case 6: unpack_kvarn_slice_contig_f32<6>(p0, tok, lane, dst); unpack_kvarn_slice_contig_f32<6>(p1, tok, lane, dst + 128); break;
        case 7: unpack_kvarn_slice_contig_f32<7>(p0, tok, lane, dst); unpack_kvarn_slice_contig_f32<7>(p1, tok, lane, dst + 128); break;
        case 8: unpack_kvarn_slice_contig_f32<8>(p0, tok, lane, dst); unpack_kvarn_slice_contig_f32<8>(p1, tok, lane, dst + 128); break;
        default:
            *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(dst + 128 + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            break;
    }
}

__device__ __forceinline__ void load_ring_row_f32(const uint16_t* __restrict__ ring,
                                                  int cell, int ring_cap, int kvh, int n_head_kv,
                                                  int lane, float* __restrict__ dst) {
    const int ring_row = cell % ring_cap;
    const uint16_t* row = ring + ((size_t) ring_row * (size_t) n_head_kv + (size_t) kvh) * HD;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int d = k * 32 + lane;
        dst[d] = __half2float(__ushort_as_half(__ldg(row + d)));
    }
}

__device__ __forceinline__ void load_int8_row_f32(const int8_t* __restrict__ codes,
                                                  const uint16_t* __restrict__ scales,
                                                  long long row, int lane, float* __restrict__ dst) {
    const int8_t* crow = codes + row * HD;
    const uint16_t* srow = scales + row * (HD / KV_Q8_GROUP);
    // Strided-by-32: k=0,1 -> group 0; k=2,3 -> group 1; k=4,5 -> group 2; k=6,7 -> group 3.
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float sc = __half2float(__ushort_as_half(__ldg(srow + g)));
        const int d0 = g * 64 + lane;
        const int d1 = d0 + 32;
        dst[d0] = (float) __ldg(crow + d0) * sc;
        dst[d1] = (float) __ldg(crow + d1) * sc;
    }
}

__device__ __forceinline__ void load_q4_row_f32(const uint8_t* __restrict__ pool,
                                                long long row, int lane, float* __restrict__ dst) {
    constexpr int bytes_per_head = (HD / QK4_0) * (int) sizeof(block_q4_0);
    const block_q4_0* blks = reinterpret_cast<const block_q4_0*>(pool + row * bytes_per_head);
    const int j = (lane < 16) ? lane : (lane - 16);
#pragma unroll
    for (int b = 0; b < HD / QK4_0; ++b) {
        const block_q4_0* blk = blks + b;
        const float d = __half2float(__ushort_as_half(__ldg(&blk->d)));
        const uint8_t byte = __ldg(blk->qs + j);
        const int nib = (lane < 16) ? ((int) (byte & 0x0Fu) - 8) : ((int) (byte >> 4) - 8);
        dst[b * QK4_0 + lane] = (float) nib * d;
    }
}

template <int EXT_MODE>
__device__ __forceinline__ void stage_kv_row(bool value, int cell, int is_exact, long long srow,
                                             const QsaAttnPools& p, const KvExtDesc& ext,
                                             int kvh, int n_head_kv, int lane, float* __restrict__ dst) {
    if (is_exact) {
        load_ring_row_f32(value ? ext.v_ring : ext.k_ring, cell, ext.ring_cap, kvh, n_head_kv, lane, dst);
        return;
    }
    if constexpr (EXT_MODE == kExtKVarN) {
        load_kvarn_row_f32(value ? ext.v_kvarn : ext.k_kvarn, cell, kvh, n_head_kv,
                           value ? ext.v_bits : ext.k_bits, lane, dst);
    } else if constexpr (EXT_MODE == kExtInt8) {
        load_int8_row_f32(value ? p.v_q : p.k_q, value ? p.v_scale : p.k_scale, srow, lane, dst);
    } else if constexpr (EXT_MODE == kExtQ4) {
        load_q4_row_f32(value ? p.v_q4 : p.k_q4, srow, lane, dst);
    } else {  // kExtK8V4
        if (value) load_q4_row_f32(p.v_q4, srow, lane, dst);
        else load_int8_row_f32(p.k_q, p.k_scale, srow, lane, dst);
    }
}

template <int EXT_MODE>
__global__ void __launch_bounds__(THREADS, 2) ext_attn_chunk_kernel(
    const float* __restrict__ q, QsaAttnPools p, KvExtDesc ext,
    const KvExtState* __restrict__ ext_state,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc_rot, float* __restrict__ part_acc_exact,
    float* __restrict__ part_m, float* __restrict__ part_l,
    float* __restrict__ part_flags,
    int n_chunks, int cap, long long scratch_stride) {
    // Batch indexing (blockIdx.z = query index).
    const size_t qi = (size_t) blockIdx.z;
    q += qi * (size_t) (n_kv_heads * G) * HD;
    ids += qi * (size_t) cap;
    steps += qi * (size_t) kStepCount;
    part_acc_rot += qi * (size_t) scratch_stride;
    part_acc_exact += qi * (size_t) scratch_stride;
    part_m += qi * (size_t) scratch_stride;
    part_l += qi * (size_t) scratch_stride;
    part_flags += qi * (size_t) scratch_stride;

    alignas(16) __shared__ float sm_row[TILE][HD];      // 12 KB: bank-conflict-free strided-by-32 staging
    alignas(16) __shared__ float sm_prob[G][CHUNK];     // 1.5 KB: scores -> softmax probs
    alignas(16) __shared__ int32_t sm_cell[CHUNK];
    alignas(16) __shared__ long long sm_srow[CHUNK];
    alignas(16) __shared__ uint8_t sm_exact[CHUNK];
    alignas(16) __shared__ int32_t sm_has_rot;
    alignas(16) __shared__ int32_t sm_has_exact;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..11 == local Q head
    const int lane = tid & 31;   // 0..31
    const int chunk = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int c0 = chunk * CHUNK;
    const int n_ids = __ldg(steps + kStepWidth);
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;

    if (n_here <= 0) {
        if (tid < G) {
            part_m[slot * G + tid] = -FLT_MAX;
            part_l[slot * G + tid] = 0.0f;
            part_flags[slot * G + tid] = 0.0f;
        }
        return;
    }

    const int q_pos = __ldg(steps + kStepPos);
    int read_cut = 0;
    if constexpr (EXT_MODE == kExtKVarN) {
        const int sg = ext_state ? __ldg(&ext_state->sealed_groups) : ext.max_groups;
        const int cut_q = kv_ext_kvarn_cutoff(q_pos, ext.pt_tail);
        const int cut_sg = sg * kKvarnTileTokens;
        read_cut = cut_q < cut_sg ? cut_q : cut_sg;
    } else {
        read_cut = kv_ext_std_cutoff(q_pos, ext.pt_tail);
    }

    // Cooperative metadata setup in warp 0 (1 lane per cell).
    if (warp == 0) {
        int cell = -1;
        uint8_t is_ex = 0u;
        long long srow = -1;
        const bool valid = lane < n_here;
        if (valid) {
            cell = __ldg(ids + c0 + lane);
            is_ex = (cell >= read_cut) ? 1u : 0u;
            if constexpr (EXT_MODE != kExtKVarN) {
                if (!is_ex) {
                    const long long page = (long long) __ldg(p.page_table + cell / page_size);
                    srow = (page * (long long) n_kv_heads + (long long) kvh) * (long long) page_size +
                           (long long) (cell % page_size);
                }
            }
        }
        sm_cell[lane] = cell;
        sm_exact[lane] = is_ex;
        sm_srow[lane] = srow;
        const unsigned m_ex = __ballot_sync(0xffffffffu, valid && is_ex != 0u);
        const unsigned m_rot = __ballot_sync(0xffffffffu, valid && is_ex == 0u);
        if (lane == 0) {
            sm_has_exact = (m_ex != 0u) ? 1 : 0;
            sm_has_rot = (m_rot != 0u) ? 1 : 0;
        }
    }

    // Load this warp's Q head into strided-by-32 registers.
    const float* qh = q + (size_t) (kvh * G + warp) * HD;
    float q_raw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) q_raw[k] = __ldg(qh + k * 32 + lane);

    __syncthreads();
    const bool has_rot = sm_has_rot != 0;
    const bool has_exact = sm_has_exact != 0;

    // Prepare rotated Q ONLY for modes that need rotated K dot products and ONLY when chunk has body cells.
    float q_rot[8];
    if constexpr (EXT_MODE == kExtKVarN) {
        if (has_rot) {
#pragma unroll
            for (int k = 0; k < 8; ++k) q_rot[k] = q_raw[k];
            wht128_warp(q_rot[0], q_rot[1], q_rot[2], q_rot[3], lane);
            wht128_warp(q_rot[4], q_rot[5], q_rot[6], q_rot[7], lane);
        }
    } else if constexpr (EXT_MODE == kExtQ4) {
        if (has_rot) {
#pragma unroll
            for (int k = 0; k < 8; ++k) q_rot[k] = q_raw[k];
            fwht256_warp(q_rot, lane);
        }
    }

    // ---- Phase 1: Q.K scores over tiles of TILE = 12 cells (all 12 warps load 1 row each) ----
    for (int t0 = 0; t0 < n_here; t0 += TILE) {
        const int t_n = min(TILE, n_here - t0);
        if (warp < t_n) {
            const int c = t0 + warp;
            stage_kv_row<EXT_MODE>(false, sm_cell[c], sm_exact[c], sm_srow[c], p, ext, kvh, n_kv_heads, lane,
                                   sm_row[warp]);
        }
        __syncthreads();

        for (int j = 0; j < t_n; ++j) {
            const float* kr = sm_row[j];
            const bool is_ex = (sm_exact[t0 + j] != 0u);
            float dot = 0.0f;
            if constexpr (EXT_MODE == kExtKVarN || EXT_MODE == kExtQ4) {
                if (!has_exact) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) dot = fmaf(q_rot[k], kr[k * 32 + lane], dot);
                } else if (!has_rot) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) dot = fmaf(q_raw[k], kr[k * 32 + lane], dot);
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float qv = is_ex ? q_raw[k] : q_rot[k];
                        dot = fmaf(qv, kr[k * 32 + lane], dot);
                    }
                }
            } else {
                // int8+PT and k8v4+PT: K is unrotated in both body and ring.
#pragma unroll
                for (int k = 0; k < 8; ++k) dot = fmaf(q_raw[k], kr[k * 32 + lane], dot);
            }
            dot = warp_sum(dot);
            if (lane == 0) sm_prob[warp][t0 + j] = dot * scale;
        }
        __syncthreads();
    }

    // ---- Phase 2: Per-head chunk softmax (1 lane per cell) ----
    const float sc = (lane < n_here) ? sm_prob[warp][lane] : -FLT_MAX;
    const float m = warp_max(sc);
    const float ev = (lane < n_here) ? __expf(sc - m) : 0.0f;
    sm_prob[warp][lane] = ev;
    const float l = warp_sum(ev);
    if (lane == 0) {
        part_m[slot * G + warp] = m;
        part_l[slot * G + warp] = l;
        const int flg = (has_rot ? 1 : 0) | (has_exact ? 2 : 0);
        part_flags[slot * G + warp] = (float) flg;
    }

    // ---- Phase 3: P.V accumulation (separate rotated-body and exact-ring accumulators) ----
    float acc_rot[8];
    float acc_exact[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc_rot[k] = 0.0f;
        acc_exact[k] = 0.0f;
    }

    for (int t0 = 0; t0 < n_here; t0 += TILE) {
        const int t_n = min(TILE, n_here - t0);
        if (warp < t_n) {
            const int c = t0 + warp;
            stage_kv_row<EXT_MODE>(true, sm_cell[c], sm_exact[c], sm_srow[c], p, ext, kvh, n_kv_heads, lane,
                                   sm_row[warp]);
        }
        __syncthreads();

        if (!has_exact) {
            // All-cold fast path (common case: ~30/32 chunks at top_k=2048).
            for (int j = 0; j < t_n; ++j) {
                const float w = sm_prob[warp][t0 + j];
                const float* vr = sm_row[j];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc_rot[k] = fmaf(w, vr[k * 32 + lane], acc_rot[k]);
            }
        } else if (!has_rot) {
            for (int j = 0; j < t_n; ++j) {
                const float w = sm_prob[warp][t0 + j];
                const float* vr = sm_row[j];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc_exact[k] = fmaf(w, vr[k * 32 + lane], acc_exact[k]);
            }
        } else {
            for (int j = 0; j < t_n; ++j) {
                const float w = sm_prob[warp][t0 + j];
                const float* vr = sm_row[j];
                const bool is_ex = (sm_exact[t0 + j] != 0u);
                if (is_ex) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc_exact[k] = fmaf(w, vr[k * 32 + lane], acc_exact[k]);
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc_rot[k] = fmaf(w, vr[k * 32 + lane], acc_rot[k]);
                }
            }
        }
        __syncthreads();
    }

    const size_t base = ((size_t) slot * G + (size_t) warp) * HD;
    if (has_rot) {
#pragma unroll
        for (int k = 0; k < 8; ++k) part_acc_rot[base + k * 32 + lane] = acc_rot[k];
    }
    if (has_exact) {
#pragma unroll
        for (int k = 0; k < 8; ++k) part_acc_exact[base + k * 32 + lane] = acc_exact[k];
    }
}

template <int EXT_MODE>
__global__ void __launch_bounds__(HD) ext_attn_merge_kernel(
    const float* __restrict__ part_acc_rot, const float* __restrict__ part_acc_exact,
    const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ part_flags,
    int n_chunks, float* __restrict__ attn, long long scratch_stride) {
    const size_t qi = (size_t) blockIdx.y;
    part_acc_rot += qi * (size_t) scratch_stride;
    part_acc_exact += qi * (size_t) scratch_stride;
    part_m += qi * (size_t) scratch_stride;
    part_l += qi * (size_t) scratch_stride;
    part_flags += qi * (size_t) scratch_stride;
    attn += qi * (size_t) gridDim.x * HD;

    alignas(16) __shared__ float sm_rot[HD];

    const int h = (int) blockIdx.x;
    const int kvh = h / G;
    const int hl = h % G;
    const int d = (int) threadIdx.x;

    float M = -FLT_MAX;
    int any_flg = 0;
    for (int c = 0; c < n_chunks; ++c) {
        const int idx = (kvh * n_chunks + c) * G + hl;
        const int flg = (int) part_flags[idx];
        any_flg |= flg;
        if (flg != 0) M = fmaxf(M, part_m[idx]);
    }

    if (any_flg == 0 || M == -FLT_MAX) {
        attn[(size_t) h * HD + d] = 0.0f;
        return;
    }

    float L = 0.0f;
    float acc_rot = 0.0f;
    float acc_exact = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const int idx = slot * G + hl;
        const int flg = (int) part_flags[idx];
        if (flg == 0) continue;
        const float w = __expf(part_m[idx] - M);
        L = fmaf(part_l[idx], w, L);
        const size_t base = (size_t) idx * HD + d;
        if (flg & 1) acc_rot = fmaf(part_acc_rot[base], w, acc_rot);
        if (flg & 2) acc_exact = fmaf(part_acc_exact[base], w, acc_exact);
    }

    // Apply mode-matched inverse WHT ONCE to the merged rotated-body accumulator.
    if constexpr (EXT_MODE != kExtInt8) {
        if (any_flg & 1) {
            sm_rot[d] = acc_rot;
            __syncthreads();
            if (d < 32) {
                float r[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) r[k] = sm_rot[k * 32 + d];
                if constexpr (EXT_MODE == kExtKVarN) {
                    wht128_warp(r[0], r[1], r[2], r[3], d);
                    wht128_warp(r[4], r[5], r[6], r[7], d);
                } else {
                    fwht256_warp(r, d);
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) sm_rot[k * 32 + d] = r[k];
            }
            __syncthreads();
            acc_rot = sm_rot[d];
        }
    }

    attn[(size_t) h * HD + d] = (L > 0.0f) ? ((acc_rot + acc_exact) / L) : 0.0f;
}

int resolve_ext_mode(const KvExtDesc& ext, const QsaAttnPools& pools, const QsaShapes& s, const char* who) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || s.n_head_kv <= 0) {
        std::fprintf(stderr, "%s: unsupported geometry (head_dim=%lld, n_head=%lld, n_head_kv=%lld)\n",
                     who, (long long) s.head_dim, (long long) s.n_head, (long long) s.n_head_kv);
        std::exit(1);
    }
    if (ext.is_kvarn) {
        if (!maya_kvarn_pair_compiled(ext.k_bits, ext.v_bits)) {
            std::fprintf(stderr, "%s: KVarN pair (%d/%d) is not compiled\n", who, ext.k_bits, ext.v_bits);
            std::exit(1);
        }
        if (!ext.k_kvarn || !ext.v_kvarn || !ext.k_ring || !ext.v_ring || ext.ring_cap <= 0) {
            std::fprintf(stderr, "%s: incomplete KVarN pools/ring\n", who);
            std::exit(1);
        }
        return kExtKVarN;
    }
    if (!pools.page_table) {
        std::fprintf(stderr, "%s: missing page_table for standard+PT mode\n", who);
        std::exit(1);
    }
    if (ext.pt_tail > 0 && (!ext.k_ring || !ext.v_ring || ext.ring_cap <= 0)) {
        std::fprintf(stderr, "%s: missing FP16 PT ring for tail=%d\n", who, ext.pt_tail);
        std::exit(1);
    }
    if (ext.std_mode == (int32_t) KvExtStdMode::Int8) {
        if (!pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale) {
            std::fprintf(stderr, "%s: incomplete int8 pools\n", who);
            std::exit(1);
        }
        return kExtInt8;
    }
    if (ext.std_mode == (int32_t) KvExtStdMode::Q4_0) {
        if (!pools.k_q4 || !pools.v_q4) {
            std::fprintf(stderr, "%s: incomplete q4_0 pools\n", who);
            std::exit(1);
        }
        return kExtQ4;
    }
    if (ext.std_mode == (int32_t) KvExtStdMode::K8V4) {
        if (!pools.k_q || !pools.k_scale || !pools.v_q4) {
            std::fprintf(stderr, "%s: incomplete k8v4 pools\n", who);
            std::exit(1);
        }
        return kExtK8V4;
    }
    std::fprintf(stderr, "%s: unsupported std_mode=%d\n", who, ext.std_mode);
    std::exit(1);
}

template <int EXT_MODE>
void launch_ext_decode(const float* q, const QsaAttnPools& pools,
                       const KvExtDesc& ext, const KvExtState* ext_state,
                       const int32_t* ids, const int32_t* steps,
                       int64_t cap, const QsaShapes& s,
                       float* scratch, float* attn, int64_t n_q, cudaStream_t st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_ext_decode_attn_scratch_floats(cap, s);
    float* part_acc_rot = scratch;
    float* part_acc_exact = part_acc_rot + (size_t) n_chunks * (size_t) s.n_head * HD;
    float* part_m = part_acc_exact + (size_t) n_chunks * (size_t) s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * (size_t) s.n_head;
    float* part_flags = part_l + (size_t) n_chunks * (size_t) s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);

    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = (n_q - q0 < 65535) ? (n_q - q0) : 65535;
        const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) nb);
        ext_attn_chunk_kernel<EXT_MODE><<<grid, THREADS, 0, st>>>(
            q + q0 * s.n_head * HD, pools, ext, ext_state,
            ids + q0 * cap, steps + q0 * kStepCount,
            (int) s.n_head_kv, (int) s.page_size, scale,
            part_acc_rot, part_acc_exact, part_m, part_l, part_flags,
            n_chunks, (int) cap, stride);
        ext_attn_merge_kernel<EXT_MODE><<<dim3((unsigned) s.n_head, (unsigned) nb), HD, 0, st>>>(
            part_acc_rot, part_acc_exact, part_m, part_l, part_flags,
            n_chunks, attn + q0 * s.n_head * HD, stride);
    }
}

void dispatch_ext_decode(int ext_mode, const float* q, const QsaAttnPools& pools,
                         const KvExtDesc& ext, const KvExtState* ext_state,
                         const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s,
                         float* scratch, float* attn, int64_t n_q, void* stream, const char* who) {
    cudaStream_t st = (cudaStream_t) stream;
    switch (ext_mode) {
        case kExtKVarN:
            launch_ext_decode<kExtKVarN>(q, pools, ext, ext_state, ids, steps, cap, s, scratch, attn, n_q, st);
            break;
        case kExtInt8:
            launch_ext_decode<kExtInt8>(q, pools, ext, ext_state, ids, steps, cap, s, scratch, attn, n_q, st);
            break;
        case kExtQ4:
            launch_ext_decode<kExtQ4>(q, pools, ext, ext_state, ids, steps, cap, s, scratch, attn, n_q, st);
            break;
        case kExtK8V4:
            launch_ext_decode<kExtK8V4>(q, pools, ext, ext_state, ids, steps, cap, s, scratch, attn, n_q, st);
            break;
        default:
            break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", who, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

uint64_t qsa_ext_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (uint64_t) (2 * HD + 3) + 64u;
}

void qsa_ext_decode_attn_step(const float* q, const QsaAttnPools& pools,
                              const KvExtDesc& ext, const KvExtState* ext_state,
                              const int32_t* ids, const int32_t* step,
                              int64_t cap, const QsaShapes& s,
                              float* scratch, float* attn, void* stream) {
    if (cap <= 0 || !q || !ids || !step || !scratch || !attn) {
        std::fprintf(stderr, "qsa_ext_decode_attn_step: missing required buffers\n");
        std::exit(1);
    }
    if (ext.is_kvarn && !ext_state) {
        std::fprintf(stderr, "qsa_ext_decode_attn_step: ext_state is required for KVarN\n");
        std::exit(1);
    }
    const int ext_mode = resolve_ext_mode(ext, pools, s, "qsa_ext_decode_attn_step");
    dispatch_ext_decode(ext_mode, q, pools, ext, ext_state, ids, step, cap, s, scratch, attn, 1, stream,
                        "qsa_ext_decode_attn_step");
}

void qsa_ext_decode_attn_batch(const float* q, const QsaAttnPools& pools,
                               const KvExtDesc& ext, const KvExtState* ext_state,
                               const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s,
                               float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (cap <= 0 || !q || !ids || !steps || !scratch || !attn) {
        std::fprintf(stderr, "qsa_ext_decode_attn_batch: missing required buffers\n");
        std::exit(1);
    }
    const int ext_mode = resolve_ext_mode(ext, pools, s, "qsa_ext_decode_attn_batch");
    dispatch_ext_decode(ext_mode, q, pools, ext, ext_state, ids, steps, cap, s, scratch, attn, n_q, stream,
                        "qsa_ext_decode_attn_batch");
}

}  // namespace maya::kernels
