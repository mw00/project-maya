// src/kernels/cuda/kv_kvarn.cu - Clean-room MIT KVarN ring append & fused GPU group-seal kernels.
//
// SPDX-License-Identifier: MIT
//
// Compiled per-TU with --fmad=false (CUDA) / -ffp-contract=off (HIP) so IEEE-754 operations match the CPU
// scalar oracle in include/maya/kernels/kv_kvarn.hpp byte-for-byte across all bit widths 2..8 and iters {8, 16}.
//
// Design:
//   - Register-resident CTA per (group, slice): 1024 threads (32 warps x 32 lanes, 4 rows/warp, ~34.8 KB
//     static SMEM) on CUDA; 512 threads (16 warps x 32 lanes, 8 rows/warp, ~20.5 KB static SMEM) on HIP/SYCL
//     to stay well under SYCL's 32 KB default shared memory limit.
//       * Each lane owns 4 columns (k * 32 + lane, k = 0..3).
//       * 128-pt WHT and row variance reductions execute purely in registers + full-mask warp shuffles.
//       * Column variance reductions use bank-conflict-free [kSealWarps][128] static shared memory,
//         reused for Phase 4 quantized row staging after Sinkhorn completes.
//       * All n_head_kv * (head_dim / 128) * 2 slices (8 slices for Qwen 3.8) seal in a single kernel launch.
//   - HIP/SYCL clean: alignas(16) __shared__, full warp mask 0xffffffffu, only mapped CUDA runtime calls.

#include "maya/kernels/kv_kvarn.hpp"
#include "maya/kernels/kv_ext.hpp"
#include "maya/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace maya::kernels {
namespace {

void kvarn_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_kvarn: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Balanced 128-element binary-tree reduction for a pair of rows (sum and sum_sq) held in 1 warp.
// Interleaves shuffles at each level for better ILP while matching kvarn_tree_sum_128() bit-for-bit.
__device__ __forceinline__ void warp_tree_sum_128_pair(float v0, float v1, float v2, float v3,
                                                       float q0, float q1, float q2, float q3,
                                                       float& sum_out, float& sq_out) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        v0 = v0 + __shfl_xor_sync(0xffffffffu, v0, off);
        q0 = q0 + __shfl_xor_sync(0xffffffffu, q0, off);
        v1 = v1 + __shfl_xor_sync(0xffffffffu, v1, off);
        q1 = q1 + __shfl_xor_sync(0xffffffffu, q1, off);
        v2 = v2 + __shfl_xor_sync(0xffffffffu, v2, off);
        q2 = q2 + __shfl_xor_sync(0xffffffffu, q2, off);
        v3 = v3 + __shfl_xor_sync(0xffffffffu, v3, off);
        q3 = q3 + __shfl_xor_sync(0xffffffffu, q3, off);
    }
    sum_out = (v0 + v1) + (v2 + v3);
    sq_out  = (q0 + q1) + (q2 + q3);
}

// Balanced 128-element binary-tree reduction for a single row held in 1 warp (4 elements per lane).
__device__ __forceinline__ float warp_tree_sum_128(float v0, float v1, float v2, float v3) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        v0 = v0 + __shfl_xor_sync(0xffffffffu, v0, off);
        v1 = v1 + __shfl_xor_sync(0xffffffffu, v1, off);
        v2 = v2 + __shfl_xor_sync(0xffffffffu, v2, off);
        v3 = v3 + __shfl_xor_sync(0xffffffffu, v3, off);
    }
    return (v0 + v1) + (v2 + v3);
}

// Reduce 32 warp partial sums (4 rows/warp) in exact balanced binary-tree order matching kvarn_tree_sum_128().
__device__ __forceinline__ float tree_sum_32(const float p[32]) {
    float t[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) t[i] = p[2 * i] + p[2 * i + 1];
    const float a0 = (t[0] + t[1]) + (t[2] + t[3]);
    const float a1 = (t[4] + t[5]) + (t[6] + t[7]);
    const float a2 = (t[8] + t[9]) + (t[10] + t[11]);
    const float a3 = (t[12] + t[13]) + (t[14] + t[15]);
    return (a0 + a1) + (a2 + a3);
}

// Reduce 16 warp partial sums (8 rows/warp) in exact balanced binary-tree order matching kvarn_tree_sum_128().
__device__ __forceinline__ float tree_sum_16(const float p[16]) {
    const float a0 = (p[0] + p[1]) + (p[2] + p[3]);
    const float a1 = (p[4] + p[5]) + (p[6] + p[7]);
    const float a2 = (p[8] + p[9]) + (p[10] + p[11]);
    const float a3 = (p[12] + p[13]) + (p[14] + p[15]);
    return (a0 + a1) + (a2 + a3);
}

#if !defined(MAYA_USE_HIP) && !defined(SYCL_LANGUAGE_VERSION)
constexpr int kSealWarps = 32;
#else
constexpr int kSealWarps = 16;
#endif
constexpr int kSealThreads = kSealWarps * 32;
constexpr int kSealRowsPerWarp = kKvarnTileTokens / kSealWarps;

// Write `n_tokens` rows of unrotated FP32 K and V into the modulo FP16 ring.
__global__ void kv_kvarn_ring_append_kernel(uint16_t* __restrict__ k_ring,
                                            uint16_t* __restrict__ v_ring,
                                            const float* __restrict__ k_src,
                                            const float* __restrict__ v_src,
                                            int64_t pos0, int64_t n_tokens,
                                            int ring_cap, int row_elems) {
    const int64_t total = n_tokens * (int64_t) row_elems;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t t = idx / row_elems;
    const int col = (int) (idx - t * row_elems);
    const int64_t ring_row = (pos0 + t) % (int64_t) ring_cap;
    const int64_t dst_idx = ring_row * (int64_t) row_elems + col;

    k_ring[dst_idx] = f16_from_f32(k_src[idx]);
    v_ring[dst_idx] = f16_from_f32(v_src[idx]);
}

// Device-scalar single-token ring append reading pos = step[kStepPos].
__global__ void kv_kvarn_ring_append_step_kernel(uint16_t* __restrict__ k_ring,
                                                 uint16_t* __restrict__ v_ring,
                                                 const float* __restrict__ k_src,
                                                 const float* __restrict__ v_src,
                                                 const int32_t* __restrict__ step,
                                                 int ring_cap, int row_elems) {
    const int idx = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= row_elems) return;
    const int64_t pos = (int64_t) step[kStepPos];
    const int64_t ring_row = pos % (int64_t) ring_cap;
    const int64_t dst_idx = ring_row * (int64_t) row_elems + idx;
    k_ring[dst_idx] = f16_from_f32(k_src[idx]);
    v_ring[dst_idx] = f16_from_f32(v_src[idx]);
}

// Pack one 128-code row from sm_q_row[warp] into 4 * bits aligned uint32_t words.
// Template parameter BITS in [2..8] avoids variable shifts and unrolls cleanly.
template <int BITS>
__device__ __forceinline__ void pack_row_words(const uint8_t* __restrict__ q_row,
                                               uint32_t* __restrict__ dst_words,
                                               int lane) {
    constexpr int kWords = 4 * BITS;  // 8 .. 32 words, fits in 1 warp
    if (lane >= kWords) return;

    constexpr uint32_t kMask = (1u << BITS) - 1u;
    const int bit_start = lane * 32;
    const int bit_end = bit_start + 32;
    const int c_first = bit_start / BITS;
    const int c_last = (bit_end - 1) / BITS;

    uint32_t word = 0u;
    for (int c = c_first; c <= c_last; ++c) {
        const uint32_t q = (uint32_t) q_row[c] & kMask;
        const int pos = c * BITS - bit_start;
        if (pos >= 0) {
            word |= (q << pos);
        } else {
            word |= (q >> (-pos));
        }
    }
    dst_words[lane] = word;
}

template <int BITS>
__device__ __forceinline__ void emit_packed_row(const uint8_t* __restrict__ q_row,
                                                uint8_t* __restrict__ dst_row,
                                                int lane) {
    pack_row_words<BITS>(q_row, reinterpret_cast<uint32_t*>(dst_row), lane);
}

// Core CTA helper sealing a single (g_abs, slice_all) slice. Shared by bulk and conditional kernels so
// arithmetic and packing stay byte-for-byte identical. Caller must ensure uniform control flow across CTA.
__device__ __forceinline__ void seal_one_group_slice(const uint16_t* __restrict__ k_ring,
                                                     const uint16_t* __restrict__ v_ring,
                                                     uint8_t* __restrict__ k_kvarn,
                                                     uint8_t* __restrict__ v_kvarn,
                                                     int64_t g_abs, int slice_all,
                                                     int ring_cap, int n_head_kv, int head_dim,
                                                     int k_bits, int v_bits, int iters) {
    alignas(16) __shared__ float sm_col_sum[kSealWarps][128];
    alignas(16) __shared__ float sm_col_sq[kSealWarps][128];
    alignas(16) __shared__ float sm_var_r[128];
    alignas(16) __shared__ float sm_var_c[128];
    alignas(16) __shared__ float sm_r_s[128];
    alignas(16) __shared__ float sm_c_s[128];
    alignas(16) __shared__ float sm_log_mean;
    alignas(16) __shared__ int sm_n_act;
    // Reuse sm_col_sum storage for packed-row staging in Phase 4 (after Sinkhorn completes).
    uint8_t* sm_q_base = reinterpret_cast<uint8_t*>(&sm_col_sum[0][0]);

    const int tid = (int) threadIdx.x;  // 0..kSealThreads-1
    const int warp = tid >> 5;          // 0..kSealWarps-1
    const int lane = tid & 31;          // 0..31

    const int slices_per_head = head_dim / kKvarnSliceDim;
    const int slices_per_side = n_head_kv * slices_per_head;
    const bool is_v = slice_all >= slices_per_side;
    const int slice_idx = is_v ? (slice_all - slices_per_side) : slice_all;
    const int kv_head = slice_idx / slices_per_head;
    const int half_idx = slice_idx % slices_per_head;
    const int bits = is_v ? v_bits : k_bits;

    const uint16_t* ring_src = is_v ? v_ring : k_ring;
    const int row_elems = n_head_kv * head_dim;
    const int slice_col_base = kv_head * head_dim + half_idx * kKvarnSliceDim;
    const int64_t pos_base = g_abs * (int64_t) kKvarnTileTokens;

    const uint64_t sbytes = (uint64_t) kvarn_slice_bytes(bits);
    const uint64_t dst_off = ((uint64_t) g_abs * (uint64_t) slices_per_side + (uint64_t) slice_idx) * sbytes;
    uint8_t* dst = (is_v ? v_kvarn : k_kvarn) + dst_off;

    // 1. Load 128x128 FP16 slice from modulo ring into registers w[kSealRowsPerWarp][4] and run 128-pt WHT.
    float w[kSealRowsPerWarp][4];
#pragma unroll
    for (int r = 0; r < kSealRowsPerWarp; ++r) {
        const int row = warp * kSealRowsPerWarp + r;
        const int64_t ring_row = (pos_base + (int64_t) row) % (int64_t) ring_cap;
        const uint16_t* src_row = ring_src + ring_row * (int64_t) row_elems + slice_col_base;

        float x0 = f32_from_f16(src_row[lane]);
        float x1 = f32_from_f16(src_row[lane + 32]);
        float x2 = f32_from_f16(src_row[lane + 64]);
        float x3 = f32_from_f16(src_row[lane + 96]);

        // WHT stages 1, 2, 4, 8, 16 (low 5 bits across warp lanes).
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
        // WHT stage 32 (between 0<->1 and 2<->3).
        {
            const float t0 = x0 + x1;
            const float t1 = x0 - x1;
            const float t2 = x2 + x3;
            const float t3 = x2 - x3;
            x0 = t0; x1 = t1; x2 = t2; x3 = t3;
        }
        // WHT stage 64 (between 0<->2 and 1<->3).
        {
            const float t0 = x0 + x2;
            const float t2 = x0 - x2;
            const float t1 = x1 + x3;
            const float t3 = x1 - x3;
            x0 = t0; x1 = t1; x2 = t2; x3 = t3;
        }
        w[r][0] = x0 * kKvarnInvSqrt128;
        w[r][1] = x1 * kKvarnInvSqrt128;
        w[r][2] = x2 * kKvarnInvSqrt128;
        w[r][3] = x3 * kKvarnInvSqrt128;
    }

    // Initialize Sinkhorn linear scales (log-scales live in registers for tid < 128).
    if (tid < 128) {
        sm_r_s[tid] = 1.0f;
        sm_c_s[tid] = 1.0f;
    }
    float log_r = 0.0f;
    float log_c = 0.0f;
    __syncthreads();

    // 2. Dual-axis variance-based Sinkhorn iterations (iters in {8, 16}).
    //    4-warp parallel tree_sum_16 + logf/expf; logf(mean_var) evaluated once per pass in lane 0.
    for (int it = 0; it < iters; ++it) {
        // ---- Row variance pass (warp-local) ----
        const float c0 = sm_c_s[lane];
        const float c1 = sm_c_s[lane + 32];
        const float c2 = sm_c_s[lane + 64];
        const float c3 = sm_c_s[lane + 96];

#pragma unroll
        for (int r = 0; r < kSealRowsPerWarp; ++r) {
            const int row = warp * kSealRowsPerWarp + r;
            const float rs = sm_r_s[row];
            const float v0 = (w[r][0] * rs) * c0;
            const float v1 = (w[r][1] * rs) * c1;
            const float v2 = (w[r][2] * rs) * c2;
            const float v3 = (w[r][3] * rs) * c3;
            float sum = 0.0f, sum_sq = 0.0f;
            warp_tree_sum_128_pair(v0, v1, v2, v3, v0 * v0, v1 * v1, v2 * v2, v3 * v3, sum, sum_sq);
            if (lane == 0) {
                sm_var_r[row] = kvarn_pop_variance(sum, sum_sq);
            }
        }
        __syncthreads();

        // Warp 0 computes exact balanced-tree mean of active row variances and logf(mean_var) ONCE.
        if (warp == 0) {
            const float vr0 = sm_var_r[lane];
            const float vr1 = sm_var_r[lane + 32];
            const float vr2 = sm_var_r[lane + 64];
            const float vr3 = sm_var_r[lane + 96];
            const bool a0 = vr0 > kKvarnVarFloor;
            const bool a1 = vr1 > kKvarnVarFloor;
            const bool a2 = vr2 > kKvarnVarFloor;
            const bool a3 = vr3 > kKvarnVarFloor;
            const float sum_v = warp_tree_sum_128(a0 ? vr0 : 0.0f, a1 ? vr1 : 0.0f,
                                                  a2 ? vr2 : 0.0f, a3 ? vr3 : 0.0f);
            const int n_act = __popc(__ballot_sync(0xffffffffu, a0)) +
                              __popc(__ballot_sync(0xffffffffu, a1)) +
                              __popc(__ballot_sync(0xffffffffu, a2)) +
                              __popc(__ballot_sync(0xffffffffu, a3));
            if (lane == 0) {
                sm_n_act = n_act;
                sm_log_mean = (n_act > 0) ? kvarn_logf(sum_v / (float) n_act) : 0.0f;
            }
        }
        __syncthreads();

        if (tid < 128 && sm_n_act > 0) {
            const float v = sm_var_r[tid];
            if (v > kKvarnVarFloor) {
                log_r = kvarn_clamp(log_r + 0.5f * (sm_log_mean - kvarn_logf(v)),
                                    kKvarnLogScaleMin, kKvarnLogScaleMax);
                sm_r_s[tid] = kvarn_expf(log_r);
            }
        }
        __syncthreads();

        // ---- Column variance pass (kSealRowsPerWarp rows local per warp + shared tree) ----
        float rs[kSealRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kSealRowsPerWarp; ++r) rs[r] = sm_r_s[warp * kSealRowsPerWarp + r];

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float cs = sm_c_s[k * 32 + lane];
            float p[kSealRowsPerWarp];
            float q[kSealRowsPerWarp];
#pragma unroll
            for (int r = 0; r < kSealRowsPerWarp; ++r) {
                const float x = (w[r][k] * rs[r]) * cs;
                p[r] = x;
                q[r] = x * x;
            }
            if constexpr (kSealRowsPerWarp == 4) {
                sm_col_sum[warp][k * 32 + lane] = (p[0] + p[1]) + (p[2] + p[3]);
                sm_col_sq[warp][k * 32 + lane]  = (q[0] + q[1]) + (q[2] + q[3]);
            } else {
                sm_col_sum[warp][k * 32 + lane] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                sm_col_sq[warp][k * 32 + lane]  = ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7]));
            }
        }
        __syncthreads();

        if (tid < 128) {
            float ps[kSealWarps];
            float qs[kSealWarps];
#pragma unroll
            for (int wi = 0; wi < kSealWarps; ++wi) {
                ps[wi] = sm_col_sum[wi][tid];
                qs[wi] = sm_col_sq[wi][tid];
            }
            if constexpr (kSealWarps == 32) {
                sm_var_c[tid] = kvarn_pop_variance(tree_sum_32(ps), tree_sum_32(qs));
            } else {
                sm_var_c[tid] = kvarn_pop_variance(tree_sum_16(ps), tree_sum_16(qs));
            }
        }
        __syncthreads();

        // Warp 0 computes exact balanced-tree mean of active column variances and logf(mean_var) ONCE.
        if (warp == 0) {
            const float vc0 = sm_var_c[lane];
            const float vc1 = sm_var_c[lane + 32];
            const float vc2 = sm_var_c[lane + 64];
            const float vc3 = sm_var_c[lane + 96];
            const bool a0 = vc0 > kKvarnVarFloor;
            const bool a1 = vc1 > kKvarnVarFloor;
            const bool a2 = vc2 > kKvarnVarFloor;
            const bool a3 = vc3 > kKvarnVarFloor;
            const float sum_v = warp_tree_sum_128(a0 ? vc0 : 0.0f, a1 ? vc1 : 0.0f,
                                                  a2 ? vc2 : 0.0f, a3 ? vc3 : 0.0f);
            const int n_act = __popc(__ballot_sync(0xffffffffu, a0)) +
                              __popc(__ballot_sync(0xffffffffu, a1)) +
                              __popc(__ballot_sync(0xffffffffu, a2)) +
                              __popc(__ballot_sync(0xffffffffu, a3));
            if (lane == 0) {
                sm_n_act = n_act;
                sm_log_mean = (n_act > 0) ? kvarn_logf(sum_v / (float) n_act) : 0.0f;
            }
        }
        __syncthreads();

        if (tid < 128 && sm_n_act > 0) {
            const float v = sm_var_c[tid];
            if (v > kKvarnVarFloor) {
                log_c = kvarn_clamp(log_c + 0.5f * (sm_log_mean - kvarn_logf(v)),
                                    kKvarnLogScaleMin, kKvarnLogScaleMax);
                sm_c_s[tid] = kvarn_expf(log_c);
            }
        }
        __syncthreads();
    }

    // 3. Emit FP16 col_scale[128] header and round-trip exact values before row quantization.
    uint16_t* col_scale_h = reinterpret_cast<uint16_t*>(dst + kKvarnColScaleOffset);
    uint16_t* row_min_h = reinterpret_cast<uint16_t*>(dst + kKvarnRowMinOffset);
    uint16_t* row_step_h = reinterpret_cast<uint16_t*>(dst + kKvarnRowStepOffset);
    if (tid < 128) {
        const uint16_t h = f16_from_f32(sm_c_s[tid]);
        col_scale_h[tid] = h;
        sm_c_s[tid] = f32_from_f16(h);
    }
    __syncthreads();

    // 4. Per-row unsigned asymmetric RTN quantization + token-major LSB-first packing.
    const uint32_t qmax = (1u << bits) - 1u;
    const float fqmax = (float) qmax;
    const int row_bytes = kvarn_row_payload_bytes(bits);
    uint8_t* payload = dst + kKvarnHeaderBytes;

    const float cs0 = sm_c_s[lane];
    const float cs1 = sm_c_s[lane + 32];
    const float cs2 = sm_c_s[lane + 64];
    const float cs3 = sm_c_s[lane + 96];

#pragma unroll
    for (int r = 0; r < kSealRowsPerWarp; ++r) {
        const int row = warp * kSealRowsPerWarp + r;
        const float y0 = w[r][0] * cs0;
        const float y1 = w[r][1] * cs1;
        const float y2 = w[r][2] * cs2;
        const float y3 = w[r][3] * cs3;

        float rmin = kvarn_fmin(kvarn_fmin(y0, y1), kvarn_fmin(y2, y3));
        float rmax = kvarn_fmax(kvarn_fmax(y0, y1), kvarn_fmax(y2, y3));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            rmin = kvarn_fmin(rmin, __shfl_xor_sync(0xffffffffu, rmin, off));
            rmax = kvarn_fmax(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
        }

        uint16_t rmin_bits = 0;
        uint16_t step_bits = 0;
        float rmin_q = 0.0f;
        float step_q = 0.0f;
        if (lane == 0) {
            if (!kvarn_is_finite(rmin)) rmin = 0.0f;
            if (!kvarn_is_finite(rmax)) rmax = 0.0f;
            rmin_bits = f16_from_f32(rmin);
            row_min_h[row] = rmin_bits;
            rmin_q = f32_from_f16(rmin_bits);

            const float span = rmax - rmin_q;
            const float step_raw = (span > 0.0f && kvarn_is_finite(span)) ? (span / fqmax) : 0.0f;
            step_bits = f16_from_f32(step_raw > 0.0f ? step_raw : 0.0f);
            row_step_h[row] = step_bits;
            step_q = f32_from_f16(step_bits);
        }
        rmin_q = __shfl_sync(0xffffffffu, rmin_q, 0);
        step_q = __shfl_sync(0xffffffffu, step_q, 0);

        const bool active = (step_q > 0.0f) && kvarn_is_finite(step_q) && kvarn_is_finite(rmin_q);
        uint8_t* q_row = sm_q_base + (size_t) warp * 128u;
        q_row[lane]      = active ? (uint8_t) kvarn_rtn_clamp((y0 - rmin_q) / step_q, qmax) : 0u;
        q_row[lane + 32] = active ? (uint8_t) kvarn_rtn_clamp((y1 - rmin_q) / step_q, qmax) : 0u;
        q_row[lane + 64] = active ? (uint8_t) kvarn_rtn_clamp((y2 - rmin_q) / step_q, qmax) : 0u;
        q_row[lane + 96] = active ? (uint8_t) kvarn_rtn_clamp((y3 - rmin_q) / step_q, qmax) : 0u;
        __syncwarp(0xffffffffu);

        uint8_t* dst_row = payload + row * row_bytes;
        switch (bits) {
            case 2: emit_packed_row<2>(q_row, dst_row, lane); break;
            case 3: emit_packed_row<3>(q_row, dst_row, lane); break;
            case 4: emit_packed_row<4>(q_row, dst_row, lane); break;
            case 5: emit_packed_row<5>(q_row, dst_row, lane); break;
            case 6: emit_packed_row<6>(q_row, dst_row, lane); break;
            case 7: emit_packed_row<7>(q_row, dst_row, lane); break;
            case 8: emit_packed_row<8>(q_row, dst_row, lane); break;
            default: break;
        }
        __syncwarp(0xffffffffu);
    }
}

// Fused KVarN group sealer: 1 CTA (kSealThreads) per (group, slice).
// grid.x = n_groups, grid.y = n_slices_per_side * 2 (first half K, second half V).
__global__ void __launch_bounds__(kSealThreads, 1) kv_kvarn_seal_groups_kernel(
                                            const uint16_t* __restrict__ k_ring,
                                            const uint16_t* __restrict__ v_ring,
                                            uint8_t* __restrict__ k_kvarn,
                                            uint8_t* __restrict__ v_kvarn,
                                            int64_t group0,
                                            int ring_cap, int n_head_kv, int head_dim,
                                            int k_bits, int v_bits, int iters) {
    seal_one_group_slice(k_ring, v_ring, k_kvarn, v_kvarn,
                         group0 + (int64_t) blockIdx.x, (int) blockIdx.y,
                         ring_cap, n_head_kv, head_dim, k_bits, v_bits, iters);
}

// Graph-safe conditional single-group seal kernel (reads step[kStepPos] when pos_ptr != nullptr,
// else uses explicit new_end). Always fixed topology; does NOT modify state.
__global__ void __launch_bounds__(kSealThreads, 1) kv_kvarn_seal_cond_kernel(
                                          const uint16_t* __restrict__ k_ring,
                                          const uint16_t* __restrict__ v_ring,
                                          uint8_t* __restrict__ k_kvarn,
                                          uint8_t* __restrict__ v_kvarn,
                                          const int32_t* __restrict__ step,
                                          int32_t explicit_end,
                                          const KvExtState* __restrict__ state,
                                          int pt_tail, int max_groups,
                                          int ring_cap, int n_head_kv, int head_dim,
                                          int k_bits, int v_bits, int iters) {
    const int32_t end = step ? (step[kStepPos] + 1) : explicit_end;
    int32_t target = kv_ext_kvarn_cutoff((int) end, pt_tail) / kKvarnTileTokens;
    if (target > max_groups) target = max_groups;
    const int32_t sealed = state->sealed_groups;
    if (sealed >= target) return;
    seal_one_group_slice(k_ring, v_ring, k_kvarn, v_kvarn,
                         (int64_t) sealed, (int) blockIdx.y,
                         ring_cap, n_head_kv, head_dim, k_bits, v_bits, iters);
}

__global__ void kv_ext_state_commit_step_kernel(KvExtState* __restrict__ state,
                                                const int32_t* __restrict__ step,
                                                int pt_tail, int is_kvarn, int max_groups) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int32_t end = step[kStepPos] + 1;
    state->committed_end = end;
    if (is_kvarn) {
        int32_t target = kv_ext_kvarn_cutoff((int) end, pt_tail) / kKvarnTileTokens;
        if (target > max_groups) target = max_groups;
        state->sealed_groups = target;
    }
}

__global__ void kv_ext_state_set_kernel(KvExtState* __restrict__ state,
                                        int32_t sealed_groups, int32_t committed_end) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    state->sealed_groups = sealed_groups;
    state->committed_end = committed_end;
}

}  // namespace

void kv_kvarn_ring_append_cuda(uint16_t* k_ring, uint16_t* v_ring,
                               const float* k_src, const float* v_src,
                               int64_t pos0, int64_t n_tokens,
                               int ring_cap, int n_head_kv, int head_dim,
                               void* stream) {
    if (n_tokens <= 0) return;
    if (ring_cap <= 0 || n_head_kv <= 0 || head_dim <= 0) {
        std::fprintf(stderr, "kv_kvarn_ring_append_cuda: invalid ring geometry\n");
        std::exit(1);
    }
    const int row_elems = n_head_kv * head_dim;
    const int64_t total = n_tokens * (int64_t) row_elems;
    constexpr int kBlock = 256;
    const int64_t grid = (total + kBlock - 1) / kBlock;
    kv_kvarn_ring_append_kernel<<<dim3((unsigned) grid), dim3(kBlock), 0, (cudaStream_t) stream>>>(
        k_ring, v_ring, k_src, v_src, pos0, n_tokens, ring_cap, row_elems);
    kvarn_check("ring_append launch");
}

void kv_kvarn_seal_groups_cuda(const uint16_t* k_ring, const uint16_t* v_ring,
                               uint8_t* k_kvarn, uint8_t* v_kvarn,
                               int64_t group0, int64_t n_groups,
                               int ring_cap, int n_head_kv, int head_dim,
                               int k_bits, int v_bits, int iters,
                               void* stream) {
    if (n_groups <= 0) return;
    if (ring_cap < kKvarnTileTokens || n_head_kv <= 0 || head_dim <= 0 ||
        (head_dim % kKvarnSliceDim) != 0) {
        std::fprintf(stderr, "kv_kvarn_seal_groups_cuda: invalid geometry (ring_cap=%d, h=%d, d=%d)\n",
                     ring_cap, n_head_kv, head_dim);
        std::exit(1);
    }
    if (!maya_kvarn_pair_compiled(k_bits, v_bits)) {
        std::fprintf(stderr, "kv_kvarn_seal_groups_cuda: KVarN pair (%d/%d) is not compiled\n", k_bits, v_bits);
        std::exit(1);
    }
    if (!kvarn_valid_iters(iters)) {
        std::fprintf(stderr, "kv_kvarn_seal_groups_cuda: invalid iters=%d (expected 8 or 16)\n", iters);
        std::exit(1);
    }
    const int slices_per_side = n_head_kv * (head_dim / kKvarnSliceDim);
    const dim3 grid((unsigned) n_groups, (unsigned) (slices_per_side * 2));
    kv_kvarn_seal_groups_kernel<<<grid, dim3(kSealThreads), 0, (cudaStream_t) stream>>>(
        k_ring, v_ring, k_kvarn, v_kvarn, group0, ring_cap, n_head_kv, head_dim, k_bits, v_bits, iters);
    kvarn_check("seal_groups launch");
}

void kv_kvarn_ring_append_step_cuda(uint16_t* k_ring, uint16_t* v_ring,
                                    const float* k_src, const float* v_src,
                                    const int32_t* step,
                                    int ring_cap, int n_head_kv, int head_dim,
                                    void* stream) {
    if (!k_ring || !v_ring || !k_src || !v_src || !step || ring_cap <= 0 || n_head_kv <= 0 || head_dim <= 0) {
        std::fprintf(stderr, "kv_kvarn_ring_append_step_cuda: invalid args\n");
        std::exit(1);
    }
    const int row_elems = n_head_kv * head_dim;
    constexpr int kBlock = 256;
    const int grid = (row_elems + kBlock - 1) / kBlock;
    kv_kvarn_ring_append_step_kernel<<<dim3((unsigned) grid), dim3(kBlock), 0, (cudaStream_t) stream>>>(
        k_ring, v_ring, k_src, v_src, step, ring_cap, row_elems);
    kvarn_check("ring_append_step launch");
}

void kv_kvarn_seal_step_cuda(const uint16_t* k_ring, const uint16_t* v_ring,
                             uint8_t* k_kvarn, uint8_t* v_kvarn,
                             const int32_t* step, const KvExtState* state,
                             int pt_tail, int max_groups,
                             int ring_cap, int n_head_kv, int head_dim,
                             int k_bits, int v_bits, int iters,
                             void* stream) {
    if (!step || !state || max_groups <= 0) return;
    if (ring_cap < kKvarnTileTokens || n_head_kv <= 0 || head_dim <= 0 || (head_dim % kKvarnSliceDim) != 0) {
        std::fprintf(stderr, "kv_kvarn_seal_step_cuda: invalid geometry\n");
        std::exit(1);
    }
    if (!maya_kvarn_pair_compiled(k_bits, v_bits) || !kvarn_valid_iters(iters)) {
        std::fprintf(stderr, "kv_kvarn_seal_step_cuda: unsupported KVarN config (%d/%d iters=%d)\n",
                     k_bits, v_bits, iters);
        std::exit(1);
    }
    const int slices_per_side = n_head_kv * (head_dim / kKvarnSliceDim);
    const dim3 grid(1u, (unsigned) (slices_per_side * 2));
    kv_kvarn_seal_cond_kernel<<<grid, dim3(kSealThreads), 0, (cudaStream_t) stream>>>(
        k_ring, v_ring, k_kvarn, v_kvarn, step, 0, state, pt_tail, max_groups,
        ring_cap, n_head_kv, head_dim, k_bits, v_bits, iters);
    kvarn_check("seal_step launch");
}

void kv_kvarn_seal_until_cuda(const uint16_t* k_ring, const uint16_t* v_ring,
                              uint8_t* k_kvarn, uint8_t* v_kvarn,
                              const KvExtState* state, int32_t new_end,
                              int pt_tail, int max_groups,
                              int ring_cap, int n_head_kv, int head_dim,
                              int k_bits, int v_bits, int iters,
                              void* stream) {
    if (!state || max_groups <= 0) return;
    if (ring_cap < kKvarnTileTokens || n_head_kv <= 0 || head_dim <= 0 || (head_dim % kKvarnSliceDim) != 0) {
        std::fprintf(stderr, "kv_kvarn_seal_until_cuda: invalid geometry\n");
        std::exit(1);
    }
    if (!maya_kvarn_pair_compiled(k_bits, v_bits) || !kvarn_valid_iters(iters)) {
        std::fprintf(stderr, "kv_kvarn_seal_until_cuda: unsupported KVarN config (%d/%d iters=%d)\n",
                     k_bits, v_bits, iters);
        std::exit(1);
    }
    const int slices_per_side = n_head_kv * (head_dim / kKvarnSliceDim);
    const dim3 grid(1u, (unsigned) (slices_per_side * 2));
    kv_kvarn_seal_cond_kernel<<<grid, dim3(kSealThreads), 0, (cudaStream_t) stream>>>(
        k_ring, v_ring, k_kvarn, v_kvarn, nullptr, new_end, state, pt_tail, max_groups,
        ring_cap, n_head_kv, head_dim, k_bits, v_bits, iters);
    kvarn_check("seal_until launch");
}

void kv_ext_state_commit_step_cuda(KvExtState* state, const int32_t* step,
                                   int pt_tail, int is_kvarn, int max_groups,
                                   void* stream) {
    if (!state || !step) return;
    kv_ext_state_commit_step_kernel<<<dim3(1u), dim3(1u), 0, (cudaStream_t) stream>>>(
        state, step, pt_tail, is_kvarn, max_groups);
    kvarn_check("state_commit_step launch");
}

void kv_ext_state_set_cuda(KvExtState* state, int32_t sealed_groups, int32_t committed_end,
                           void* stream) {
    if (!state) return;
    kv_ext_state_set_kernel<<<dim3(1u), dim3(1u), 0, (cudaStream_t) stream>>>(
        state, sealed_groups, committed_end);
    kvarn_check("state_set launch");
}

}  // namespace maya::kernels
