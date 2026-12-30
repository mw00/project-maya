// src/kernels/cuda/qsa_ext_prompt_attn.cu - Clean-room MIT SM80 Tensor Core QSA KVarN + PT prompt attention.
//
// SPDX-License-Identifier: MIT
//
// Follows Maya's SM80 Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) tiled prompt
// attention design with power-of-two Q prescaling and hi+lo FP16 splitting for both Q and P:
//   - grid(min(n_q, 65535), n_head_kv), block = 128 (4 warps).
//   - CH = 32 cells per chunk, single online softmax (m, l) across all visible cells.
//   - Shared memory ~32.26 KB (fits 3 CTAs/SM on RTX 3090 sm_86 with 100 KB SMEM).
//   - Supports ALL 4 extended KV modes on Tensor Cores:
//       * EXT_MODE 0: KVarN (2..8 bit compiled pairs), 2x128-pt slice WHT.
//       * EXT_MODE 1: int8 + PT (unrotated Q and V).
//       * EXT_MODE 2: q4_0 + PT (256-pt FWHT on Q and acc_rot).
//       * EXT_MODE 3: k8v4 + PT (unrotated Q, 256-pt FWHT on acc_rot).
//   - Dual-basis handling for chunks:
//       * All-cold chunks (!has_exact): full-speed Tensor Core MMA in body basis (no exact overhead).
//       * All-exact chunks (!has_rot): flips S.qh/ql to unrotated Q once and runs full-speed MMA in exact basis.
//       * Mixed chunks (has_rot && has_exact): MMA for the active S.qh/ql basis + FP32 dot for the minority
//         partition; PV runs dual-basis MMA with separate vmax_rot / vmax_exact prescaling into acc_rot / acc_exact.
//   - Epilogue applies mode-matched inverse WHT ONCE to acc_rot, then writes (acc_rot + acc_exact) / l.
//   - Returns false on < sm_80, HIP, SYCL, unsupported geometry, or uncompiled KVarN pair so the caller falls
//     back to qsa_ext_decode_attn_batch.

#include "maya/kernels/qsa_ext_attn.hpp"
#include "maya/kernels/kv_q4.hpp"
#include "maya/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace maya::kernels {

#if defined(MAYA_USE_HIP) || defined(SYCL_LANGUAGE_VERSION)

bool qsa_ext_prompt_attn_batch(const float*, const QsaAttnPools&,
                               const KvExtDesc&, const KvExtState*,
                               const int32_t*, const int32_t*,
                               int64_t, const QsaShapes&,
                               float*, int64_t, void*) {
    return false;
}

#else

namespace {

constexpr int HD = 256;
constexpr int G = 12;
constexpr int CH = 32;
constexpr int THREADS = 128;
constexpr int QS = HD + 8;   // 264 halves: bank-conflict-free & 16-byte aligned
constexpr int KVS = HD + 8;  // 264 halves: bank-conflict-free & 16-byte aligned

constexpr int kExtKVarN = 0;
constexpr int kExtInt8 = 1;
constexpr int kExtQ4 = 2;
constexpr int kExtK8V4 = 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define MAYA_EXT_PA_SM80 1
#else
#define MAYA_EXT_PA_SM80 0
#endif

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if MAYA_EXT_PA_SM80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
    __trap();
#endif
}

__device__ __forceinline__ float rcp_fast(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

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
    const float t0 = x0 + x1, t1 = x0 - x1, t2 = x2 + x3, t3 = x2 - x3;
    x0 = (t0 + t2) * kKvarnInvSqrt128;
    x2 = (t0 - t2) * kKvarnInvSqrt128;
    x1 = (t1 + t3) * kKvarnInvSqrt128;
    x3 = (t1 - t3) * kKvarnInvSqrt128;
}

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

template <int BITS, bool CHECK_EXACT>
__device__ __forceinline__ void stage_kvarn_slice_contig_h16(
    const uint8_t* __restrict__ side_pool,
    const int32_t* __restrict__ cells,
    const uint8_t* __restrict__ is_exact,
    int c_start, int c_end, int kvh, int n_head_kv, int slice_half, int lane,
    __half* __restrict__ kv_base, float sc_base[CH][4]) {
    constexpr uint32_t kMask = (1u << BITS) - 1u;
    constexpr int kWords = 4 * BITS;
    constexpr float kFqMax = (float) kMask;
    const int slices_per_side = n_head_kv * kKvarnSlicesPerHead;
    const size_t sbytes = (size_t) kvarn_slice_bytes(BITS);
    const size_t slice_slot = (size_t) kvh * kKvarnSlicesPerHead + (size_t) slice_half;
    const int half_off = slice_half * kKvarnSliceDim;
    const int sc_off = slice_half * 2;

    int last_g = -1;
    float inv_cs[4] = {0.f, 0.f, 0.f, 0.f};
    float max_inv_cs = 0.0f;

    for (int c = c_start; c < c_end; ++c) {
        if constexpr (CHECK_EXACT) {
            if (is_exact[c]) continue;
        }
        const int cell = cells[c];
        const int group = cell / kKvarnTileTokens;
        const int tok = cell & (kKvarnTileTokens - 1);
        const uint8_t* slice_ptr = side_pool + ((size_t) group * (size_t) slices_per_side + slice_slot) * sbytes;

        // Issue row metadata & payload loads BEFORE col_scale math so global latencies overlap in flight.
        const uint16_t* row_min_h = reinterpret_cast<const uint16_t*>(slice_ptr + kKvarnRowMinOffset);
        const uint16_t* row_step_h = reinterpret_cast<const uint16_t*>(slice_ptr + kKvarnRowStepOffset);
        const uint16_t rmin_bits = __ldg(row_min_h + tok);
        const uint16_t rstep_bits = __ldg(row_step_h + tok);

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

        if (group != last_g) {
            const uint2 cs_u2 = __ldg(reinterpret_cast<const uint2*>(slice_ptr + kKvarnColScaleOffset) + lane);
            const __half2* cs_h2 = reinterpret_cast<const __half2*>(&cs_u2);
            const float2 f0 = __half22float2(cs_h2[0]);
            const float2 f1 = __half22float2(cs_h2[1]);
            // FP16 max finite value is 65504.0f, so (0 < f < 65536) is exact for positive finite FP16.
            inv_cs[0] = (f0.x > 0.0f && f0.x < 65536.0f) ? rcp_fast(f0.x) : 0.0f;
            inv_cs[1] = (f0.y > 0.0f && f0.y < 65536.0f) ? rcp_fast(f0.y) : 0.0f;
            inv_cs[2] = (f1.x > 0.0f && f1.x < 65536.0f) ? rcp_fast(f1.x) : 0.0f;
            inv_cs[3] = (f1.y > 0.0f && f1.y < 65536.0f) ? rcp_fast(f1.y) : 0.0f;
            max_inv_cs = warp_max(fmaxf(fmaxf(inv_cs[0], inv_cs[1]), fmaxf(inv_cs[2], inv_cs[3])));
            last_g = group;
        }

        const float rmin = __half2float(__ushort_as_half(rmin_bits));
        const float rstep = __half2float(__ushort_as_half(rstep_bits));

        // Strict affine-endpoint upper bound: avoids per-row warp_max reduction and decouples stores.
        const float r_hi = fmaf(kFqMax, rstep, rmin);
        const float gm = fmaxf(fabsf(rmin), fabsf(r_hi)) * max_inv_cs;
        const float inv_gm = (gm > 0.0f && isfinite(gm)) ? rcp_fast(gm) : 0.0f;
        const float rmin_s = rmin * inv_gm;
        const float rstep_s = rstep * inv_gm;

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

        const float v0 = fmaf((float) q0, rstep_s, rmin_s) * inv_cs[0];
        const float v1 = fmaf((float) q1, rstep_s, rmin_s) * inv_cs[1];
        const float v2 = fmaf((float) q2, rstep_s, rmin_s) * inv_cs[2];
        const float v3 = fmaf((float) q3, rstep_s, rmin_s) * inv_cs[3];

        if (lane == 0) {
            sc_base[c][sc_off] = gm;
            sc_base[c][sc_off + 1] = gm;
        }
        const uint32_t h01 = pack_h2(v0, v1);
        const uint32_t h23 = pack_h2(v2, v3);
        *reinterpret_cast<uint2*>(kv_base + c * KVS + half_off + lane * 4) = make_uint2(h01, h23);
    }
}

template <int BITS>
__device__ __forceinline__ void stage_kvarn_warp_rows_bits(
    const uint8_t* __restrict__ side_pool,
    const int32_t* __restrict__ cells,
    const uint8_t* __restrict__ is_exact,
    bool has_exact,
    int c_start, int c_end, int kvh, int n_head_kv, int lane,
    __half* __restrict__ kv_base, float sc_base[CH][4]) {
    if (!has_exact) {
        stage_kvarn_slice_contig_h16<BITS, false>(side_pool, cells, is_exact, c_start, c_end, kvh, n_head_kv, 0, lane,
                                                  kv_base, sc_base);
        stage_kvarn_slice_contig_h16<BITS, false>(side_pool, cells, is_exact, c_start, c_end, kvh, n_head_kv, 1, lane,
                                                  kv_base, sc_base);
    } else {
        stage_kvarn_slice_contig_h16<BITS, true>(side_pool, cells, is_exact, c_start, c_end, kvh, n_head_kv, 0, lane,
                                                 kv_base, sc_base);
        stage_kvarn_slice_contig_h16<BITS, true>(side_pool, cells, is_exact, c_start, c_end, kvh, n_head_kv, 1, lane,
                                                 kv_base, sc_base);
    }
}

__device__ __forceinline__ void stage_kvarn_warp_rows(
    const uint8_t* __restrict__ side_pool,
    const int32_t* __restrict__ cells,
    const uint8_t* __restrict__ is_exact,
    bool has_exact,
    int c_start, int c_end, int kvh, int n_head_kv, int bits, int lane,
    __half* __restrict__ kv_base, float sc_base[CH][4]) {
    switch (bits) {
        case 2: stage_kvarn_warp_rows_bits<2>(side_pool, cells, is_exact, has_exact, c_start, c_end, kvh, n_head_kv, lane, kv_base, sc_base); break;
        case 3: stage_kvarn_warp_rows_bits<3>(side_pool, cells, is_exact, has_exact, c_start, c_end, kvh, n_head_kv, lane, kv_base, sc_base); break;
        case 4: stage_kvarn_warp_rows_bits<4>(side_pool, cells, is_exact, has_exact, c_start, c_end, kvh, n_head_kv, lane, kv_base, sc_base); break;
        case 5: stage_kvarn_warp_rows_bits<5>(side_pool, cells, is_exact, has_exact, c_start, c_end, kvh, n_head_kv, lane, kv_base, sc_base); break;
        case 6: stage_kvarn_warp_rows_bits<6>(side_pool, cells, is_exact, has_exact, c_start, c_end, kvh, n_head_kv, lane, kv_base, sc_base); break;
        case 7: stage_kvarn_warp_rows_bits<7>(side_pool, cells, is_exact, has_exact, c_start, c_end, kvh, n_head_kv, lane, kv_base, sc_base); break;
        case 8: stage_kvarn_warp_rows_bits<8>(side_pool, cells, is_exact, has_exact, c_start, c_end, kvh, n_head_kv, lane, kv_base, sc_base); break;
        default: break;
    }
}

__device__ __forceinline__ void load_int8_row_h16(const int8_t* __restrict__ codes,
                                                  const uint16_t* __restrict__ scales,
                                                  long long row, int lane,
                                                  __half* __restrict__ dst_row,
                                                  float sc_out[4]) {
    const int8_t* crow = codes + row * HD;
    const uint16_t* srow = scales + row * (HD / KV_Q8_GROUP);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        sc_out[g] = __half2float(__ushort_as_half(__ldg(srow + g)));
        const int d0 = g * 64 + lane;
        const int d1 = d0 + 32;
        dst_row[d0] = __float2half_rn((float) __ldg(crow + d0));
        dst_row[d1] = __float2half_rn((float) __ldg(crow + d1));
    }
}

__device__ __forceinline__ void load_q4_row_scaled_h16(const uint8_t* __restrict__ pool,
                                                       long long row, int lane,
                                                       __half* __restrict__ dst_row,
                                                       float sc_out[4]) {
    constexpr int bytes_per_head = (HD / QK4_0) * (int) sizeof(block_q4_0);
    const block_q4_0* blks = reinterpret_cast<const block_q4_0*>(pool + row * bytes_per_head);
    const int j = (lane < 16) ? lane : (lane - 16);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const block_q4_0* b0 = blks + (g * 2);
        const block_q4_0* b1 = b0 + 1;
        const float d0 = __half2float(__ushort_as_half(__ldg(&b0->d)));
        const float d1 = __half2float(__ushort_as_half(__ldg(&b1->d)));
        const float gm = fmaxf(fabsf(d0), fabsf(d1)) * 8.0f;
        const float inv = gm > 0.0f ? rcp_fast(gm) : 0.0f;
        sc_out[g] = gm;

        const uint8_t byte0 = __ldg(b0->qs + j);
        const uint8_t byte1 = __ldg(b1->qs + j);
        const int n0 = (lane < 16) ? ((int) (byte0 & 0x0Fu) - 8) : ((int) (byte0 >> 4) - 8);
        const int n1 = (lane < 16) ? ((int) (byte1 & 0x0Fu) - 8) : ((int) (byte1 >> 4) - 8);
        dst_row[g * 64 + lane]      = __float2half_rn((float) n0 * (d0 * inv));
        dst_row[g * 64 + 32 + lane] = __float2half_rn((float) n1 * (d1 * inv));
    }
}

__device__ __forceinline__ void load_ring_row_h16(const uint16_t* __restrict__ ring,
                                                  int cell, int ring_cap, int kvh, int n_head_kv,
                                                  int lane, __half* __restrict__ dst_row,
                                                  float sc_out[4]) {
    const int ring_row = cell % ring_cap;
    const uint16_t* row = ring + ((size_t) ring_row * (size_t) n_head_kv + (size_t) kvh) * HD;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int d = k * 32 + lane;
        dst_row[d] = __ushort_as_half(__ldg(row + d));
    }
    sc_out[0] = sc_out[1] = sc_out[2] = sc_out[3] = 1.0f;
}

template <int EXT_MODE>
__device__ __forceinline__ void stage_kv_h16(bool value, int cell, int is_exact, long long srow,
                                             const QsaAttnPools& p, const KvExtDesc& ext,
                                             int kvh, int n_head_kv, int lane,
                                             __half* __restrict__ dst_row, float sc_out[4]) {
    if (is_exact) {
        load_ring_row_h16(value ? ext.v_ring : ext.k_ring, cell, ext.ring_cap, kvh, n_head_kv, lane, dst_row, sc_out);
        return;
    }
    if constexpr (EXT_MODE == kExtInt8) {
        load_int8_row_h16(value ? p.v_q : p.k_q, value ? p.v_scale : p.k_scale, srow, lane, dst_row, sc_out);
    } else if constexpr (EXT_MODE == kExtQ4) {
        load_q4_row_scaled_h16(value ? p.v_q4 : p.k_q4, srow, lane, dst_row, sc_out);
    } else if constexpr (EXT_MODE == kExtK8V4) {
        if (value) load_q4_row_scaled_h16(p.v_q4, srow, lane, dst_row, sc_out);
        else load_int8_row_h16(p.k_q, p.k_scale, srow, lane, dst_row, sc_out);
    }
}

struct ExtPromptSmem {
    __half qh[G][QS];         // 6,336 B (3 CTAs/SM on SM86: total 32,256 B + 1,024 B driver <= 100 KB / 3)
    __half ql[G][QS];         // 6,336 B
    __half kv[CH][KVS];       // 16,896 B (reused for inverse WHT epilogue as float[12][HD] = 12,288 B)
    float sc[CH][4];          // 512 B
    float s[G][CH + 1];       // 1,584 B
    int32_t cell[CH];         // 128 B
    long long srow[CH];       // 256 B
    uint8_t is_exact[CH];     // 32 B
    float qmax[4];            // 16 B
    float alpha[G];           // 48 B
    float lsum[G];            // 48 B
    float mrow[G];            // 48 B
    int32_t has_rot;          // 4 B
    int32_t has_exact;        // 4 B
    float qup;                // 4 B
    float qdown;              // 4 B
};

template <int EXT_MODE>
__device__ __forceinline__ void load_q_tiles(ExtPromptSmem& S, const float* __restrict__ q,
                                             int warp, int lane, float scale_log2, bool want_rot) {
    constexpr bool kModeUsesQRot = (EXT_MODE == kExtKVarN || EXT_MODE == kExtQ4);
    const bool do_rot = kModeUsesQRot && want_rot;
    float qm = 0.0f;
    for (int h = warp; h < G; h += 4) {
        float r[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = __ldg(q + (size_t) h * HD + k * 32 + lane);
        if (do_rot) {
            if constexpr (EXT_MODE == kExtKVarN) {
                wht128_warp(r[0], r[1], r[2], r[3], lane);
                wht128_warp(r[4], r[5], r[6], r[7], lane);
            } else if constexpr (EXT_MODE == kExtQ4) {
                fwht256_warp(r, lane);
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) qm = fmaxf(qm, fabsf(r[k]));
    }
    qm = warp_max(qm);
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();

    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);
    if (warp == 0 && lane == 0) {
        S.qup = qup;
        S.qdown = qdown;
    }

    for (int h = warp; h < G; h += 4) {
        float r[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = __ldg(q + (size_t) h * HD + k * 32 + lane);
        if (do_rot) {
            if constexpr (EXT_MODE == kExtKVarN) {
                wht128_warp(r[0], r[1], r[2], r[3], lane);
                wht128_warp(r[4], r[5], r[6], r[7], lane);
            } else if constexpr (EXT_MODE == kExtQ4) {
                fwht256_warp(r, lane);
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float x = r[k] * qup;
            const __half hi = __float2half_rn(x);
            S.qh[h][k * 32 + lane] = hi;
            S.ql[h][k * 32 + lane] = __float2half_rn(x - __half2float(hi));
        }
    }
    __syncthreads();
}

template <int EXT_MODE>
__global__ void __launch_bounds__(THREADS) ext_prompt_attn_kernel(
    const float* __restrict__ q, QsaAttnPools p, KvExtDesc ext,
    const KvExtState* __restrict__ ext_state,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale_log2,
    float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    ExtPromptSmem& S = *reinterpret_cast<ExtPromptSmem*>(smem_raw);

    const int qi = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * (size_t) n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * (size_t) n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * (size_t) cap;
    const int32_t* st_row = steps + (size_t) qi * (size_t) kStepCount;
    const int n = __ldg(st_row + kStepWidth);
    const int q_pos = __ldg(st_row + kStepPos);

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    if (tid < G) {
        S.mrow[tid] = -INFINITY;
        S.lsum[tid] = 0.0f;
    }

    if (n <= 0) {
        for (int h = warp; h < G; h += 4) {
#pragma unroll
            for (int k = 0; k < 8; ++k) attn[(size_t) h * HD + k * 32 + lane] = 0.0f;
        }
        return;
    }

    int read_cut = 0;
    if constexpr (EXT_MODE == kExtKVarN) {
        const int sg = ext_state ? __ldg(&ext_state->sealed_groups) : ext.max_groups;
        const int cut_q = kv_ext_kvarn_cutoff(q_pos, ext.pt_tail);
        const int cut_sg = sg * kKvarnTileTokens;
        read_cut = cut_q < cut_sg ? cut_q : cut_sg;
    } else {
        read_cut = kv_ext_std_cutoff(q_pos, ext.pt_tail);
    }

    constexpr bool kDualQ = (EXT_MODE == kExtKVarN || EXT_MODE == kExtQ4);
    bool q_is_rot = kDualQ;
    load_q_tiles<EXT_MODE>(S, q, warp, lane, scale_log2, q_is_rot);

    float acc_rot[8][4];
    float acc_exact[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc_rot[j][0] = acc_rot[j][1] = acc_rot[j][2] = acc_rot[j][3] = 0.0f;
        acc_exact[j][0] = acc_exact[j][1] = acc_exact[j][2] = acc_exact[j][3] = 0.0f;
    }

    bool any_rot_global = false;

    for (int c0 = 0; c0 < n; c0 += CH) {
        if (c0 > 0) __syncthreads();  // protect S.cell/is_exact/srow/kv/sc/s from previous chunk's PV reads
        const int nh = min(CH, n - c0);

        // Metadata setup in warp 0.
        if (warp == 0) {
            int cell = -1;
            uint8_t is_ex = 0u;
            long long srow = -1;
            const bool valid = lane < nh;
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
            S.cell[lane] = cell;
            S.is_exact[lane] = is_ex;
            S.srow[lane] = srow;
            const unsigned m_ex = __ballot_sync(0xffffffffu, valid && is_ex != 0u);
            const unsigned m_rot = __ballot_sync(0xffffffffu, valid && is_ex == 0u);
            if (lane == 0) {
                S.has_exact = (m_ex != 0u) ? 1 : 0;
                S.has_rot = (m_rot != 0u) ? 1 : 0;
            }
        }
        __syncthreads();

        const bool has_rot = S.has_rot != 0;
        const bool has_exact = S.has_exact != 0;
        any_rot_global |= has_rot;

        // Flip Q basis once when transitioning between all-cold and all-exact chunks (dual-Q modes only).
        if constexpr (kDualQ) {
            if (!has_exact && !q_is_rot) {
                q_is_rot = true;
                load_q_tiles<EXT_MODE>(S, q, warp, lane, scale_log2, true);
            } else if (!has_rot && q_is_rot) {
                q_is_rot = false;
                load_q_tiles<EXT_MODE>(S, q, warp, lane, scale_log2, false);
            }
        }

        // ---- Phase 1: Stage K into S.kv (FP16) + S.sc (FP32) ----
        if constexpr (EXT_MODE == kExtKVarN) {
            const int c_start = warp * 8;
            const int c_end = min(c_start + 8, nh);
            if (c_start < c_end) {
                if (has_rot) {
                    stage_kvarn_warp_rows(ext.k_kvarn, S.cell, S.is_exact, has_exact, c_start, c_end, kvh, n_kv_heads,
                                          ext.k_bits, lane, &S.kv[0][0], S.sc);
                }
                if (has_exact) {
                    for (int c = c_start; c < c_end; ++c) {
                        if (!S.is_exact[c]) continue;
                        float sc4[4];
                        load_ring_row_h16(ext.k_ring, S.cell[c], ext.ring_cap, kvh, n_kv_heads, lane, S.kv[c], sc4);
                        if (lane == 0) {
                            S.sc[c][0] = sc4[0]; S.sc[c][1] = sc4[1];
                            S.sc[c][2] = sc4[2]; S.sc[c][3] = sc4[3];
                        }
                    }
                }
            }
        } else {
            for (int c = warp; c < nh; c += 4) {
                float sc4[4];
                stage_kv_h16<EXT_MODE>(false, S.cell[c], S.is_exact[c], S.srow[c], p, ext, kvh, n_kv_heads, lane,
                                       S.kv[c], sc4);
                if (lane == 0) {
                    S.sc[c][0] = sc4[0];
                    S.sc[c][1] = sc4[1];
                    S.sc[c][2] = sc4[2];
                    S.sc[c][3] = sc4[3];
                }
            }
        }
        if (nh < CH) {
            for (int c = nh + warp; c < CH; c += 4) {
#pragma unroll
                for (int k = 0; k < 8; ++k) S.kv[c][k * 32 + lane] = __half(0);
                if (lane == 0) S.sc[c][0] = S.sc[c][1] = S.sc[c][2] = S.sc[c][3] = 0.0f;
            }
        }
        __syncthreads();

        const float qdown = S.qdown;

        // ---- Phase 1b: Q.K Tensor Core MMA (hi + lo Q split) ----
        const int cb = warp * 8;
        const bool hi_row = (gid + 8 < G);
        float sc_out[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k0 = (g * 4 + kk) * 16;
                uint32_t ah[4], al[4], b[2];
                ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                ah[1] = hi_row ? *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]) : 0u;
                ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                ah[3] = hi_row ? *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]) : 0u;
                al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                al[1] = hi_row ? *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]) : 0u;
                al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                al[3] = hi_row ? *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]) : 0u;
                b[0] = *reinterpret_cast<const uint32_t*>(&S.kv[cb + gid][k0 + 2 * tig]);
                b[1] = *reinterpret_cast<const uint32_t*>(&S.kv[cb + gid][k0 + 2 * tig + 8]);
                mma16816(tg, ah, b);
                mma16816(tg, al, b);
            }
            const float s0 = S.sc[cb + 2 * tig][g];
            const float s1 = S.sc[cb + 2 * tig + 1][g];
            sc_out[0] = fmaf(tg[0], s0, sc_out[0]);
            sc_out[1] = fmaf(tg[1], s1, sc_out[1]);
            sc_out[2] = fmaf(tg[2], s0, sc_out[2]);
            sc_out[3] = fmaf(tg[3], s1, sc_out[3]);
        }
        {
            const int c = cb + 2 * tig;
            S.s[gid][c]     = (c < nh)     ? (sc_out[0] * qdown) : -INFINITY;
            S.s[gid][c + 1] = (c + 1 < nh) ? (sc_out[1] * qdown) : -INFINITY;
            if (hi_row) {
                S.s[gid + 8][c]     = (c < nh)     ? (sc_out[2] * qdown) : -INFINITY;
                S.s[gid + 8][c + 1] = (c + 1 < nh) ? (sc_out[3] * qdown) : -INFINITY;
            }
        }
        __syncthreads();

        // Mixed-chunk correction (dual-Q modes only): recompute the minority partition cells in exact FP32
        // directly from the opposite basis (zero double-counting, exact dual-basis math).
        if constexpr (kDualQ) {
            if (has_rot && has_exact) {
                for (int c = 0; c < nh; ++c) {
                    const bool is_ex = (S.is_exact[c] != 0u);
                    // When q_is_rot is true, S.qh/ql matched body cells, so exact cells need q_raw.
                    // When q_is_rot is false, S.qh/ql matched exact cells, so body cells need q_rot.
                    if (is_ex != q_is_rot) continue;
                    // Load K row in FP32 directly via warp-owned S.kv (already unrotated for exact, rotated for body).
                    float krow[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int d = k * 32 + lane;
                        krow[k] = __half2float(S.kv[c][d]) * S.sc[c][d >> 6];
                    }
                    for (int h = warp; h < G; h += 4) {
                        float qv[8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) qv[k] = __ldg(q + (size_t) h * HD + k * 32 + lane);
                        if (!is_ex) {
                            if constexpr (EXT_MODE == kExtKVarN) {
                                wht128_warp(qv[0], qv[1], qv[2], qv[3], lane);
                                wht128_warp(qv[4], qv[5], qv[6], qv[7], lane);
                            } else {
                                fwht256_warp(qv, lane);
                            }
                        }
                        float dot = 0.0f;
#pragma unroll
                        for (int k = 0; k < 8; ++k) dot = fmaf(qv[k], krow[k], dot);
                        dot = warp_sum(dot);
                        if (lane == 0) S.s[h][c] = dot * scale_log2;
                    }
                }
                __syncthreads();
            }
        }

        // ---- Phase 2: Online softmax (row t/8, 8 threads per row, 4 cells per thread) ----
        {
            const int r = tid >> 3;
            const int sub = tid & 7;
            float m_old = -INFINITY;
            float m_new = -INFINITY;
            float sum = 0.0f;
            if (r < G) {
                float x[4];
                float mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[j] = S.s[r][sub * 4 + j];
                    mx = fmaxf(mx, x[j]);
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                m_old = S.mrow[r];
                m_new = fmaxf(m_old, mx);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                    S.s[r][sub * 4 + j] = e;
                    sum += e;
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            __syncwarp(0xffffffffu);
            if (r < G && sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // ---- Phase 3: Stage V into S.kv (FP16) + S.sc (FP32) ----
        if constexpr (EXT_MODE == kExtKVarN) {
            const int c_start = warp * 8;
            const int c_end = min(c_start + 8, nh);
            if (c_start < c_end) {
                if (has_rot) {
                    stage_kvarn_warp_rows(ext.v_kvarn, S.cell, S.is_exact, has_exact, c_start, c_end, kvh, n_kv_heads,
                                          ext.v_bits, lane, &S.kv[0][0], S.sc);
                }
                if (has_exact) {
                    for (int c = c_start; c < c_end; ++c) {
                        if (!S.is_exact[c]) continue;
                        float sc4[4];
                        load_ring_row_h16(ext.v_ring, S.cell[c], ext.ring_cap, kvh, n_kv_heads, lane, S.kv[c], sc4);
                        if (lane == 0) {
                            S.sc[c][0] = sc4[0]; S.sc[c][1] = sc4[1];
                            S.sc[c][2] = sc4[2]; S.sc[c][3] = sc4[3];
                        }
                    }
                }
            }
        } else {
            for (int c = warp; c < nh; c += 4) {
                float sc4[4];
                stage_kv_h16<EXT_MODE>(true, S.cell[c], S.is_exact[c], S.srow[c], p, ext, kvh, n_kv_heads, lane,
                                       S.kv[c], sc4);
                if (lane == 0) {
                    S.sc[c][0] = sc4[0];
                    S.sc[c][1] = sc4[1];
                    S.sc[c][2] = sc4[2];
                    S.sc[c][3] = sc4[3];
                }
            }
        }
        if (nh < CH) {
            for (int c = nh + warp; c < CH; c += 4) {
#pragma unroll
                for (int k = 0; k < 8; ++k) S.kv[c][k * 32 + lane] = __half(0);
                if (lane == 0) S.sc[c][0] = S.sc[c][1] = S.sc[c][2] = S.sc[c][3] = 0.0f;
            }
        }
        __syncthreads();

        // ---- Phase 3b: P.V Tensor Core MMA (separate acc_rot and acc_exact with independent prescaling) ----
        {
            const float a0 = S.alpha[gid];
            const float a1 = hi_row ? S.alpha[gid + 8] : 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc_rot[j][0] *= a0; acc_rot[j][1] *= a0; acc_rot[j][2] *= a1; acc_rot[j][3] *= a1;
                if constexpr (EXT_MODE != kExtInt8) {
                    acc_exact[j][0] *= a0; acc_exact[j][1] *= a0; acc_exact[j][2] *= a1; acc_exact[j][3] *= a1;
                }
            }

            // Lambda-free helper for accumulating one masked partition (is_exact_pass == false -> rot, true -> exact).
            const float my_sc = S.sc[lane][warp];
            const bool my_ex = (lane < nh) && (S.is_exact[lane] != 0u);

            const bool run_rot = (EXT_MODE == kExtInt8) ? true : has_rot;
            const bool run_exact = (EXT_MODE == kExtInt8) ? false : has_exact;

            if (run_rot) {
                const float vmax_r = warp_max((EXT_MODE == kExtInt8 || !my_ex) ? my_sc : 0.0f);
                const float vup = (vmax_r > 0.0f) ? (16384.0f / vmax_r) : 0.0f;
                const float vdown = vmax_r * (1.0f / 16384.0f);
                float tmp[8][4];
#pragma unroll
                for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
                for (int ks = 0; ks < CH / 16; ++ks) {
                    const int cA = ks * 16 + 2 * tig;
                    const int cB = cA + 8;
                    const float m0 = (EXT_MODE == kExtInt8 || S.is_exact[cA] == 0u) ? 1.0f : 0.0f;
                    const float m1 = (EXT_MODE == kExtInt8 || S.is_exact[cA + 1] == 0u) ? 1.0f : 0.0f;
                    const float m2 = (EXT_MODE == kExtInt8 || S.is_exact[cB] == 0u) ? 1.0f : 0.0f;
                    const float m3 = (EXT_MODE == kExtInt8 || S.is_exact[cB + 1] == 0u) ? 1.0f : 0.0f;
                    const float w0 = S.sc[cA][warp] * vup * m0;
                    const float w1 = S.sc[cA + 1][warp] * vup * m1;
                    const float w2 = S.sc[cB][warp] * vup * m2;
                    const float w3 = S.sc[cB + 1][warp] * vup * m3;
                    const float p00 = S.s[gid][cA] * w0,     p01 = S.s[gid][cA + 1] * w1;
                    const float p10 = hi_row ? (S.s[gid + 8][cA] * w0) : 0.0f;
                    const float p11 = hi_row ? (S.s[gid + 8][cA + 1] * w1) : 0.0f;
                    const float p02 = S.s[gid][cB] * w2,     p03 = S.s[gid][cB + 1] * w3;
                    const float p12 = hi_row ? (S.s[gid + 8][cB] * w2) : 0.0f;
                    const float p13 = hi_row ? (S.s[gid + 8][cB + 1] * w3) : 0.0f;
                    uint32_t ah[4], al[4];
                    ah[0] = pack_h2(p00, p01);
                    ah[1] = pack_h2(p10, p11);
                    ah[2] = pack_h2(p02, p03);
                    ah[3] = pack_h2(p12, p13);
                    const __half2* h2 = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h2[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h2[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h2[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h2[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int d = warp * 64 + j * 8 + gid;
                        const __half2 b0 = __halves2half2(S.kv[cA][d], S.kv[cA + 1][d]);
                        const __half2 b1 = __halves2half2(S.kv[cB][d], S.kv[cB + 1][d]);
                        uint32_t b[2];
                        b[0] = *reinterpret_cast<const uint32_t*>(&b0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&b1);
                        mma16816(tmp[j], ah, b);
                        mma16816(tmp[j], al, b);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc_rot[j][0] = fmaf(tmp[j][0], vdown, acc_rot[j][0]);
                    acc_rot[j][1] = fmaf(tmp[j][1], vdown, acc_rot[j][1]);
                    acc_rot[j][2] = fmaf(tmp[j][2], vdown, acc_rot[j][2]);
                    acc_rot[j][3] = fmaf(tmp[j][3], vdown, acc_rot[j][3]);
                }
            }

            if (run_exact) {
                const float vmax_e = warp_max(my_ex ? my_sc : 0.0f);
                const float vup = (vmax_e > 0.0f) ? (16384.0f / vmax_e) : 0.0f;
                const float vdown = vmax_e * (1.0f / 16384.0f);
                float tmp[8][4];
#pragma unroll
                for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
                for (int ks = 0; ks < CH / 16; ++ks) {
                    const int cA = ks * 16 + 2 * tig;
                    const int cB = cA + 8;
                    const float m0 = (S.is_exact[cA] != 0u) ? 1.0f : 0.0f;
                    const float m1 = (S.is_exact[cA + 1] != 0u) ? 1.0f : 0.0f;
                    const float m2 = (S.is_exact[cB] != 0u) ? 1.0f : 0.0f;
                    const float m3 = (S.is_exact[cB + 1] != 0u) ? 1.0f : 0.0f;
                    const float w0 = S.sc[cA][warp] * vup * m0;
                    const float w1 = S.sc[cA + 1][warp] * vup * m1;
                    const float w2 = S.sc[cB][warp] * vup * m2;
                    const float w3 = S.sc[cB + 1][warp] * vup * m3;
                    const float p00 = S.s[gid][cA] * w0,     p01 = S.s[gid][cA + 1] * w1;
                    const float p10 = hi_row ? (S.s[gid + 8][cA] * w0) : 0.0f;
                    const float p11 = hi_row ? (S.s[gid + 8][cA + 1] * w1) : 0.0f;
                    const float p02 = S.s[gid][cB] * w2,     p03 = S.s[gid][cB + 1] * w3;
                    const float p12 = hi_row ? (S.s[gid + 8][cB] * w2) : 0.0f;
                    const float p13 = hi_row ? (S.s[gid + 8][cB + 1] * w3) : 0.0f;
                    uint32_t ah[4], al[4];
                    ah[0] = pack_h2(p00, p01);
                    ah[1] = pack_h2(p10, p11);
                    ah[2] = pack_h2(p02, p03);
                    ah[3] = pack_h2(p12, p13);
                    const __half2* h2 = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h2[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h2[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h2[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h2[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int d = warp * 64 + j * 8 + gid;
                        const __half2 b0 = __halves2half2(S.kv[cA][d], S.kv[cA + 1][d]);
                        const __half2 b1 = __halves2half2(S.kv[cB][d], S.kv[cB + 1][d]);
                        uint32_t b[2];
                        b[0] = *reinterpret_cast<const uint32_t*>(&b0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&b1);
                        mma16816(tmp[j], ah, b);
                        mma16816(tmp[j], al, b);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc_exact[j][0] = fmaf(tmp[j][0], vdown, acc_exact[j][0]);
                    acc_exact[j][1] = fmaf(tmp[j][1], vdown, acc_exact[j][1]);
                    acc_exact[j][2] = fmaf(tmp[j][2], vdown, acc_exact[j][2]);
                    acc_exact[j][3] = fmaf(tmp[j][3], vdown, acc_exact[j][3]);
                }
            }
        }
    }

    // ---- Phase 4: Epilogue — apply mode-matched inverse WHT ONCE to acc_rot ----
    __syncthreads();
    if constexpr (EXT_MODE != kExtInt8) {
        if (any_rot_global) {
            float* out_rot = reinterpret_cast<float*>(&S.kv[0][0]);  // 12 * 256 * 4 = 12,288 B <= 16,896 B
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = warp * 64 + j * 8 + 2 * tig;
                out_rot[(size_t) gid * HD + d] = acc_rot[j][0];
                out_rot[(size_t) gid * HD + d + 1] = acc_rot[j][1];
                if (gid + 8 < G) {
                    out_rot[(size_t) (gid + 8) * HD + d] = acc_rot[j][2];
                    out_rot[(size_t) (gid + 8) * HD + d + 1] = acc_rot[j][3];
                }
            }
            __syncthreads();
            for (int h = warp; h < G; h += 4) {
                float r[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) r[k] = out_rot[(size_t) h * HD + k * 32 + lane];
                if constexpr (EXT_MODE == kExtKVarN) {
                    wht128_warp(r[0], r[1], r[2], r[3], lane);
                    wht128_warp(r[4], r[5], r[6], r[7], lane);
                } else {
                    fwht256_warp(r, lane);
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) out_rot[(size_t) h * HD + k * 32 + lane] = r[k];
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = warp * 64 + j * 8 + 2 * tig;
                acc_rot[j][0] = out_rot[(size_t) gid * HD + d];
                acc_rot[j][1] = out_rot[(size_t) gid * HD + d + 1];
                if (gid + 8 < G) {
                    acc_rot[j][2] = out_rot[(size_t) (gid + 8) * HD + d];
                    acc_rot[j][3] = out_rot[(size_t) (gid + 8) * HD + d + 1];
                }
            }
        }
    }

    const bool hi_ep = (gid + 8 < G);
    const float l0 = S.lsum[gid];
    const float l1 = hi_ep ? S.lsum[gid + 8] : 0.0f;
    const float i0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float i1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        const float r0 = (EXT_MODE == kExtInt8) ? acc_rot[j][0] : (acc_rot[j][0] + acc_exact[j][0]);
        const float r1 = (EXT_MODE == kExtInt8) ? acc_rot[j][1] : (acc_rot[j][1] + acc_exact[j][1]);
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(r0 * i0, r1 * i0);
        if (hi_ep) {
            const float r2 = (EXT_MODE == kExtInt8) ? acc_rot[j][2] : (acc_rot[j][2] + acc_exact[j][2]);
            const float r3 = (EXT_MODE == kExtInt8) ? acc_rot[j][3] : (acc_rot[j][3] + acc_exact[j][3]);
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(r2 * i1, r3 * i1);
        }
    }
}

template <int EXT_MODE>
bool launch_ext_prompt(const float* q, const QsaAttnPools& pools,
                       const KvExtDesc& ext, const KvExtState* ext_state,
                       const int32_t* ids, const int32_t* steps,
                       int64_t cap, const QsaShapes& s,
                       float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    const int bytes = (int) sizeof(ExtPromptSmem);
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(ext_prompt_attn_kernel<EXT_MODE>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = (n_q - q0 < 65535) ? (n_q - q0) : 65535;
        ext_prompt_attn_kernel<EXT_MODE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ext, ext_state,
            ids + q0 * cap, steps + q0 * kStepCount,
            (int) s.n_head_kv, (int) s.page_size, scale_log2,
            attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_ext_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

bool qsa_ext_prompt_attn_batch(const float* q, const QsaAttnPools& pools,
                               const KvExtDesc& ext, const KvExtState* ext_state,
                               const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s,
                               float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    {
        static int cc_major[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            cudaGetLastError();
            return false;
        }
        if (cc_major[dev] == 0) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            cc_major[dev] = major;
        }
        if (cc_major[dev] < 8) return false;
    }

    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || s.n_head_kv <= 0 ||
        cap <= 0 || !q || !ids || !steps || !attn) {
        return false;
    }

    cudaStream_t st = (cudaStream_t) stream;
    if (ext.is_kvarn) {
        if (!maya_kvarn_pair_compiled(ext.k_bits, ext.v_bits) ||
            !ext.k_kvarn || !ext.v_kvarn || !ext.k_ring || !ext.v_ring || ext.ring_cap <= 0) {
            return false;
        }
        return launch_ext_prompt<kExtKVarN>(q, pools, ext, ext_state, ids, steps, cap, s, attn, n_q, st);
    }
    if (!pools.page_table) return false;
    if (ext.pt_tail > 0 && (!ext.k_ring || !ext.v_ring || ext.ring_cap <= 0)) return false;

    if (ext.std_mode == (int32_t) KvExtStdMode::Int8) {
        if (!pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        return launch_ext_prompt<kExtInt8>(q, pools, ext, ext_state, ids, steps, cap, s, attn, n_q, st);
    }
    if (ext.std_mode == (int32_t) KvExtStdMode::Q4_0) {
        if (!pools.k_q4 || !pools.v_q4) return false;
        return launch_ext_prompt<kExtQ4>(q, pools, ext, ext_state, ids, steps, cap, s, attn, n_q, st);
    }
    if (ext.std_mode == (int32_t) KvExtStdMode::K8V4) {
        if (!pools.k_q || !pools.k_scale || !pools.v_q4) return false;
        return launch_ext_prompt<kExtK8V4>(q, pools, ext, ext_state, ids, steps, cap, s, attn, n_q, st);
    }
    return false;
}

#endif  // !MAYA_USE_HIP && !SYCL_LANGUAGE_VERSION

}  // namespace maya::kernels
