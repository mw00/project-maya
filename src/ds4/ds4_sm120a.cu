// src/ds4/ds4_sm120a.cu - Original Blackwell sm_120a/sm_121a block-scaled MXFP4 indexer kernel for maya-ds4.
// Compiled exclusively for arch-accelerated Blackwell targets (120a-real / 121a-real) and dispatched per-device at
// runtime so heterogeneous rigs (e.g. RTX 3090 sm_86 + RTX 5060 Ti sm_120) coexist cleanly in one binary.
#include "ds4_sm120a.cuh"
#include "ds4_pdl.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace maya::ds4::sm120a {
namespace {

constexpr int kDim = 128;
constexpr int kRowBytes = 80;      // kv_row_bytes(kKvFp4p, 128): 64B E2M1 + 4B UE8M0 + 12B pad
constexpr int kRowWords = 20;      // 80 / 4
constexpr int kRowChunks = 5;      // 80 / 16 (16-byte aligned cp.async.cg chunks)
constexpr int kKeyTile = 64;       // 8 warps x 8 keys per warp
constexpr int kThreads = 256;      // 8 warps

__device__ __forceinline__ uint32_t smem_ptr32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_cg16(void* dst, const void* src, int valid_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_ptr32(dst)), "l"(src), "r"(valid_bytes) : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kWait>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kWait) : "memory");
}

// Blackwell (sm_120a) native 256-bit coherent global loads (32 bytes in one instruction).
__device__ __forceinline__ void ld256_nc_f32(const float* p, float4& lo, float4& hi) {
    asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=f"(lo.x), "=f"(lo.y), "=f"(lo.z), "=f"(lo.w),
                   "=f"(hi.x), "=f"(hi.y), "=f"(hi.z), "=f"(hi.w)
                 : "l"(p));
}

__device__ __forceinline__ void ld256_nc_u32(const void* p, uint4& lo, uint4& hi) {
    asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(p));
}

// Sanitize any 0xFF UE8M0 bytes (NaN in Blackwell hardware) to 0x00 branch-free.
__device__ __forceinline__ uint32_t clean_ue8m0(uint32_t v) {
    return v & ~__vcmpeq4(v, 0xffffffffu);
}

// Convert 8 scaled FP32 values into 8 packed E2M1 nibbles (even index in low nibble, matching kKvFp4p).
__device__ __forceinline__ uint32_t cvt_f32x8_to_e2m1x8(float4 lo, float4 hi, float inv_s) {
    uint32_t packed;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(packed)
        : "f"(lo.x * inv_s), "f"(lo.y * inv_s), "f"(lo.z * inv_s), "f"(lo.w * inv_s),
          "f"(hi.x * inv_s), "f"(hi.y * inv_s), "f"(hi.z * inv_s), "f"(hi.w * inv_s));
    return packed;
}

// Native Blackwell m16n8k64 block-scaled MXFP4 MMA.
// kBid = 0 selects UE8M0 bytes [1:0] (K = 0..63); kBid = 2 selects bytes [3:2] (K = 64..127).
template <uint16_t kBid>
__device__ __forceinline__ void mma_mxfp4_16864(float (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1,
                                                uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid),
          "r"(sfb), "h"(kBid), "h"(kTid));
}

__device__ __forceinline__ void resolve_row_bounds(const Rows& r, int t, int& out_n, int& out_k) {
    if (r.gen == 0) {
        out_n = r.n[t];
        out_k = r.k[t];
        return;
    }
    const int nn = static_cast<int>((r.p0 + t + 1) / r.R);
    const int cb = min(r.ccap, (nn + r.blk - 1) / r.blk);
    switch (r.gen) {
    case 1: out_n = nn; out_k = min(r.kcap, nn); break;
    case 2: out_n = nn; out_k = cb; break;
    case 3: out_n = cb * r.blk; out_k = min(r.kcap, nn); break;
    default: out_n = (nn + r.blk - 1) / r.blk; out_k = r.kcap; break;
    }
}

// Clean-room sm_120a MXFP4 indexer kernel:
// - 8 warps/CTA, each warp owns 8 consecutive keys of the 64-key tile (1 N=8 MMA tile -> zero cross-warp sync).
// - Queries [QT][32][128] quantized cooperatively into SMEM once at CTA start using hardware cvt.e2m1x2.
// - Key rows [64][80B] double-buffered via 16-byte cp.async.cg directly into SMEM.
template <int QT>
__global__ void __launch_bounds__(kThreads, 2)
mxfp4_index_score_kernel(const float* __restrict__ q, const float* __restrict__ w,
                         const uint8_t* __restrict__ kp, int heads, int n, int T,
                         const int* __restrict__ cand, int cand_stride, int blk,
                         Rows lim, float* __restrict__ out, long long out_stride, int ntiles) {
    pdl_wait();
    pdl_trigger();

    __shared__ __align__(16) uint32_t q_codes[QT][32][16];   // 16 u32 = 64B E2M1 codes per head
    __shared__ __align__(16) uint32_t q_scales[QT][32];      // 4 packed UE8M0 scale bytes per head
    __shared__ float w_head[QT][32];
    __shared__ __align__(16) uint32_t k_stage[2][kKeyTile][kRowWords];
    __shared__ int lim_n[QT];
    __shared__ int lim_k[QT];

    const int t0 = static_cast<int>(blockIdx.y) * QT;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tq_lane = lane & 3; // 0..3

    // 1. Resolve per-query causal/candidate limits and head weights.
    if (tid < QT) {
        int ln = 0, lk = 0;
        if (t0 + tid < T) resolve_row_bounds(lim, t0 + tid, ln, lk);
        lim_n[tid] = ln;
        lim_k[tid] = lk;
    }
    for (int i = tid; i < QT * 32; i += kThreads) {
        const int qi = i >> 5;
        const int h = i & 31;
        const int t = t0 + qi;
        w_head[qi][h] = (t < T && h < heads) ? w[(size_t) t * 64 + h] : 0.0f;
    }

    // 2. Cooperatively quantize all QT * 32 query heads into MXFP4 (E2M1 + UE8M0 per 32 dims).
    // Each quad (4 consecutive lanes) owns one 32-dim block (8 floats per lane = 2 float4 loads).
    const int total_blocks = QT * 32 * 4;   // 4 blocks of 32 dims per head
    const int quad_id = tid >> 2;           // 0..63
    const int quad_lane = tid & 3;          // 0..3
    for (int blk_idx = quad_id; blk_idx < total_blocks; blk_idx += (kThreads >> 2)) {
        const int hb = blk_idx >> 2;        // head index in [0, QT*32)
        const int kb = blk_idx & 3;         // 32-dim group in [0, 3]
        const int qi = hb >> 5;
        const int h = hb & 31;
        const int t = t0 + qi;

        float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < T && h < heads) {
            const float* qp = q + ((size_t) t * heads + h) * kDim + kb * 32 + quad_lane * 8;
            if (((uintptr_t) qp & 31u) == 0u) {
                ld256_nc_f32(qp, f0, f1);
            } else {
                f0 = __ldg(reinterpret_cast<const float4*>(qp));
                f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
            }
        }
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

        uint32_t sb = 0u;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            // Smallest power-of-two scale >= amax / 6.0 so |q| * inv_s <= 6.0 (exact E2M1 range).
            const float need = amax * (1.0f / 6.0f);
            uint32_t exp_u = (__float_as_uint(need) + 0x007fffffu) >> 23;
            if (exp_u < 1u) exp_u = 1u;
            if (exp_u > 254u) exp_u = 254u;
            sb = exp_u;
            inv_s = __uint_as_float((254u - exp_u) << 23);
        }
        q_codes[qi][h][kb * 4 + quad_lane] = cvt_f32x8_to_e2m1x8(f0, f1, inv_s);
        // Lane 0 of each quad writes the UE8M0 scale byte into q_scales[qi][h] via byte pointer.
        if (quad_lane == 0) {
            reinterpret_cast<uint8_t*>(&q_scales[qi][h])[kb] = static_cast<uint8_t>(sb);
        }
    }
    __syncthreads();

    const int* cd = (cand != nullptr) ? (cand + (size_t) t0 * cand_stride) : nullptr;
    auto resolve_key_pos = [&](int slot_idx, int qi) -> int {
        if (slot_idx >= n) return -1;
        int p = slot_idx;
        if (cd != nullptr) {
            if (slot_idx >= lim_k[qi] * blk) return -1;
            p = cd[slot_idx / blk] * blk + (slot_idx % blk);
        }
        if (p >= lim_n[qi]) return -1;
        if (lim.tree_on && p >= lim.tree_g0) p = lim.tree_g0 + (int) lim.tree_map[t0 + qi][p - lim.tree_g0];
        return p;
    };

    // Issue 2-stage cp.async.cg of 64 key rows (320 chunks of 16B) for tile `tile_idx`.
    auto issue_key_tile = [&](int tile_idx, int st) {
        const int base_i = tile_idx * kKeyTile;
        for (int c = tid; c < kKeyTile * kRowChunks; c += kThreads) {
            const int row_local = c / kRowChunks;
            const int chunk_local = c - row_local * kRowChunks;
            const int slot_idx = base_i + row_local;
            const int p = (cd != nullptr) ? resolve_key_pos(slot_idx, 0) : (slot_idx < n ? slot_idx : -1);
            void* dst = &k_stage[st][row_local][chunk_local * 4];
            if (p >= 0) {
                const void* src = kp + (size_t) p * kRowBytes + chunk_local * 16;
                cp_async_cg16(dst, src, 16);
            } else {
                cp_async_cg16(dst, kp, 0);   // zero-fill padding without dereferencing invalid address
            }
        }
        cp_commit();
    };

    const int tile_first = static_cast<int>(blockIdx.x);
    const int tile_stride = static_cast<int>(gridDim.x);
    if (tile_first >= ntiles) return;

    int stage = 0;
    issue_key_tile(tile_first, stage);
    cp_wait<0>();
    __syncthreads();

    const int n_htiles = (heads + 15) >> 4;   // 1 or 2 M=16 head tiles
    for (int tile_idx = tile_first; tile_idx < ntiles; tile_idx += tile_stride) {
        // Load this stage's key row into warp registers immediately, then launch next tile's cp.async into the
        // opposite stage so copies overlap the entire QT MMA loop with a single __syncthreads() per tile.
        const int krow_local = warp * 8 + g;
        const uint32_t b0_lo = k_stage[stage][krow_local][tq_lane];
        const uint32_t b1_lo = k_stage[stage][krow_local][4 + tq_lane];
        const uint32_t b0_hi = k_stage[stage][krow_local][8 + tq_lane];
        const uint32_t b1_hi = k_stage[stage][krow_local][12 + tq_lane];
        const uint32_t sfb = clean_ue8m0(k_stage[stage][krow_local][16]);

        const int next_tile = tile_idx + tile_stride;
        if (next_tile < ntiles) issue_key_tile(next_tile, stage ^ 1);

        const int slot_even = tile_idx * kKeyTile + warp * 8 + 2 * tq_lane;
        const int slot_odd = slot_even + 1;

#pragma unroll
        for (int qi = 0; qi < QT; ++qi) {
            const int t = t0 + qi;
            if (t >= T) break;

            float sum_even = 0.0f;
            float sum_odd = 0.0f;

#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                if (mh >= n_htiles) break;
                const int h0 = mh * 16 + g;
                const int h1 = h0 + 8;

                uint32_t a_lo[4];
                a_lo[0] = q_codes[qi][h0][tq_lane];
                a_lo[1] = q_codes[qi][h1][tq_lane];
                a_lo[2] = q_codes[qi][h0][4 + tq_lane];
                a_lo[3] = q_codes[qi][h1][4 + tq_lane];

                uint32_t a_hi[4];
                a_hi[0] = q_codes[qi][h0][8 + tq_lane];
                a_hi[1] = q_codes[qi][h1][8 + tq_lane];
                a_hi[2] = q_codes[qi][h0][12 + tq_lane];
                a_hi[3] = q_codes[qi][h1][12 + tq_lane];

                // Verified RTX 5060 Ti PTX layout (tid=0):
                // lane 4*g + 0 supplies row h0 scales; lane 4*g + 1 supplies row h1 scales.
                const int h_sc = (tq_lane & 1) ? h1 : h0;
                const uint32_t sfa = clean_ue8m0(q_scales[qi][h_sc]);

                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_mxfp4_16864<0>(acc, a_lo, b0_lo, b1_lo, sfa, sfb);
                mma_mxfp4_16864<2>(acc, a_hi, b0_hi, b1_hi, sfa, sfb);

                const float wh0 = w_head[qi][h0];
                const float wh1 = w_head[qi][h1];
                sum_even = fmaf(fmaxf(acc[0], 0.0f), wh0, sum_even);
                sum_even = fmaf(fmaxf(acc[2], 0.0f), wh1, sum_even);
                sum_odd = fmaf(fmaxf(acc[1], 0.0f), wh0, sum_odd);
                sum_odd = fmaf(fmaxf(acc[3], 0.0f), wh1, sum_odd);
            }

            // Reduce across all 8 groups (g = 0..7) within the warp for each key column (2*tq_lane, 2*tq_lane + 1).
            sum_even += __shfl_xor_sync(0xffffffffu, sum_even, 16);
            sum_even += __shfl_xor_sync(0xffffffffu, sum_even, 8);
            sum_even += __shfl_xor_sync(0xffffffffu, sum_even, 4);

            sum_odd += __shfl_xor_sync(0xffffffffu, sum_odd, 16);
            sum_odd += __shfl_xor_sync(0xffffffffu, sum_odd, 8);
            sum_odd += __shfl_xor_sync(0xffffffffu, sum_odd, 4);

            if (g == 0) {
                float* dst = out + (size_t) t * out_stride;
                if (slot_even < n) {
                    const int pe = resolve_key_pos(slot_even, qi);
                    dst[slot_even] = (pe >= 0) ? sum_even : __int_as_float(0xff800000);
                }
                if (slot_odd < n) {
                    const int po = resolve_key_pos(slot_odd, qi);
                    dst[slot_odd] = (po >= 0) ? sum_odd : __int_as_float(0xff800000);
                }
            }
        }
        stage ^= 1;
        if (next_tile < ntiles) {
            cp_wait<0>();
            __syncthreads();
        }
    }
}

template <int QT>
void launch_mxfp4_index(int gx, int gy, cudaStream_t s, const float* q, const float* w, const uint8_t* kp,
                        int heads, int n, int T, const int* cand, int cand_stride, int blk,
                        const Rows& lim, float* out, long long out_stride, int ntiles) {
    pdl_launch(mxfp4_index_score_kernel<QT>, dim3(gx, gy), kThreads, 0, s, q, w, kp, heads, n, T,
               cand, cand_stride, blk, lim, out, out_stride, ntiles);
}

// Native sm_120a hardware decode of 8 E2M1 nibbles (1 u32) -> four __half2s.
__device__ __forceinline__ void cvt_e2m1x8_to_f16x8(uint32_t word, __half2 (&out)[4]) {
    uint32_t h0, h1, h2, h3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(word));
    out[0] = *reinterpret_cast<__half2*>(&h0);
    out[1] = *reinterpret_cast<__half2*>(&h1);
    out[2] = *reinterpret_cast<__half2*>(&h2);
    out[3] = *reinterpret_cast<__half2*>(&h3);
}

// Native sm_120a hardware decode of 2 E4M3 scale bytes -> __half2 (sanitizing 0x7F/0xFF NaNs to 0x00).
__device__ __forceinline__ __half2 cvt_e4m3x2_to_f16x2(uint16_t sc) {
    uint16_t clean = sc;
    if ((clean & 0x7fu) == 0x7fu) clean &= 0xff00u;
    if (((clean >> 8) & 0x7fu) == 0x7fu) clean &= 0x00ffu;
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(clean));
    return *reinterpret_cast<__half2*>(&h2_bits);
}

__global__ void __launch_bounds__(kThreads)
unpack_sel_fp4_sm120a_kernel(const uint8_t* __restrict__ ckv, const int* __restrict__ sel, int sel_stride,
                             AttnRows ar, int cap, uint16_t* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    constexpr int kStageRows = 16;
    const int t = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x) * kStageRows + (static_cast<int>(threadIdx.x) >> 4);
    const int part = static_cast<int>(threadIdx.x) & 15;
    int n_sel;
    if (ar.gen) {
        const long long pa = ar.p0 + ar.t0 + t;
        n_sel = ar.R > 0 ? static_cast<int>(min(static_cast<long long>(ar.kcap), (pa + 1) / ar.R)) : 0;
    } else {
        n_sel = ar.nsel[t];
    }
    if (i >= n_sel) return;
    const int pos = sel[(size_t) t * sel_stride + i];
    const uint8_t* rr = ckv + (size_t) pos * kv_row_bytes(kKvFp4, 512);
    const uint4 cw = __ldg(reinterpret_cast<const uint4*>(rr + part * 16));
    const uint16_t sc = *reinterpret_cast<const uint16_t*>(rr + 256 + part * 2);
    const __half2 sc_h2 = cvt_e4m3x2_to_f16x2(sc);
    const __half2 s0 = __low2half2(sc_h2);
    const __half2 s1 = __high2half2(sc_h2);
    const uint32_t wv[4] = {cw.x, cw.y, cw.z, cw.w};
    uint32_t o[16];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 h2[4];
        cvt_e2m1x8_to_f16x8(wv[w], h2);
        const __half2 sc_w = (w < 2) ? s0 : s1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(__hmul2(h2[k], sc_w));
            o[w * 4 + k] = (__float_as_uint(f.x) >> 16) | (__float_as_uint(f.y) & 0xffff0000u);
        }
    }
    const size_t r = (size_t) t * cap + i;
    uint4* dst = reinterpret_cast<uint4*>(out + r * 512 + part * 32);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    dst[2] = make_uint4(o[8], o[9], o[10], o[11]);
    dst[3] = make_uint4(o[12], o[13], o[14], o[15]);
}

// Helper: decode 32 FP4 values (16B codes + 2B E4M3 scales) directly to 4 uint4s (32 BF16) using sm_120a hardware.
__device__ __forceinline__ void unpack32_fp4_sm120a(const uint8_t* __restrict__ rr, int part, uint4* dst) {
    const uint4 cw = __ldg(reinterpret_cast<const uint4*>(rr + part * 16));
    const uint16_t sc = __ldg(reinterpret_cast<const uint16_t*>(rr + 256 + part * 2));
    const __half2 sc_h2 = cvt_e4m3x2_to_f16x2(sc);
    const __half2 s0 = __low2half2(sc_h2);
    const __half2 s1 = __high2half2(sc_h2);
    const uint32_t wv[4] = {cw.x, cw.y, cw.z, cw.w};
    uint32_t o[16];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 h2[4];
        cvt_e2m1x8_to_f16x8(wv[w], h2);
        const __half2 sc_w = (w < 2) ? s0 : s1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(__hmul2(h2[k], sc_w));
            o[w * 4 + k] = (__float_as_uint(f.x) >> 16) | (__float_as_uint(f.y) & 0xffff0000u);
        }
    }
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    dst[2] = make_uint4(o[8], o[9], o[10], o[11]);
    dst[3] = make_uint4(o[12], o[13], o[14], o[15]);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float warp_sum_sm120a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float pow2_ceil_sm120a(float x) {
    const uint32_t b = __float_as_uint(x);
    const int e = static_cast<int>((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return __uint_as_float(static_cast<uint32_t>(e + 127) << 23);
}

// Hardware E4M3 round-trip for a pair of values (lo, hi) clamped to [-448, 448].
__device__ __forceinline__ float2 e4m3_rt2_sm120a(float lo, float hi) {
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(packed) : "f"(hi), "f"(lo));
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(packed));
    return __half22float2(*reinterpret_cast<__half2*>(&h2_bits));
}

// In-register decode Finish epilogue for len == 512, tid owning (e0 = tid, e1 = tid + 256):
// Applies optional RoPE (inverse or forward) + E4M3 per-32-element rounding (quant == 1) with zero SMEM/sync.
__device__ __forceinline__ void finish_in_reg_sm120a(float& r0, float& r1, const Finish& fin, int pos) {
    const int tid = static_cast<int>(threadIdx.x);
    if (fin.rd > 0) {
        const int r0_off = 512 - fin.rd;
        const float o0 = __shfl_xor_sync(0xffffffffu, r0, 1);
        const float o1 = __shfl_xor_sync(0xffffffffu, r1, 1);
        if (tid >= r0_off) {
            const int i = (tid - r0_off) >> 1;
            const float ang = static_cast<float>(pos) * fin.freqs[i];
            float sn, c;
            sincosf(ang, &sn, &c);
            if (fin.inverse) sn = -sn;
            r0 = (((tid - r0_off) & 1) == 0) ? (r0 * c - o0 * sn) : (o0 * sn + r0 * c);
        }
        const int e1 = tid + 256;
        if (e1 >= r0_off) {
            const int i = (e1 - r0_off) >> 1;
            const float ang = static_cast<float>(pos) * fin.freqs[i];
            float sn, c;
            sincosf(ang, &sn, &c);
            if (fin.inverse) sn = -sn;
            r1 = (((e1 - r0_off) & 1) == 0) ? (r1 * c - o1 * sn) : (o1 * sn + r1 * c);
        }
    }
    if (fin.quant == 1) {
        float a0 = fabsf(r0), a1 = fabsf(r1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        const float s0 = pow2_ceil_sm120a(fmaxf(a0, 1e-4f) * (1.0f / 448.0f));
        const float s1 = pow2_ceil_sm120a(fmaxf(a1, 1e-4f) * (1.0f / 448.0f));
        const float2 q = e4m3_rt2_sm120a(fminf(fmaxf(r0 / s0, -448.0f), 448.0f),
                                         fminf(fmaxf(r1 / s1, -448.0f), 448.0f));
        r0 = q.x * s0;
        r1 = q.y * s1;
    }
}

constexpr int kAttnStage = 16;
constexpr int kSplitKStride = 516;   // 512 o floats + m_run + den + 2 pad

// Clean-room fused sm_120a 2-head shared-KV sparse decode attention directly over kKvFp4 (zero scr->rows traffic).
template <bool kFin>
__global__ void __launch_bounds__(kThreads, 2)
sparse_attn_fp4_mh2_sm120a_kernel(const float* __restrict__ q, const uint16_t* __restrict__ win,
                                  const uint8_t* __restrict__ ckv, const int* __restrict__ sel, int sel_stride,
                                  AttnRows ar, const float* __restrict__ sink, int heads, float scale,
                                  float* __restrict__ out, Finish fin) {
    pdl_wait();
    pdl_trigger();
    constexpr int d = 512;
    const int h0 = static_cast<int>(blockIdx.x) * 2;
    const int h1 = h0 + 1;
    const int t = static_cast<int>(blockIdx.y);
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max(static_cast<long long>(ar.win) - ar.p0, ta + 1);
        w0 = static_cast<int>(first);
        n_win = static_cast<int>(ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? static_cast<int>(min(static_cast<long long>(ar.kcap), (pa + 1) / ar.R)) : 0;
    } else {
        n_win = ar.nwin[t];
        n_sel = ar.nsel[t];
        w0 = ar.win0[t];
    }
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);

    __shared__ __align__(16) uint16_t tile[kAttnStage * d];
    __shared__ float sc0[kAttnStage], sc1[kAttnStage];
    __shared__ float m_run_s[2], tile_scale_s[2], den_s[2];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, wp = tid >> 5;
    const int sr = tid >> 4, part = tid & 15;

    // Bank-conflict-free Q layout: lane owns cols (k * 64 + lane * 2, k * 64 + lane * 2 + 1) for k = 0..7.
    const float* qb0 = q + ((size_t) t * heads + h0) * d;
    const float* qb1 = q + ((size_t) t * heads + h1) * d;
    float qr0[16], qr1[16];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float2 f0 = __ldg(reinterpret_cast<const float2*>(qb0 + k * 64 + lane * 2));
        const float2 f1 = __ldg(reinterpret_cast<const float2*>(qb1 + k * 64 + lane * 2));
        qr0[k * 2 + 0] = f0.x; qr0[k * 2 + 1] = f0.y;
        qr1[k * 2 + 0] = f1.x; qr1[k * 2 + 1] = f1.y;
    }
    if (tid < 2) {
        m_run_s[tid] = -1e30f;
        den_s[tid] = 0.0f;
    }
    __syncthreads();

    float o0a = 0.0f, o1a = 0.0f;
    float o0b = 0.0f, o1b = 0.0f;
    const int total = n_win + n_sel;

    for (int t0 = 0; t0 < total; t0 += kAttnStage) {
        const int nt = min(kAttnStage, total - t0);
        if (sr < nt) {
            const int j = t0 + sr;
            uint4* dst = reinterpret_cast<uint4*>(tile + sr * d + part * 32);
            if (j < n_win) {
                int widx = w0 + j;
                if (ar.tree && widx >= ar.win) widx = ar.win + (int) ar.anc[t][widx - ar.win];
                const uint16_t* src_p = win + (size_t) widx * d + part * 32;
                if (((uintptr_t) src_p & 31u) == 0u) {
                    ld256_nc_u32(src_p, dst[0], dst[1]);
                    ld256_nc_u32(src_p + 16, dst[2], dst[3]);
                } else {
                    const uint4* src = reinterpret_cast<const uint4*>(src_p);
                    dst[0] = __ldg(src + 0);
                    dst[1] = __ldg(src + 1);
                    dst[2] = __ldg(src + 2);
                    dst[3] = __ldg(src + 3);
                }
            } else {
                const int pos = __ldg(sl + (j - n_win));
                unpack32_fp4_sm120a(ckv + (size_t) pos * crow, part, dst);
            }
        }
        __syncthreads();

        // QK dot product from SMEM (zero bank conflicts, 2 rows per warp, shared across h0 & h1).
        for (int j = wp; j < nt; j += 8) {
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(tile + j * d);
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t pair = row_u32[k * 32 + lane];
                const float kv0 = bf16_to_f32(static_cast<uint16_t>(pair & 0xffffu));
                const float kv1 = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
                a0 = fmaf(qr0[k * 2 + 0], kv0, a0);
                a0 = fmaf(qr0[k * 2 + 1], kv1, a0);
                a1 = fmaf(qr1[k * 2 + 0], kv0, a1);
                a1 = fmaf(qr1[k * 2 + 1], kv1, a1);
            }
            a0 = warp_sum_sm120a(a0);
            a1 = warp_sum_sm120a(a1);
            if (lane == 0) {
                sc0[j] = a0 * scale;
                sc1[j] = a1 * scale;
            }
        }
        __syncthreads();

        // Online softmax over nt <= 16 rows: warp 0 for h0, warp 1 for h1.
        if (wp < 2) {
            float* sc = (wp == 0) ? sc0 : sc1;
            float m = (lane < nt) ? sc[lane] : -1e30f;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float m_old = m_run_s[wp];
            const float m_new = fmaxf(m_old, m);
            float p = (lane < nt) ? expf(sc[lane] - m_new) : 0.0f;
            if (lane < nt) sc[lane] = p;
            float s = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) {
                const float cs = expf(m_old - m_new);
                tile_scale_s[wp] = cs;
                den_s[wp] = den_s[wp] * cs + s;
                m_run_s[wp] = m_new;
            }
        }
        __syncthreads();

        // PV weighted sum from the same SMEM tile: tid owns dims (tid, tid + 256).
        const float cs0 = tile_scale_s[0], cs1 = tile_scale_s[1];
        o0a *= cs0; o1a *= cs0;
        o0b *= cs1; o1b *= cs1;
        int j = 0;
        for (; j + 4 <= nt; j += 4) {
            const float v0a = bf16_to_f32(tile[(j + 0) * d + tid]);
            const float v1a = bf16_to_f32(tile[(j + 1) * d + tid]);
            const float v2a = bf16_to_f32(tile[(j + 2) * d + tid]);
            const float v3a = bf16_to_f32(tile[(j + 3) * d + tid]);
            const float v0b = bf16_to_f32(tile[(j + 0) * d + tid + 256]);
            const float v1b = bf16_to_f32(tile[(j + 1) * d + tid + 256]);
            const float v2b = bf16_to_f32(tile[(j + 2) * d + tid + 256]);
            const float v3b = bf16_to_f32(tile[(j + 3) * d + tid + 256]);
            const float p00 = sc0[j + 0], p01 = sc0[j + 1], p02 = sc0[j + 2], p03 = sc0[j + 3];
            const float p10 = sc1[j + 0], p11 = sc1[j + 1], p12 = sc1[j + 2], p13 = sc1[j + 3];
            o0a = fmaf(p00, v0a, fmaf(p01, v1a, fmaf(p02, v2a, fmaf(p03, v3a, o0a))));
            o1a = fmaf(p00, v0b, fmaf(p01, v1b, fmaf(p02, v2b, fmaf(p03, v3b, o1a))));
            o0b = fmaf(p10, v0a, fmaf(p11, v1a, fmaf(p12, v2a, fmaf(p13, v3a, o0b))));
            o1b = fmaf(p10, v0b, fmaf(p11, v1b, fmaf(p12, v2b, fmaf(p13, v3b, o1b))));
        }
        for (; j < nt; ++j) {
            const float va = bf16_to_f32(tile[j * d + tid]);
            const float vb = bf16_to_f32(tile[j * d + tid + 256]);
            o0a = fmaf(sc0[j], va, o0a); o1a = fmaf(sc0[j], vb, o1a);
            o0b = fmaf(sc1[j], va, o0b); o1b = fmaf(sc1[j], vb, o1b);
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / (den_s[0] + expf(sink[h0] - m_run_s[0]));
    const float inv1 = 1.0f / (den_s[1] + expf(sink[h1] - m_run_s[1]));
    float r0a = o0a * inv0, r1a = o1a * inv0;
    float r0b = o0b * inv1, r1b = o1b * inv1;
    if constexpr (kFin) {
        const long long v0 = static_cast<long long>(t) * heads + h0;
        const long long v1 = static_cast<long long>(t) * heads + h1;
        const int pos0 = fin.rd > 0 ? fin.pos + static_cast<int>(v0 / fin.vpp) * fin.pos_step : 0;
        const int pos1 = fin.rd > 0 ? fin.pos + static_cast<int>(v1 / fin.vpp) * fin.pos_step : 0;
        finish_in_reg_sm120a(r0a, r1a, fin, pos0);
        finish_in_reg_sm120a(r0b, r1b, fin, pos1);
    }
    float* ov0 = out + ((size_t) t * heads + h0) * d;
    float* ov1 = out + ((size_t) t * heads + h1) * d;
    ov0[tid] = r0a; ov0[tid + 256] = r1a;
    ov1[tid] = r0b; ov1[tid + 256] = r1b;
}

// Clean-room fused sm_120a 1-head sparse decode attention with optional Split-KV (S > 1 writes partials to part_buf).
template <bool kSplit, bool kFin>
__global__ void __launch_bounds__(kThreads, 2)
sparse_attn_fp4_1h_sm120a_kernel(const float* __restrict__ q, const uint16_t* __restrict__ win,
                                 const uint8_t* __restrict__ ckv, const int* __restrict__ sel, int sel_stride,
                                 AttnRows ar, const float* __restrict__ sink, int heads, int splits, float scale,
                                 float* __restrict__ out, float* __restrict__ part_buf, Finish fin) {
    pdl_wait();
    pdl_trigger();
    constexpr int d = 512;
    const int h = static_cast<int>(blockIdx.x);
    const int t = kSplit ? 0 : static_cast<int>(blockIdx.y);
    const int sp = kSplit ? static_cast<int>(blockIdx.y) : 0;

    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max(static_cast<long long>(ar.win) - ar.p0, ta + 1);
        w0 = static_cast<int>(first);
        n_win = static_cast<int>(ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? static_cast<int>(min(static_cast<long long>(ar.kcap), (pa + 1) / ar.R)) : 0;
    } else {
        n_win = ar.nwin[t];
        n_sel = ar.nsel[t];
        w0 = ar.win0[t];
    }
    const int total = n_win + n_sel;
    int lo = 0, hi = total;
    if constexpr (kSplit) {
        const int chunk = (((total + splits - 1) / splits) + kAttnStage - 1) & ~(kAttnStage - 1);
        lo = min(total, sp * chunk);
        hi = min(total, lo + chunk);
        if (lo >= hi) {
            float* dst = part_buf + ((size_t) h * splits + sp) * kSplitKStride;
            const int tid = static_cast<int>(threadIdx.x);
            dst[tid] = 0.0f;
            dst[tid + 256] = 0.0f;
            if (tid == 0) {
                dst[512] = -1e30f;
                dst[513] = 0.0f;
            }
            return;
        }
    }

    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);

    __shared__ __align__(16) uint16_t tile[kAttnStage * d];
    __shared__ float sc[kAttnStage];
    __shared__ float m_run_s, tile_scale_s, den_s;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, wp = tid >> 5;
    const int sr = tid >> 4, part = tid & 15;

    const float* qb = q + ((size_t) t * heads + h) * d;
    float qr[16];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float2 fv = __ldg(reinterpret_cast<const float2*>(qb + k * 64 + lane * 2));
        qr[k * 2 + 0] = fv.x;
        qr[k * 2 + 1] = fv.y;
    }
    if (tid == 0) {
        m_run_s = -1e30f;
        den_s = 0.0f;
    }
    __syncthreads();

    float o0 = 0.0f, o1 = 0.0f;
    for (int t0 = lo; t0 < hi; t0 += kAttnStage) {
        const int nt = min(kAttnStage, hi - t0);
        if (sr < nt) {
            const int j = t0 + sr;
            uint4* dst = reinterpret_cast<uint4*>(tile + sr * d + part * 32);
            if (j < n_win) {
                int widx = w0 + j;
                if (ar.tree && widx >= ar.win) widx = ar.win + (int) ar.anc[t][widx - ar.win];
                const uint16_t* src_p = win + (size_t) widx * d + part * 32;
                if (((uintptr_t) src_p & 31u) == 0u) {
                    ld256_nc_u32(src_p, dst[0], dst[1]);
                    ld256_nc_u32(src_p + 16, dst[2], dst[3]);
                } else {
                    const uint4* src = reinterpret_cast<const uint4*>(src_p);
                    dst[0] = __ldg(src + 0);
                    dst[1] = __ldg(src + 1);
                    dst[2] = __ldg(src + 2);
                    dst[3] = __ldg(src + 3);
                }
            } else {
                const int pos = __ldg(sl + (j - n_win));
                unpack32_fp4_sm120a(ckv + (size_t) pos * crow, part, dst);
            }
        }
        __syncthreads();

        for (int j = wp; j < nt; j += 8) {
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(tile + j * d);
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t pair = row_u32[k * 32 + lane];
                acc = fmaf(qr[k * 2 + 0], bf16_to_f32(static_cast<uint16_t>(pair & 0xffffu)), acc);
                acc = fmaf(qr[k * 2 + 1], bf16_to_f32(static_cast<uint16_t>(pair >> 16)), acc);
            }
            acc = warp_sum_sm120a(acc);
            if (lane == 0) sc[j] = acc * scale;
        }
        __syncthreads();

        if (wp == 0) {
            float m = (lane < nt) ? sc[lane] : -1e30f;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float m_old = m_run_s;
            const float m_new = fmaxf(m_old, m);
            float p = (lane < nt) ? expf(sc[lane] - m_new) : 0.0f;
            if (lane < nt) sc[lane] = p;
            float s = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) {
                const float cs = expf(m_old - m_new);
                tile_scale_s = cs;
                den_s = den_s * cs + s;
                m_run_s = m_new;
            }
        }
        __syncthreads();

        const float cs = tile_scale_s;
        o0 *= cs; o1 *= cs;
        int j = 0;
        for (; j + 4 <= nt; j += 4) {
            const float p0 = sc[j + 0], p1 = sc[j + 1], p2 = sc[j + 2], p3 = sc[j + 3];
            o0 = fmaf(p0, bf16_to_f32(tile[(j + 0) * d + tid]),
                 fmaf(p1, bf16_to_f32(tile[(j + 1) * d + tid]),
                 fmaf(p2, bf16_to_f32(tile[(j + 2) * d + tid]),
                 fmaf(p3, bf16_to_f32(tile[(j + 3) * d + tid]), o0))));
            o1 = fmaf(p0, bf16_to_f32(tile[(j + 0) * d + tid + 256]),
                 fmaf(p1, bf16_to_f32(tile[(j + 1) * d + tid + 256]),
                 fmaf(p2, bf16_to_f32(tile[(j + 2) * d + tid + 256]),
                 fmaf(p3, bf16_to_f32(tile[(j + 3) * d + tid + 256]), o1))));
        }
        for (; j < nt; ++j) {
            const float pj = sc[j];
            o0 = fmaf(pj, bf16_to_f32(tile[j * d + tid]), o0);
            o1 = fmaf(pj, bf16_to_f32(tile[j * d + tid + 256]), o1);
        }
        __syncthreads();
    }

    if constexpr (kSplit) {
        float* dst = part_buf + ((size_t) h * splits + sp) * kSplitKStride;
        dst[tid] = o0;
        dst[tid + 256] = o1;
        if (tid == 0) {
            dst[512] = m_run_s;
            dst[513] = den_s;
        }
    } else {
        const float inv = 1.0f / (den_s + expf(sink[h] - m_run_s));
        float r0 = o0 * inv, r1 = o1 * inv;
        if constexpr (kFin) {
            const long long v = static_cast<long long>(t) * heads + h;
            const int pos = fin.rd > 0 ? fin.pos + static_cast<int>(v / fin.vpp) * fin.pos_step : 0;
            finish_in_reg_sm120a(r0, r1, fin, pos);
        }
        float* ov = out + ((size_t) t * heads + h) * d;
        ov[tid] = r0;
        ov[tid + 256] = r1;
    }
}

template <bool kFin>
__global__ void __launch_bounds__(kThreads)
sparse_attn_splitk_combine_sm120a_kernel(const float* __restrict__ part_buf, const float* __restrict__ sink,
                                         int heads, int splits, float* __restrict__ out, Finish fin) {
    pdl_wait();
    pdl_trigger();
    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    float m_all = -1e30f;
    float ms[8], ds[8];
    for (int sp = 0; sp < splits; ++sp) {
        const float* p = part_buf + ((size_t) h * splits + sp) * kSplitKStride;
        ms[sp] = p[512];
        ds[sp] = p[513];
        if (ds[sp] > 0.0f) m_all = fmaxf(m_all, ms[sp]);
    }
    float den_all = expf(sink[h] - m_all);
    float o0 = 0.0f, o1 = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        if (ds[sp] <= 0.0f) continue;
        const float w = expf(ms[sp] - m_all);
        den_all += ds[sp] * w;
        const float* p = part_buf + ((size_t) h * splits + sp) * kSplitKStride;
        o0 = fmaf(p[tid], w, o0);
        o1 = fmaf(p[tid + 256], w, o1);
    }
    const float inv = 1.0f / den_all;
    float r0 = o0 * inv, r1 = o1 * inv;
    if constexpr (kFin) {
        const int pos = fin.rd > 0 ? fin.pos + (h / fin.vpp) * fin.pos_step : 0;
        finish_in_reg_sm120a(r0, r1, fin, pos);
    }
    float* ov = out + (size_t) h * 512;
    ov[tid] = r0;
    ov[tid + 256] = r1;
}

}  // namespace

namespace {
bool sm120a_hw_ready() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int8_t> cached[64];
    int8_t v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0, min = 0;
        bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                  cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                  maj == 12 && (min == 0 || min == 1);
        if (ok) {
            cudaFuncAttributes fa{};
            ok = cudaFuncGetAttributes(&fa, mxfp4_index_score_kernel<1>) == cudaSuccess &&
                 fa.binaryVersion == maj * 10 + min;
            if (!ok) (void) cudaGetLastError();
        }
        v = ok ? 1 : -1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0;
}
}  // namespace

bool device_ready() {
    static const bool env_on = [] {
        const char* e = std::getenv("DS4_INDEX_SM120A");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!env_on || !sm120a_hw_ready()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        static std::atomic<uint64_t> logged{0};
        if (!((logged.fetch_or(1ull << dev, std::memory_order_relaxed) >> dev) & 1u)) {
            int maj = 0, min = 0;
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
            std::fprintf(stderr, "ds4: CUDA%d indexer scores on native sm_%d%da MXFP4 m16n8k64 (DS4_INDEX_SM120A=1)\n",
                         dev, maj, min);
        }
    }
    return true;
}

bool index_score_mxfp4(const float* q, const float* w, const uint8_t* kp, int heads, int n, int T,
                       const int* cand, int cand_stride, int blk, const Rows& lim,
                       float* out, long long out_stride, cudaStream_t s) {
    if (heads <= 0 || heads > 32 || n <= 0 || T <= 0 || !device_ready()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> sms[64]{};
    int sm = sms[dev].load(std::memory_order_relaxed);
    if (sm <= 0) {
        int mps = 1;
        cudaDeviceGetAttribute(&mps, cudaDevAttrMultiProcessorCount, dev);
        sm = std::max(1, mps);
        sms[dev].store(sm, std::memory_order_relaxed);
    }
    // For tree speculative verify without candidates, score shared committed prefix [0..tree_g0) with full QT sharing;
    // caller launches tiny tail [tree_g0..n) separately.
    const int n_run = (lim.tree_on && cand == nullptr) ? std::min(n, lim.tree_g0) : n;
    if (n_run <= 0) return false;
    const int qt = (cand != nullptr) ? 1 : (T >= 8 ? 8 : (T <= 4 ? T : 4));
    const int qg = (T + qt - 1) / qt;
    const int ntiles = (n_run + kKeyTile - 1) / kKeyTile;
    const int gx = std::max(1, std::min(ntiles, (4 * sm + qg - 1) / qg));
    switch (qt) {
    case 1: launch_mxfp4_index<1>(gx, qg, s, q, w, kp, heads, n_run, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
    case 2: launch_mxfp4_index<2>(gx, qg, s, q, w, kp, heads, n_run, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
    case 3: launch_mxfp4_index<3>(gx, qg, s, q, w, kp, heads, n_run, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
    case 8: launch_mxfp4_index<8>(gx, qg, s, q, w, kp, heads, n_run, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
    default: launch_mxfp4_index<4>(gx, qg, s, q, w, kp, heads, n_run, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
    }
    return true;
}

bool unpack_sel_fp4(const uint8_t* ckv, const int* sel, int sel_stride, const AttnRows& ar,
                    int T, int cap, uint16_t* out, cudaStream_t s) {
    static const bool env_on = [] {
        const char* e = std::getenv("DS4_UNPACK_SM120A");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!env_on || T <= 0 || sel_stride <= 0 || !sm120a_hw_ready()) return false;
    const int gx = (sel_stride + 15) / 16;
    pdl_launch(unpack_sel_fp4_sm120a_kernel, dim3(gx, T), kThreads, 0, s, ckv, sel, sel_stride, ar, cap, out);
    return true;
}

bool sparse_attn_fp4(const float* q, const uint16_t* win, const uint8_t* ckv, const int* sel, int sel_stride,
                     const AttnRows& ar, const float* sink, int heads, int T, float scale, float* out,
                     const AttnScratch* scr, const Finish* fin, bool* fin_done, cudaStream_t s) {
    static const bool env_on = [] {
        const char* e = std::getenv("DS4_ATTN_SM120A");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!env_on || heads <= 0 || T <= 0 || (ar.gen != 0 && ar.lo != 0) || !sm120a_hw_ready()) return false;
    const bool can_fin = fin != nullptr && fin->w == nullptr && fin->dst == nullptr && fin->pdst == nullptr &&
                         fin->q8 == nullptr && (fin->quant == 0 || fin->quant == 1) && fin->rd >= 0 && fin->vpp >= 1;
    const Finish fval = can_fin ? *fin : Finish();

    if (T >= 2 && (heads & 1) == 0 && (heads / 2) * T >= 24) {
        int max_nsel = 0;
        if (ar.gen == 0) {
            for (int t = 0; t < T; ++t) max_nsel = std::max(max_nsel, ar.nsel[t]);
        } else if (ar.R > 0) {
            const long long pa = ar.p0 + ar.t0 + (T - 1);
            max_nsel = static_cast<int>(std::min(static_cast<long long>(ar.kcap), (pa + 1) / ar.R));
        }
        // For large n_sel (e.g. 2048 at 32K+ context), unpacking once per query via sm120a::unpack_sel_fp4
        // + 64-row sparse_attn_mh2 avoids decoding each FP4 row (heads/2) times per query.
        if (max_nsel > 128) return false;
        if (fin_done != nullptr) *fin_done = can_fin;
        if (can_fin) {
            pdl_launch(sparse_attn_fp4_mh2_sm120a_kernel<true>, dim3(heads / 2, T), kThreads, 0, s,
                       q, win, ckv, sel, sel_stride, ar, sink, heads, scale, out, fval);
        } else {
            pdl_launch(sparse_attn_fp4_mh2_sm120a_kernel<false>, dim3(heads / 2, T), kThreads, 0, s,
                       q, win, ckv, sel, sel_stride, ar, sink, heads, scale, out, fval);
        }
        return true;
    }

    if (T == 1 && scr != nullptr && scr->rows != nullptr) {
        int total_est = 0;
        if (ar.gen == 0) {
            total_est = ar.nwin[0] + ar.nsel[0];
        } else {
            const long long pa = ar.p0 + ar.t0;
            const long long first = std::max(static_cast<long long>(ar.win) - ar.p0, static_cast<long long>(ar.t0) + 1);
            const int nw = static_cast<int>(ar.win + ar.t0 - first + 1);
            const int ns = ar.R > 0 ? static_cast<int>(std::min(static_cast<long long>(ar.kcap), (pa + 1) / ar.R)) : 0;
            total_est = nw + ns;
        }
        const int splits = (total_est >= 256) ? 4 : 1;
        const size_t scr_bytes = (size_t) scr->max_t * (size_t) scr->cap * 512 * sizeof(uint16_t);
        const size_t need_bytes = (size_t) heads * (size_t) splits * kSplitKStride * sizeof(float);
        if (splits > 1 && need_bytes <= scr_bytes) {
            float* part_buf = reinterpret_cast<float*>(scr->rows);
            if (fin_done != nullptr) *fin_done = can_fin;
            pdl_launch(sparse_attn_fp4_1h_sm120a_kernel<true, false>, dim3(heads, splits), kThreads, 0, s,
                       q, win, ckv, sel, sel_stride, ar, sink, heads, splits, scale, out, part_buf, Finish());
            if (can_fin) {
                pdl_launch(sparse_attn_splitk_combine_sm120a_kernel<true>, dim3(heads), kThreads, 0, s,
                           part_buf, sink, heads, splits, out, fval);
            } else {
                pdl_launch(sparse_attn_splitk_combine_sm120a_kernel<false>, dim3(heads), kThreads, 0, s,
                           part_buf, sink, heads, splits, out, fval);
            }
            return true;
        }
    }

    if (fin_done != nullptr) *fin_done = can_fin;
    if (can_fin) {
        pdl_launch(sparse_attn_fp4_1h_sm120a_kernel<false, true>, dim3(heads, T), kThreads, 0, s,
                   q, win, ckv, sel, sel_stride, ar, sink, heads, 1, scale, out, nullptr, fval);
    } else {
        pdl_launch(sparse_attn_fp4_1h_sm120a_kernel<false, false>, dim3(heads, T), kThreads, 0, s,
                   q, win, ckv, sel, sel_stride, ar, sink, heads, 1, scale, out, nullptr, fval);
    }
    return true;
}

}  // namespace maya::ds4::sm120a
