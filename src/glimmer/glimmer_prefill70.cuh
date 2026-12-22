#pragma once
// src/glimmer/glimmer_prefill70.cuh - prompt attention on Volta's fp16 tensor cores (sm_70..sm_7x), 16 query heads to a K/V
// head, dim 128. A block takes 8 tokens of one K/V head, a warp one token's 16 heads.
//   - The K/V tile after the current one is read from memory before the current one is computed on, and goes into the other
//     of two shared-memory buffers afterwards, so that the reads' latency is hidden and a tile needs one barrier.
//   - The softmax works on the accumulator fragments. On Volta a lane holds 8 of a fragment's 16 x 16 values: columns
//     c, c + 1, c + 4, c + 5 of rows r (x[0, 1, 4, 5]) and r + 2 (x[2, 3, 6, 7]). The four lanes that share these rows differ
//     in bits 1 and 3. The output fragments have the same layout, so their rows are rescaled in registers as well.
#include "glimmer_kv_rows.hpp"

#include <cuda_fp16.h>
#include <mma.h>

namespace strata::glimmer::kernels {

namespace prefill70 {
constexpr int kWarps = 8, kKeys = 64, kLd = 136, kLdP = kKeys + 8;
constexpr int kTileBytes = 2 * kKeys * kLd * 2;                              // K and V of 64 keys
constexpr int kSmemBytes = 2 * kTileBytes + kWarps * 16 * kLdP * 2;          // 88064 (opt-in above 48 KB)
}  // namespace prefill70

template <bool kQ8>
__global__ void __launch_bounds__(prefill70::kWarps * 32, 1) k_prefill_attention70(
    const float* __restrict__ q, const void* __restrict__ cache_k, const void* __restrict__ cache_v, float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int sw_win, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && (__CUDA_ARCH__ < 800)
    using namespace nvcuda;
    using namespace prefill70;
    constexpr int kDim = 128, kSteps = kKeys * (kDim / 8) / (kWarps * 32);   // of 8 values, a thread and tile
    extern __shared__ __align__(128) unsigned char smem[];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    auto tile_k = [&](int b) { return reinterpret_cast<__half*>(smem + b * kTileBytes); };
    auto tile_v = [&](int b) { return reinterpret_cast<__half*>(smem + b * kTileBytes) + kKeys * kLd; };
    __half* s_p = reinterpret_cast<__half*>(smem + 2 * kTileBytes) + warp * 16 * kLdP;

    const int pos0 = *d_pos, row_base = static_cast<int>(blockIdx.x) * kWarps, row = row_base + warp;
    const int kv_h = static_cast<int>(blockIdx.y), h_base = kv_h * 16, nv = n_kv * kDim;
    const bool row_ok = row < T;
    // The keys of this token, and of the block's tokens together.
    const int k_end = pos0 + row + 1, k_beg = (sw_win > 0 && k_end > sw_win) ? k_end - sw_win : 0;
    const int blk_end = pos0 + min(T, row_base + kWarps);
    const int blk_beg = (sw_win > 0 && pos0 + row_base + 1 > sw_win) ? pos0 + row_base + 1 - sw_win : 0;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[8];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) wmma::fill_fragment(o[dt], 0.0f);
    if (row_ok) {                                            // staged where the first K/V tile goes afterwards
        __half* s_q = reinterpret_cast<__half*>(smem) + warp * 16 * kLd;
        const float* qp = q + (static_cast<size_t>(row) * n_head + h_base) * kDim;
        for (int i = lane; i < 16 * 32; i += 32) {
            const int r = i >> 5, c = (i & 31) * 4;
            const float4 v = *reinterpret_cast<const float4*>(qp + r * kDim + c);
            __half2* dst = reinterpret_cast<__half2*>(s_q + r * kLd + c);
            dst[0] = __floats2half2_rn(v.x, v.y);
            dst[1] = __floats2half2_rn(v.z, v.w);
        }
        __syncwarp();
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) wmma::load_matrix_sync(qa[kc], s_q + kc * 16, kLd);
    }
    __syncthreads();

    // A tile on its way from the cache to shared memory: 8 values of K and of V a step (q8: bytes and their scale).
    struct Moving { int4 k, v; };
    Moving mv[kSteps];
    const int stride = kQ8 ? kv8_stride(n_kv, kDim) : nv * 2;
    auto fetch = [&](int kt0) {
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int idx = tid + s * kWarps * 32, t = kt0 + (idx >> 4), e = kv_h * kDim + (idx & 15) * 8;
            mv[s].k = mv[s].v = make_int4(0, 0, 0, 0);       // past the end: zeros, which add nothing to S or P V
            if (t >= blk_end) continue;
            const size_t at = static_cast<size_t>(swa_slot(t, sw_win)) * stride;
            const int8_t* kc = static_cast<const int8_t*>(cache_k) + at;
            const int8_t* vc = static_cast<const int8_t*>(cache_v) + at;
            if constexpr (kQ8) {
                const int2 kb = *reinterpret_cast<const int2*>(kc + e), vb = *reinterpret_cast<const int2*>(vc + e);
                mv[s].k = make_int4(kb.x, kb.y, *reinterpret_cast<const unsigned short*>(kc + nv + (e >> 5) * 2), 0);
                mv[s].v = make_int4(vb.x, vb.y, *reinterpret_cast<const unsigned short*>(vc + nv + (e >> 5) * 2), 0);
            } else {
                mv[s].k = *reinterpret_cast<const int4*>(kc + e * 2);
                mv[s].v = *reinterpret_cast<const int4*>(vc + e * 2);
            }
        }
    };
    auto widen = [](const int4& b) {
        if constexpr (!kQ8) return b;
        const unsigned short bits = static_cast<unsigned short>(b.z);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&bits));
        half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int w = (j < 2 ? b.x : b.y) >> (16 * (j & 1));
            h[j] = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(w)) * sc, static_cast<float>(static_cast<int8_t>(w >> 8)) * sc);
        }
        return *reinterpret_cast<int4*>(h);
    };
    auto land = [&](int b) {
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int idx = tid + s * kWarps * 32, at = (idx >> 4) * kLd + (idx & 15) * 8;
            *reinterpret_cast<int4*>(tile_k(b) + at) = widen(mv[s].k);
            *reinterpret_cast<int4*>(tile_v(b) + at) = widen(mv[s].v);
        }
    };

    // The rows (r, r + 2) and first column of this lane's accumulator values.
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4 + ((lane >> 2) & 1) * 8;
    const int c0 = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8;
    const float lscale = scale * 1.4426950408889634f;        // the softmax in powers of 2
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};

    fetch(blk_beg);
    land(0);
    __syncthreads();
    int b = 0;
    for (int kt0 = blk_beg; kt0 < blk_end; kt0 += kKeys, b ^= 1) {
        const bool more = kt0 + kKeys < blk_end;
        if (more) fetch(kt0 + kKeys);
        if (row_ok && kt0 < k_end && kt0 + kKeys > k_beg) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf[kKeys / 16];
#pragma unroll
            for (int nt = 0; nt < kKeys / 16; ++nt) wmma::fill_fragment(sf[nt], 0.0f);
#pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
#pragma unroll
                for (int nt = 0; nt < kKeys / 16; ++nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                    wmma::load_matrix_sync(kb, tile_k(b) + nt * 16 * kLd + kc * 16, kLd);
                    wmma::mma_sync(sf[nt], qa[kc], kb, sf[nt]);
                }
            }
            const bool whole = kt0 >= k_beg && kt0 + kKeys <= k_end;
            float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < kKeys / 16; ++nt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float x = sf[nt].x[e] * lscale;
                    if (!whole) {
                        const int t = kt0 + nt * 16 + c0 + (e & 1) + (e & 4);
                        if (t < k_beg || t >= k_end) x = -INFINITY;
                    }
                    sf[nt].x[e] = x;
                    mx[(e >> 1) & 1] = fmaxf(mx[(e >> 1) & 1], x);
                }
            }
            float al[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 8));
                const float n = fmaxf(m[i], mx[i]);
                al[i] = exp2f(m[i] - n);
                m[i] = n;
                l[i] *= al[i];
            }
#pragma unroll
            for (int nt = 0; nt < kKeys / 16; ++nt) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {                // (r, c), (r + 2, c), (r, c + 4), (r + 2, c + 4)
                    const int i = g & 1;
                    const float p0 = exp2f(sf[nt].x[2 * g] - m[i]), p1 = exp2f(sf[nt].x[2 * g + 1] - m[i]);
                    l[i] += p0 + p1;
                    *reinterpret_cast<half2*>(s_p + (r0 + 2 * i) * kLdP + nt * 16 + c0 + (g >> 1) * 4) = __floats2half2_rn(p0, p1);
                }
            }
            __syncwarp();
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) o[dt].x[e] *= al[(e >> 1) & 1];
            }
#pragma unroll
            for (int kk = 0; kk < kKeys / 16; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                wmma::load_matrix_sync(pa, s_p + kk * 16, kLdP);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                    wmma::load_matrix_sync(vb, tile_v(b) + kk * 16 * kLd + dt * 16, kLd);
                    wmma::mma_sync(o[dt], pa, vb, o[dt]);
                }
            }
            __syncwarp();
        }
        if (more) land(b ^ 1);                               // the tile before this one is no longer read
        __syncthreads();
    }
    if (!row_ok) return;
    float inv[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 8);
        inv[i] = 1.0f / l[i];
    }
    float* op = out + (static_cast<size_t>(row) * n_head + h_base) * kDim;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) o[dt].x[e] *= inv[(e >> 1) & 1];
        wmma::store_matrix_sync(op + dt * 16, o[dt], kDim, wmma::mem_row_major);
    }
#endif
}

}  // namespace strata::glimmer::kernels
