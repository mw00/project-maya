// src/prefill/moe_rdna_f16.cu - HIP-only RDNA3/4 FP16 WMMA grouped IQ prefill for GLM
// Covers IQ2_XXS, IQ2_S, IQ3_XXS (100% of GLM-5.3-Flash routed experts) with pre-converted half2
// codebooks, LDS sign XOR tables, swizzled LDS, double-buffered loads, and adaptive 64/16-row tiles.
#if defined(__HIPCC__)
#if !defined(MAYA_USE_HIP)
#define MAYA_USE_HIP 1
#endif

#include "maya/prefill/moe_rdna_f16.hpp"
#include "common.cuh"
#include "maya/kernels/rdna_wmma.hpp"

#include "ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace maya::prefill::rdna_f16 {
namespace {

constexpr int T_IQ2_XXS = GGML_TYPE_IQ2_XXS;
constexpr int T_IQ2_S   = GGML_TYPE_IQ2_S;
constexpr int T_IQ3_XXS = GGML_TYPE_IQ3_XXS;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill rdna_f16: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ uint32_t ld2u(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8);
}
__device__ __forceinline__ uint32_t byte_at(const uint32_t* bw, int off) {
    return (bw[off >> 2] >> (8 * (off & 3))) & 0xFFu;
}
__device__ __forceinline__ uint32_t h2_to_u32(__half2 v) {
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    return u;
}
__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    __half2 v;
    __builtin_memcpy(&v, &u, 4);
    return v;
}
__device__ __forceinline__ uint4 sign_mask_f16(uint32_t s8) {
    return make_uint4(
        ((s8 & 1u) << 15) | (((s8 >> 1) & 1u) << 31),
        (((s8 >> 2) & 1u) << 15) | (((s8 >> 3) & 1u) << 31),
        (((s8 >> 4) & 1u) << 15) | (((s8 >> 5) & 1u) << 31),
        (((s8 >> 6) & 1u) << 15) | (((s8 >> 7) & 1u) << 31));
}

// Build per-device half2 LUTs directly from ggml-common.h's __constant__ grids.
__global__ void init_h2_luts_kernel(uint4* iq2xxs_h2, uint4* iq2s_h2, uint2* iq3xxs_h2) {
    const int tid = threadIdx.x;
    if (tid < 256) {
        const uint64_t g = iq2xxs_grid[tid];
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = (float) (uint8_t) (g >> (8 * j)) * 0.25f;
        iq2xxs_h2[tid] = make_uint4(
            h2_to_u32(__floats2half2_rn(v[0], v[1])), h2_to_u32(__floats2half2_rn(v[2], v[3])),
            h2_to_u32(__floats2half2_rn(v[4], v[5])), h2_to_u32(__floats2half2_rn(v[6], v[7])));

        const uint32_t g3 = iq3xxs_grid[tid];
        float v3[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v3[j] = (float) (uint8_t) (g3 >> (8 * j)) * 0.25f;
        iq3xxs_h2[tid] = make_uint2(
            h2_to_u32(__floats2half2_rn(v3[0], v3[1])), h2_to_u32(__floats2half2_rn(v3[2], v3[3])));
    }
    for (int i = tid; i < 1024; i += blockDim.x) {
        const uint64_t g = iq2s_grid[i];
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = (float) (uint8_t) (g >> (8 * j)) * 0.125f;
        iq2s_h2[i] = make_uint4(
            h2_to_u32(__floats2half2_rn(v[0], v[1])), h2_to_u32(__floats2half2_rn(v[2], v[3])),
            h2_to_u32(__floats2half2_rn(v[4], v[5])), h2_to_u32(__floats2half2_rn(v[6], v[7])));
    }
}

// Enumerate populated tiles as int4(expert_idx, row0, nrows, 0).
// When use_128 is true, experts with > 64 rows emit BM=128 tiles into tiles[0..nt128-1]
// and any remaining 1..64 tail rows emit BM=64 tiles into tiles[nt128..nt128+nt64-1].
__global__ void make_tiles_f16_kernel(const int* __restrict__ bounds, int ne, int4* __restrict__ tiles,
                                      int nt128_total, int use_128) {
    __shared__ int s128[513], s64[513];
    if (threadIdx.x == 0) {
        s128[0] = 0;
        s64[0] = 0;
        for (int e = 0; e < ne; ++e) {
            const int cnt = bounds[e + 1] - bounds[e];
            int n128 = 0, n64 = 0;
            if (use_128) {
                const int rem = cnt & 127;
                n128 = (cnt >> 7) + (rem > 64 ? 1 : 0);
                n64 = (rem > 0 && rem <= 64) ? 1 : 0;
            } else {
                n64 = (cnt + 63) / 64;
            }
            s128[e + 1] = s128[e] + n128;
            s64[e + 1] = s64[e] + n64;
        }
    }
    __syncthreads();
    const int b0 = bounds[0];
    for (int e = threadIdx.x; e < ne; e += blockDim.x) {
        const int r0 = bounds[e] - b0;
        const int cnt = bounds[e + 1] - bounds[e];
        const int n128 = s128[e + 1] - s128[e];
        const int n64 = s64[e + 1] - s64[e];
        for (int k = 0; k < n128; ++k) {
            const int off = 128 * k;
            tiles[s128[e] + k] = make_int4(e, r0 + off, min(128, cnt - off), 0);
        }
        const int off64 = 128 * n128;
        for (int k = 0; k < n64; ++k) {
            const int off = off64 + 64 * k;
            tiles[nt128_total + s64[e] + k] = make_int4(e, r0 + off, min(64, cnt - off), 0);
        }
    }
}

template <int TY> constexpr int blk_bytes() {
    return TY == T_IQ2_XXS ? 66 : TY == T_IQ2_S ? 82 : 98;
}
template <int TY> constexpr int blk_words() {
    return TY == T_IQ2_XXS ? 17 : TY == T_IQ2_S ? 21 : 25;
}
template <int TY> constexpr int sm_entries() {
    return TY == T_IQ2_S ? 256 : 128;
}
template <int TY> constexpr int g3_entries() {
    return TY == T_IQ3_XXS ? 256 : 1;
}

template <int TY, int NW>
__device__ __forceinline__ void load_superblock(const uint8_t* row, int kb, uint32_t (&bw)[NW]) {
    constexpr int nv = (NW - 1) / 4;
    const uint8_t* b = row + (size_t) kb * blk_bytes<TY>();
#pragma unroll
    for (int i = 0; i < nv; ++i) {
        uint4 v;
        __builtin_memcpy(&v, b + 16 * i, 16);
        bw[4 * i] = v.x;
        bw[4 * i + 1] = v.y;
        bw[4 * i + 2] = v.z;
        bw[4 * i + 3] = v.w;
    }
    bw[4 * nv] = ld2u(b + 16 * nv);
}

#if defined(MAYA_RDNA_WMMA)
__device__ __forceinline__ maya::kernels::wmma_h16 frag_swiz(const uint4* row4, int r, int kk) {
    maya::kernels::wmma_h16 v;
    const int s = r & 7;
    const uint4 a = row4[(2 * kk) ^ s];
    const uint4 b = row4[(2 * kk + 1) ^ s];
    __builtin_memcpy(&v, &a, 16);
    __builtin_memcpy(((char*) &v) + 16, &b, 16);
    return v;
}
#endif

// 4-wave (128-thread) RDNA3/4 FP16 WMMA grouped IQ MoE kernel.
// BM = 64 rows, BN = 128 weight rows (GU: 64 gate + 64 up; DN: 128 down), BK = 64.
// Handles sm16 (nrows <= 16) and mid3 (33..48) without idle waves.
template <int TY, bool GU>
__global__ void __launch_bounds__(128)
experts_rdna_f16_kernel(const uint8_t* __restrict__ wbase, size_t stride,
                        const maya::prefill::rdna4::Geometry geo,
                        const int4* __restrict__ tiles,
                        const uint16_t* __restrict__ x16, const int* __restrict__ src,
                        int K, int F, int E,
                        uint16_t* __restrict__ h16, float* __restrict__ out,
                        const uint4* __restrict__ lut4, const uint2* __restrict__ lut2) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 64, BK = 64;
    __shared__ __align__(16) uint4 Xs[BM * 8];
    __shared__ __align__(16) uint4 Ws[128 * 8];
    __shared__ __align__(16) uint4 Sm[sm_entries<TY>()];
    __shared__ __align__(16) uint2 G3[g3_entries<TY>()];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int mh = warp & 1, nh = warp >> 1;

    // Populate LDS sign-flip table (and IQ3_XXS half2 grid in LDS)
    if constexpr (TY == T_IQ2_S) {
        Sm[tid] = sign_mask_f16((uint32_t) tid);
        Sm[tid + 128] = sign_mask_f16((uint32_t) (tid + 128));
    } else {
        const uint32_t p = (uint32_t) (__popc(tid) & 1);
        Sm[tid] = sign_mask_f16((uint32_t) tid | (p << 7));
        if constexpr (TY == T_IQ3_XXS) {
            G3[tid] = __ldg(lut2 + tid);
            G3[tid + 128] = __ldg(lut2 + tid + 128);
        }
    }

    const int4 tl = tiles[blockIdx.y];   // (expert, row0, nrows, 0)
    const int ex = tl.x, row0 = tl.y, nrows = tl.z;
    const uint8_t* blob = geo.offs ? (wbase + geo.offs[ex]) : (wbase + (size_t) ex * stride);
    const uint8_t* wrow;
    if constexpr (GU) {
        const int r0 = blockIdx.x * 64;
        wrow = blob + (tid < 64 ? geo.gate_off : geo.up_off) + (size_t) (r0 + (tid & 63)) * geo.gu_row;
    } else {
        wrow = blob + geo.down_off + (size_t) (blockIdx.x * 128 + tid) * geo.d_row;
    }

    // X load mapping: 2 threads per row, 4 uint4s (= 32 FP16) per thread
    const int xr = tid >> 1, xc4 = (tid & 1) * 4;
    const bool xok = xr < nrows;
    const int xrow_idx = xok ? (src ? src[row0 + xr] : (row0 + xr)) : 0;
    const uint4* xsrc = (const uint4*) (x16 + (size_t) xrow_idx * (size_t) K) + xc4;
    const int nk = K / BK;

    const bool sm = nrows <= 16;
    const bool mid3 = nrows > 32 && nrows <= 48;
    const int m0 = sm ? 0 : 16 * mh;
    const int m1 = mid3 ? 32 : (32 + 16 * mh);
    const int ng = sm ? 1 : ((mid3 || nrows > m1) ? 2 : (nrows > m0 ? 1 : 0));
    auto mine_sm = [&](int j) __attribute__((always_inline)) { return GU ? (j & 1) == mh : (j >> 1) == mh; };
    auto mine0 = [&](int j) __attribute__((always_inline)) { return !sm || mine_sm(j); };
    auto mine1 = [&](int j) __attribute__((always_inline)) { return !mid3 || mine_sm(j); };

    uint4 xv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) xv[i] = xok ? xsrc[i] : make_uint4(0u, 0u, 0u, 0u);

    wmma_f8 acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = wmma_f8{};

    uint32_t bw[blk_words<TY>()];
    load_superblock<TY>(wrow, 0, bw);
    const int wr_s = tid & 7, xr_s = xr & 7;

    for (int kb = 0; kb < nk / 4; ++kb) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ks = 4 * kb + s;
            lds_sync();
#pragma unroll
            for (int i = 0; i < 4; ++i) Xs[xr * 8 + ((xc4 + i) ^ xr_s)] = xv[i];

            const float d = __half2float(__ushort_as_half((uint16_t) bw[0]));
            uint4* d4 = Ws + tid * 8;

            if constexpr (TY == T_IQ2_XXS) {
#pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    const int i = 4 * s + 2 * sb;
                    const uint32_t qw = (bw[i] >> 16) | (bw[i + 1] << 16);
                    const uint32_t aux = (bw[i + 1] >> 16) | (bw[i + 2] << 16);
                    const __half2 hdb = __half2half2(__float2half(d * (0.5f + (float) (aux >> 28))));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint4 g = __ldg(lut4 + ((qw >> (8 * l)) & 0xFFu));
                        const uint4 sg = Sm[(aux >> (7 * l)) & 127u];
                        d4[(4 * sb + l) ^ wr_s] = make_uint4(
                            h2_to_u32(__hmul2(u32_to_h2(g.x ^ sg.x), hdb)),
                            h2_to_u32(__hmul2(u32_to_h2(g.y ^ sg.y), hdb)),
                            h2_to_u32(__hmul2(u32_to_h2(g.z ^ sg.z), hdb)),
                            h2_to_u32(__hmul2(u32_to_h2(g.w ^ sg.w), hdb)));
                    }
                }
            } else if constexpr (TY == T_IQ2_S) {
#pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    const int ib = 2 * s + sb;
                    const uint32_t qs = (bw[ib] >> 16) | (bw[ib + 1] << 16);
                    const uint32_t signs = (bw[8 + ib] >> 16) | (bw[9 + ib] << 16);
                    const uint32_t qh = byte_at(bw, 66 + ib);
                    const uint32_t sc = byte_at(bw, 74 + ib);
                    const __half2 hdb0 = __half2half2(__float2half(d * (float) (2 * (sc & 15u) + 1)));
                    const __half2 hdb1 = __half2half2(__float2half(d * (float) (2 * ((sc >> 4) & 15u) + 1)));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = ((qs >> (8 * l)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u);
                        const uint4 g = __ldg(lut4 + idx);
                        const uint4 sg = Sm[(signs >> (8 * l)) & 255u];
                        const __half2 hdb = l < 2 ? hdb0 : hdb1;
                        d4[(4 * sb + l) ^ wr_s] = make_uint4(
                            h2_to_u32(__hmul2(u32_to_h2(g.x ^ sg.x), hdb)),
                            h2_to_u32(__hmul2(u32_to_h2(g.y ^ sg.y), hdb)),
                            h2_to_u32(__hmul2(u32_to_h2(g.z ^ sg.z), hdb)),
                            h2_to_u32(__hmul2(u32_to_h2(g.w ^ sg.w), hdb)));
                    }
                }
            } else {  // T_IQ3_XXS
#pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    const int ib = 2 * s + sb;
                    const int i = 2 * ib;
                    const uint32_t q0 = (bw[i] >> 16) | (bw[i + 1] << 16);
                    const uint32_t q1 = (bw[i + 1] >> 16) | (bw[i + 2] << 16);
                    const uint32_t aux = (bw[16 + ib] >> 16) | (bw[17 + ib] << 16);
                    const __half2 hdb = __half2half2(__float2half(d * (float) (2 * (aux >> 28) + 1)));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t qw = l < 2 ? q0 : q1;
                        const int sh = 16 * (l & 1);
                        const uint2 g0 = G3[(qw >> sh) & 255u];
                        const uint2 g1 = G3[(qw >> (sh + 8)) & 255u];
                        const uint4 sg = Sm[(aux >> (7 * l)) & 127u];
                        d4[(4 * sb + l) ^ wr_s] = make_uint4(
                            h2_to_u32(__hmul2(u32_to_h2(g0.x ^ sg.x), hdb)),
                            h2_to_u32(__hmul2(u32_to_h2(g0.y ^ sg.y), hdb)),
                            h2_to_u32(__hmul2(u32_to_h2(g1.x ^ sg.z), hdb)),
                            h2_to_u32(__hmul2(u32_to_h2(g1.y ^ sg.w), hdb)));
                    }
                }
            }

            lds_sync();
            if (ks + 1 < nk) {
                if (s == 3) load_superblock<TY>(wrow, kb + 1, bw);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    xv[i] = xok ? xsrc[(ks + 1) * 8 + i] : make_uint4(0u, 0u, 0u, 0u);
            }

            if (ng == 2) {
                const int rA = m0 + (lane & 15), rB = m1 + (lane & 15);
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const wmma_h16 a0 = frag_swiz(Xs + rA * 8, rA, kk);
                    const wmma_h16 a1 = frag_swiz(Xs + rB * 8, rB, kk);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int wr = (GU ? (j < 2 ? 32 * nh + 16 * j : 64 + 32 * nh + 16 * (j - 2))
                                           : 64 * nh + 16 * j) + (lane & 15);
                        const wmma_h16 b = frag_swiz(Ws + wr * 8, wr, kk);
                        acc[j] = wmma_f16(a0, b, acc[j]);
                        if (mine1(j)) acc[4 + j] = wmma_f16(a1, b, acc[4 + j]);
                    }
                }
            } else if (ng == 1) {
                const int rA = m0 + (lane & 15);
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const wmma_h16 a0 = frag_swiz(Xs + rA * 8, rA, kk);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (!mine0(j)) continue;
                        const int wr = (GU ? (j < 2 ? 32 * nh + 16 * j : 64 + 32 * nh + 16 * (j - 2))
                                           : 64 * nh + 16 * j) + (lane & 15);
                        acc[j] = wmma_f16(a0, frag_swiz(Ws + wr * 8, wr, kk), acc[j]);
                    }
                }
            }
        }
    }

    const int hi = lane >> 4;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        if (g >= ng) continue;
        const int mg = (g == 0) ? m0 : m1;
        if constexpr (GU) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (!(g == 0 ? mine0(j) : mine1(j))) continue;
                const int col = blockIdx.x * 64 + 32 * nh + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi);
                    if (m >= nrows) continue;
                    const float gt = fminf(acc[4 * g + j][i], geo.limit);
                    const float up = fminf(fmaxf(acc[4 * g + j + 2][i], -geo.limit), geo.limit);
                    h16[(size_t) (row0 + m) * (size_t) F + col] =
                        __half_as_ushort(__float2half(gt / (1.0f + __expf(-gt)) * up));
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!(g == 0 ? mine0(j) : mine1(j))) continue;
                const int col = blockIdx.x * 128 + 64 * nh + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi);
                    if (m < nrows)
                        out[(size_t) (row0 + m) * (size_t) E + col] = acc[4 * g + j][i];
                }
            }
        }
    }
#else
    (void) wbase; (void) stride; (void) geo; (void) tiles; (void) x16; (void) src;
    (void) K; (void) F; (void) E; (void) h16; (void) out; (void) lut4; (void) lut2;
    __trap();
#endif
}

// 8-wave (256-thread) RDNA3/4 FP16 WMMA grouped IQ MoE kernel for populated experts (nrows in 65..128).
// BM = 128 rows, BN = 128 weight rows, BK = 64 -> halves weight reads & IQ dequants vs BM=64 (0-ULP identical).
template <int TY, bool GU>
__global__ void __launch_bounds__(256)
experts_rdna_f16_128_kernel(const uint8_t* __restrict__ wbase, size_t stride,
                            const maya::prefill::rdna4::Geometry geo,
                            const int4* __restrict__ tiles,
                            const uint16_t* __restrict__ x16, const int* __restrict__ src,
                            int K, int F, int E,
                            uint16_t* __restrict__ h16, float* __restrict__ out,
                            const uint4* __restrict__ lut4, const uint2* __restrict__ lut2) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 128, BK = 64;
    __shared__ __align__(16) uint4 Xs[BM * 8];
    __shared__ __align__(16) uint4 Ws[128 * 8];
    __shared__ __align__(16) uint4 Sm[sm_entries<TY>()];
    __shared__ __align__(16) uint2 G3[g3_entries<TY>()];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int mh = warp & 3, nh = warp >> 2;

    if constexpr (TY == T_IQ2_S) {
        Sm[tid] = sign_mask_f16((uint32_t) tid);
    } else {
        if (tid < 128) {
            const uint32_t p = (uint32_t) (__popc(tid) & 1);
            Sm[tid] = sign_mask_f16((uint32_t) tid | (p << 7));
        }
        if constexpr (TY == T_IQ3_XXS) G3[tid] = __ldg(lut2 + tid);
    }

    const int4 tl = tiles[blockIdx.y];
    const int ex = tl.x, row0 = tl.y, nrows = tl.z;
    const uint8_t* blob = geo.offs ? (wbase + geo.offs[ex]) : (wbase + (size_t) ex * stride);
    const uint8_t* wrow = nullptr;
    if (tid < 128) {
        if constexpr (GU) {
            const int r0 = blockIdx.x * 64;
            wrow = blob + (tid < 64 ? geo.gate_off : geo.up_off) + (size_t) (r0 + (tid & 63)) * geo.gu_row;
        } else {
            wrow = blob + geo.down_off + (size_t) (blockIdx.x * 128 + tid) * geo.d_row;
        }
    }

    // X load mapping: 2 threads per row x 128 rows = 256 threads, 4 uint4s (= 32 FP16) per thread
    const int xr = tid >> 1, xc4 = (tid & 1) * 4;
    const bool xok = xr < nrows;
    const int xrow_idx = xok ? (src ? src[row0 + xr] : (row0 + xr)) : 0;
    const uint4* xsrc = (const uint4*) (x16 + (size_t) xrow_idx * (size_t) K) + xc4;
    const int nk = K / BK;

    const int m0 = 16 * mh;       // 0, 16, 32, 48 (always < nrows since nrows >= 65)
    const int m1 = 64 + 16 * mh;  // 64, 80, 96, 112
    const bool do_m1 = nrows > m1;

    uint4 xv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) xv[i] = xok ? xsrc[i] : make_uint4(0u, 0u, 0u, 0u);

    wmma_f8 acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = wmma_f8{};

    uint32_t bw[blk_words<TY>()];
    if (tid < 128) load_superblock<TY>(wrow, 0, bw);
    const int wr_s = tid & 7, xr_s = xr & 7;

    for (int kb = 0; kb < nk / 4; ++kb) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ks = 4 * kb + s;
            lds_sync();
#pragma unroll
            for (int i = 0; i < 4; ++i) Xs[xr * 8 + ((xc4 + i) ^ xr_s)] = xv[i];

            if (tid < 128) {
                const float d = __half2float(__ushort_as_half((uint16_t) bw[0]));
                uint4* d4 = Ws + tid * 8;
                if constexpr (TY == T_IQ2_XXS) {
#pragma unroll
                    for (int sb = 0; sb < 2; ++sb) {
                        const int i = 4 * s + 2 * sb;
                        const uint32_t qw = (bw[i] >> 16) | (bw[i + 1] << 16);
                        const uint32_t aux = (bw[i + 1] >> 16) | (bw[i + 2] << 16);
                        const __half2 hdb = __half2half2(__float2half(d * (0.5f + (float) (aux >> 28))));
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint4 g = __ldg(lut4 + ((qw >> (8 * l)) & 0xFFu));
                            const uint4 sg = Sm[(aux >> (7 * l)) & 127u];
                            d4[(4 * sb + l) ^ wr_s] = make_uint4(
                                h2_to_u32(__hmul2(u32_to_h2(g.x ^ sg.x), hdb)),
                                h2_to_u32(__hmul2(u32_to_h2(g.y ^ sg.y), hdb)),
                                h2_to_u32(__hmul2(u32_to_h2(g.z ^ sg.z), hdb)),
                                h2_to_u32(__hmul2(u32_to_h2(g.w ^ sg.w), hdb)));
                        }
                    }
                } else if constexpr (TY == T_IQ2_S) {
#pragma unroll
                    for (int sb = 0; sb < 2; ++sb) {
                        const int ib = 2 * s + sb;
                        const uint32_t qs = (bw[ib] >> 16) | (bw[ib + 1] << 16);
                        const uint32_t signs = (bw[8 + ib] >> 16) | (bw[9 + ib] << 16);
                        const uint32_t qh = byte_at(bw, 66 + ib);
                        const uint32_t sc = byte_at(bw, 74 + ib);
                        const __half2 hdb0 = __half2half2(__float2half(d * (float) (2 * (sc & 15u) + 1)));
                        const __half2 hdb1 = __half2half2(__float2half(d * (float) (2 * ((sc >> 4) & 15u) + 1)));
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t idx = ((qs >> (8 * l)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u);
                            const uint4 g = __ldg(lut4 + idx);
                            const uint4 sg = Sm[(signs >> (8 * l)) & 255u];
                            const __half2 hdb = l < 2 ? hdb0 : hdb1;
                            d4[(4 * sb + l) ^ wr_s] = make_uint4(
                                h2_to_u32(__hmul2(u32_to_h2(g.x ^ sg.x), hdb)),
                                h2_to_u32(__hmul2(u32_to_h2(g.y ^ sg.y), hdb)),
                                h2_to_u32(__hmul2(u32_to_h2(g.z ^ sg.z), hdb)),
                                h2_to_u32(__hmul2(u32_to_h2(g.w ^ sg.w), hdb)));
                        }
                    }
                } else {  // T_IQ3_XXS
#pragma unroll
                    for (int sb = 0; sb < 2; ++sb) {
                        const int ib = 2 * s + sb;
                        const int i = 2 * ib;
                        const uint32_t q0 = (bw[i] >> 16) | (bw[i + 1] << 16);
                        const uint32_t q1 = (bw[i + 1] >> 16) | (bw[i + 2] << 16);
                        const uint32_t aux = (bw[16 + ib] >> 16) | (bw[17 + ib] << 16);
                        const __half2 hdb = __half2half2(__float2half(d * (float) (2 * (aux >> 28) + 1)));
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t qw = l < 2 ? q0 : q1;
                            const int sh = 16 * (l & 1);
                            const uint2 g0 = G3[(qw >> sh) & 255u];
                            const uint2 g1 = G3[(qw >> (sh + 8)) & 255u];
                            const uint4 sg = Sm[(aux >> (7 * l)) & 127u];
                            d4[(4 * sb + l) ^ wr_s] = make_uint4(
                                h2_to_u32(__hmul2(u32_to_h2(g0.x ^ sg.x), hdb)),
                                h2_to_u32(__hmul2(u32_to_h2(g0.y ^ sg.y), hdb)),
                                h2_to_u32(__hmul2(u32_to_h2(g1.x ^ sg.z), hdb)),
                                h2_to_u32(__hmul2(u32_to_h2(g1.y ^ sg.w), hdb)));
                        }
                    }
                }
            }

            lds_sync();
            if (ks + 1 < nk) {
                if (tid < 128 && s == 3) load_superblock<TY>(wrow, kb + 1, bw);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    xv[i] = xok ? xsrc[(ks + 1) * 8 + i] : make_uint4(0u, 0u, 0u, 0u);
            }

            const int rA = m0 + (lane & 15);
            if (do_m1) {
                const int rB = m1 + (lane & 15);
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const wmma_h16 a0 = frag_swiz(Xs + rA * 8, rA, kk);
                    const wmma_h16 a1 = frag_swiz(Xs + rB * 8, rB, kk);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int wr = (GU ? (j < 2 ? 32 * nh + 16 * j : 64 + 32 * nh + 16 * (j - 2))
                                           : 64 * nh + 16 * j) + (lane & 15);
                        const wmma_h16 b = frag_swiz(Ws + wr * 8, wr, kk);
                        acc[j] = wmma_f16(a0, b, acc[j]);
                        acc[4 + j] = wmma_f16(a1, b, acc[4 + j]);
                    }
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const wmma_h16 a0 = frag_swiz(Xs + rA * 8, rA, kk);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int wr = (GU ? (j < 2 ? 32 * nh + 16 * j : 64 + 32 * nh + 16 * (j - 2))
                                           : 64 * nh + 16 * j) + (lane & 15);
                        acc[j] = wmma_f16(a0, frag_swiz(Ws + wr * 8, wr, kk), acc[j]);
                    }
                }
            }
        }
    }

    const int hi = lane >> 4;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        if (g == 1 && !do_m1) continue;
        const int mg = (g == 0) ? m0 : m1;
        if constexpr (GU) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = blockIdx.x * 64 + 32 * nh + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi);
                    if (m >= nrows) continue;
                    const float gt = fminf(acc[4 * g + j][i], geo.limit);
                    const float up = fminf(fmaxf(acc[4 * g + j + 2][i], -geo.limit), geo.limit);
                    h16[(size_t) (row0 + m) * (size_t) F + col] =
                        __half_as_ushort(__float2half(gt / (1.0f + __expf(-gt)) * up));
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = blockIdx.x * 128 + 64 * nh + 16 * j + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = mg + wmma_row(i, hi);
                    if (m < nrows)
                        out[(size_t) (row0 + m) * (size_t) E + col] = acc[4 * g + j][i];
                }
            }
        }
    }
#else
    (void) wbase; (void) stride; (void) geo; (void) tiles; (void) x16; (void) src;
    (void) K; (void) F; (void) E; (void) h16; (void) out; (void) lut4; (void) lut2;
    __trap();
#endif
}

struct DevLuts {
    bool ready = false;
    bool ok = false;
    uint4* iq2xxs = nullptr;
    uint4* iq2s = nullptr;
    uint2* iq3xxs = nullptr;
};

DevLuts& dev_luts(cudaStream_t s) {
    static DevLuts table[32];
    static std::mutex mx;
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    std::lock_guard<std::mutex> lk(mx);
    if (dev < 0 || dev >= 32) return table[0];
    auto& d = table[dev];
    if (d.ready) return d;
    d.ready = true;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return d;
    if (std::strncmp(p.gcnArchName, "gfx11", 5) != 0 && std::strncmp(p.gcnArchName, "gfx12", 5) != 0)
        return d;
    if (cudaMalloc(&d.iq2xxs, 256 * sizeof(uint4)) != cudaSuccess ||
        cudaMalloc(&d.iq2s, 1024 * sizeof(uint4)) != cudaSuccess ||
        cudaMalloc(&d.iq3xxs, 256 * sizeof(uint2)) != cudaSuccess) {
        (void) cudaGetLastError();
        return d;
    }
    init_h2_luts_kernel<<<1, 256, 0, s>>>(d.iq2xxs, d.iq2s, d.iq3xxs);
    if (cudaGetLastError() == cudaSuccess) d.ok = true;
    return d;
}

bool type_ok(int t) { return t == T_IQ2_XXS || t == T_IQ2_S || t == T_IQ3_XXS; }

}  // namespace

bool available() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_PREFILL_F16_MOE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!on) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    if (std::strncmp(p.gcnArchName, "gfx11", 5) != 0 && std::strncmp(p.gcnArchName, "gfx12", 5) != 0) return false;
    hipFuncAttributes fa{};
    if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(experts_rdna_f16_kernel<T_IQ2_XXS, true>)) != hipSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return fa.sharedSizeBytes >= 8192;
}

bool supported(int gu_type, int down_type) {
    return available() && type_ok(gu_type) && type_ok(down_type);
}

void experts(const uint8_t* wbase, size_t stride, const maya::prefill::rdna4::Geometry& geo,
             int ne, const int* bounds, const int* host_bounds, void* tile_scratch,
             const uint16_t* x16, const int* src, uint16_t* h16, float* out, void* stream) {
    if (ne <= 0) return;
    const auto s = (cudaStream_t) stream;
    const int E = geo.n_embd > 0 ? geo.n_embd : 4096;
    const int F = geo.n_ff > 0 ? geo.n_ff : 2048;
    static const bool bm128_on = [] {
        const char* v = std::getenv("MAYA_GLM_PREFILL_F16_BM128");
        return v == nullptr || std::atoi(v) != 0;
    }();
    int nt128 = 0, nt64 = 0;
    for (int e = 0; e < ne; ++e) {
        const int cnt = host_bounds[e + 1] - host_bounds[e];
        if (bm128_on) {
            const int rem = cnt & 127;
            nt128 += (cnt >> 7) + (rem > 64 ? 1 : 0);
            nt64 += (rem > 0 && rem <= 64) ? 1 : 0;
        } else {
            nt64 += (cnt + 63) / 64;
        }
    }
    if (nt128 + nt64 <= 0) return;
    auto& d = dev_luts(s);
    if (!d.ok) std::abort();

    auto* tiles = (int4*) tile_scratch;
    make_tiles_f16_kernel<<<1, 256, 0, s>>>(bounds, ne, tiles, nt128, bm128_on ? 1 : 0);

    if (nt128 > 0) {
        const dim3 grid_gu128((unsigned) (F / 64), (unsigned) nt128);
        switch (geo.gu_type) {
            case T_IQ2_XXS:
                experts_rdna_f16_128_kernel<T_IQ2_XXS, true><<<grid_gu128, 256, 0, s>>>(
                    wbase, stride, geo, tiles, x16, src, E, F, E, h16, nullptr, d.iq2xxs, nullptr);
                break;
            case T_IQ2_S:
                experts_rdna_f16_128_kernel<T_IQ2_S, true><<<grid_gu128, 256, 0, s>>>(
                    wbase, stride, geo, tiles, x16, src, E, F, E, h16, nullptr, d.iq2s, nullptr);
                break;
            case T_IQ3_XXS:
                experts_rdna_f16_128_kernel<T_IQ3_XXS, true><<<grid_gu128, 256, 0, s>>>(
                    wbase, stride, geo, tiles, x16, src, E, F, E, h16, nullptr, nullptr, d.iq3xxs);
                break;
            default:
                std::abort();
        }
    }
    if (nt64 > 0) {
        const dim3 grid_gu64((unsigned) (F / 64), (unsigned) nt64);
        const int4* t64 = tiles + nt128;
        switch (geo.gu_type) {
            case T_IQ2_XXS:
                experts_rdna_f16_kernel<T_IQ2_XXS, true><<<grid_gu64, 128, 0, s>>>(
                    wbase, stride, geo, t64, x16, src, E, F, E, h16, nullptr, d.iq2xxs, nullptr);
                break;
            case T_IQ2_S:
                experts_rdna_f16_kernel<T_IQ2_S, true><<<grid_gu64, 128, 0, s>>>(
                    wbase, stride, geo, t64, x16, src, E, F, E, h16, nullptr, d.iq2s, nullptr);
                break;
            case T_IQ3_XXS:
                experts_rdna_f16_kernel<T_IQ3_XXS, true><<<grid_gu64, 128, 0, s>>>(
                    wbase, stride, geo, t64, x16, src, E, F, E, h16, nullptr, nullptr, d.iq3xxs);
                break;
            default:
                std::abort();
        }
    }

    if (nt128 > 0) {
        const dim3 grid_dn128((unsigned) (E / 128), (unsigned) nt128);
        switch (geo.d_type) {
            case T_IQ2_XXS:
                experts_rdna_f16_128_kernel<T_IQ2_XXS, false><<<grid_dn128, 256, 0, s>>>(
                    wbase, stride, geo, tiles, h16, nullptr, F, F, E, nullptr, out, d.iq2xxs, nullptr);
                break;
            case T_IQ2_S:
                experts_rdna_f16_128_kernel<T_IQ2_S, false><<<grid_dn128, 256, 0, s>>>(
                    wbase, stride, geo, tiles, h16, nullptr, F, F, E, nullptr, out, d.iq2s, nullptr);
                break;
            case T_IQ3_XXS:
                experts_rdna_f16_128_kernel<T_IQ3_XXS, false><<<grid_dn128, 256, 0, s>>>(
                    wbase, stride, geo, tiles, h16, nullptr, F, F, E, nullptr, out, nullptr, d.iq3xxs);
                break;
            default:
                std::abort();
        }
    }
    if (nt64 > 0) {
        const dim3 grid_dn64((unsigned) (E / 128), (unsigned) nt64);
        const int4* t64 = tiles + nt128;
        switch (geo.d_type) {
            case T_IQ2_XXS:
                experts_rdna_f16_kernel<T_IQ2_XXS, false><<<grid_dn64, 128, 0, s>>>(
                    wbase, stride, geo, t64, h16, nullptr, F, F, E, nullptr, out, d.iq2xxs, nullptr);
                break;
            case T_IQ2_S:
                experts_rdna_f16_kernel<T_IQ2_S, false><<<grid_dn64, 128, 0, s>>>(
                    wbase, stride, geo, t64, h16, nullptr, F, F, E, nullptr, out, d.iq2s, nullptr);
                break;
            case T_IQ3_XXS:
                experts_rdna_f16_kernel<T_IQ3_XXS, false><<<grid_dn64, 128, 0, s>>>(
                    wbase, stride, geo, t64, h16, nullptr, F, F, E, nullptr, out, nullptr, d.iq3xxs);
                break;
            default:
                std::abort();
        }
    }
    ck(cudaGetLastError(), "experts");
}

}  // namespace maya::prefill::rdna_f16

#endif  // defined(__HIPCC__)
