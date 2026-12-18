// src/kernels/cuda/glm_hip_rdna.cu - HIP-only RDNA3/4 WMMA FP16 and FP32/BF16 GEMM kernels for GLM.
// Compiled only when MAYA_ENABLE_HIP=ON; removes rocBLAS/hipBLASLt overlay dependence on gfx1100/gfx1151.
#if defined(MAYA_USE_HIP)

#include "maya/kernels/glm_hip_rdna.hpp"
#include "maya/kernels/rdna_wmma.hpp"

#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#if !defined(_WIN32)
#include <dirent.h>
#include <sys/stat.h>
#endif

namespace maya::kernels::glm_hip_rdna {
namespace {

#if defined(MAYA_RDNA_WMMA)
__device__ __forceinline__ maya::kernels::wmma_h16 rm_frag(const uint16_t* p) {
    maya::kernels::wmma_h16 v;
    const uint4* q = (const uint4*) p;
    const uint4 a = q[0], b = q[1];
    __builtin_memcpy(&v, &a, 16);
    __builtin_memcpy(((char*) &v) + 16, &b, 16);
    return v;
}

using wmma_bf16 = short __attribute__((ext_vector_type(16)));

__device__ __forceinline__ wmma_bf16 rm_frag_bf16(const uint16_t* p) {
    wmma_bf16 v;
    const uint4* q = (const uint4*) p;
    const uint4 a = q[0], b = q[1];
    __builtin_memcpy(&v, &a, 16);
    __builtin_memcpy(((char*) &v) + 16, &b, 16);
    return v;
}

__device__ __forceinline__ maya::kernels::wmma_f8 wmma_bf16_op(wmma_bf16 a, wmma_bf16 b, maya::kernels::wmma_f8 c) {
#if defined(__GFX12__)
    using bf8 = short __attribute__((ext_vector_type(8)));
    const int k0 = (int) (threadIdx.x & 31) / 16 * 8;
    bf8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        aa[i] = a[k0 + i];
        bb[i] = b[k0 + i];
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, bb, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#endif
}

__device__ __forceinline__ uint2 f4_to_bf16x4(float4 v) {
    const auto cvt = [](float x) -> uint32_t {
        uint32_t u = __float_as_uint(x);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return u >> 16;
    };
    return make_uint2(cvt(v.x) | (cvt(v.y) << 16), cvt(v.z) | (cvt(v.w) << 16));
}

__device__ __forceinline__ uint4 pack_f4x2_bf16(float4 a, float4 b) {
    const uint2 lo = f4_to_bf16x4(a);
    const uint2 hi = f4_to_bf16x4(b);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}
#endif

template<bool Out16>
__device__ __forceinline__ void store_elem(void* base, size_t off, float val, float beta) {
    if constexpr (Out16) {
        __half* dst = ((__half*) base) + off;
        const float out = beta != 0.0f ? fmaf(beta, __half2float(*dst), val) : val;
        *dst = __float2half(out);
    } else {
        float* dst = ((float*) base) + off;
        *dst = beta != 0.0f ? fmaf(beta, *dst, val) : val;
    }
}

// Fast 128x128x64 XOR-swizzled WMMA FP16 GEMM (OP_T, OP_N in cuBLAS col-major):
//   Y[b][t][n] = beta * Y + alpha * sum_{k=0..K-1} W[b][n][k] * X[b][t][k]
// Uses exactly 32 KB LDS (2 blocks/WGP = 2x occupancy on RDNA3) with 0 bank conflicts.
// Requires: (K & 63) == 0, (ldW & 7) == 0, (ldX & 7) == 0, 16-byte aligned W and X.
template<bool Out16>
__global__ void __launch_bounds__(256)
glm_rdna_gemm_f16_128_kernel(const uint16_t* __restrict__ W, int ldW, long long strideW,
                             int N, int K,
                             const uint16_t* __restrict__ X, int ldX, long long strideX, int T,
                             void* __restrict__ Y, int ldY, long long strideY,
                             float alpha, float beta) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ __align__(16) uint4 Xs[BM * 8];   // 16 KB
    __shared__ __align__(16) uint4 Ws[BN * 8];   // 16 KB (total 32 KB -> 2 workgroups/WGP)
    const int batch = (int) blockIdx.z;
    const uint16_t* Wb = W + (size_t) batch * (size_t) strideW;
    const uint16_t* Xb = X + (size_t) batch * (size_t) strideX;
    void* Yb = Out16 ? (void*) (((__half*) Y) + (size_t) batch * (size_t) strideY)
                     : (void*) (((float*) Y) + (size_t) batch * (size_t) strideY);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2;
    const int idx = (int) blockIdx.y * (int) gridDim.x + (int) blockIdx.x;
    const int grp = 8;
    const int gsize = grp * (int) gridDim.y;
    const int gid = idx / gsize;
    const int first_x = gid * grp;
    const int gw = min(grp, (int) gridDim.x - first_x);
    const int rem = idx - gid * gsize;
    const int bx = first_x + (rem % gw), by = rem / gw;
    const int m0 = by * BM, n0 = bx * BN;
    const int r = tid >> 1, c4 = (tid & 1) * 4, rs = r & 7;
    const bool mok = m0 + r < T, nok = n0 + r < N;
    const uint4* xsrc = (const uint4*) (Xb + (size_t) (m0 + (mok ? r : 0)) * (size_t) ldX) + c4;
    const uint4* wsrc = (const uint4*) (Wb + (size_t) (n0 + (nok ? r : 0)) * (size_t) ldW) + c4;

    uint4 xv[4], wv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xv[i] = mok ? xsrc[i] : make_uint4(0u, 0u, 0u, 0u);
        wv[i] = nok ? wsrc[i] : make_uint4(0u, 0u, 0u, 0u);
    }
    wmma_f8 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = wmma_f8{};
    const auto frag_swiz = [](const uint4* row4, int rr, int kk) __attribute__((always_inline)) {
        wmma_h16 v;
        const int s = rr & 7;
        const uint4 a = row4[(2 * kk) ^ s];
        const uint4 b = row4[(2 * kk + 1) ^ s];
        __builtin_memcpy(&v, &a, 16);
        __builtin_memcpy(((char*) &v) + 16, &b, 16);
        return v;
    };
    const int nk = K / BK;
    for (int kb = 0; kb < nk; ++kb) {
        lds_sync();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            Xs[r * 8 + ((c4 + i) ^ rs)] = xv[i];
            Ws[r * 8 + ((c4 + i) ^ rs)] = wv[i];
        }
        lds_sync();
        if (kb + 1 < nk) {
            const int o = (kb + 1) * 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[i] = mok ? xsrc[o + i] : make_uint4(0u, 0u, 0u, 0u);
                wv[i] = nok ? wsrc[o + i] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int rA0 = 32 * wm + (lane & 15);
        const int rA1 = 32 * wm + 16 + (lane & 15);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const wmma_h16 a0 = frag_swiz(Xs + rA0 * 8, rA0, kk);
            const wmma_h16 a1 = frag_swiz(Xs + rA1 * 8, rA1, kk);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int rB = 64 * wn + 16 * ni + (lane & 15);
                const wmma_h16 b = frag_swiz(Ws + rB * 8, rB, kk);
                acc[0][ni] = wmma_f16(a0, b, acc[0][ni]);
                acc[1][ni] = wmma_f16(a1, b, acc[1][ni]);
            }
        }
    }
    const int hi = lane >> 4;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + 64 * wn + 16 * ni + (lane & 15);
            if (col >= N) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m0 + 32 * wm + 16 * mi + wmma_row(i, hi);
                if (row < T) store_elem<Out16>(Yb, (size_t) row * (size_t) ldY + col, alpha * acc[mi][ni][i], beta);
            }
        }
#else
    (void) W; (void) ldW; (void) strideW; (void) N; (void) K; (void) X; (void) ldX; (void) strideX;
    (void) T; (void) Y; (void) ldY; (void) strideY; (void) alpha; (void) beta;
    __trap();
#endif
}

// General 64x64x32 WMMA FP16 GEMM (any N, T, K, strides, alpha, beta; batched via blockIdx.z).
template<bool Out16>
__global__ void __launch_bounds__(128)
glm_rdna_gemm_f16_64_kernel(const uint16_t* __restrict__ W, int ldW, long long strideW,
                            int N, int K,
                            const uint16_t* __restrict__ X, int ldX, long long strideX, int T,
                            void* __restrict__ Y, int ldY, long long strideY,
                            float alpha, float beta) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 64, BN = 64, BK = 32, LD = 40;
    __shared__ __align__(16) uint16_t Xs[BM * LD];
    __shared__ __align__(16) uint16_t Ws[BN * LD];
    const int batch = (int) blockIdx.z;
    const uint16_t* Wb = W + (size_t) batch * (size_t) strideW;
    const uint16_t* Xb = X + (size_t) batch * (size_t) strideX;
    void* Yb = Out16 ? (void*) (((__half*) Y) + (size_t) batch * (size_t) strideY)
                     : (void*) (((float*) Y) + (size_t) batch * (size_t) strideY);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 1, wn = warp >> 1;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int r = tid >> 1, c = (tid & 1) * 16;
    const bool m_ok = m0 + r < T, n_ok = n0 + r < N;
    const uint16_t* xrow = Xb + (size_t) (m_ok ? m0 + r : 0) * (size_t) ldX;
    const uint16_t* wrow = Wb + (size_t) (n_ok ? n0 + r : 0) * (size_t) ldW;
    wmma_f8 acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) acc[mi][ni] = wmma_f8{};
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool k_full = k0 + c + 16 <= K;
        uint16_t* xd = Xs + r * LD + c;
        uint16_t* wd = Ws + r * LD + c;
        if (m_ok && k_full && (((uintptr_t) (xrow + k0 + c) & 15u) == 0)) {
            const uint4* s = (const uint4*) (xrow + k0 + c);
            *(uint4*) xd = s[0];
            *(uint4*) (xd + 8) = s[1];
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) xd[i] = (m_ok && k0 + c + i < K) ? xrow[k0 + c + i] : (uint16_t) 0;
        }
        if (n_ok && k_full && (((uintptr_t) (wrow + k0 + c) & 15u) == 0)) {
            const uint4* s = (const uint4*) (wrow + k0 + c);
            *(uint4*) wd = s[0];
            *(uint4*) (wd + 8) = s[1];
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) wd[i] = (n_ok && k0 + c + i < K) ? wrow[k0 + c + i] : (uint16_t) 0;
        }
        lds_sync();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const wmma_h16 a0 = rm_frag(Xs + (32 * wm + (lane & 15)) * LD + kk * 16);
            const wmma_h16 a1 = rm_frag(Xs + (32 * wm + 16 + (lane & 15)) * LD + kk * 16);
            const wmma_h16 b0 = rm_frag(Ws + (32 * wn + (lane & 15)) * LD + kk * 16);
            const wmma_h16 b1 = rm_frag(Ws + (32 * wn + 16 + (lane & 15)) * LD + kk * 16);
            acc[0][0] = wmma_f16(a0, b0, acc[0][0]);
            acc[0][1] = wmma_f16(a0, b1, acc[0][1]);
            acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
            acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
        }
        lds_sync();
    }
    const int hi = lane >> 4;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = n0 + 32 * wn + 16 * ni + (lane & 15);
            if (col >= N) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m0 + 32 * wm + 16 * mi + wmma_row(i, hi);
                if (row < T) store_elem<Out16>(Yb, (size_t) row * (size_t) ldY + col, alpha * acc[mi][ni][i], beta);
            }
        }
#else
    (void) W; (void) ldW; (void) strideW; (void) N; (void) K; (void) X; (void) ldX; (void) strideX;
    (void) T; (void) Y; (void) ldY; (void) strideY; (void) alpha; (void) beta;
    __trap();
#endif
}

// Narrow 32x32x64 BF16 WMMA GEMM (W is BF16, X is F32 converted on-the-fly to BF16 in LDS, Y is F32).
// Tailored for hc_read (N=24, K=16384, T=4096): 128 blocks, 9.2 KB LDS, zero wasted N-tiles.
__global__ void __launch_bounds__(128)
glm_rdna_gemm_bf16_narrow_kernel(const uint16_t* __restrict__ W, int ldW, long long strideW,
                                 int N, int K,
                                 const float* __restrict__ X, int ldX, long long strideX, int T,
                                 float* __restrict__ Y, int ldY, long long strideY,
                                 float alpha, float beta) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 32, BN = 32, BK = 64, LD = 72;
    __shared__ __align__(16) uint16_t Xs[BM * LD];
    __shared__ __align__(16) uint16_t Ws[BN * LD];
    const int batch = (int) blockIdx.z;
    const uint16_t* Wb = W + (size_t) batch * (size_t) strideW;
    const float* Xb = X + (size_t) batch * (size_t) strideX;
    float* Yb = Y + (size_t) batch * (size_t) strideY;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 1, wn = warp >> 1;
    const int n0 = (int) blockIdx.x * BN, m0 = (int) blockIdx.y * BM;
    const int r = tid >> 2, c = (tid & 3) * 16;
    const bool mok = m0 + r < T, nok = n0 + r < N;
    const float4* xsrc = (const float4*) (Xb + (size_t) (m0 + (mok ? r : 0)) * (size_t) ldX + c);
    const uint4* wsrc = (const uint4*) (Wb + (size_t) (n0 + (nok ? r : 0)) * (size_t) ldW + c);

    float4 xf[4];
    uint4 wv[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) xf[i] = mok ? xsrc[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < 2; ++i) wv[i] = nok ? wsrc[i] : make_uint4(0u, 0u, 0u, 0u);

    wmma_f8 acc = wmma_f8{};
    const int nk = K / BK;
    for (int kb = 0; kb < nk; ++kb) {
        lds_sync();
        *(uint4*) (Xs + r * LD + c + 0) = pack_f4x2_bf16(xf[0], xf[1]);
        *(uint4*) (Xs + r * LD + c + 8) = pack_f4x2_bf16(xf[2], xf[3]);
        *(uint4*) (Ws + r * LD + c + 0) = wv[0];
        *(uint4*) (Ws + r * LD + c + 8) = wv[1];
        lds_sync();
        if (kb + 1 < nk) {
            const int ox = (kb + 1) * 16;
            const int ow = (kb + 1) * 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) xf[i] = mok ? xsrc[ox + i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < 2; ++i) wv[i] = nok ? wsrc[ow + i] : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const wmma_bf16 a = rm_frag_bf16(Xs + (16 * wm + (lane & 15)) * LD + kk * 16);
            const wmma_bf16 b = rm_frag_bf16(Ws + (16 * wn + (lane & 15)) * LD + kk * 16);
            acc = wmma_bf16_op(a, b, acc);
        }
    }
    const int hi = lane >> 4;
    const int col = n0 + 16 * wn + (lane & 15);
    if (col < N) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = m0 + 16 * wm + wmma_row(i, hi);
            if (row < T) {
                float* dst = Yb + (size_t) row * (size_t) ldY + col;
                const float val = alpha * acc[i];
                *dst = beta != 0.0f ? fmaf(beta, *dst, val) : val;
            }
        }
    }
#else
    (void) W; (void) ldW; (void) strideW; (void) N; (void) K; (void) X; (void) ldX; (void) strideX;
    (void) T; (void) Y; (void) ldY; (void) strideY; (void) alpha; (void) beta;
    __trap();
#endif
}

// Fast 128x128x64 swizzled BF16 WMMA GEMM (W is BF16, X is F32 -> BF16 in LDS, Y is F32).
__global__ void __launch_bounds__(256)
glm_rdna_gemm_bf16_128_kernel(const uint16_t* __restrict__ W, int ldW, long long strideW,
                              int N, int K,
                              const float* __restrict__ X, int ldX, long long strideX, int T,
                              float* __restrict__ Y, int ldY, long long strideY,
                              float alpha, float beta) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 128, BN = 128, BK = 64, LD = 72;
    __shared__ __align__(16) uint16_t Xs[BM * LD];
    __shared__ __align__(16) uint16_t Ws[BN * LD];
    const int batch = (int) blockIdx.z;
    const uint16_t* Wb = W + (size_t) batch * (size_t) strideW;
    const float* Xb = X + (size_t) batch * (size_t) strideX;
    float* Yb = Y + (size_t) batch * (size_t) strideY;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 3, wn = warp >> 2;
    const int idx = (int) blockIdx.y * (int) gridDim.x + (int) blockIdx.x;
    const int grp = 8;
    const int gsize = grp * (int) gridDim.y;
    const int gid = idx / gsize;
    const int first_x = gid * grp;
    const int gw = min(grp, (int) gridDim.x - first_x);
    const int rem = idx - gid * gsize;
    const int bx = first_x + (rem % gw), by = rem / gw;
    const int m0 = by * BM, n0 = bx * BN;
    const int r = tid >> 1, c = (tid & 1) * 32;
    const bool mok = m0 + r < T, nok = n0 + r < N;
    const float4* xsrc = (const float4*) (Xb + (size_t) (m0 + (mok ? r : 0)) * (size_t) ldX + c);
    const uint4* wsrc = (const uint4*) (Wb + (size_t) (n0 + (nok ? r : 0)) * (size_t) ldW + c);

    uint4 xv[4], wv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 xa = mok ? xsrc[2 * i + 0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 xb = mok ? xsrc[2 * i + 1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        xv[i] = pack_f4x2_bf16(xa, xb);
        wv[i] = nok ? wsrc[i] : make_uint4(0u, 0u, 0u, 0u);
    }
    wmma_f8 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = wmma_f8{};
    const int nk = K / BK;
    for (int kb = 0; kb < nk; ++kb) {
        lds_sync();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *(uint4*) (Xs + r * LD + c + 8 * i) = xv[i];
            *(uint4*) (Ws + r * LD + c + 8 * i) = wv[i];
        }
        lds_sync();
        if (kb + 1 < nk) {
            const int ox = (kb + 1) * 16;
            const int ow = (kb + 1) * 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 xa = mok ? xsrc[ox + 2 * i + 0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 xb = mok ? xsrc[ox + 2 * i + 1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                xv[i] = pack_f4x2_bf16(xa, xb);
                wv[i] = nok ? wsrc[ow + i] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const wmma_bf16 a0 = rm_frag_bf16(Xs + (32 * wm + (lane & 15)) * LD + kk * 16);
            const wmma_bf16 a1 = rm_frag_bf16(Xs + (32 * wm + 16 + (lane & 15)) * LD + kk * 16);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const wmma_bf16 b = rm_frag_bf16(Ws + (64 * wn + 16 * ni + (lane & 15)) * LD + kk * 16);
                acc[0][ni] = wmma_bf16_op(a0, b, acc[0][ni]);
                acc[1][ni] = wmma_bf16_op(a1, b, acc[1][ni]);
            }
        }
    }
    const int hi = lane >> 4;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + 64 * wn + 16 * ni + (lane & 15);
            if (col >= N) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m0 + 32 * wm + 16 * mi + wmma_row(i, hi);
                if (row < T) {
                    float* dst = Yb + (size_t) row * (size_t) ldY + col;
                    const float val = alpha * acc[mi][ni][i];
                    *dst = beta != 0.0f ? fmaf(beta, *dst, val) : val;
                }
            }
        }
#else
    (void) W; (void) ldW; (void) strideW; (void) N; (void) K; (void) X; (void) ldX; (void) strideX;
    (void) T; (void) Y; (void) ldY; (void) strideY; (void) alpha; (void) beta;
    __trap();
#endif
}

// Fast 64x64x16 FP32 GEMM (W is BF16 when Wbf16=true, else F32; X and Y are F32).
template<bool Wbf16>
__global__ void __launch_bounds__(256)
glm_rdna_gemm_f32_tn_64_kernel(const void* __restrict__ W, int ldW, long long strideW,
                               int N, int K,
                               const float* __restrict__ X, int ldX, long long strideX, int T,
                               float* __restrict__ Y, int ldY, long long strideY,
                               float alpha, float beta) {
    __shared__ float Ws[16][65];
    __shared__ float Xs[16][65];
    const int batch = (int) blockIdx.z;
    const float* Xb = X + (size_t) batch * (size_t) strideX;
    float* Yb = Y + (size_t) batch * (size_t) strideY;

    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64;
    float acc[4][4] = {};
    const int lr = tid >> 2, lc = (tid & 3) * 4;
    for (int k0 = 0; k0 < K; k0 += 16) {
        if constexpr (Wbf16) {
            const uint16_t* Wb = ((const uint16_t*) W) + (size_t) batch * (size_t) strideW;
            if (n0 + lr < N && k0 + lc + 4 <= K) {
                const uint2 raw = *(const uint2*) (Wb + (size_t) (n0 + lr) * (size_t) ldW + k0 + lc);
                Ws[lc + 0][lr] = __uint_as_float(raw.x << 16);
                Ws[lc + 1][lr] = __uint_as_float(raw.x & 0xffff0000u);
                Ws[lc + 2][lr] = __uint_as_float(raw.y << 16);
                Ws[lc + 3][lr] = __uint_as_float(raw.y & 0xffff0000u);
            } else {
                Ws[lc + 0][lr] = Ws[lc + 1][lr] = Ws[lc + 2][lr] = Ws[lc + 3][lr] = 0.0f;
            }
        } else {
            const float* Wb = ((const float*) W) + (size_t) batch * (size_t) strideW;
            const float4 vw = (n0 + lr < N && k0 + lc + 4 <= K)
                                  ? *(const float4*) (Wb + (size_t) (n0 + lr) * (size_t) ldW + k0 + lc)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            Ws[lc + 0][lr] = vw.x; Ws[lc + 1][lr] = vw.y; Ws[lc + 2][lr] = vw.z; Ws[lc + 3][lr] = vw.w;
        }
        const float4 vx = (m0 + lr < T && k0 + lc + 4 <= K)
                              ? *(const float4*) (Xb + (size_t) (m0 + lr) * (size_t) ldX + k0 + lc)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        Xs[lc + 0][lr] = vx.x; Xs[lc + 1][lr] = vx.y; Xs[lc + 2][lr] = vx.z; Xs[lc + 3][lr] = vx.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float w0 = Ws[k][tx + 0], w1 = Ws[k][tx + 16], w2 = Ws[k][tx + 32], w3 = Ws[k][tx + 48];
            const float x0 = Xs[k][ty + 0], x1 = Xs[k][ty + 16], x2 = Xs[k][ty + 32], x3 = Xs[k][ty + 48];
            acc[0][0] = fmaf(w0, x0, acc[0][0]); acc[0][1] = fmaf(w1, x0, acc[0][1]);
            acc[0][2] = fmaf(w2, x0, acc[0][2]); acc[0][3] = fmaf(w3, x0, acc[0][3]);
            acc[1][0] = fmaf(w0, x1, acc[1][0]); acc[1][1] = fmaf(w1, x1, acc[1][1]);
            acc[1][2] = fmaf(w2, x1, acc[1][2]); acc[1][3] = fmaf(w3, x1, acc[1][3]);
            acc[2][0] = fmaf(w0, x2, acc[2][0]); acc[2][1] = fmaf(w1, x2, acc[2][1]);
            acc[2][2] = fmaf(w2, x2, acc[2][2]); acc[2][3] = fmaf(w3, x2, acc[2][3]);
            acc[3][0] = fmaf(w0, x3, acc[3][0]); acc[3][1] = fmaf(w1, x3, acc[3][1]);
            acc[3][2] = fmaf(w2, x3, acc[3][2]); acc[3][3] = fmaf(w3, x3, acc[3][3]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = m0 + ty + j * 16;
        if (r >= T) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = n0 + tx + i * 16;
            if (c < N) {
                float* dst = Yb + (size_t) r * (size_t) ldY + c;
                const float val = alpha * acc[j][i];
                *dst = beta != 0.0f ? fmaf(beta, *dst, val) : val;
            }
        }
    }
}

template<bool Wbf16>
__global__ void __launch_bounds__(256)
glm_rdna_gemm_f32_tn_32_kernel(const void* __restrict__ W, int ldW, long long strideW,
                               int N, int K,
                               const float* __restrict__ X, int ldX, long long strideX, int T,
                               float* __restrict__ Y, int ldY, long long strideY,
                               float alpha, float beta) {
    __shared__ float Ws[32][17];
    __shared__ float Xs[32][17];
    const int batch = (int) blockIdx.z;
    const float* Xb = X + (size_t) batch * (size_t) strideX;
    float* Yb = Y + (size_t) batch * (size_t) strideY;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int n0 = blockIdx.x * 32, m0 = blockIdx.y * 32;
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 2; ++i) {
            const int r = ty + i * 16;
            if constexpr (Wbf16) {
                const uint16_t* Wb = ((const uint16_t*) W) + (size_t) batch * (size_t) strideW;
                Ws[r][tx] = (n0 + r < N && k0 + tx < K)
                                ? __uint_as_float((uint32_t) Wb[(size_t) (n0 + r) * (size_t) ldW + k0 + tx] << 16)
                                : 0.0f;
            } else {
                const float* Wb = ((const float*) W) + (size_t) batch * (size_t) strideW;
                Ws[r][tx] = (n0 + r < N && k0 + tx < K) ? Wb[(size_t) (n0 + r) * (size_t) ldW + k0 + tx] : 0.0f;
            }
            Xs[r][tx] = (m0 + r < T && k0 + tx < K) ? Xb[(size_t) (m0 + r) * (size_t) ldX + k0 + tx] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float w0 = Ws[tx][k], w1 = Ws[tx + 16][k];
            const float x0 = Xs[ty][k], x1 = Xs[ty + 16][k];
            c00 = fmaf(w0, x0, c00); c01 = fmaf(w1, x0, c01);
            c10 = fmaf(w0, x1, c10); c11 = fmaf(w1, x1, c11);
        }
        __syncthreads();
    }
    const auto store = [&](int r, int c, float v) {
        if (r < T && c < N) {
            float* dst = Yb + (size_t) r * (size_t) ldY + c;
            const float val = alpha * v;
            *dst = beta != 0.0f ? fmaf(beta, *dst, val) : val;
        }
    };
    store(m0 + ty, n0 + tx, c00);
    store(m0 + ty, n0 + tx + 16, c01);
    store(m0 + ty + 16, n0 + tx, c10);
    store(m0 + ty + 16, n0 + tx + 16, c11);
}

bool rdna_wmma_gpu() {
#if !defined(MAYA_HAS_WMMA) || !MAYA_HAS_WMMA
    return false;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static int cache[64] = {};
    if (cache[dev] != 0) return cache[dev] > 0;
    cudaDeviceProp p{};
    const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                    (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || std::strncmp(p.gcnArchName, "gfx12", 5) == 0);
    cache[dev] = ok ? 1 : -1;
    return ok;
#endif
}

}  // namespace

bool hip_blas_ok() {
    static const int force = std::getenv("MAYA_GLM_RDNA_GEMM") ? std::atoi(std::getenv("MAYA_GLM_RDNA_GEMM")) : -1;
    if (force > 0) return false;
    if (force == 0) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return true;
    static int cache[64] = {};
    if (cache[dev] != 0) return cache[dev] > 0;
#if !defined(_WIN32)
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        std::string arch(p.gcnArchName);
        if (const size_t col = arch.find(':'); col != std::string::npos) arch.resize(col);
        if (!arch.empty()) {
            const char* env_dir = std::getenv("ROCBLAS_TENSILE_LIBPATH");
            const std::string dir = (env_dir && *env_dir) ? std::string(env_dir) : "/opt/rocm/lib/rocblas/library";
            struct stat st{};
            bool found = (::stat((dir + "/" + arch).c_str(), &st) == 0);
            if (!found) {
                if (DIR* d = ::opendir(dir.c_str())) {
                    while (const dirent* e = ::readdir(d)) {
                        if (std::strstr(e->d_name, arch.c_str())) { found = true; break; }
                    }
                    ::closedir(d);
                }
            }
            cache[dev] = found ? 1 : -1;
            return found;
        }
    }
#endif
    cache[dev] = 1;
    return true;
}

bool use_rdna_gemm(bool has_hipblaslt_tuning) {
    static const int force = std::getenv("MAYA_GLM_RDNA_GEMM") ? std::atoi(std::getenv("MAYA_GLM_RDNA_GEMM")) : -1;
    if (force == 0) return false;
    if (!rdna_wmma_gpu()) return false;
    if (force > 0) return true;
    if (!hip_blas_ok()) return true;
    return !has_hipblaslt_tuning;
}

bool gemm_f16_tn(const uint16_t* W, int ldW, int N, int K,
                 const uint16_t* X, int ldX, int T,
                 void* Y, int ldY, bool out_f16,
                 float alpha, float beta, cudaStream_t s,
                 int batch, long long strideW, long long strideX, long long strideY) {
    if (N <= 0 || T <= 0 || K <= 0 || batch <= 0) return true;
    if (!rdna_wmma_gpu()) return false;
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    const bool fast128 = T >= 64 && N >= 64 && (K & 63) == 0 && (ldW & 7) == 0 && (ldX & 7) == 0 &&
                         (batch == 1 || ((strideW & 7) == 0 && (strideX & 7) == 0)) &&
                         (((uintptr_t) W & 15u) == 0) && (((uintptr_t) X & 15u) == 0);
    if (fast128) {
        const dim3 g((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128), (unsigned) batch);
        if (out_f16)
            glm_rdna_gemm_f16_128_kernel<true><<<g, 256, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY,
                                                                 strideY, alpha, beta);
        else
            glm_rdna_gemm_f16_128_kernel<false><<<g, 256, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY,
                                                                  strideY, alpha, beta);
        return true;
    }
    const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64), (unsigned) batch);
    if (out_f16)
        glm_rdna_gemm_f16_64_kernel<true><<<g, 128, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY,
                                                            strideY, alpha, beta);
    else
        glm_rdna_gemm_f16_64_kernel<false><<<g, 128, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY,
                                                             strideY, alpha, beta);
    return true;
#else
    return false;
#endif
}

bool gemm_bf16_f32_tn(const uint16_t* W_bf16, int ldW, int N, int K,
                      const float* X, int ldX, int T,
                      float* Y, int ldY,
                      float alpha, float beta, cudaStream_t s,
                      int batch, long long strideW, long long strideX, long long strideY) {
    if (N <= 0 || T <= 0 || K <= 0 || batch <= 0) return true;
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    static const bool bf16_wmma_on = [] {
        const char* v = std::getenv("MAYA_GLM_RDNA_BF16_WMMA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (bf16_wmma_on && rdna_wmma_gpu() && (K & 63) == 0 && (ldW & 7) == 0 && (ldX & 3) == 0 &&
        (batch == 1 || ((strideW & 7) == 0 && (strideX & 3) == 0)) &&
        (((uintptr_t) W_bf16 & 15u) == 0) && (((uintptr_t) X & 15u) == 0)) {
        if (N <= 32 && T >= 16) {
            const dim3 g((unsigned) ((N + 31) / 32), (unsigned) ((T + 31) / 32), (unsigned) batch);
            glm_rdna_gemm_bf16_narrow_kernel<<<g, 128, 0, s>>>(W_bf16, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY,
                                                               strideY, alpha, beta);
            return true;
        }
        if (N >= 64 && T >= 64) {
            const dim3 g((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128), (unsigned) batch);
            glm_rdna_gemm_bf16_128_kernel<<<g, 256, 0, s>>>(W_bf16, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY,
                                                            strideY, alpha, beta);
            return true;
        }
    }
#endif
    if ((K & 15) == 0 && (ldW & 3) == 0 && (ldX & 3) == 0 &&
        (batch == 1 || ((strideW & 3) == 0 && (strideX & 3) == 0)) &&
        (((uintptr_t) W_bf16 & 7u) == 0) && (((uintptr_t) X & 15u) == 0)) {
        const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64), (unsigned) batch);
        glm_rdna_gemm_f32_tn_64_kernel<true><<<g, 256, 0, s>>>(W_bf16, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY,
                                                               strideY, alpha, beta);
        return true;
    }
    const dim3 g((unsigned) ((N + 31) / 32), (unsigned) ((T + 31) / 32), (unsigned) batch);
    glm_rdna_gemm_f32_tn_32_kernel<true><<<g, 256, 0, s>>>(W_bf16, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY,
                                                           strideY, alpha, beta);
    return true;
}

bool gemm_f32_tn(const float* W, int ldW, int N, int K,
                 const float* X, int ldX, int T,
                 float* Y, int ldY,
                 float alpha, float beta, cudaStream_t s,
                 int batch, long long strideW, long long strideX, long long strideY) {
    if (N <= 0 || T <= 0 || K <= 0 || batch <= 0) return true;
    if ((K & 15) == 0 && (ldW & 3) == 0 && (ldX & 3) == 0 &&
        (batch == 1 || ((strideW & 3) == 0 && (strideX & 3) == 0)) &&
        (((uintptr_t) W & 15u) == 0) && (((uintptr_t) X & 15u) == 0)) {
        const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64), (unsigned) batch);
        glm_rdna_gemm_f32_tn_64_kernel<false><<<g, 256, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY,
                                                                strideY, alpha, beta);
        return true;
    }
    const dim3 g((unsigned) ((N + 31) / 32), (unsigned) ((T + 31) / 32), (unsigned) batch);
    glm_rdna_gemm_f32_tn_32_kernel<false><<<g, 256, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY,
                                                            strideY, alpha, beta);
    return true;
}

}  // namespace maya::kernels::glm_hip_rdna

#endif  // defined(MAYA_USE_HIP)
