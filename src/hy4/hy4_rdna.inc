// src/hy4/hy4_rdna.inc - AMD (HIP) RDNA3/4 WMMA FP16 and FP32 GEMM kernels for maya-hy4.
// Included inside src/hy4/hy4_kernels.cu under #if defined(MAYA_USE_HIP).
// Eliminates the need for per-arch rocBLAS/hipBLASLt Tensile overlays on gfx1100/gfx1151 and avoids slow hipBLAS
// fallbacks when hipBLASLt cannot load its library.
#if defined(MAYA_USE_HIP)

namespace {

#if defined(MAYA_RDNA_WMMA)
__device__ __forceinline__ maya::kernels::wmma_h16 hy4_rm_frag(const uint16_t* p) {
    maya::kernels::wmma_h16 v;
    const uint4* q = (const uint4*) p;
    const uint4 a = q[0], b = q[1];
    __builtin_memcpy(&v, &a, 16);
    __builtin_memcpy(((char*) &v) + 16, &b, 16);
    return v;
}
#endif

// Fast 128x128x64 swizzled WMMA FP16 GEMM (LD=72, zero VGPR spill):
//   Y[b][t][n] = beta * Y[b][t][n] + alpha * sum_{k=0..K-1} W[b][n][k] * X[b][t][k]
// Optional MASK_N (causal/SWA score tile skip) and MASK_K (causal/SWA value K-block skip).
// Requires: (K & 63) == 0, (ldW & 7) == 0, (ldX & 7) == 0, 16-byte aligned W and X.
template <bool OUT_F16 = false, bool MASK_N = false, bool MASK_K = false, bool OUT_HT = false, bool GATE_F16 = false>
__global__ void __launch_bounds__(256)
hy4_rdna_gemm_f16_128_kernel(const uint16_t* __restrict__ W, int ldW, long long strideW,
                             int N, int K,
                             const uint16_t* __restrict__ X, int ldX, long long strideX, int T,
                             void* __restrict__ Yv, int ldY, long long strideY,
                             float alpha, float beta,
                             int H_attn = 0, int k0_attn = 0, int nkr_attn = 0,
                             const int* __restrict__ pos_attn = nullptr, int win_attn = 0,
                             int out_T_tot = 0, int out_t0 = 0,
                             const uint16_t* __restrict__ G16 = nullptr, int ldG = 0, long long strideG = 0) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 128, BN = 128, BK = 64, LD = 72;
    __shared__ __align__(16) uint16_t Xs[BM * LD];
    __shared__ __align__(16) uint16_t Ws[BN * LD];
    const int batch = (int) blockIdx.z;
    const uint16_t* Wb = W + (size_t) batch * (size_t) strideW;
    const uint16_t* Xb = X + (size_t) batch * (size_t) strideX;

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

    int kb_lo = 0, kb_hi = K / BK;
    if constexpr (MASK_N || MASK_K) {
        const int ts_max = T / H_attn - 1;
        const int t_lo = min(ts_max, m0 / H_attn);
        const int t_hi = min(ts_max, (min(T, m0 + BM) - 1) / H_attn);
        const int p_min = pos_attn[t_lo], p_max = pos_attn[t_hi];
        const int j_lo = win_attn > 0 ? max(0, p_min - win_attn + 1 - k0_attn) : 0;
        const int j_hi = min(nkr_attn, p_max + 1 - k0_attn);
        if constexpr (MASK_N) {
            if (n0 >= j_hi || n0 + BN <= j_lo) return;
        }
        if constexpr (MASK_K) {
            kb_lo = j_lo >> 6;
            kb_hi = min(K / BK, (j_hi + 63) >> 6);
        }
    }

    const int r = tid >> 1, c = (tid & 1) * 32;
    const bool mok = m0 + r < T, nok = n0 + r < N;
    const uint4* xsrc = (const uint4*) (Xb + (size_t) (m0 + (mok ? r : 0)) * (size_t) ldX + c);
    const uint4* wsrc = (const uint4*) (Wb + (size_t) (n0 + (nok ? r : 0)) * (size_t) ldW + c);

    wmma_f8 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = wmma_f8{};

    if (kb_lo < kb_hi) {
        uint4 xv[4], wv[4];
        const int o0 = kb_lo * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xv[i] = mok ? xsrc[o0 + i] : make_uint4(0u, 0u, 0u, 0u);
            wv[i] = nok ? wsrc[o0 + i] : make_uint4(0u, 0u, 0u, 0u);
        }
        for (int kb = kb_lo; kb < kb_hi; ++kb) {
            lds_sync();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *(uint4*) (Xs + r * LD + c + 8 * i) = xv[i];
                *(uint4*) (Ws + r * LD + c + 8 * i) = wv[i];
            }
            lds_sync();
            if (kb + 1 < kb_hi) {
                const int o = (kb + 1) * 8;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    xv[i] = mok ? xsrc[o + i] : make_uint4(0u, 0u, 0u, 0u);
                    wv[i] = nok ? wsrc[o + i] : make_uint4(0u, 0u, 0u, 0u);
                }
            }
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const wmma_h16 a0 = hy4_rm_frag(Xs + (32 * wm + (lane & 15)) * LD + kk * 16);
                const wmma_h16 a1 = hy4_rm_frag(Xs + (32 * wm + 16 + (lane & 15)) * LD + kk * 16);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const wmma_h16 b = hy4_rm_frag(Ws + (64 * wn + 16 * ni + (lane & 15)) * LD + kk * 16);
                    acc[0][ni] = wmma_f16(a0, b, acc[0][ni]);
                    acc[1][ni] = wmma_f16(a1, b, acc[1][ni]);
                }
            }
        }
    }
    const int hi = lane >> 4;
    if constexpr (OUT_F16) {
        uint16_t* Yb = (uint16_t*) Yv + (size_t) batch * (size_t) strideY;
        const uint16_t* Gb = GATE_F16 ? (G16 + (size_t) batch * (size_t) strideG) : nullptr;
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
                        uint16_t* dst;
                        if constexpr (OUT_HT) {
                            const int tok_rel = row / H_attn;
                            const int head = row - tok_rel * H_attn;
                            dst = Yb + ((size_t) head * (size_t) out_T_tot + (size_t) (out_t0 + tok_rel)) * (size_t) ldY + col;
                        } else {
                            dst = Yb + (size_t) row * (size_t) ldY + col;
                        }
                        const float val = alpha * acc[mi][ni][i];
                        if constexpr (GATE_F16) {
                            const float q16 = __half2float(__float2half_rn(val));
                            const float gv = __half2float(__ushort_as_half(Gb[(size_t) row * (size_t) ldG + col]));
                            *dst = __half_as_ushort(__float2half_rn(q16 / (1.0f + expf(-gv))));
                        } else {
                            const float out_v = beta != 0.0f ? fmaf(beta, __half2float(__ushort_as_half(*dst)), val) : val;
                            *dst = __half_as_ushort(__float2half_rn(out_v));
                        }
                    }
                }
            }
    } else {
        float* Yb = (float*) Yv + (size_t) batch * (size_t) strideY;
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
    }
#else
    (void) W; (void) ldW; (void) strideW; (void) N; (void) K; (void) X; (void) ldX; (void) strideX;
    (void) T; (void) Yv; (void) ldY; (void) strideY; (void) alpha; (void) beta;
    (void) H_attn; (void) k0_attn; (void) nkr_attn; (void) pos_attn; (void) win_attn;
    (void) out_T_tot; (void) out_t0; (void) G16; (void) ldG; (void) strideG;
    __trap();
#endif
}

// Fast 32x32 LDS-tiled transpose K[0..nkr-1][0..KL-1] -> VT[0..KL-1][0..nk_pad-1] (zero-pads j >= nkr).
__global__ void __launch_bounds__(256)
hy4_transpose_k_to_v_f16_kernel(const uint16_t* __restrict__ K, int ldK, int nkr, int nk_pad, int KL,
                                uint16_t* __restrict__ VT, int ldVT) {
    __shared__ uint16_t tile[32][33];
    const int d0 = (int) blockIdx.x * 32;
    const int j0 = (int) blockIdx.y * 32;
    const int tx = (int) threadIdx.x & 31;
    const int ty = (int) threadIdx.x >> 5;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int jr = j0 + ty + p * 8;
        const int dc = d0 + tx;
        tile[ty + p * 8][tx] = (jr < nkr && dc < KL) ? K[(size_t) jr * (size_t) ldK + dc] : (uint16_t) 0;
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int dr = d0 + ty + p * 8;
        const int jc = j0 + tx;
        if (dr < KL && jc < nk_pad) VT[(size_t) dr * (size_t) ldVT + jc] = tile[tx][ty + p * 8];
    }
}

// General 64x64x32 WMMA FP16 GEMM (any N, T, K, strides, alpha, beta; batched via blockIdx.z).
template <bool OUT_F16 = false>
__global__ void __launch_bounds__(128)
hy4_rdna_gemm_f16_64_kernel(const uint16_t* __restrict__ W, int ldW, long long strideW,
                            int N, int K,
                            const uint16_t* __restrict__ X, int ldX, long long strideX, int T,
                            void* __restrict__ Yv, int ldY, long long strideY,
                            float alpha, float beta) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 64, BN = 64, BK = 32, LD = 40;
    __shared__ __align__(16) uint16_t Xs[BM * LD];
    __shared__ __align__(16) uint16_t Ws[BN * LD];
    const int batch = (int) blockIdx.z;
    const uint16_t* Wb = W + (size_t) batch * (size_t) strideW;
    const uint16_t* Xb = X + (size_t) batch * (size_t) strideX;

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
            const wmma_h16 a0 = hy4_rm_frag(Xs + (32 * wm + (lane & 15)) * LD + kk * 16);
            const wmma_h16 a1 = hy4_rm_frag(Xs + (32 * wm + 16 + (lane & 15)) * LD + kk * 16);
            const wmma_h16 b0 = hy4_rm_frag(Ws + (32 * wn + (lane & 15)) * LD + kk * 16);
            const wmma_h16 b1 = hy4_rm_frag(Ws + (32 * wn + 16 + (lane & 15)) * LD + kk * 16);
            acc[0][0] = wmma_f16(a0, b0, acc[0][0]);
            acc[0][1] = wmma_f16(a0, b1, acc[0][1]);
            acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
            acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
        }
        lds_sync();
    }
    const int hi = lane >> 4;
    if constexpr (OUT_F16) {
        uint16_t* Yb = (uint16_t*) Yv + (size_t) batch * (size_t) strideY;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = n0 + 32 * wn + 16 * ni + (lane & 15);
                if (col >= N) continue;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m0 + 32 * wm + 16 * mi + wmma_row(i, hi);
                    if (row < T) {
                        uint16_t* dst = Yb + (size_t) row * (size_t) ldY + col;
                        const float val = alpha * acc[mi][ni][i];
                        const float out_v = beta != 0.0f ? fmaf(beta, __half2float(__ushort_as_half(*dst)), val) : val;
                        *dst = __half_as_ushort(__float2half_rn(out_v));
                    }
                }
            }
    } else {
        float* Yb = (float*) Yv + (size_t) batch * (size_t) strideY;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = n0 + 32 * wn + 16 * ni + (lane & 15);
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
    }
#else
    (void) W; (void) ldW; (void) strideW; (void) N; (void) K; (void) X; (void) ldX; (void) strideX;
    (void) T; (void) Yv; (void) ldY; (void) strideY; (void) alpha; (void) beta;
    __trap();
#endif
}

// Fast 128x128x64 swizzled WMMA FP16 GEMM (OP_N, OP_N in cuBLAS col-major):
//   A is [K][ldA] row-major, X is [T][ldX], Y is [T][ldY]:
//   Y[t][n] = beta * Y[t][n] + alpha * sum_{k=0..K-1} A[k][n] * X[t][k]
// Requires: (K & 63) == 0, (N & 7) == 0, (ldA & 7) == 0, (ldX & 7) == 0, 16-byte aligned A and X.
template <bool OUT_F16 = false>
__global__ void __launch_bounds__(256)
hy4_rdna_gemm_f16_nn_128_kernel(const uint16_t* __restrict__ A, int ldA,
                                int N, int K,
                                const uint16_t* __restrict__ X, int ldX, int T,
                                void* __restrict__ Yv, int ldY,
                                float alpha, float beta) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 128, BN = 128, BK = 64, LD = 72;
    __shared__ __align__(16) uint16_t Xs[BM * LD];
    __shared__ __align__(16) uint16_t Ws[BN * LD];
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

    // X[m][k]: 256 threads load 128 rows x 64 cols (32 vals = 4 uint4s per thread).
    const int xr = tid >> 1, xc = (tid & 1) * 32;
    const bool mok = m0 + xr < T;
    const uint4* xsrc = (const uint4*) (X + (size_t) (m0 + (mok ? xr : 0)) * (size_t) ldX + xc);
    // A[k][n]: 256 threads load 64 k-rows x 128 n-cols (16 threads/k-row x 16 k-rows x 4 passes = 100% coalesced 256B loads).
    const int ak0 = tid >> 4, an = (tid & 15) * 8;
    const bool aok = (n0 + an) < N;
    const uint4* asrc = (const uint4*) (A + (size_t) ak0 * (size_t) ldA + n0 + an);
    const int a_rstep = (16 * ldA) >> 3;   // uint4 stride per 16 k-rows
    const int a_kstep = (BK * ldA) >> 3;   // uint4 stride per BK k-rows

    uint4 xv[4], av[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xv[i] = mok ? xsrc[i] : make_uint4(0u, 0u, 0u, 0u);
        av[i] = aok ? asrc[(size_t) i * (size_t) a_rstep] : make_uint4(0u, 0u, 0u, 0u);
    }
    wmma_f8 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = wmma_f8{};
    const int nk = K / BK;
    const int j_rot = tid & 7;
    for (int kb = 0; kb < nk; ++kb) {
        lds_sync();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *(uint4*) (Xs + xr * LD + xc + 8 * i) = xv[i];
            uint16_t tmp[8];
            *(uint4*) tmp = av[i];
            const int ak = ak0 + 16 * i;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int jj = (j + j_rot) & 7;
                Ws[(an + jj) * LD + ak] = tmp[jj];
            }
        }
        lds_sync();
        if (kb + 1 < nk) {
            const int xo = (kb + 1) * 8;
            const size_t ao = (size_t) (kb + 1) * (size_t) a_kstep;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[i] = mok ? xsrc[xo + i] : make_uint4(0u, 0u, 0u, 0u);
                av[i] = aok ? asrc[ao + (size_t) i * (size_t) a_rstep] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const wmma_h16 a0 = hy4_rm_frag(Xs + (32 * wm + (lane & 15)) * LD + kk * 16);
            const wmma_h16 a1 = hy4_rm_frag(Xs + (32 * wm + 16 + (lane & 15)) * LD + kk * 16);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const wmma_h16 b = hy4_rm_frag(Ws + (64 * wn + 16 * ni + (lane & 15)) * LD + kk * 16);
                acc[0][ni] = wmma_f16(a0, b, acc[0][ni]);
                acc[1][ni] = wmma_f16(a1, b, acc[1][ni]);
            }
        }
    }
    const int hi = lane >> 4;
    if constexpr (OUT_F16) {
        uint16_t* Y = (uint16_t*) Yv;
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
                        uint16_t* dst = Y + (size_t) row * (size_t) ldY + col;
                        const float val = alpha * acc[mi][ni][i];
                        const float out_v = beta != 0.0f ? fmaf(beta, __half2float(__ushort_as_half(*dst)), val) : val;
                        *dst = __half_as_ushort(__float2half_rn(out_v));
                    }
                }
            }
    } else {
        float* Y = (float*) Yv;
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
                        float* dst = Y + (size_t) row * (size_t) ldY + col;
                        const float val = alpha * acc[mi][ni][i];
                        *dst = beta != 0.0f ? fmaf(beta, *dst, val) : val;
                    }
                }
            }
    }
#else
    (void) A; (void) ldA; (void) N; (void) K; (void) X; (void) ldX; (void) T; (void) Yv; (void) ldY;
    (void) alpha; (void) beta;
    __trap();
#endif
}

// 64x64x32 WMMA FP16 GEMM (OP_N, OP_N in cuBLAS col-major):
//   A is [K][ldA] row-major (col-major N x K with lda = ldA), X is [T][ldX], Y is [T][ldY]:
//   Y[t][n] = beta * Y[t][n] + alpha * sum_{k=0..K-1} A[k][n] * X[t][k]
template <bool OUT_F16 = false>
__global__ void __launch_bounds__(128)
hy4_rdna_gemm_f16_nn_64_kernel(const uint16_t* __restrict__ A, int ldA,
                               int N, int K,
                               const uint16_t* __restrict__ X, int ldX, int T,
                               void* __restrict__ Yv, int ldY,
                               float alpha, float beta) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int BM = 64, BN = 64, BK = 32, LD = 40;
    __shared__ __align__(16) uint16_t Xs[BM * LD];
    __shared__ __align__(16) uint16_t Ws[BN * LD];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 1, wn = warp >> 1;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int r = tid >> 1, c = (tid & 1) * 16;
    const bool m_ok = m0 + r < T;
    const uint16_t* xrow = X + (size_t) (m_ok ? m0 + r : 0) * (size_t) ldX;
    // For A[k][n]: 128 threads load 32 k-rows x 64 n-cols = 2048 values (16 values/thread: 4 threads per k-row).
    const int ak = tid >> 2, an = (tid & 3) * 16;
    wmma_f8 acc[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) acc[mi][ni] = wmma_f8{};
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool k_full = k0 + c + 16 <= K;
        uint16_t* xd = Xs + r * LD + c;
        if (m_ok && k_full && (((uintptr_t) (xrow + k0 + c) & 15u) == 0)) {
            const uint4* s = (const uint4*) (xrow + k0 + c);
            *(uint4*) xd = s[0];
            *(uint4*) (xd + 8) = s[1];
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) xd[i] = (m_ok && k0 + c + i < K) ? xrow[k0 + c + i] : (uint16_t) 0;
        }
        const bool ak_ok = k0 + ak < K;
        const uint16_t* arow = A + (size_t) (ak_ok ? k0 + ak : 0) * (size_t) ldA + n0 + an;
        if (ak_ok && n0 + an + 16 <= N && (((uintptr_t) arow & 15u) == 0)) {
            const uint4* s = (const uint4*) arow;
            uint16_t tmp[16];
            *(uint4*) tmp = s[0];
            *(uint4*) (tmp + 8) = s[1];
#pragma unroll
            for (int i = 0; i < 16; ++i) Ws[(an + i) * LD + ak] = tmp[i];
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                Ws[(an + i) * LD + ak] = (ak_ok && n0 + an + i < N) ? arow[i] : (uint16_t) 0;
        }
        lds_sync();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const wmma_h16 a0 = hy4_rm_frag(Xs + (32 * wm + (lane & 15)) * LD + kk * 16);
            const wmma_h16 a1 = hy4_rm_frag(Xs + (32 * wm + 16 + (lane & 15)) * LD + kk * 16);
            const wmma_h16 b0 = hy4_rm_frag(Ws + (32 * wn + (lane & 15)) * LD + kk * 16);
            const wmma_h16 b1 = hy4_rm_frag(Ws + (32 * wn + 16 + (lane & 15)) * LD + kk * 16);
            acc[0][0] = wmma_f16(a0, b0, acc[0][0]);
            acc[0][1] = wmma_f16(a0, b1, acc[0][1]);
            acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
            acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
        }
        lds_sync();
    }
    const int hi = lane >> 4;
    if constexpr (OUT_F16) {
        uint16_t* Y = (uint16_t*) Yv;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = n0 + 32 * wn + 16 * ni + (lane & 15);
                if (col >= N) continue;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m0 + 32 * wm + 16 * mi + wmma_row(i, hi);
                    if (row < T) {
                        uint16_t* dst = Y + (size_t) row * (size_t) ldY + col;
                        const float val = alpha * acc[mi][ni][i];
                        const float out_v = beta != 0.0f ? fmaf(beta, __half2float(__ushort_as_half(*dst)), val) : val;
                        *dst = __half_as_ushort(__float2half_rn(out_v));
                    }
                }
            }
    } else {
        float* Y = (float*) Yv;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = n0 + 32 * wn + 16 * ni + (lane & 15);
                if (col >= N) continue;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m0 + 32 * wm + 16 * mi + wmma_row(i, hi);
                    if (row < T) {
                        float* dst = Y + (size_t) row * (size_t) ldY + col;
                        const float val = alpha * acc[mi][ni][i];
                        *dst = beta != 0.0f ? fmaf(beta, *dst, val) : val;
                    }
                }
            }
    }
#else
    (void) A; (void) ldA; (void) N; (void) K; (void) X; (void) ldX; (void) T; (void) Yv; (void) ldY;
    (void) alpha; (void) beta;
    __trap();
#endif
}

// Fast 64x64x16 FP32 GEMM (OP_T, OP_N in cuBLAS col-major):
//   C[b][t][n] = beta * C[b][t][n] + alpha * sum_k W[b][n][k] * X[b][t][k]
__global__ void __launch_bounds__(256)
hy4_rdna_gemm_f32_tn_64_kernel(const float* __restrict__ W, int ldW, long long strideW,
                               int N, int K,
                               const float* __restrict__ X, int ldX, long long strideX, int T,
                               float* __restrict__ Y, int ldY, long long strideY,
                               float alpha, float beta) {
    __shared__ float Ws[16][65];
    __shared__ float Xs[16][65];
    const int batch = (int) blockIdx.z;
    const float* Wb = W + (size_t) batch * (size_t) strideW;
    const float* Xb = X + (size_t) batch * (size_t) strideX;
    float* Yb = Y + (size_t) batch * (size_t) strideY;

    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64;
    float acc[4][4] = {};
    const int lr = tid >> 2, lc = (tid & 3) * 4;
    for (int k0 = 0; k0 < K; k0 += 16) {
        const float4 vw = (n0 + lr < N && k0 + lc + 4 <= K)
                              ? *(const float4*) (Wb + (size_t) (n0 + lr) * (size_t) ldW + k0 + lc)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 vx = (m0 + lr < T && k0 + lc + 4 <= K)
                              ? *(const float4*) (Xb + (size_t) (m0 + lr) * (size_t) ldX + k0 + lc)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        Ws[lc + 0][lr] = vw.x, Ws[lc + 1][lr] = vw.y, Ws[lc + 2][lr] = vw.z, Ws[lc + 3][lr] = vw.w;
        Xs[lc + 0][lr] = vx.x, Xs[lc + 1][lr] = vx.y, Xs[lc + 2][lr] = vx.z, Xs[lc + 3][lr] = vx.w;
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

__global__ void __launch_bounds__(256)
hy4_rdna_gemm_f32_tn_32_kernel(const float* __restrict__ W, int ldW, long long strideW,
                               int N, int K,
                               const float* __restrict__ X, int ldX, long long strideX, int T,
                               float* __restrict__ Y, int ldY, long long strideY,
                               float alpha, float beta) {
    __shared__ float Ws[32][17];
    __shared__ float Xs[32][17];
    const int batch = (int) blockIdx.z;
    const float* Wb = W + (size_t) batch * (size_t) strideW;
    const float* Xb = X + (size_t) batch * (size_t) strideX;
    float* Yb = Y + (size_t) batch * (size_t) strideY;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int n0 = blockIdx.x * 32, m0 = blockIdx.y * 32;
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 2; ++i) {
            const int r = ty + i * 16;
            Ws[r][tx] = (n0 + r < N && k0 + tx < K) ? Wb[(size_t) (n0 + r) * (size_t) ldW + k0 + tx] : 0.0f;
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
    auto store = [&](int r, int c, float v) {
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

__global__ void __launch_bounds__(256)
hy4_rdna_gemm_f32_nn_32_kernel(const float* __restrict__ A, int ldA, long long strideA,
                               int N, int K,
                               const float* __restrict__ X, int ldX, long long strideX, int T,
                               float* __restrict__ Y, int ldY, long long strideY,
                               float alpha, float beta) {
    __shared__ float As[16][33];
    __shared__ float Xs[32][17];
    const int batch = (int) blockIdx.z;
    const float* Ab = A + (size_t) batch * (size_t) strideA;
    const float* Xb = X + (size_t) batch * (size_t) strideX;
    float* Yb = Y + (size_t) batch * (size_t) strideY;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int n0 = blockIdx.x * 32, m0 = blockIdx.y * 32;
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 2; ++i) {
            const int c = tx + i * 16;
            As[ty][c] = (k0 + ty < K && n0 + c < N) ? Ab[(size_t) (k0 + ty) * (size_t) ldA + n0 + c] : 0.0f;
            const int r = ty + i * 16;
            Xs[r][tx] = (m0 + r < T && k0 + tx < K) ? Xb[(size_t) (m0 + r) * (size_t) ldX + k0 + tx] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = As[k][tx], a1 = As[k][tx + 16];
            const float x0 = Xs[ty][k], x1 = Xs[ty + 16][k];
            c00 = fmaf(a0, x0, c00); c01 = fmaf(a1, x0, c01);
            c10 = fmaf(a0, x1, c10); c11 = fmaf(a1, x1, c11);
        }
        __syncthreads();
    }
    auto store = [&](int r, int c, float v) {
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

// Portable F16 GEMM fallbacks (RDNA 2 / non-WMMA GPUs when rocBLAS Tensile kernels are absent):
__global__ void __launch_bounds__(256)
hy4_rdna_gemm_f16_tn_32_kernel(const uint16_t* __restrict__ W, int ldW, long long strideW,
                               int N, int K,
                               const uint16_t* __restrict__ X, int ldX, long long strideX, int T,
                               float* __restrict__ Y, int ldY, long long strideY,
                               float alpha, float beta) {
    __shared__ float Ws[32][17];
    __shared__ float Xs[32][17];
    const int batch = (int) blockIdx.z;
    const uint16_t* Wb = W + (size_t) batch * (size_t) strideW;
    const uint16_t* Xb = X + (size_t) batch * (size_t) strideX;
    float* Yb = Y + (size_t) batch * (size_t) strideY;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int n0 = blockIdx.x * 32, m0 = blockIdx.y * 32;
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 2; ++i) {
            const int r = ty + i * 16;
            Ws[r][tx] = (n0 + r < N && k0 + tx < K)
                            ? __half2float(__ushort_as_half(Wb[(size_t) (n0 + r) * (size_t) ldW + k0 + tx]))
                            : 0.0f;
            Xs[r][tx] = (m0 + r < T && k0 + tx < K)
                            ? __half2float(__ushort_as_half(Xb[(size_t) (m0 + r) * (size_t) ldX + k0 + tx]))
                            : 0.0f;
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
    auto store = [&](int r, int c, float v) {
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

__global__ void __launch_bounds__(256)
hy4_rdna_gemm_f16_nn_32_kernel(const uint16_t* __restrict__ A, int ldA,
                               int N, int K,
                               const uint16_t* __restrict__ X, int ldX, int T,
                               float* __restrict__ Y, int ldY,
                               float alpha, float beta) {
    __shared__ float As[16][33];
    __shared__ float Xs[32][17];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int n0 = blockIdx.x * 32, m0 = blockIdx.y * 32;
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 2; ++i) {
            const int c = tx + i * 16;
            As[ty][c] = (k0 + ty < K && n0 + c < N)
                            ? __half2float(__ushort_as_half(A[(size_t) (k0 + ty) * (size_t) ldA + n0 + c]))
                            : 0.0f;
            const int r = ty + i * 16;
            Xs[r][tx] = (m0 + r < T && k0 + tx < K)
                            ? __half2float(__ushort_as_half(X[(size_t) (m0 + r) * (size_t) ldX + k0 + tx]))
                            : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float a0 = As[k][tx], a1 = As[k][tx + 16];
            const float x0 = Xs[ty][k], x1 = Xs[ty + 16][k];
            c00 = fmaf(a0, x0, c00); c01 = fmaf(a1, x0, c01);
            c10 = fmaf(a0, x1, c10); c11 = fmaf(a1, x1, c11);
        }
        __syncthreads();
    }
    auto store = [&](int r, int c, float v) {
        if (r < T && c < N) {
            float* dst = Y + (size_t) r * (size_t) ldY + c;
            const float val = alpha * v;
            *dst = beta != 0.0f ? fmaf(beta, *dst, val) : val;
        }
    };
    store(m0 + ty, n0 + tx, c00);
    store(m0 + ty, n0 + tx + 16, c01);
    store(m0 + ty + 16, n0 + tx, c10);
    store(m0 + ty + 16, n0 + tx + 16, c11);
}

// BF16 GEMM (for hy4_vision.cu when vision uses BF16 weights on gfx11 without rocBLAS overlay):
__global__ void __launch_bounds__(256)
hy4_rdna_gemm_bf16_tn_32_kernel(const uint16_t* __restrict__ W, int ldW,
                                int N, int K,
                                const uint16_t* __restrict__ X, int ldX, int T,
                                float* __restrict__ Y, int ldY,
                                float alpha, float beta) {
    __shared__ float Ws[32][17];
    __shared__ float Xs[32][17];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int n0 = blockIdx.x * 32, m0 = blockIdx.y * 32;
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = 0; i < 2; ++i) {
            const int r = ty + i * 16;
            const uint32_t wv = (n0 + r < N && k0 + tx < K) ? ((uint32_t) W[(size_t) (n0 + r) * (size_t) ldW + k0 + tx] << 16) : 0u;
            const uint32_t xv = (m0 + r < T && k0 + tx < K) ? ((uint32_t) X[(size_t) (m0 + r) * (size_t) ldX + k0 + tx] << 16) : 0u;
            Ws[r][tx] = __uint_as_float(wv);
            Xs[r][tx] = __uint_as_float(xv);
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
    auto store = [&](int r, int c, float v) {
        if (r < T && c < N) {
            float* dst = Y + (size_t) r * (size_t) ldY + c;
            const float val = alpha * v;
            *dst = beta != 0.0f ? fmaf(beta, *dst, val) : val;
        }
    };
    store(m0 + ty, n0 + tx, c00);
    store(m0 + ty, n0 + tx + 16, c01);
    store(m0 + ty + 16, n0 + tx, c10);
    store(m0 + ty + 16, n0 + tx + 16, c11);
}

__global__ void __launch_bounds__(256)
hy4_pack_heads_f32_to_f16_kernel(const float* __restrict__ x, size_t ldt, size_t ldh, int T, int H, int K,
                                 uint16_t* __restrict__ dst, int ldd) {
    const int k4 = K >> 2;
    const size_t hk4 = (size_t) H * (size_t) k4;
    const size_t total = (size_t) T * hk4;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / hk4);
        const size_t rem = idx - (size_t) t * hk4;
        const int h = (int) (rem / (size_t) k4);
        const int c4 = (int) (rem - (size_t) h * (size_t) k4);
        const float4 v = *(const float4*) (x + (size_t) t * ldt + (size_t) h * ldh + (size_t) c4 * 4);
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 u;
        __builtin_memcpy(&u.x, &h0, 4);
        __builtin_memcpy(&u.y, &h1, 4);
        *(uint2*) (dst + ((size_t) h * (size_t) T + (size_t) t) * (size_t) ldd + (size_t) c4 * 4) = u;
    }
}

__global__ void __launch_bounds__(256)
hy4_pack_heads_f16_to_f16_kernel(const uint16_t* __restrict__ x, size_t ldt, size_t ldh, int T, int H, int K,
                                 uint16_t* __restrict__ dst, int ldd) {
    const int k8 = K >> 3;
    const size_t hk8 = (size_t) H * (size_t) k8;
    const size_t total = (size_t) T * hk8;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / hk8);
        const size_t rem = idx - (size_t) t * hk8;
        const int h = (int) (rem / (size_t) k8);
        const int c8 = (int) (rem - (size_t) h * (size_t) k8);
        *(uint4*) (dst + ((size_t) h * (size_t) T + (size_t) t) * (size_t) ldd + (size_t) c8 * 8) =
            *(const uint4*) (x + (size_t) t * ldt + (size_t) h * ldh + (size_t) c8 * 8);
    }
}

__global__ void __launch_bounds__(256)
hy4_sigmoid_mul_f16_to_f16_kernel(const uint16_t* __restrict__ x16, int ldx, const void* __restrict__ g, int ldg,
                                  bool g_f16, uint16_t* __restrict__ out16, int T, int K, int ldo) {
    const int k4 = K >> 2;
    const size_t total = (size_t) T * (size_t) k4;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int c4 = (int) (idx % (size_t) k4);
        const int t = (int) (idx / (size_t) k4);
        const uint2 u = *(const uint2*) (x16 + (size_t) t * (size_t) ldx + (size_t) c4 * 4);
        const __half2 h0 = *(const __half2*) &u.x;
        const __half2 h1 = *(const __half2*) &u.y;
        float gx, gy, gz, gw;
        if (g_f16) {
            const uint2 gu = *(const uint2*) ((const uint16_t*) g + (size_t) t * (size_t) ldg + (size_t) c4 * 4);
            const __half2 gh0 = *(const __half2*) &gu.x;
            const __half2 gh1 = *(const __half2*) &gu.y;
            gx = __low2float(gh0);
            gy = __high2float(gh0);
            gz = __low2float(gh1);
            gw = __high2float(gh1);
        } else {
            const float4 gv = *(const float4*) ((const float*) g + (size_t) t * (size_t) ldg + (size_t) c4 * 4);
            gx = gv.x;
            gy = gv.y;
            gz = gv.z;
            gw = gv.w;
        }
        const __half2 o0 = __floats2half2_rn(__low2float(h0) / (1.0f + expf(-gx)),
                                             __high2float(h0) / (1.0f + expf(-gy)));
        const __half2 o1 = __floats2half2_rn(__low2float(h1) / (1.0f + expf(-gz)),
                                             __high2float(h1) / (1.0f + expf(-gw)));
        uint2 ou;
        __builtin_memcpy(&ou.x, &o0, 4);
        __builtin_memcpy(&ou.y, &o1, 4);
        *(uint2*) (out16 + (size_t) t * (size_t) ldo + (size_t) c4 * 4) = ou;
    }
}

__global__ void __launch_bounds__(256)
hy4_rope_copy_f16_in16_kernel(const uint16_t* __restrict__ q16, size_t ldt, int T, int nh, size_t ld, int off,
                              int n_rot, const int* __restrict__ pos, float base, uint16_t* __restrict__ qcat16,
                              size_t ldq, int kl) {
    const int half = n_rot / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh * half) return;
    const int h = i / half, p = i % half;
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const uint32_t w = *(const uint32_t*) (q16 + (size_t) t * ldt + (size_t) h * ld + off + 2 * p);
        const __half2 in2 = *(const __half2*) &w;
        float a = __low2float(in2), b = __high2float(in2);
        rope_pair(a, b, (float) pos[t], p, n_rot, base);
        const __half2 h2 = __floats2half2_rn(a, b);
        const size_t r = (size_t) t * (size_t) nh + (size_t) h;
        *(uint32_t*) (qcat16 + r * ldq + kl + 2 * p) = *(const uint32_t*) &h2;
    }
}

__global__ void __launch_bounds__(256)
hy4_swiglu_f16_to_f16_kernel(const uint16_t* __restrict__ g16, const uint16_t* __restrict__ u16, int ldg, int T, int K,
                             uint16_t* __restrict__ out16, int ldo) {
    const int k4 = K >> 2;
    const size_t total = (size_t) T * (size_t) k4;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t) gridDim.x * blockDim.x) {
        const int c4 = (int) (idx % (size_t) k4);
        const int t = (int) (idx / (size_t) k4);
        const size_t off = (size_t) t * (size_t) ldg + (size_t) c4 * 4;
        const uint2 gv = *(const uint2*) (g16 + off);
        const uint2 uv = *(const uint2*) (u16 + off);
        const __half2 g0 = *(const __half2*) &gv.x, g1 = *(const __half2*) &gv.y;
        const __half2 u0 = *(const __half2*) &uv.x, u1 = *(const __half2*) &uv.y;
        const float gx = __low2float(g0), gy = __high2float(g0), gz = __low2float(g1), gw = __high2float(g1);
        const __half2 o0 = __floats2half2_rn((gx / (1.0f + expf(-gx))) * __low2float(u0),
                                             (gy / (1.0f + expf(-gy))) * __high2float(u0));
        const __half2 o1 = __floats2half2_rn((gz / (1.0f + expf(-gz))) * __low2float(u1),
                                             (gw / (1.0f + expf(-gw))) * __high2float(u1));
        uint2 ou;
        __builtin_memcpy(&ou.x, &o0, 4);
        __builtin_memcpy(&ou.y, &o1, 4);
        *(uint2*) (out16 + (size_t) t * (size_t) ldo + (size_t) c4 * 4) = ou;
    }
}

}  // namespace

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

bool hip_blas_ok() {
    static const int force = std::getenv("HY4_RDNA_GEMM") ? std::atoi(std::getenv("HY4_RDNA_GEMM")) : -1;
    if (force > 0) return false;
    if (force == 0) return true;
    // RDNA3/4 native WMMA GEMM outperforms hipBLASLt on gfx1100 and gfx1151, needs no Tensile overlay,
    // and avoids hipBLASLt workspace overhead (HY4_RDNA_GEMM=0 forces hipBLAS/hipBLASLt).
    if (rdna_wmma_gpu()) return false;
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

bool rdna_gemm_f16_tn(const uint16_t* W, int ldW, int N, int K,
                      const uint16_t* X, int ldX, int T,
                      float* Y, int ldY, float alpha, float beta, cudaStream_t s,
                      int batch, long long strideW, long long strideX, long long strideY) {
    if (N <= 0 || T <= 0 || K <= 0 || batch <= 0) return true;
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    if (rdna_wmma_gpu()) {
        if (T >= 128 && N >= 128 && (K & 63) == 0 && (ldW & 7) == 0 && (ldX & 7) == 0 &&
            (batch == 1 || ((strideW & 7) == 0 && (strideX & 7) == 0)) &&
            (((uintptr_t) W & 15u) == 0) && (((uintptr_t) X & 15u) == 0)) {
            const dim3 g((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128), (unsigned) batch);
            hy4_rdna_gemm_f16_128_kernel<false, false, false><<<g, 256, 0, s>>>(
                W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY, strideY, alpha, beta);
            check("hy4_rdna_gemm_f16_128");
            return true;
        }
        const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64), (unsigned) batch);
        hy4_rdna_gemm_f16_64_kernel<false><<<g, 128, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY, strideY,
                                                             alpha, beta);
        check("hy4_rdna_gemm_f16_64");
        return true;
    }
#endif
    const dim3 g((unsigned) ((N + 31) / 32), (unsigned) ((T + 31) / 32), (unsigned) batch);
    hy4_rdna_gemm_f16_tn_32_kernel<<<g, 256, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY, strideY,
                                                     alpha, beta);
    check("hy4_rdna_gemm_f16_tn_32");
    return true;
}

bool rdna_gemm_f16_tn_out16(const uint16_t* W, int ldW, int N, int K,
                            const uint16_t* X, int ldX, int T,
                            uint16_t* Y, int ldY, float alpha, float beta, cudaStream_t s,
                            int batch, long long strideW, long long strideX, long long strideY) {
    if (N <= 0 || T <= 0 || K <= 0 || batch <= 0) return true;
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    if (rdna_wmma_gpu()) {
        if (T >= 128 && N >= 128 && (K & 63) == 0 && (ldW & 7) == 0 && (ldX & 7) == 0 &&
            (batch == 1 || ((strideW & 7) == 0 && (strideX & 7) == 0)) &&
            (((uintptr_t) W & 15u) == 0) && (((uintptr_t) X & 15u) == 0)) {
            const dim3 g((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128), (unsigned) batch);
            hy4_rdna_gemm_f16_128_kernel<true, false, false><<<g, 256, 0, s>>>(
                W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY, strideY, alpha, beta);
            check("hy4_rdna_gemm_f16_128_out16");
            return true;
        }
        const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64), (unsigned) batch);
        hy4_rdna_gemm_f16_64_kernel<true><<<g, 128, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY, strideY,
                                                            alpha, beta);
        check("hy4_rdna_gemm_f16_64_out16");
        return true;
    }
#endif
    return false;
}

bool rdna_gemm_f16_tn_out16_gate(const uint16_t* W, int ldW, int N, int K,
                                 const uint16_t* X, int ldX, int T,
                                 uint16_t* Y, int ldY, float alpha, cudaStream_t s,
                                 int batch, long long strideW, long long strideX, long long strideY,
                                 const uint16_t* G16, int ldG, long long strideG) {
    if (N <= 0 || T <= 0 || K <= 0 || batch <= 0) return true;
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    if (rdna_wmma_gpu() && T >= 128 && N >= 128 && (K & 63) == 0 && (ldW & 7) == 0 && (ldX & 7) == 0 &&
        (batch == 1 || ((strideW & 7) == 0 && (strideX & 7) == 0)) &&
        (((uintptr_t) W & 15u) == 0) && (((uintptr_t) X & 15u) == 0)) {
        const dim3 g((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128), (unsigned) batch);
        hy4_rdna_gemm_f16_128_kernel<true, false, false, false, true><<<g, 256, 0, s>>>(
            W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY, strideY, alpha, 0.0f, 0, 0, 0, nullptr, 0, 0, 0,
            G16, ldG, strideG);
        check("hy4_rdna_gemm_f16_128_out16_gate");
        return true;
    }
#endif
    return false;
}

bool rdna_gemm_f16_tn_scores(const uint16_t* W, int ldW, int N, int K, const uint16_t* X, int ldX, int T,
                             uint16_t* Y, int ldY, float alpha, int H, int k0, int nkr, const int* pos, int window,
                             cudaStream_t s) {
    if (N <= 0 || T <= 0 || K <= 0 || H <= 0) return false;
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    if (rdna_wmma_gpu() && T >= 128 && N >= 128 && (K & 63) == 0 && (ldW & 7) == 0 && (ldX & 7) == 0 &&
        (((uintptr_t) W & 15u) == 0) && (((uintptr_t) X & 15u) == 0)) {
        const dim3 g((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128), 1u);
        hy4_rdna_gemm_f16_128_kernel<true, true, false><<<g, 256, 0, s>>>(
            W, ldW, 0, N, K, X, ldX, 0, T, Y, ldY, 0, alpha, 0.0f, H, k0, nkr, pos, window);
        check("hy4_rdna_gemm_f16_128_scores");
        return true;
    }
#endif
    return false;
}

void rdna_transpose_k_to_v_f16(const uint16_t* K, int ldK, int nkr, int nk_pad, int KL, uint16_t* VT, int ldVT,
                               cudaStream_t s) {
    if (nkr <= 0 || nk_pad <= 0 || KL <= 0) return;
    const dim3 g((unsigned) ((KL + 31) / 32), (unsigned) ((nk_pad + 31) / 32));
    hy4_transpose_k_to_v_f16_kernel<<<g, 256, 0, s>>>(K, ldK, nkr, nk_pad, KL, VT, ldVT);
    check("hy4_transpose_k_to_v_f16");
}

bool rdna_gemm_f16_tn_values(const uint16_t* VT, int ldVT, int N, int K, const uint16_t* P, int ldP, int T,
                             void* Y, int ldY, bool out_f16, int H, int k0, int nkr, const int* pos, int window,
                             cudaStream_t s, int out_T_tot, int out_t0) {
    if (N <= 0 || T <= 0 || K <= 0 || H <= 0) return false;
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    if (rdna_wmma_gpu() && T >= 128 && N >= 128 && (K & 63) == 0 && (ldVT & 7) == 0 && (ldP & 7) == 0 &&
        (((uintptr_t) VT & 15u) == 0) && (((uintptr_t) P & 15u) == 0)) {
        const dim3 g((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128), 1u);
        if (out_f16 && out_T_tot > 0) {
            hy4_rdna_gemm_f16_128_kernel<true, false, true, true, false><<<g, 256, 0, s>>>(
                VT, ldVT, 0, N, K, P, ldP, 0, T, Y, ldY, 0, 1.0f, 0.0f, H, k0, nkr, pos, window, out_T_tot, out_t0);
        } else if (out_f16) {
            hy4_rdna_gemm_f16_128_kernel<true, false, true, false, false><<<g, 256, 0, s>>>(
                VT, ldVT, 0, N, K, P, ldP, 0, T, Y, ldY, 0, 1.0f, 0.0f, H, k0, nkr, pos, window);
        } else {
            hy4_rdna_gemm_f16_128_kernel<false, false, true, false, false><<<g, 256, 0, s>>>(
                VT, ldVT, 0, N, K, P, ldP, 0, T, Y, ldY, 0, 1.0f, 0.0f, H, k0, nkr, pos, window);
        }
        check("hy4_rdna_gemm_f16_128_values");
        return true;
    }
#endif
    return false;
}

bool rdna_gemm_f16_nn(const uint16_t* A, int ldA, int N, int K,
                      const uint16_t* X, int ldX, int T,
                      float* Y, int ldY, float alpha, float beta, cudaStream_t s) {
    if (N <= 0 || T <= 0 || K <= 0) return true;
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    if (rdna_wmma_gpu()) {
        if (T >= 128 && N >= 128 && (K & 63) == 0 && (N & 7) == 0 && (ldA & 7) == 0 && (ldX & 7) == 0 &&
            (((uintptr_t) A & 15u) == 0) && (((uintptr_t) X & 15u) == 0)) {
            const dim3 g((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128));
            hy4_rdna_gemm_f16_nn_128_kernel<false><<<g, 256, 0, s>>>(A, ldA, N, K, X, ldX, T, Y, ldY, alpha, beta);
            check("hy4_rdna_gemm_f16_nn_128");
            return true;
        }
        const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64));
        hy4_rdna_gemm_f16_nn_64_kernel<false><<<g, 128, 0, s>>>(A, ldA, N, K, X, ldX, T, Y, ldY, alpha, beta);
        check("hy4_rdna_gemm_f16_nn_64");
        return true;
    }
#endif
    const dim3 g((unsigned) ((N + 31) / 32), (unsigned) ((T + 31) / 32));
    hy4_rdna_gemm_f16_nn_32_kernel<<<g, 256, 0, s>>>(A, ldA, N, K, X, ldX, T, Y, ldY, alpha, beta);
    check("hy4_rdna_gemm_f16_nn_32");
    return true;
}

bool rdna_gemm_f16_nn_out16(const uint16_t* A, int ldA, int N, int K,
                            const uint16_t* X, int ldX, int T,
                            uint16_t* Y, int ldY, float alpha, float beta, cudaStream_t s) {
    if (N <= 0 || T <= 0 || K <= 0) return true;
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    if (rdna_wmma_gpu()) {
        if (T >= 128 && N >= 128 && (K & 63) == 0 && (N & 7) == 0 && (ldA & 7) == 0 && (ldX & 7) == 0 &&
            (((uintptr_t) A & 15u) == 0) && (((uintptr_t) X & 15u) == 0)) {
            const dim3 g((unsigned) ((N + 127) / 128), (unsigned) ((T + 127) / 128));
            hy4_rdna_gemm_f16_nn_128_kernel<true><<<g, 256, 0, s>>>(A, ldA, N, K, X, ldX, T, Y, ldY, alpha, beta);
            check("hy4_rdna_gemm_f16_nn_128_out16");
            return true;
        }
        const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64));
        hy4_rdna_gemm_f16_nn_64_kernel<true><<<g, 128, 0, s>>>(A, ldA, N, K, X, ldX, T, Y, ldY, alpha, beta);
        check("hy4_rdna_gemm_f16_nn_64_out16");
        return true;
    }
#endif
    return false;
}

void pack_heads_f16(const void* x, bool in_f16, size_t ldt, size_t ldh, int T, int H, int K, uint16_t* dst, int ldd,
                    cudaStream_t s) {
    if (T <= 0 || H <= 0 || K <= 0) return;
    if (in_f16) {
        const size_t total = (size_t) H * (size_t) T * (size_t) (K >> 3);
        const unsigned nb = (unsigned) std::min<size_t>(4096, (total + 255) / 256);
        hy4_pack_heads_f16_to_f16_kernel<<<nb, 256, 0, s>>>((const uint16_t*) x, ldt, ldh, T, H, K, dst, ldd);
        check("pack_heads_f16_to_f16");
    } else {
        const size_t total = (size_t) H * (size_t) T * (size_t) (K >> 2);
        const unsigned nb = (unsigned) std::min<size_t>(4096, (total + 255) / 256);
        hy4_pack_heads_f32_to_f16_kernel<<<nb, 256, 0, s>>>((const float*) x, ldt, ldh, T, H, K, dst, ldd);
        check("pack_heads_f32_to_f16");
    }
}

void sigmoid_mul_f16_to_f16(const uint16_t* x16, int ldx, const void* g, int ldg, bool g_f16, uint16_t* out16,
                            int T, int K, int ldo, cudaStream_t s) {
    if (T <= 0 || K <= 0) return;
    const size_t total = (size_t) T * (size_t) (K >> 2);
    const unsigned nb = (unsigned) std::min<size_t>(4096, (total + 255) / 256);
    hy4_sigmoid_mul_f16_to_f16_kernel<<<nb, 256, 0, s>>>(x16, ldx, g, ldg, g_f16, out16, T, K, ldo);
    check("sigmoid_mul_f16_to_f16");
}

void rope_copy_f16_in16(const uint16_t* q16, size_t ldt, int T, int nh, size_t ld, int off, int n_rot, const int* pos,
                        float base, uint16_t* qcat16, size_t ldq, int kl, cudaStream_t s) {
    if (T <= 0 || nh <= 0 || n_rot <= 0) return;
    const int n = nh * (n_rot / 2);
    hy4_rope_copy_f16_in16_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) std::min(T, 65535)), 256, 0, s>>>(
        q16, ldt, T, nh, ld, off, n_rot, pos, base, qcat16, ldq, kl);
    check("rope_copy_f16_in16");
}

void swiglu_f16_to_f16(const uint16_t* g16, const uint16_t* u16, int ldg, int T, int K, uint16_t* out16, int ldo,
                       cudaStream_t s) {
    if (T <= 0 || K <= 0) return;
    const size_t total = (size_t) T * (size_t) (K >> 2);
    const unsigned nb = (unsigned) std::min<size_t>(4096, (total + 255) / 256);
    hy4_swiglu_f16_to_f16_kernel<<<nb, 256, 0, s>>>(g16, u16, ldg, T, K, out16, ldo);
    check("swiglu_f16_to_f16");
}

bool rdna_gemm_f32_tn(const float* W, int ldW, int N, int K,
                      const float* X, int ldX, int T,
                      float* Y, int ldY, float alpha, float beta, cudaStream_t s,
                      int batch, long long strideW, long long strideX, long long strideY) {
    if (N <= 0 || T <= 0 || K <= 0 || batch <= 0) return true;
    if ((K & 15) == 0 && (ldW & 3) == 0 && (ldX & 3) == 0 &&
        (batch == 1 || ((strideW & 3) == 0 && (strideX & 3) == 0)) &&
        (((uintptr_t) W & 15u) == 0) && (((uintptr_t) X & 15u) == 0)) {
        const dim3 g((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64), (unsigned) batch);
        hy4_rdna_gemm_f32_tn_64_kernel<<<g, 256, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY, strideY,
                                                         alpha, beta);
        check("hy4_rdna_gemm_f32_tn_64");
        return true;
    }
    const dim3 g((unsigned) ((N + 31) / 32), (unsigned) ((T + 31) / 32), (unsigned) batch);
    hy4_rdna_gemm_f32_tn_32_kernel<<<g, 256, 0, s>>>(W, ldW, strideW, N, K, X, ldX, strideX, T, Y, ldY, strideY,
                                                     alpha, beta);
    check("hy4_rdna_gemm_f32_tn_32");
    return true;
}

bool rdna_gemm_f32_nn(const float* A, int ldA, int N, int K,
                      const float* X, int ldX, int T,
                      float* Y, int ldY, float alpha, float beta, cudaStream_t s,
                      int batch, long long strideA, long long strideX, long long strideY) {
    if (N <= 0 || T <= 0 || K <= 0 || batch <= 0) return true;
    const dim3 g((unsigned) ((N + 31) / 32), (unsigned) ((T + 31) / 32), (unsigned) batch);
    hy4_rdna_gemm_f32_nn_32_kernel<<<g, 256, 0, s>>>(A, ldA, strideA, N, K, X, ldX, strideX, T, Y, ldY, strideY,
                                                     alpha, beta);
    check("hy4_rdna_gemm_f32_nn_32");
    return true;
}

bool rdna_gemm_bf16_tn(const uint16_t* W, int ldW, int N, int K,
                       const uint16_t* X, int ldX, int T,
                       float* Y, int ldY, float alpha, float beta, cudaStream_t s) {
    if (N <= 0 || T <= 0 || K <= 0) return true;
    const dim3 g((unsigned) ((N + 31) / 32), (unsigned) ((T + 31) / 32));
    hy4_rdna_gemm_bf16_tn_32_kernel<<<g, 256, 0, s>>>(W, ldW, N, K, X, ldX, T, Y, ldY, alpha, beta);
    check("hy4_rdna_gemm_bf16_tn_32");
    return true;
}

#endif  // defined(MAYA_USE_HIP)
