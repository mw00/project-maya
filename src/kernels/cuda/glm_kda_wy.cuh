// src/kernels/cuda/glm_kda_wy.cuh - Opt-in Chunked WY Tensor Core KDA kernels (sm_80+).
// Included inside namespace maya::kernels::glmb { namespace { ... } } in glm_batch.cu.
// Controlled by MAYA_GLM_KDA_WY (default 0 = upstream exact scalar FP32; 1 = Chunked WY TF32+FP16).
#pragma once

// ---- Chunked WY Tensor Core KDA (C = 32, D = 128, TF32 prep + Dynamic-Scaled FP16 state)
// Literature-aligned mixed-precision layout (KDA / FLA / FlashAttention-3):
//   - Persistent state S, log-decay prefix sums g, and triangular inversion A^-1 stay strictly in FP32.
//   - kda_wy_prep_kernel uses round-to-nearest TF32 WMMA (10-bit mantissa + full FP32 exponent -> zero overflow on
//     shifted diagonal exponentials even at lb = -10, 8x finer mantissa than BF16) and stores K_decay/Q_decay/K_end/
//     L_QK/T_inv in FP16 (__half) with dynamic scale_Ti for T_inv.
//   - kda_wy_state_kernel (single-wave kv_split=1, 512 threads = 16 warps, fused kda_out) uses dynamic per-chunk
//     block-scaled FP16 WMMA (284 TFLOPS on sm_86, 10-bit mantissa, full FP32 dynamic range via scale_S/W/D).
// Per (chunk, head) scratch layout (29,440 B, 256-B aligned):
//   [0..8192)      K_decay  (32 x 128 f16)
//   [8192..16384)  Q_decay  (32 x 128 f16)
//   [16384..24576) K_end    (32 x 128 f16)
//   [24576..26624) T_inv    (32 x 32  f16, divided by scale_Ti)
//   [26624..28672) L_QK     (32 x 32  f16)
//   [28672..29184) exp_end  (128      f32)
//   [29184..29188) scale_Ti (1        f32)
constexpr int kKdaWyC = 32;
[[maybe_unused]] constexpr size_t kKdaWyOffKd = 0;
[[maybe_unused]] constexpr size_t kKdaWyOffQd = 8192;
[[maybe_unused]] constexpr size_t kKdaWyOffKe = 16384;
[[maybe_unused]] constexpr size_t kKdaWyOffTi = 24576;
[[maybe_unused]] constexpr size_t kKdaWyOffLq = 26624;
[[maybe_unused]] constexpr size_t kKdaWyOffEe = 28672;
[[maybe_unused]] constexpr size_t kKdaWyOffSti = 29184;
constexpr size_t kKdaWyChunkBytes = 29440;

__global__ void __launch_bounds__(128, 2)
kda_wy_prep_kernel(const float* __restrict__ q_raw, const float* __restrict__ k_raw,
                   const float* __restrict__ g1_raw, const float* __restrict__ dt_bias,
                   const float* __restrict__ ssm_a, float lb, const float* __restrict__ beta_raw,
                   uint8_t* __restrict__ scratch, int n_head, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const int ch = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t0 = ch * kKdaWyC;
    const int t_valid = min(kKdaWyC, T - t0);
    const int DI = n_head * 128;

    // 2 float buffers (32 x 132 = 16,896 B each -> 33,792 B) + sM/sL (8,192 B) + red/beta (1,152 B) = 43,136 B <= 48 KB
    __shared__ float sX[32 * 132];
    __shared__ float sY[32 * 132];
    __shared__ float sM[32 * 32];
    __shared__ float sL[32 * 32];
    __shared__ float sBeta[32];
    __shared__ float sRedQ[32][4];
    __shared__ float sRedK[32][4];

    if (tid < kKdaWyC) {
        sBeta[tid] = (tid < t_valid) ? (1.0f / (1.0f + expf(-beta_raw[(size_t) (t0 + tid) * n_head + h]))) : 0.0f;
    }

    const float db = dt_bias[(size_t) h * 128 + tid];
    const float neg_a = -ssm_a[h];

    float q_r[32], k_r[32], g_r[32];
    float g_acc = 0.0f;
#pragma unroll
    for (int t = 0; t < kKdaWyC; ++t) {
        float qv = 0.0f, kv = 0.0f;
        if (t < t_valid) {
            const size_t base = (size_t) (t0 + t) * DI + (size_t) h * 128 + tid;
            qv = q_raw[base];
            kv = k_raw[base];
            g_acc += lb * dsigmoid((g1_raw[base] + db) * neg_a);
        }
        q_r[t] = qv;
        k_r[t] = kv;
        g_r[t] = g_acc;
        float sq = qv * qv, sk = kv * kv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
        }
        if (lane == 0) {
            sRedQ[t][warp] = sq;
            sRedK[t][warp] = sk;
        }
    }
    __syncthreads();

    // Fused L2 normalization of q and k (identical to kda_prep_kernel)
#pragma unroll
    for (int t = 0; t < kKdaWyC; ++t) {
        const float rq = rsqrtf(sRedQ[t][0] + sRedQ[t][1] + sRedQ[t][2] + sRedQ[t][3] + 1e-6f);
        const float rk = rsqrtf(sRedK[t][0] + sRedK[t][1] + sRedK[t][2] + sRedK[t][3] + 1e-6f);
        q_r[t] *= rq;
        k_r[t] *= rk;
    }

    uint8_t* base_out = scratch + ((size_t) ch * n_head + h) * kKdaWyChunkBytes;
    __half* gKd = reinterpret_cast<__half*>(base_out + kKdaWyOffKd);
    __half* gQd = reinterpret_cast<__half*>(base_out + kKdaWyOffQd);
    __half* gKe = reinterpret_cast<__half*>(base_out + kKdaWyOffKe);
    __half* gTi = reinterpret_cast<__half*>(base_out + kKdaWyOffTi);
    __half* gLq = reinterpret_cast<__half*>(base_out + kKdaWyOffLq);
    float* gEe  = reinterpret_cast<float*>(base_out + kKdaWyOffEe);
    float* gSti = reinterpret_cast<float*>(base_out + kKdaWyOffSti);

    const float g_end = g_r[kKdaWyC - 1];
    gEe[tid] = __expf(g_end);
#pragma unroll
    for (int t = 0; t < kKdaWyC; ++t) {
        const float eg = __expf(g_r[t]);
        const float ee = __expf(g_end - g_r[t]);
        gKd[t * 128 + tid] = __float2half_rn(eg * k_r[t]);
        gQd[t * 128 + tid] = __float2half_rn(eg * q_r[t]);
        gKe[t * 128 + tid] = __float2half_rn(ee * k_r[t]);
    }

    // Helper: 16x16x8 TF32 WMMA with hardware round-to-nearest-even across 8 K-steps (64 dims)
    auto tf32_dot64 = [](const float* pA, const float* pB, int k_off,
                         wmma::fragment<wmma::accumulator, 16, 16, 8, float>& acc) {
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, pA + k_off + ks * 8, 132);
            wmma::load_matrix_sync(fb, pB + k_off + ks * 8, 132);
#pragma unroll
            for (int t = 0; t < fa.num_elements; ++t) fa.x[t] = wmma::__float_to_tf32(fa.x[t]);
#pragma unroll
            for (int t = 0; t < fb.num_elements; ++t) fb.x[t] = wmma::__float_to_tf32(fb.x[t]);
            wmma::mma_sync(acc, fa, fb, acc);
        }
    };

    // Pass A1: Diagonal 16x16 blocks of M = K @ K^T (split-K across all 4 warps; upper triangle of sM holds partial)
    const float g_mid0 = g_r[7];
    const float g_mid1 = g_r[23];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        sX[t * 132 + tid] = __expf(g_r[t] - g_mid0) * k_r[t];
        sY[t * 132 + tid] = __expf(g_mid0 - g_r[t]) * k_r[t];
    }
#pragma unroll
    for (int t = 16; t < 32; ++t) {
        sX[t * 132 + tid] = __expf(g_r[t] - g_mid1) * k_r[t];
        sY[t * 132 + tid] = __expf(g_mid1 - g_r[t]) * k_r[t];
    }
    __syncthreads();
    {
        const int blk = (warp >= 2) ? 16 : 0;
        const int k_off = (warp & 1) ? 64 : 0;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        tf32_dot64(sX + blk * 132, sY + blk * 132, k_off, acc);
        // k_off==0 stores directly into diagonal of sM; k_off==64 stores into dead sL (0,16)/(16,0) scratch
        float* dst = (k_off == 0) ? (sM + blk * 32 + blk)
                                  : (sL + (blk == 0 ? 16 : 16 * 32));
        wmma::store_matrix_sync(dst, acc, 32, wmma::mem_row_major);
    }
    __syncthreads();
    // Sum split-K halves into sM(0,0) and sM(1,1), and simultaneously fill sX with ep * q (sY still holds em * k!)
    for (int idx = tid; idx < 256; idx += 128) {
        const int r = idx >> 4, c = idx & 15;
        sM[r * 32 + c] += sL[r * 32 + (16 + c)];
        sM[(16 + r) * 32 + (16 + c)] += sL[(16 + r) * 32 + c];
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) sX[t * 132 + tid] = __expf(g_r[t] - g_mid0) * q_r[t];
#pragma unroll
    for (int t = 16; t < 32; ++t) sX[t * 132 + tid] = __expf(g_r[t] - g_mid1) * q_r[t];
    __syncthreads();

    // Pass A2: Diagonal 16x16 blocks of L_QK = Q @ K^T (split-K across all 4 warps; upper-right of sM is scratch)
    {
        const int blk = (warp >= 2) ? 16 : 0;
        const int k_off = (warp & 1) ? 64 : 0;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        tf32_dot64(sX + blk * 132, sY + blk * 132, k_off, acc);
        // k_off==0 -> sL(blk, blk); k_off==64 -> dead sM(0,16) for blk=0 and sM(16,0) for blk=16
        float* dst = (k_off == 0) ? (sL + blk * 32 + blk)
                                  : (sM + (blk == 0 ? 16 : 16 * 32));
        wmma::store_matrix_sync(dst, acc, 32, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 256; idx += 128) {
        const int r = idx >> 4, c = idx & 15;
        sL[r * 32 + c] += sM[r * 32 + (16 + c)];
        sL[(16 + r) * 32 + (16 + c)] += sM[(16 + r) * 32 + c];
    }

    // Pass B: Off-diagonal 16x16 block (1,0): t in [16..31], r in [0..15], shifted by g_ref = g_r[15] (all exp <= 1)
    // sX[0..15] = e_hi * k[16..31], sX[16..31] = e_hi * q[16..31], sY[0..15] = e_lo * k[0..15]
    const float g_ref = g_r[15];
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        const float e_hi = __expf(g_r[16 + u] - g_ref);
        const float e_lo = __expf(g_ref - g_r[u]);
        sX[u * 132 + tid]        = e_hi * k_r[16 + u];
        sX[(16 + u) * 132 + tid] = e_hi * q_r[16 + u];
        sY[u * 132 + tid]        = e_lo * k_r[u];
    }
    __syncthreads();
    {
        const bool is_q = (warp >= 2);
        const int k_off = (warp & 1) ? 64 : 0;
        const float* pA = sX + (is_q ? 16 * 132 : 0);
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        tf32_dot64(pA, sY, k_off, acc);
        // k_off==0 -> sM(16,0) / sL(16,0); k_off==64 -> dead upper-right sM(0,16) / sL(0,16)
        float* dst = (k_off == 0) ? ((is_q ? sL : sM) + 16 * 32)
                                  : ((is_q ? sL : sM) + 16);
        wmma::store_matrix_sync(dst, acc, 32, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 256; idx += 128) {
        const int r = idx >> 4, c = idx & 15;
        sM[(16 + r) * 32 + c] += sM[r * 32 + (16 + c)];
        sL[(16 + r) * 32 + c] += sL[r * 32 + (16 + c)];
    }
    __syncthreads();

    // Alias sAinv onto now-dead sX (16,896 B > 4,096 B)
    float* sAinv = sX;

    // Pass C: Store L_QK (lower incl. diag, |entry| <= 1 -> exact FP16) to global, form A = I + diag(beta)*strict_lower(M)
    for (int idx = tid; idx < 1024; idx += 128) {
        const int r = idx >> 5, c = idx & 31;
        gLq[idx] = __float2half_rn(c <= r ? sL[idx] : 0.0f);
        sM[idx] = (c < r) ? (sBeta[r] * sM[idx]) : ((c == r) ? 1.0f : 0.0f);
        sAinv[idx] = 0.0f;
    }
    __syncthreads();

    // Parallel inversion of diagonal 16x16 unit-lower-triangular blocks A00 (warp 0) and A11 (warp 1) in FP32
    if (warp < 2 && lane < 16) {
        const int off = warp * 16;
        const int c = lane;
        for (int r = 0; r < 16; ++r) {
            float v = (r == c) ? 1.0f : 0.0f;
            if (r > c) {
                for (int kk = c; kk < r; ++kk) v -= sM[(off + r) * 32 + (off + kk)] * sAinv[(off + kk) * 32 + (off + c)];
            }
            sAinv[(off + r) * 32 + (off + c)] = v;
            __syncwarp(0x0000ffffu);
        }
    }
    __syncthreads();

    // Off-diagonal block Ainv_10 = -A11^-1 * A10 * A00^-1 (reuse dead sL[0..255] as sTmp)
    for (int idx = tid; idx < 256; idx += 128) {
        const int r = idx >> 4, c = idx & 15;
        float acc = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) acc += sM[(16 + r) * 32 + kk] * sAinv[kk * 32 + c];
        sL[idx] = acc;
    }
    __syncthreads();
    for (int idx = tid; idx < 256; idx += 128) {
        const int r = idx >> 4, c = idx & 15;
        float acc = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) acc += sAinv[(16 + r) * 32 + (16 + kk)] * sL[kk * 16 + c];
        sAinv[(16 + r) * 32 + c] = -acc;
    }
    __syncthreads();

    // Compute dynamic scale_Ti for T_inv = A^-1 * diag(beta) so FP16 never overflows or loses subnormal precision
    float tmax = 0.0f;
    for (int idx = tid; idx < 1024; idx += 128) {
        const int r = idx >> 5, c = idx & 31;
        const float tv = (c <= r) ? (sAinv[idx] * sBeta[c]) : 0.0f;
        sL[idx] = tv;
        tmax = fmaxf(tmax, fabsf(tv));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
    if (lane == 0) sRedQ[0][warp] = tmax;
    __syncthreads();
    const float ti_amax = fmaxf(fmaxf(sRedQ[0][0], sRedQ[0][1]), fmaxf(sRedQ[0][2], sRedQ[0][3]));
    const float scale_ti = fmaxf(ti_amax * (1.0f / 1024.0f), 1e-12f);
    const float inv_scale_ti = 1.0f / scale_ti;
    if (tid == 0) *gSti = scale_ti;

    for (int idx = tid; idx < 1024; idx += 128) {
        gTi[idx] = __float2half_rn(sL[idx] * inv_scale_ti);
    }
#else
    (void) q_raw; (void) k_raw; (void) g1_raw; (void) dt_bias; (void) ssm_a; (void) lb;
    (void) beta_raw; (void) scratch; (void) n_head; (void) T;
#endif
}

// Dynamic SMEM size for kda_wy_state_kernel (kv_split=1, 512 threads = 16 warps, Dynamic-Scaled FP16):
//   sS_f16   : 128 * 136 * 2 = 34,816 B
//   sA       :  32 * 136 * 2 =  8,704 B
//   sD       :  32 * 136 * 2 =  8,704 B
//   sB       :  32 *  40 * 2 =  2,560 B
//   sW       :  32 * 128 * 4 = 16,384 B (also 16 warps x 256 floats)
//   sExp     : 128 *       4 =    512 B
//   sWarpMax :  16 *       4 =     64 B
//   Total    :                 71,744 B
constexpr int kKdaWyStateSmem = 71744;

__global__ void __launch_bounds__(512, 1)
kda_wy_state_kernel(const float* __restrict__ v, const float* __restrict__ g2_raw,
                    const float* __restrict__ norm_w, float eps,
                    float* __restrict__ state, const uint8_t* __restrict__ scratch,
                    __half* __restrict__ out16, int n_head, int T, int n_chunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int wid = tid >> 5;       // 0..15
    const int lane = tid & 31;      // 0..31
    const int r4 = wid >> 2;        // 0..3 (4x4 warp grid for 128x128 S)
    const int c4 = wid & 3;         // 0..3
    const int r2 = wid >> 3;        // 0..1 (2x8 warp grid for 32x128 W/Delta/O)
    const int c8 = wid & 7;         // 0..7
    const int DI = n_head * 128;

    extern __shared__ uint8_t smem_raw[];
    __half* sS_f16   = reinterpret_cast<__half*>(smem_raw);
    __half* sA       = reinterpret_cast<__half*>(smem_raw + 34816);
    __half* sD       = reinterpret_cast<__half*>(smem_raw + 34816 + 8704);
    __half* sB       = reinterpret_cast<__half*>(smem_raw + 34816 + 8704 + 8704);
    float*  sW       = reinterpret_cast<float*>(smem_raw + 34816 + 8704 + 8704 + 2560);
    float*  sExp     = reinterpret_cast<float*>(smem_raw + 34816 + 8704 + 8704 + 2560 + 16384);
    float*  sWarpMax = reinterpret_cast<float*>(smem_raw + 34816 + 8704 + 8704 + 2560 + 16384 + 512);

    float* Sh = state + (size_t) h * 128 * 128;
    const float4 nw = reinterpret_cast<const float4*>(norm_w)[lane];
    const float inv_sqrt_d = rsqrtf(128.0f);

    auto block_amax = [&](float local_max) -> float {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
        if (lane == 0) sWarpMax[wid] = local_max;
        __syncthreads();
        float m = sWarpMax[lane & 15];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        return m;
    };

    // Load initial FP32 state S[128][128] into register fragments (4 tiles = 32x32 per warp)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fragS[4];
    float init_max = 0.0f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            wmma::load_matrix_sync(fragS[r * 2 + c],
                                   Sh + (r4 * 32 + r * 16) * 128 + (c4 * 32 + c * 16),
                                   128, wmma::mem_row_major);
#pragma unroll
            for (int t = 0; t < fragS[r * 2 + c].num_elements; ++t)
                init_max = fmaxf(init_max, fabsf(fragS[r * 2 + c].x[t]));
        }
    }

    float scale_S = fmaxf(block_amax(init_max) * (1.0f / 1024.0f), 1e-12f);
    {
        const float inv_s = 1.0f / scale_S;
        const float4* Sh4 = reinterpret_cast<const float4*>(Sh);
        for (int idx4 = tid; idx4 < 4096; idx4 += 512) {
            const float4 f = Sh4[idx4];
            const int r = idx4 >> 5, c4i = idx4 & 31;
            const __half2 h01 = __floats2half2_rn(f.x * inv_s, f.y * inv_s);
            const __half2 h23 = __floats2half2_rn(f.z * inv_s, f.w * inv_s);
            uint2 u;
            __builtin_memcpy(&u.x, &h01, 4);
            __builtin_memcpy(&u.y, &h23, 4);
            *reinterpret_cast<uint2*>(&sS_f16[r * 136 + c4i * 4]) = u;
        }
    }

    float* myW = sW + wid * 256;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int t0 = ch * kKdaWyC;
        const uint8_t* base_in = scratch + ((size_t) ch * n_head + h) * kKdaWyChunkBytes;
        const uint4* gKd4 = reinterpret_cast<const uint4*>(base_in + kKdaWyOffKd);
        const uint4* gQd4 = reinterpret_cast<const uint4*>(base_in + kKdaWyOffQd);
        const uint4* gKe4 = reinterpret_cast<const uint4*>(base_in + kKdaWyOffKe);
        const uint4* gTi4 = reinterpret_cast<const uint4*>(base_in + kKdaWyOffTi);
        const uint4* gLq4 = reinterpret_cast<const uint4*>(base_in + kKdaWyOffLq);
        const float* gEe  = reinterpret_cast<const float*>(base_in + kKdaWyOffEe);
        const float scale_Ti = *reinterpret_cast<const float*>(base_in + kKdaWyOffSti);

        // 1. Load K_decay (512 uint4s = 1/thread) -> sA, T_inv (128 uint4s) -> sB
        {
            const int r = tid >> 4, c8i = tid & 15;
            *reinterpret_cast<uint4*>(&sA[r * 136 + c8i * 8]) = gKd4[tid];
        }
        if (tid < 128) {
            const int r = tid >> 2, c8i = tid & 3;
            *reinterpret_cast<uint4*>(&sB[r * 40 + c8i * 8]) = gTi4[tid];
        }
        __syncthreads();

        // 2. K_decay @ S_f16 * scale_S -> sW[32][128] (16 warps = 2x8 tiles, 1 tile per warp)
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sA[(r2 * 16) * 136 + ks * 16], 136);
                wmma::load_matrix_sync(fb, &sS_f16[(ks * 16) * 136 + c8 * 16], 136);
                wmma::mma_sync(acc, fa, fb, acc);
            }
#pragma unroll
            for (int t = 0; t < acc.num_elements; ++t) acc.x[t] *= scale_S;
            wmma::store_matrix_sync(&sW[(r2 * 16) * 128 + c8 * 16], acc, 128, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. W_rhs = V - (K_decay @ S) in FP32 -> dynamic scale_W -> sD (f16)
        float w_max = 0.0f;
        float4 wr_reg[2];
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx4 = tid + pass * 512;
            const int r = idx4 >> 5, col4 = idx4 & 31;
            const float4 wv = reinterpret_cast<const float4*>(sW)[idx4];
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t0 + r < T) {
                vv = reinterpret_cast<const float4*>(v + (size_t) (t0 + r) * DI + (size_t) h * 128)[col4];
            }
            const float4 d = make_float4(vv.x - wv.x, vv.y - wv.y, vv.z - wv.z, vv.w - wv.w);
            wr_reg[pass] = d;
            w_max = fmaxf(w_max, fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)), fmaxf(fabsf(d.z), fabsf(d.w))));
        }
        const float scale_W = fmaxf(block_amax(w_max) * (1.0f / 1024.0f), 1e-12f);
        const float inv_scale_W = 1.0f / scale_W;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx4 = tid + pass * 512;
            const int r = idx4 >> 5, col4 = idx4 & 31;
            const float4 d = wr_reg[pass];
            const __half2 h01 = __floats2half2_rn(d.x * inv_scale_W, d.y * inv_scale_W);
            const __half2 h23 = __floats2half2_rn(d.z * inv_scale_W, d.w * inv_scale_W);
            uint2 u;
            __builtin_memcpy(&u.x, &h01, 4);
            __builtin_memcpy(&u.y, &h23, 4);
            *reinterpret_cast<uint2*>(&sD[r * 136 + col4 * 4]) = u;
        }
        __syncthreads();

        // 4. Delta = T_inv @ W_rhs * (scale_Ti * scale_W) -> sW[32][128], track d_max in regs, overlap Q_decay -> sA
        float d_max = 0.0f;
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sB[(r2 * 16) * 40 + ks * 16], 40);
                wmma::load_matrix_sync(fb, &sD[(ks * 16) * 136 + c8 * 16], 136);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            const float sc = scale_Ti * scale_W;
#pragma unroll
            for (int t = 0; t < acc.num_elements; ++t) {
                acc.x[t] *= sc;
                d_max = fmaxf(d_max, fabsf(acc.x[t]));
            }
            wmma::store_matrix_sync(&sW[(r2 * 16) * 128 + c8 * 16], acc, 128, wmma::mem_row_major);
        }
        {
            const int r = tid >> 4, c8i = tid & 15;
            *reinterpret_cast<uint4*>(&sA[r * 136 + c8i * 8]) = gQd4[tid];
        }
        // Piggyback warp-max reduction onto the Step 4 barrier (zero extra __syncthreads!)
        const float scale_D = fmaxf(block_amax(d_max) * (1.0f / 1024.0f), 1e-12f);
        const float inv_scale_D = 1.0f / scale_D;

        // 5. Convert Delta (sW * inv_scale_D -> sD f16) and load L_QK -> sB
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx4 = tid + pass * 512;
            const int r = idx4 >> 5, col4 = idx4 & 31;
            const float4 dv = reinterpret_cast<const float4*>(sW)[idx4];
            const __half2 h01 = __floats2half2_rn(dv.x * inv_scale_D, dv.y * inv_scale_D);
            const __half2 h23 = __floats2half2_rn(dv.z * inv_scale_D, dv.w * inv_scale_D);
            uint2 u;
            __builtin_memcpy(&u.x, &h01, 4);
            __builtin_memcpy(&u.y, &h23, 4);
            *reinterpret_cast<uint2*>(&sD[r * 136 + col4 * 4]) = u;
        }
        if (tid < 128) {
            const int r = tid >> 2, c8i = tid & 3;
            *reinterpret_cast<uint4*>(&sB[r * 40 + c8i * 8]) = gLq4[tid];
        }
        __syncthreads();

        // 6. O = (Q_decay @ S_f16) * scale_S + (L_QK @ Delta_f16) * scale_D -> sW[32][128]
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> accQ;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> accL;
            wmma::fill_fragment(accQ, 0.0f);
            wmma::fill_fragment(accL, 0.0f);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sA[(r2 * 16) * 136 + ks * 16], 136);
                wmma::load_matrix_sync(fb, &sS_f16[(ks * 16) * 136 + c8 * 16], 136);
                wmma::mma_sync(accQ, fa, fb, accQ);
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sB[(r2 * 16) * 40 + ks * 16], 40);
                wmma::load_matrix_sync(fb, &sD[(ks * 16) * 136 + c8 * 16], 136);
                wmma::mma_sync(accL, fa, fb, accL);
            }
#pragma unroll
            for (int t = 0; t < accQ.num_elements; ++t) accQ.x[t] = accQ.x[t] * scale_S + accL.x[t] * scale_D;
            wmma::store_matrix_sync(&sW[(r2 * 16) * 128 + c8 * 16], accQ, 128, wmma::mem_row_major);
        }
        __syncthreads();

        // 7. Fused kda_out (RMS norm * norm_w * sigmoid(g2) -> out16) + load K_end -> sA, exp_end -> sExp
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int r = wid + rp * 16;
            if (t0 + r < T) {
                const float4 ov = reinterpret_cast<const float4*>(sW + r * 128)[lane];
                const float o0 = ov.x * inv_sqrt_d;
                const float o1 = ov.y * inv_sqrt_d;
                const float o2 = ov.z * inv_sqrt_d;
                const float o3 = ov.w * inv_sqrt_d;
                float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
                const float inv = rsqrtf(ss / 128.0f + eps);
                const size_t base4 = ((size_t) (t0 + r) * n_head + h) * 32 + lane;
                const float4 gv = reinterpret_cast<const float4*>(g2_raw)[base4];
                const __half2 h01 = __floats2half2_rn(o0 * inv * nw.x * dsigmoid(gv.x), o1 * inv * nw.y * dsigmoid(gv.y));
                const __half2 h23 = __floats2half2_rn(o2 * inv * nw.z * dsigmoid(gv.z), o3 * inv * nw.w * dsigmoid(gv.w));
                uint2 u;
                __builtin_memcpy(&u.x, &h01, 4);
                __builtin_memcpy(&u.y, &h23, 4);
                reinterpret_cast<uint2*>(out16)[base4] = u;
            }
        }
        {
            const int r = tid >> 4, c8i = tid & 15;
            *reinterpret_cast<uint4*>(&sA[r * 136 + c8i * 8]) = gKe4[tid];
        }
        if (tid < 128) sExp[tid] = gEe[tid];
        __syncthreads();

        // 8. S = diag(exp_end) * S + (K_end^T @ Delta_f16) * scale_D in FP32, then rescale sS_f16 for next chunk
        const bool more = (ch + 1 < n_chunks);
        float s_max = 0.0f;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> dS;
                wmma::fill_fragment(dS, 0.0f);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                    wmma::load_matrix_sync(fa, &sA[(ks * 16) * 136 + r4 * 32 + r * 16], 136);
                    wmma::load_matrix_sync(fb, &sD[(ks * 16) * 136 + c4 * 32 + c * 16], 136);
                    wmma::mma_sync(dS, fa, fb, dS);
                }
                wmma::store_matrix_sync(myW, fragS[r * 2 + c], 16, wmma::mem_row_major);
                __syncwarp();
#pragma unroll
                for (int idx = lane; idx < 256; idx += 32) {
                    const int rr = idx >> 4;
                    myW[idx] *= sExp[r4 * 32 + r * 16 + rr];
                }
                __syncwarp();
                wmma::load_matrix_sync(fragS[r * 2 + c], myW, 16, wmma::mem_row_major);
#pragma unroll
                for (int t = 0; t < fragS[r * 2 + c].num_elements; ++t) {
                    const float nv = fragS[r * 2 + c].x[t] + dS.x[t] * scale_D;
                    fragS[r * 2 + c].x[t] = nv;
                    if (more) s_max = fmaxf(s_max, fabsf(nv));
                }
            }
        }
        if (more) {
            scale_S = fmaxf(block_amax(s_max) * (1.0f / 1024.0f), 1e-12f);
            const float inv_s = 1.0f / scale_S;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    wmma::store_matrix_sync(myW, fragS[r * 2 + c], 16, wmma::mem_row_major);
                    __syncwarp();
                    const int rbase = r4 * 32 + r * 16;
                    const int cbase = c4 * 32 + c * 16;
#pragma unroll
                    for (int idx = lane; idx < 256; idx += 32) {
                        const int rr = idx >> 4, cc = idx & 15;
                        sS_f16[(rbase + rr) * 136 + (cbase + cc)] = __float2half_rn(myW[idx] * inv_s);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Store final FP32 state back to global
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            wmma::store_matrix_sync(Sh + (r4 * 32 + r * 16) * 128 + (c4 * 32 + c * 16),
                                    fragS[r * 2 + c], 128, wmma::mem_row_major);
        }
    }
#else
    (void) v; (void) g2_raw; (void) norm_w; (void) eps; (void) state;
    (void) scratch; (void) out16; (void) n_head; (void) T; (void) n_chunks;
#endif
}
