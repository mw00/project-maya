// Project Maya - qwen4moe
//
// gpu/q4k_fitq_imma.h - Fast sm_80+ IMMA A8 FITQ kernels (repack, fused FWHT+int8 input quant, decode/verify
// m16n8k32.u8.s8 with atomic split-K last-arriver epilogue, and double-buffered cp.async prompt GEMM for dense
// and grouped routed experts). Uses only q4_gpu.h primitives (no raw CUDA/HIP calls, no __global__).
//
// Payload layout after q4k_fitq_repack:
//   Warp tile = 128 rows x 64 cols = 8 x 4 file tiles (16x16 each).
//   [N / 128][K / 64][W / 4][32 lanes of uint4], exact same byte count as file order when N % 128 == 0 && K % 64 == 0.
//   Lane (g, t) = 4 * g + t holds file tile (8 * bi + g, 4 * bj + t).
#pragma once

#include "q4k_fitq.h"

constexpr int q4kf_imma_nt        = 128;   // 4 warps per CTA for MV and 128x64 GEMM
constexpr int q4kf_imma_nt256     = 256;   // 8 warps per CTA for 128x128 dense prompt GEMM
constexpr int q4kf_imma_wpc       = 4;
constexpr int q4kf_imma_rstr      = 128;
constexpr int q4kf_imma_ck        = 64;    // prompt GEMM K-chunk (1 warp-tile = 64 cols)
constexpr int q4kf_imma_tok       = 64;    // 4-warp prompt GEMM token tile
constexpr int q4kf_imma_tok256    = 128;   // 8-warp dense prompt GEMM token tile
constexpr int q4kf_imma_kc        = q4kf_imma_ck / 32;  // 2
constexpr int q4kf_imma_a_bytes   = 128 * q4kf_imma_ck;                    //  8192 B
constexpr int q4kf_imma_b_bytes   = q4kf_imma_tok * q4kf_imma_ck;          //  4096 B
constexpr int q4kf_imma_b256_bytes = q4kf_imma_tok256 * q4kf_imma_ck;      //  8192 B
constexpr size_t q4kf_imma_gemm_lds    = (size_t) (2 * q4kf_imma_a_bytes + 2 * q4kf_imma_b_bytes);     // 24576 B = 24 KiB
constexpr size_t q4kf_imma_gemm256_lds = (size_t) (2 * q4kf_imma_a_bytes + 2 * q4kf_imma_b256_bytes + 2 * 8192);  // 49152 B = 48 KiB

constexpr size_t q4kf_imma_gemm256_lds_of(int code) {
    // 2*sA(16K) + 2*sB(16K) + 2*sW(12K packed / 16K plain8) = 44 KiB / 48 KiB (2 CTAs/SM <= 100 KiB, 1 barrier/K-step!)
    return code < 0 ? (size_t) 49152u : (size_t) 45056u;
}

constexpr size_t q4kf_imma_mv_lds(int nt_tiles) {
    return (size_t) q4kf_imma_wpc * 8u * (size_t) nt_tiles * (size_t) q4kf_imma_rstr * sizeof(int) + 16u;
}

Q4_DEV float q4kf_fneg_if(float x, uint32_t bit) {
    return q4_as_f32(q4_as_u32(x) ^ (bit << 31));
}

// ================================================================================================================
// 1. Load-time in-place slab repack (file order -> warp-tile IMMA order) and fast uint4 copy

template <int NT>
Q4_DEV void q4k_fitq_repack_packed(const q4_item & it, const uint32_t * src, uint32_t * dst, int n_slabs, int K,
                                   int W) {
    const int      kt    = K / 64;
    const int      kt16  = K / 16;
    const int      wch   = W / 4;
    const uint64_t total = (uint64_t) n_slabs * (uint64_t) kt * (uint64_t) wch * 32u;
    const uint64_t step  = (uint64_t) it.nbx() * (uint64_t) NT;
    for (uint64_t o = (uint64_t) it.bx() * (uint64_t) NT + (uint64_t) it.tid(); o < total; o += step) {
        const int      lane = (int) (o & 31u);
        const uint64_t t0   = o >> 5;
        const int      c    = (int) (t0 % (uint64_t) wch);
        const uint64_t wt   = t0 / (uint64_t) wch;
        const int      bi   = (int) (wt / (uint64_t) kt);
        const int      bj   = (int) (wt % (uint64_t) kt);
        const int      i    = 8 * bi + (lane >> 2);
        const int      j    = 4 * bj + (lane & 3);
        const uint32_t * p  = src + ((uint64_t) i * (uint64_t) kt16 + (uint64_t) j) * (uint64_t) W + (uint64_t) (4 * c);
        q4_st_u4(dst + o * 4u, q4_u4{ p[0], p[1], p[2], p[3] });
    }
}

template <int NT>
Q4_DEV void q4k_fitq_repack_plain8(const q4_item & it, const uint8_t * src, uint32_t * dst, int n_slabs, int K) {
    const int      kt    = K / 64;
    const int      wch   = 16;
    const uint64_t total = (uint64_t) n_slabs * (uint64_t) kt * (uint64_t) wch * 32u;
    const uint64_t step  = (uint64_t) it.nbx() * (uint64_t) NT;
    for (uint64_t o = (uint64_t) it.bx() * (uint64_t) NT + (uint64_t) it.tid(); o < total; o += step) {
        const int      lane = (int) (o & 31u);
        const uint64_t t0   = o >> 5;
        const int      c    = (int) (t0 & 15u);
        const uint64_t wt   = t0 >> 4;
        const int      bi   = (int) (wt / (uint64_t) kt);
        const int      bj   = (int) (wt % (uint64_t) kt);
        const int      i    = 8 * bi + (lane >> 2);
        const int      j    = 4 * bj + (lane & 3);
        const uint8_t * p   = src + (uint64_t) (16 * i + c) * (uint64_t) K + (uint64_t) (16 * j);
        q4_st_u4(dst + o * 4u, q4_ld_u4(p));
    }
}

template <int NT>
Q4_DEV void q4k_fitq_copy_u4(const q4_item & it, const uint32_t * src, uint32_t * dst, uint64_t n_u4) {
    const uint64_t step = (uint64_t) it.nbx() * (uint64_t) NT;
    for (uint64_t o = (uint64_t) it.bx() * (uint64_t) NT + (uint64_t) it.tid(); o < n_u4; o += step) {
        q4_st_u4(dst + o * 4u, q4_ld_u4(src + o * 4u));
    }
}

// ================================================================================================================
// 2. Fused FWHT + int8 activation quantization (produces xq[T][K], xamax[T], xsum[T])

struct q4a_fitq_rot_a8 {
    const float *    x        = nullptr;
    int32_t          ldx      = 0;
    const int32_t *  cols     = nullptr;  // column t reads x row cols[t] (else t)
    const int32_t *  perm     = nullptr;  // stored input k reads view input perm[k] (else k)
    const uint32_t * signs    = nullptr;  // [n_signs][K / 32] (rot > 1)
    const int32_t *  col_sign = nullptr;  // grouped: column t takes sign vector col_sign[t]
    int8_t *         xq       = nullptr;  // [T][K]
    float *          xamax    = nullptr;  // [T]
    int32_t *        xsum     = nullptr;  // [T]
    int32_t          K        = 0;
    int32_t          rot      = 1;
    int32_t          T         = 0;
    const int32_t *  d_n_rows  = nullptr;  // optional device [1]: skip row >= d_n_rows[0]
    bool             swiglu_in = false;    // when true on K=512: fused silu(x[0..511])*x[512..1023]
    bool             in_bf16   = false;    // when true on K=512: x holds compact BF16 rows
};

Q4_DEV void q4kf_st_u2(void * p, uint32_t x, uint32_t y) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    *reinterpret_cast<uint2 *>(p) = make_uint2(x, y);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<uint2 *>(p) = make_uint2(x, y);
#else
    const uint32_t tmp[2] = { x, y };
    memcpy(p, tmp, sizeof(tmp));
#endif
}

Q4_DEV uint32_t q4kf_pack_i8x4(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
    return q4_byte_perm(q4_byte_perm(q0, q1, 0x0040u), q4_byte_perm(q2, q3, 0x0040u), 0x5410u);
}

// Fast specialized rot_a8 for K == 2048, rot == 2048 (gate_up experts & most dense layers):
// NT = 256 (8 warps), E = 8/thread, in-reg h=1,2,4 -> warp-shfl h=8..128 -> 1-sync fwht_hi h=256..1024.
// lds: 2048 * 4 + 128 = 8320 bytes.
template <int NT>
Q4_DEV void q4k_fitq_rot_a8_2048(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
#if defined(Q4_CUDA_MMA_SM80)
    static_assert(NT == 256, "rot_a8_2048: 256 threads");
    float *       sm   = reinterpret_cast<float *>(lds);         // [2048]
    float *       r_mx = sm + 2048;                              // [8]
    int32_t *     r_sm = reinterpret_cast<int32_t *>(r_mx + 8);  // [8]
    const int     row  = it.bx();
    if (a.d_n_rows != nullptr && row >= a.d_n_rows[0]) {
        return;
    }
    const int     tid  = it.tid();
    const int     lane = q4_lane(it);
    const int     w    = q4_warp_id(it);
    const int     ct   = a.cols != nullptr ? a.cols[row] : row;
    const float * xr   = a.x + (int64_t) ct * a.ldx;
    const int     base = tid * 8;
    float         x[8];
    if (a.swiglu_in && a.perm == nullptr) {
        const q4_f4 g0 = q4_ld_f4(xr + base);
        const q4_f4 g1 = q4_ld_f4(xr + base + 4);
        const q4_f4 u0 = q4_ld_f4(xr + 512 + base);
        const q4_f4 u1 = q4_ld_f4(xr + 512 + base + 4);
        x[0] = g0.x * q4_sigmoid_fast(g0.x) * u0.x;
        x[1] = g0.y * q4_sigmoid_fast(g0.y) * u0.y;
        x[2] = g0.z * q4_sigmoid_fast(g0.z) * u0.z;
        x[3] = g0.w * q4_sigmoid_fast(g0.w) * u0.w;
        x[4] = g1.x * q4_sigmoid_fast(g1.x) * u1.x;
        x[5] = g1.y * q4_sigmoid_fast(g1.y) * u1.y;
        x[6] = g1.z * q4_sigmoid_fast(g1.z) * u1.z;
        x[7] = g1.w * q4_sigmoid_fast(g1.w) * u1.w;
    } else if (a.perm == nullptr) {
        const q4_f4 f0 = q4_ld_f4(xr + base);
        const q4_f4 f1 = q4_ld_f4(xr + base + 4);
        x[0] = f0.x; x[1] = f0.y; x[2] = f0.z; x[3] = f0.w;
        x[4] = f1.x; x[5] = f1.y; x[6] = f1.z; x[7] = f1.w;
    } else {
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            x[j] = xr[a.perm[base + j]];
        }
    }
    if (a.signs != nullptr) {
        const uint32_t * sg   = a.col_sign != nullptr ? (a.signs + (int64_t) a.col_sign[row] * 64) : a.signs;
        const uint32_t   bits = sg[tid >> 2] >> ((tid & 3) * 8);
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            x[j] = q4kf_fneg_if(x[j], (bits >> j) & 1u);
        }
    }
    Q4_UNROLL
    for (int h = 1; h < 8; h <<= 1) {
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            if ((j & h) == 0) {
                const float u = x[j], v = x[j + h];
                x[j]     = u + v;
                x[j + h] = u - v;
            }
        }
    }
    Q4_UNROLL
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            const float y = q4_shfl_xor(it, x[j], dl);
            x[j]          = y + q4kf_fneg_if(x[j], up);
        }
    }
    q4_st_f4(sm + base, q4_f4{ x[0], x[1], x[2], x[3] });
    q4_st_f4(sm + base + 4, q4_f4{ x[4], x[5], x[6], x[7] });
    q4_sync(it);
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        x[k] = sm[k * 256 + tid];
    }
    Q4_UNROLL
    for (int h = 1; h < 8; h <<= 1) {
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            if ((k & h) == 0) {
                const float u = x[k], v = x[k + h];
                x[k]     = u + v;
                x[k + h] = u - v;
            }
        }
    }
    float m = 0.0f;
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        const float ab = fabsf(x[k]);
        m              = fmaxf(m, ab == ab ? ab : q4_as_f32(0x7F800000u));
    }
    m = q4_warp_max(it, m);
    if (lane == 0) {
        r_mx[w] = m;
    }
    q4_sync(it);
    float amax = r_mx[0];
    Q4_UNROLL
    for (int i = 1; i < 8; ++i) {
        amax = fmaxf(amax, r_mx[i]);
    }
    const bool  bad = (amax == q4_as_f32(0x7F800000u));
    const float sc  = (amax > 0.0f && !bad) ? (127.0f / amax) : 0.0f;
    int8_t *    dst = a.xq + (int64_t) row * 2048 + tid;
    int         sum = 0;
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        const uint32_t q  = q4_f2i8_bias((bad ? 0.0f : x[k]) * sc);
        const int8_t   qi = (int8_t) (q & 255u);
        sum += (int) qi;
        dst[k * 256] = qi;
    }
    sum = q4_warp_sum_i32(it, sum);
    if (lane == 0) {
        r_sm[w] = sum;
    }
    q4_sync(it);
    if (tid == 0) {
        int tot = 0;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            tot += r_sm[i];
        }
        a.xamax[row] = bad ? q4_as_f32(0x7FFFFFFFu) : amax;
        a.xsum[row]  = tot;
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}

// Fast specialized rot_a8 for K == 512, rot == 512 (routed expert down_exps & down_sh):
// NT = 64 (2 warps), E = 8/thread, in-reg h=1,2,4 -> warp-shfl h=8..128 -> 1-sync h=256.
// lds: 512 * 4 + 64 = 2112 bytes.
template <int NT>
Q4_DEV void q4k_fitq_rot_a8_512(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
#if defined(Q4_CUDA_MMA_SM80)
    static_assert(NT == 64, "rot_a8_512: 64 threads");
    float *       sm   = reinterpret_cast<float *>(lds);         // [512]
    float *       r_mx = sm + 512;                               // [2]
    int32_t *     r_sm = reinterpret_cast<int32_t *>(r_mx + 4);  // [2]
    const int     row  = it.bx();
    if (a.d_n_rows != nullptr && row >= a.d_n_rows[0]) {
        return;
    }
    const int     tid  = it.tid();
    const int     lane = q4_lane(it);
    const int     w    = q4_warp_id(it);
    const int     ct   = a.cols != nullptr ? a.cols[row] : row;
    const float * xr   = a.x + (int64_t) ct * a.ldx;
    const int     base = tid * 8;
    float         x[8];
    if (a.swiglu_in && a.perm == nullptr) {
        const q4_f4 g0 = q4_ld_f4(xr + base);
        const q4_f4 g1 = q4_ld_f4(xr + base + 4);
        const q4_f4 u0 = q4_ld_f4(xr + 512 + base);
        const q4_f4 u1 = q4_ld_f4(xr + 512 + base + 4);
        x[0] = g0.x * q4_sigmoid_fast(g0.x) * u0.x;
        x[1] = g0.y * q4_sigmoid_fast(g0.y) * u0.y;
        x[2] = g0.z * q4_sigmoid_fast(g0.z) * u0.z;
        x[3] = g0.w * q4_sigmoid_fast(g0.w) * u0.w;
        x[4] = g1.x * q4_sigmoid_fast(g1.x) * u1.x;
        x[5] = g1.y * q4_sigmoid_fast(g1.y) * u1.y;
        x[6] = g1.z * q4_sigmoid_fast(g1.z) * u1.z;
        x[7] = g1.w * q4_sigmoid_fast(g1.w) * u1.w;
    } else if (a.perm == nullptr) {
        const q4_f4 f0 = q4_ld_f4(xr + base);
        const q4_f4 f1 = q4_ld_f4(xr + base + 4);
        x[0] = f0.x; x[1] = f0.y; x[2] = f0.z; x[3] = f0.w;
        x[4] = f1.x; x[5] = f1.y; x[6] = f1.z; x[7] = f1.w;
    } else {
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            x[j] = xr[a.perm[base + j]];
        }
    }
    if (a.signs != nullptr) {
        const uint32_t * sg   = a.col_sign != nullptr ? (a.signs + (int64_t) a.col_sign[row] * 16) : a.signs;
        const uint32_t   bits = sg[tid >> 2] >> ((tid & 3) * 8);
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            x[j] = q4kf_fneg_if(x[j], (bits >> j) & 1u);
        }
    }
    Q4_UNROLL
    for (int h = 1; h < 8; h <<= 1) {
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            if ((j & h) == 0) {
                const float u = x[j], v = x[j + h];
                x[j]     = u + v;
                x[j + h] = u - v;
            }
        }
    }
    Q4_UNROLL
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            const float y = q4_shfl_xor(it, x[j], dl);
            x[j]          = y + q4kf_fneg_if(x[j], up);
        }
    }
    q4_st_f4(sm + base, q4_f4{ x[0], x[1], x[2], x[3] });
    q4_st_f4(sm + base + 4, q4_f4{ x[4], x[5], x[6], x[7] });
    q4_sync(it);
    const int   other = (tid ^ 32) * 8;
    const q4_f4 y0    = q4_ld_f4(sm + other);
    const q4_f4 y1    = q4_ld_f4(sm + other + 4);
    const float yy[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
    const bool  hi    = (w != 0);
    float       m     = 0.0f;
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) {
        x[j]           = hi ? (yy[j] - x[j]) : (x[j] + yy[j]);
        const float ab = fabsf(x[j]);
        m              = fmaxf(m, ab == ab ? ab : q4_as_f32(0x7F800000u));
    }
    m = q4_warp_max(it, m);
    if (lane == 0) {
        r_mx[w] = m;
    }
    q4_sync(it);
    const float amax = fmaxf(r_mx[0], r_mx[1]);
    const bool  bad  = (amax == q4_as_f32(0x7F800000u));
    const float sc   = (amax > 0.0f && !bad) ? (127.0f / amax) : 0.0f;
    uint32_t *  dst  = reinterpret_cast<uint32_t *>(a.xq + (int64_t) row * 512 + base);
    int         sum  = 0;
    Q4_UNROLL
    for (int g = 0; g < 2; ++g) {
        uint32_t q[4];
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            q[i] = q4_f2i8_bias((bad ? 0.0f : x[4 * g + i]) * sc);
            sum += (int) (int8_t) (q[i] & 255u);
        }
        dst[g] = q4kf_pack_i8x4(q[0], q[1], q[2], q[3]);
    }
    sum = q4_warp_sum_i32(it, sum);
    if (lane == 0) {
        r_sm[w] = sum;
    }
    q4_sync(it);
    if (tid == 0) {
        a.xamax[row] = bad ? q4_as_f32(0x7FFFFFFFu) : amax;
        a.xsum[row]  = r_sm[0] + r_sm[1];
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}

// Zero-smem, zero-barrier 1-warp-per-row rot_a8 for K == 512, rot == 512, perm == nullptr:
// NT = 256 (8 warps = 8 rows/CTA, grid = ceil(T / 8)), coalesced index idx = j*128 + lane*4 + q (j=0..3, q=0..3).
// Exact stage order: in-reg b0..b1 -> 5 warp-shfl b2..b6 -> in-reg b7..b8 -> warp amax/xsum -> coalesced uint32 store.
template <int NT, bool IN_BF16 = false>
Q4_DEV void q4k_fitq_rot_a8_512_warp(const q4_item & it, const q4a_fitq_rot_a8 & a) {
#if defined(Q4_CUDA_MMA_SM80)
    static_assert(NT == 32 || NT == 256, "rot_a8_512_warp: 32 or 256 threads");
    constexpr int WPB = NT / 32;
    const int     row = it.bx() * WPB + q4_warp_id(it);
    if (row >= a.T || (a.d_n_rows != nullptr && row >= a.d_n_rows[0])) {
        return;
    }
    const int lane = q4_lane(it);
    const int ct   = a.cols != nullptr ? a.cols[row] : row;
    float     x[4][4];
    if constexpr (IN_BF16) {
        const uint16_t * xr = reinterpret_cast<const uint16_t *>(a.x) + (int64_t) ct * a.ldx;
        if (a.swiglu_in) {
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int   base = j * 128 + lane * 4;
                const q4_u2 g    = q4_ld_u2(xr + base);
                const q4_u2 u    = q4_ld_u2(xr + 512 + base);
                const float g0 = q4_bf16_lo(g.x), g1 = q4_bf16_hi(g.x), g2 = q4_bf16_lo(g.y), g3 = q4_bf16_hi(g.y);
                x[j][0] = g0 * q4_sigmoid_fast(g0) * q4_bf16_lo(u.x);
                x[j][1] = g1 * q4_sigmoid_fast(g1) * q4_bf16_hi(u.x);
                x[j][2] = g2 * q4_sigmoid_fast(g2) * q4_bf16_lo(u.y);
                x[j][3] = g3 * q4_sigmoid_fast(g3) * q4_bf16_hi(u.y);
            }
        } else {
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const q4_u2 f = q4_ld_u2(xr + j * 128 + lane * 4);
                x[j][0] = q4_bf16_lo(f.x);
                x[j][1] = q4_bf16_hi(f.x);
                x[j][2] = q4_bf16_lo(f.y);
                x[j][3] = q4_bf16_hi(f.y);
            }
        }
    } else {
        const float * xr = a.x + (int64_t) ct * a.ldx;
        if (a.swiglu_in) {
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int   base = j * 128 + lane * 4;
                const q4_f4 g    = q4_ld_f4(xr + base);
                const q4_f4 u    = q4_ld_f4(xr + 512 + base);
                x[j][0] = g.x * q4_sigmoid_fast(g.x) * u.x;
                x[j][1] = g.y * q4_sigmoid_fast(g.y) * u.y;
                x[j][2] = g.z * q4_sigmoid_fast(g.z) * u.z;
                x[j][3] = g.w * q4_sigmoid_fast(g.w) * u.w;
            }
        } else {
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const q4_f4 f = q4_ld_f4(xr + j * 128 + lane * 4);
                x[j][0] = f.x;
                x[j][1] = f.y;
                x[j][2] = f.z;
                x[j][3] = f.w;
            }
        }
    }
    if (a.signs != nullptr) {
        const uint32_t * sg   = a.col_sign != nullptr ? (a.signs + (int64_t) a.col_sign[row] * 16) : a.signs;
        const int        shft = (lane & 7) * 4;
        const int        w0   = lane >> 3;
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            const uint32_t bits = sg[j * 4 + w0] >> shft;
            x[j][0]             = q4kf_fneg_if(x[j][0], (bits >> 0) & 1u);
            x[j][1]             = q4kf_fneg_if(x[j][1], (bits >> 1) & 1u);
            x[j][2]             = q4kf_fneg_if(x[j][2], (bits >> 2) & 1u);
            x[j][3]             = q4kf_fneg_if(x[j][3], (bits >> 3) & 1u);
        }
    }
    // Bits 0..1 (in-register on q)
    Q4_UNROLL
    for (int j = 0; j < 4; ++j) {
        float a0 = x[j][0], a1 = x[j][1], a2 = x[j][2], a3 = x[j][3];
        float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
        x[j][0] = b0 + b2;
        x[j][2] = b0 - b2;
        x[j][1] = b1 + b3;
        x[j][3] = b1 - b3;
    }
    // Bits 2..6 (warp shuffles across lane)
    Q4_UNROLL
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {
                const float y = q4_shfl_xor(it, x[j][q], dl);
                x[j][q]       = y + q4kf_fneg_if(x[j][q], up);
            }
        }
    }
    // Bits 7..8 (in-register on j) + local amax
    float m = 0.0f;
    Q4_UNROLL
    for (int q = 0; q < 4; ++q) {
        float a0 = x[0][q], a1 = x[1][q], a2 = x[2][q], a3 = x[3][q];
        float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
        float c0 = b0 + b2, c2 = b0 - b2, c1 = b1 + b3, c3 = b1 - b3;
        x[0][q] = c0; x[1][q] = c1; x[2][q] = c2; x[3][q] = c3;
        const float ab0 = fabsf(c0), ab1 = fabsf(c1), ab2 = fabsf(c2), ab3 = fabsf(c3);
        m = fmaxf(m, ab0 == ab0 ? ab0 : q4_as_f32(0x7F800000u));
        m = fmaxf(m, ab1 == ab1 ? ab1 : q4_as_f32(0x7F800000u));
        m = fmaxf(m, ab2 == ab2 ? ab2 : q4_as_f32(0x7F800000u));
        m = fmaxf(m, ab3 == ab3 ? ab3 : q4_as_f32(0x7F800000u));
    }
    const float amax = q4_warp_max(it, m);
    const bool  bad  = (amax == q4_as_f32(0x7F800000u));
    const float sc   = (amax > 0.0f && !bad) ? (127.0f / amax) : 0.0f;
    uint32_t *  dst  = reinterpret_cast<uint32_t *>(a.xq + (int64_t) row * 512);
    int         sum  = 0;
    Q4_UNROLL
    for (int j = 0; j < 4; ++j) {
        const uint32_t q0 = q4_f2i8_bias((bad ? 0.0f : x[j][0]) * sc);
        const uint32_t q1 = q4_f2i8_bias((bad ? 0.0f : x[j][1]) * sc);
        const uint32_t q2 = q4_f2i8_bias((bad ? 0.0f : x[j][2]) * sc);
        const uint32_t q3 = q4_f2i8_bias((bad ? 0.0f : x[j][3]) * sc);
        sum += (int) (int8_t) (q0 & 255u) + (int) (int8_t) (q1 & 255u) + (int) (int8_t) (q2 & 255u) +
               (int) (int8_t) (q3 & 255u);
        dst[j * 32 + lane] = q4kf_pack_i8x4(q0, q1, q2, q3);
    }
    sum = q4_warp_sum_i32(it, sum);
    if (lane == 0) {
        a.xamax[row] = bad ? q4_as_f32(0x7FFFFFFFu) : amax;
        a.xsum[row]  = sum;
    }
#else
    (void) it; (void) a;
#endif
}

// Fast specialized rot_a8 for K == 4096, rot == 4096 (o_proj & ssm_out):
// NT = 256 (8 warps), E = 16/thread, in-reg h=1..8 -> warp-shfl h=16..256 -> 1-sync fwht_hi h=512..2048.
// lds: 4096 * 4 + 128 = 16512 bytes.
template <int NT, bool IN_BF16 = false>
Q4_DEV void q4k_fitq_rot_a8_4096(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
#if defined(Q4_CUDA_MMA_SM80)
    static_assert(NT == 256, "rot_a8_4096: 256 threads");
    float *       sm   = reinterpret_cast<float *>(lds);         // [4096]
    float *       r_mx = sm + 4096;                              // [8]
    int32_t *     r_sm = reinterpret_cast<int32_t *>(r_mx + 8);  // [8]
    const int     row  = it.bx();
    if (a.d_n_rows != nullptr && row >= a.d_n_rows[0]) {
        return;
    }
    const int     tid  = it.tid();
    const int     lane = q4_lane(it);
    const int     w    = q4_warp_id(it);
    const int     ct   = a.cols != nullptr ? a.cols[row] : row;
    const int     base = tid * 16;
    float         x[16];
    if constexpr (IN_BF16) {
        const uint16_t * xr = reinterpret_cast<const uint16_t *>(a.x) + (int64_t) ct * a.ldx;
        if (a.perm == nullptr) {
            Q4_UNROLL
            for (int g = 0; g < 2; ++g) {
                const q4_u4 u = q4_ld_u4(xr + base + 8 * g);
                x[8 * g + 0]  = q4_bf16_lo(u.x);
                x[8 * g + 1]  = q4_bf16_hi(u.x);
                x[8 * g + 2]  = q4_bf16_lo(u.y);
                x[8 * g + 3]  = q4_bf16_hi(u.y);
                x[8 * g + 4]  = q4_bf16_lo(u.z);
                x[8 * g + 5]  = q4_bf16_hi(u.z);
                x[8 * g + 6]  = q4_bf16_lo(u.w);
                x[8 * g + 7]  = q4_bf16_hi(u.w);
            }
        } else {
            const q4_i4 p0 = q4_ld_i4(a.perm + base);
            const q4_i4 p1 = q4_ld_i4(a.perm + base + 4);
            const q4_i4 p2 = q4_ld_i4(a.perm + base + 8);
            const q4_i4 p3 = q4_ld_i4(a.perm + base + 12);
            const bool  contig = ((p0.x & 7) == 0) && (p0.y == p0.x + 1) && (p0.z == p0.x + 2) && (p0.w == p0.x + 3) &&
                                 (p1.x == p0.x + 4) && (p1.y == p0.x + 5) && (p1.z == p0.x + 6) && (p1.w == p0.x + 7) &&
                                 (p2.x == p0.x + 8) && (p2.y == p0.x + 9) && (p2.z == p0.x + 10) && (p2.w == p0.x + 11) &&
                                 (p3.x == p0.x + 12) && (p3.y == p0.x + 13) && (p3.z == p0.x + 14) && (p3.w == p0.x + 15);
            if (contig) {
                Q4_UNROLL
                for (int g = 0; g < 2; ++g) {
                    const q4_u4 u = q4_ld_u4(xr + p0.x + 8 * g);
                    x[8 * g + 0]  = q4_bf16_lo(u.x);
                    x[8 * g + 1]  = q4_bf16_hi(u.x);
                    x[8 * g + 2]  = q4_bf16_lo(u.y);
                    x[8 * g + 3]  = q4_bf16_hi(u.y);
                    x[8 * g + 4]  = q4_bf16_lo(u.z);
                    x[8 * g + 5]  = q4_bf16_hi(u.z);
                    x[8 * g + 6]  = q4_bf16_lo(u.w);
                    x[8 * g + 7]  = q4_bf16_hi(u.w);
                }
            } else {
                const int32_t pi[16] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w,
                                         p2.x, p2.y, p2.z, p2.w, p3.x, p3.y, p3.z, p3.w };
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    x[j] = q4_bf16_to_f32(xr[pi[j]]);
                }
            }
        }
    } else {
        const float * xr = a.x + (int64_t) ct * a.ldx;
        if (a.perm == nullptr) {
            Q4_UNROLL
            for (int g = 0; g < 4; ++g) {
                const q4_f4 f = q4_ld_f4(xr + base + 4 * g);
                x[4 * g] = f.x; x[4 * g + 1] = f.y; x[4 * g + 2] = f.z; x[4 * g + 3] = f.w;
            }
        } else {
            const q4_i4 p0 = q4_ld_i4(a.perm + base);
            const q4_i4 p1 = q4_ld_i4(a.perm + base + 4);
            const q4_i4 p2 = q4_ld_i4(a.perm + base + 8);
            const q4_i4 p3 = q4_ld_i4(a.perm + base + 12);
            const bool  contig = ((p0.x & 3) == 0) && (p0.y == p0.x + 1) && (p0.z == p0.x + 2) && (p0.w == p0.x + 3) &&
                                 (p1.x == p0.x + 4) && (p1.y == p0.x + 5) && (p1.z == p0.x + 6) && (p1.w == p0.x + 7) &&
                                 (p2.x == p0.x + 8) && (p2.y == p0.x + 9) && (p2.z == p0.x + 10) && (p2.w == p0.x + 11) &&
                                 (p3.x == p0.x + 12) && (p3.y == p0.x + 13) && (p3.z == p0.x + 14) && (p3.w == p0.x + 15);
            if (contig) {
                Q4_UNROLL
                for (int g = 0; g < 4; ++g) {
                    const q4_f4 f = q4_ld_f4(xr + p0.x + 4 * g);
                    x[4 * g] = f.x; x[4 * g + 1] = f.y; x[4 * g + 2] = f.z; x[4 * g + 3] = f.w;
                }
            } else {
                const int32_t pi[16] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w,
                                         p2.x, p2.y, p2.z, p2.w, p3.x, p3.y, p3.z, p3.w };
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    x[j] = xr[pi[j]];
                }
            }
        }
    }
    if (a.signs != nullptr) {
        const uint32_t * sg   = a.col_sign != nullptr ? (a.signs + (int64_t) a.col_sign[row] * 128) : a.signs;
        const uint32_t   bits = sg[tid >> 1] >> ((tid & 1) * 16);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            x[j] = q4kf_fneg_if(x[j], (bits >> j) & 1u);
        }
    }
    Q4_UNROLL
    for (int h = 1; h < 16; h <<= 1) {
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            if ((j & h) == 0) {
                const float u = x[j], v = x[j + h];
                x[j]     = u + v;
                x[j + h] = u - v;
            }
        }
    }
    Q4_UNROLL
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const float y = q4_shfl_xor(it, x[j], dl);
            x[j]          = y + q4kf_fneg_if(x[j], up);
        }
    }
    Q4_UNROLL
    for (int g = 0; g < 4; ++g) {
        q4_st_f4(sm + base + 4 * g, q4_f4{ x[4 * g], x[4 * g + 1], x[4 * g + 2], x[4 * g + 3] });
    }
    q4_sync(it);
    float u0[8], u1[8];
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        u0[k] = sm[k * 512 + tid];
        u1[k] = sm[k * 512 + tid + 256];
    }
    Q4_UNROLL
    for (int h = 1; h < 8; h <<= 1) {
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            if ((k & h) == 0) {
                const float a0 = u0[k], b0 = u0[k + h];
                u0[k]     = a0 + b0;
                u0[k + h] = a0 - b0;
                const float a1 = u1[k], b1 = u1[k + h];
                u1[k]     = a1 + b1;
                u1[k + h] = a1 - b1;
            }
        }
    }
    float m = 0.0f;
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        const float ab0 = fabsf(u0[k]);
        const float ab1 = fabsf(u1[k]);
        m               = fmaxf(m, ab0 == ab0 ? ab0 : q4_as_f32(0x7F800000u));
        m               = fmaxf(m, ab1 == ab1 ? ab1 : q4_as_f32(0x7F800000u));
    }
    m = q4_warp_max(it, m);
    if (lane == 0) {
        r_mx[w] = m;
    }
    q4_sync(it);
    float amax = r_mx[0];
    Q4_UNROLL
    for (int i = 1; i < 8; ++i) {
        amax = fmaxf(amax, r_mx[i]);
    }
    const bool  bad = (amax == q4_as_f32(0x7F800000u));
    const float sc  = (amax > 0.0f && !bad) ? (127.0f / amax) : 0.0f;
    int8_t *    dst = a.xq + (int64_t) row * 4096 + tid;
    int         sum = 0;
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        const uint32_t q0  = q4_f2i8_bias((bad ? 0.0f : u0[k]) * sc);
        const uint32_t q1  = q4_f2i8_bias((bad ? 0.0f : u1[k]) * sc);
        const int8_t   qi0 = (int8_t) (q0 & 255u);
        const int8_t   qi1 = (int8_t) (q1 & 255u);
        sum += (int) qi0 + (int) qi1;
        dst[k * 512]       = qi0;
        dst[k * 512 + 256] = qi1;
    }
    sum = q4_warp_sum_i32(it, sum);
    if (lane == 0) {
        r_sm[w] = sum;
    }
    q4_sync(it);
    if (tid == 0) {
        int tot = 0;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            tot += r_sm[i];
        }
        a.xamax[row] = bad ? q4_as_f32(0x7FFFFFFFu) : amax;
        a.xsum[row]  = tot;
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}

// General rot_a8 for any K <= 8192 (K % 64 == 0) and any power-of-2 rot (1 .. K), e.g., rot == 1 (lm_head),
// K == 256, K == 8192, or partial-block rot < K. NT = 256, lds = K * 4 + 128 bytes (<= 32.1 KiB).
template <int NT>
Q4_DEV void q4k_fitq_rot_a8_gen(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
    static_assert(NT == 256, "rot_a8_gen: 256 threads");
    constexpr int NW   = NT / Q4_WARP;
    const int     K    = a.K;
    const int     rot  = a.rot;
    float *       sm   = reinterpret_cast<float *>(lds);         // [K]
    float *       r_mx = sm + K;                                 // [8]
    int32_t *     r_sm = reinterpret_cast<int32_t *>(r_mx + 8);  // [8]
    const int     row  = it.bx();
    if (a.d_n_rows != nullptr && row >= a.d_n_rows[0]) {
        return;
    }
    const int     tid  = it.tid();
    const int     lane = q4_lane(it);
    const int     w    = q4_warp_id(it);
    const int     ct   = a.cols != nullptr ? a.cols[row] : row;
    const float * xr   = a.x + (int64_t) ct * a.ldx;
    const uint32_t * sg = (a.signs == nullptr || rot <= 1) ? nullptr
                        : a.col_sign == nullptr            ? a.signs
                                                           : a.signs + (int64_t) a.col_sign[row] * ((K + 31) / 32);
    float m = 0.0f;
    for (int k = tid; k < K; k += NT) {
        float v = xr[a.perm != nullptr ? a.perm[k] : k];
        if (sg != nullptr && ((sg[k >> 5] >> (k & 31)) & 1u)) {
            v = -v;
        }
        sm[k] = v;
        if (rot <= 1) {
            const float ab = fabsf(v);
            m              = fmaxf(m, ab == ab ? ab : q4_as_f32(0x7F800000u));
        }
    }
    q4_sync(it);
    if (rot > 1) {
        const int half = K >> 1;
        for (int h = 1; h < rot; h <<= 1) {
            const int mask = h - 1;
            for (int p = tid; p < half; p += NT) {
                const int   i = ((p & ~mask) << 1) | (p & mask);
                const float u = sm[i], v = sm[i + h];
                sm[i]     = u + v;
                sm[i + h] = u - v;
            }
            q4_sync(it);
        }
        for (int k = tid; k < K; k += NT) {
            const float ab = fabsf(sm[k]);
            m              = fmaxf(m, ab == ab ? ab : q4_as_f32(0x7F800000u));
        }
    }
    m = q4_warp_max(it, m);
    if (lane == 0) {
        r_mx[w] = m;
    }
    q4_sync(it);
    float amax = r_mx[0];
    Q4_UNROLL
    for (int i = 1; i < NW; ++i) {
        amax = fmaxf(amax, r_mx[i]);
    }
    const bool  bad = (amax == q4_as_f32(0x7F800000u));
    const float sc  = (amax > 0.0f && !bad) ? (127.0f / amax) : 0.0f;
    uint32_t *  dst = reinterpret_cast<uint32_t *>(a.xq + (int64_t) row * K);
    int         sum = 0;
    const int   kw  = K >> 2;
    for (int j = tid; j < kw; j += NT) {
        const q4_f4 fv = q4_ld_f4(sm + 4 * j);
        const uint32_t q0 = q4_f2i8_bias((bad ? 0.0f : fv.x) * sc);
        const uint32_t q1 = q4_f2i8_bias((bad ? 0.0f : fv.y) * sc);
        const uint32_t q2 = q4_f2i8_bias((bad ? 0.0f : fv.z) * sc);
        const uint32_t q3 = q4_f2i8_bias((bad ? 0.0f : fv.w) * sc);
        sum += (int) (int8_t) (q0 & 255u) + (int) (int8_t) (q1 & 255u) + (int) (int8_t) (q2 & 255u) +
               (int) (int8_t) (q3 & 255u);
        dst[j] = q4kf_pack_i8x4(q0, q1, q2, q3);
    }
    sum = q4_warp_sum_i32(it, sum);
    if (lane == 0) {
        r_sm[w] = sum;
    }
    q4_sync(it);
    if (tid == 0) {
        int tot = 0;
        Q4_UNROLL
        for (int i = 0; i < NW; ++i) {
            tot += r_sm[i];
        }
        a.xamax[row] = bad ? q4_as_f32(0x7FFFFFFFu) : amax;
        a.xsum[row]  = tot;
    }
}

// ================================================================================================================
// 3. Fast sm_80+ tile decoders (register streams -> IMMA m16n8k32 A operands)

template <int CODE> struct q4kf_code_words;
template <> struct q4kf_code_words<-1> { static constexpr int W = 64; };
template <> struct q4kf_code_words<0>  { static constexpr int W = 16; };
template <> struct q4kf_code_words<1>  { static constexpr int W = 20; };
template <> struct q4kf_code_words<2>  { static constexpr int W = 24; };
template <> struct q4kf_code_words<3>  { static constexpr int W = 28; };
template <> struct q4kf_code_words<4>  { static constexpr int W = 32; };
template <> struct q4kf_code_words<5>  { static constexpr int W = 40; };
template <> struct q4kf_code_words<6>  { static constexpr int W = 48; };

Q4_DEV constexpr int q4kf_reg(int j, int f, int i) {
    return (2 * j + (i & 1)) * 4 + 2 * f + (i >> 1);
}

Q4_DEV constexpr int q4kf_mrow(int j, int g, int b) {
    return 16 * g + 2 * j + b;
}

Q4_DEV constexpr int q4kf_rsw(int col) {
    return 4 * ((col >> 1) & 3);
}

Q4_DEV constexpr uint32_t q4kf_k0(int p) {
    return p == 0 ? 0xA4B0A0D3u : p == 1 ? 0x56A38BFBu : p == 2 ? 0x67BC822Du : 0xED744423u;
}

Q4_DEV constexpr uint32_t q4kf_k1(int p) {
    return p == 0 ? 0xCA260199u : p == 1 ? 0xE0A3BAE7u : p == 2 ? 0x30541CA5u : 0x6764AA37u;
}

Q4_DEV constexpr uint32_t q4kf_ksy(int p) {
    return p == 0 ? 0x229C08B7u : p == 1 ? 0x1721C301u : p == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}

template <int W>
Q4_DEV uint32_t q4kf_win32(const uint32_t * w, int e) {
    const int b  = ((e - 32) % (32 * W) + 32 * W) % (32 * W);
    const int i0 = b >> 5;
    const int r  = b & 31;
    return r == 0 ? w[i0] : q4_funnelshift_l(w[(i0 + 1) % W], w[i0], r);
}

template <int L_BITS, int W_C, int KSC>
Q4_DEV uint32_t q4kf_win_c(const uint32_t * w, int e) {
    const int b  = ((e - 32) % (32 * W_C) + 32 * W_C) % (32 * W_C);
    const int i0 = b >> 5;
    const int r  = b & 31;
    uint32_t  x;
    if constexpr (KSC % 8 == 0) {
        x = (r == 0) ? w[i0]
                     : q4_byte_perm(w[(i0 + 1) % W_C], w[i0], r == 8 ? 0x6543u : r == 16 ? 0x5432u : 0x4321u);
    } else {
        x = (r == 0) ? w[i0] : q4_funnelshift_l(w[(i0 + 1) % W_C], w[i0], r);
    }
    if constexpr (L_BITS < 32) {
        x &= ((1u << L_BITS) - 1u);
    }
    return x;
}

template <int CODE>
Q4_DEV uint32_t q4kf_sreg(const uint32_t * w, int t) {
    if constexpr (CODE < 0) {
        return w[t];
    } else {
        using C = q4k_fitq_code<CODE>;
        if constexpr (C::kSc == 0) {
            const uint32_t x  = q4kf_win32<C::W>(w, (t + 1) * C::kS);
            const uint32_t r1 = x * q4kf_ksy(t & 3);
            return (r1 & 0x87878787u) * 0x11u + r1;
        } else {
            constexpr int  W_C = 2 * C::kSc;
            const uint32_t x   = q4kf_win_c<C::L, W_C, C::kSc>(w, (t + 1) * C::kSc);
            const uint32_t A   = x * q4kf_k0(t & 3);
            uint32_t       cv  = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
            if constexpr (!C::q2) {
                const uint32_t B = x * q4kf_k1(t & 3);
                cv += B & 0x0F0F0F0Fu;
            }
            uint32_t fv;
            if constexpr (C::f == 2) {
                const uint32_t wf = w[W_C + (t >> 2)];
                const int      s  = t & 3;
                fv                = s == 0 ? (wf & 0x03030303u) : ((wf >> (2 * s)) & 0x03030303u);
            } else if constexpr (C::f == 4) {
                const uint32_t wf = w[W_C + (t >> 1)];
                fv                = (t & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
            } else {
                const int      g  = t >> 3;
                const int      s  = t & 7;
                const uint32_t u0 = w[W_C + 3 * g];
                const uint32_t u1 = w[W_C + 3 * g + 1];
                const uint32_t u2 = w[W_C + 3 * g + 2];
                fv = s == 0 ? (u0 & 0x07070707u)
                   : s == 1 ? ((u0 >> 3) & 0x07070707u)
                   : s == 2 ? (u1 & 0x07070707u)
                   : s == 3 ? ((u1 >> 3) & 0x07070707u)
                   : s == 4 ? (u2 & 0x07070707u)
                   : s == 5 ? ((u2 >> 3) & 0x07070707u)
                   : s == 6 ? (((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u))
                            : (((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u));
            }
            if constexpr (C::sc == 1) {
                return cv + (uint32_t) C::dl * fv;
            } else {
                return (uint32_t) C::sc * cv + (uint32_t) C::dl * fv;
            }
        }
    }
}

template <int CODE>
Q4_DEV void q4kf_tile_regs(const uint32_t * w, int j, int f, uint32_t (&a)[4]) {
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        a[i] = q4kf_sreg<CODE>(w, q4kf_reg(j, f, i));
    }
}

// Streaming decoder for split-trellis codes 4, 5, 6 (kSc == 8, W_C == 16): decodes a single step s in [0..7]
// of band j using only the 3 coarse words (c0, c1, c2) and the 2..4 fine words (f0..f3) of that band.
template <int CODE>
Q4_DEV uint32_t q4kf_sreg_c456(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t f0, uint32_t f1, uint32_t f2,
                               uint32_t f3, int s) {
    using C = q4k_fitq_code<CODE>;
    uint32_t x;
    if (s == 0) {
        x = q4_byte_perm(c1, c0, 0x6543u);
    } else if (s == 1) {
        x = q4_byte_perm(c1, c0, 0x5432u);
    } else if (s == 2) {
        x = q4_byte_perm(c1, c0, 0x4321u);
    } else if (s == 3) {
        x = c1;
    } else if (s == 4) {
        x = q4_byte_perm(c2, c1, 0x6543u);
    } else if (s == 5) {
        x = q4_byte_perm(c2, c1, 0x5432u);
    } else if (s == 6) {
        x = q4_byte_perm(c2, c1, 0x4321u);
    } else {
        x = c2;
    }
    const uint32_t A  = x * q4kf_k0(s & 3);
    const uint32_t B  = x * q4kf_k1(s & 3);
    const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    uint32_t       fv;
    if constexpr (C::f == 2) {
        const uint32_t wf = (s < 4) ? f0 : f1;
        const int      ss = s & 3;
        fv                = ss == 0 ? (wf & 0x03030303u) : ((wf >> (2 * ss)) & 0x03030303u);
    } else if constexpr (C::f == 4) {
        const uint32_t wf = (s < 2) ? f0 : (s < 4) ? f1 : (s < 6) ? f2 : f3;
        fv                = (s & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
    } else {  // C::f == 3
        fv = s == 0 ? (f0 & 0x07070707u)
           : s == 1 ? ((f0 >> 3) & 0x07070707u)
           : s == 2 ? (f1 & 0x07070707u)
           : s == 3 ? ((f1 >> 3) & 0x07070707u)
           : s == 4 ? (f2 & 0x07070707u)
           : s == 5 ? ((f2 >> 3) & 0x07070707u)
           : s == 6 ? (((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u))
                    : (((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u));
    }
    if constexpr (C::sc == 1) {
        return cv + (uint32_t) C::dl * fv;
    } else {
        return (uint32_t) C::sc * cv + (uint32_t) C::dl * fv;
    }
}

template <int CODE>
Q4_DEV void q4kf_tile_regs_c456(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t f0, uint32_t f1, uint32_t f2,
                                uint32_t f3, uint32_t (&av0)[4], uint32_t (&av1)[4]) {
    av0[0] = q4kf_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 0);
    av0[1] = q4kf_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 4);
    av0[2] = q4kf_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 1);
    av0[3] = q4kf_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 5);
    av1[0] = q4kf_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 2);
    av1[1] = q4kf_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 6);
    av1[2] = q4kf_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 3);
    av1[3] = q4kf_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 7);
}

// Streaming decoder for code 3 (kSc == 6, W_C == 12, L == 24, f == 2): uses wc[12] + 2 fine words (f0, f1).
Q4_DEV uint32_t q4kf_sreg_c3(const uint32_t * wc, uint32_t f0, uint32_t f1, int t) {
    const uint32_t x  = q4kf_win_c<24, 12, 6>(wc, (t + 1) * 6);
    const uint32_t A  = x * q4kf_k0(t & 3);
    const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    const uint32_t wf = (t & 4) ? f1 : f0;
    const int      ss = t & 3;
    const uint32_t fv = ss == 0 ? (wf & 0x03030303u) : ((wf >> (2 * ss)) & 0x03030303u);
    return cv + 4u * fv;
}

Q4_DEV void q4kf_tile_regs_c3(const uint32_t * wc, uint32_t f0, uint32_t f1, int j, uint32_t (&av0)[4],
                              uint32_t (&av1)[4]) {
    av0[0] = q4kf_sreg_c3(wc, f0, f1, 8 * j + 0);
    av0[1] = q4kf_sreg_c3(wc, f0, f1, 8 * j + 4);
    av0[2] = q4kf_sreg_c3(wc, f0, f1, 8 * j + 1);
    av0[3] = q4kf_sreg_c3(wc, f0, f1, 8 * j + 5);
    av1[0] = q4kf_sreg_c3(wc, f0, f1, 8 * j + 2);
    av1[1] = q4kf_sreg_c3(wc, f0, f1, 8 * j + 6);
    av1[2] = q4kf_sreg_c3(wc, f0, f1, 8 * j + 3);
    av1[3] = q4kf_sreg_c3(wc, f0, f1, 8 * j + 7);
}

// Streaming 3-word band decoder for code 3 (kSc == 6, W_C == 12, L == 24, f == 2):
// even band j=2k touches w[(3k+11)%12], w[3k], w[3k+1]; odd band j=2k+1 touches w[3k], w[3k+1], w[3k+2].
Q4_DEV uint32_t q4kf_sreg_c3_s(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t f0, uint32_t f1, int odd, int s) {
    uint32_t x;
    if (odd == 0) {
        if (s == 0)      x = q4_funnelshift_l(c1, c0, 6);
        else if (s == 1) x = q4_funnelshift_l(c1, c0, 12);
        else if (s == 2) x = q4_funnelshift_l(c1, c0, 18);
        else if (s == 3) x = q4_funnelshift_l(c1, c0, 24);
        else if (s == 4) x = q4_funnelshift_l(c1, c0, 30);
        else if (s == 5) x = q4_funnelshift_l(c2, c1, 4);
        else if (s == 6) x = q4_funnelshift_l(c2, c1, 10);
        else             x = q4_funnelshift_l(c2, c1, 16);
    } else {
        if (s == 0)      x = q4_funnelshift_l(c1, c0, 22);
        else if (s == 1) x = q4_funnelshift_l(c1, c0, 28);
        else if (s == 2) x = q4_funnelshift_l(c2, c1, 2);
        else if (s == 3) x = q4_funnelshift_l(c2, c1, 8);
        else if (s == 4) x = q4_funnelshift_l(c2, c1, 14);
        else if (s == 5) x = q4_funnelshift_l(c2, c1, 20);
        else if (s == 6) x = q4_funnelshift_l(c2, c1, 26);
        else             x = c2;
    }
    x &= 0x00FFFFFFu;
    const uint32_t A  = x * q4kf_k0(s & 3);
    const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    const uint32_t wf = (s & 4) ? f1 : f0;
    const int      ss = s & 3;
    const uint32_t fv = ss == 0 ? (wf & 0x03030303u) : ((wf >> (2 * ss)) & 0x03030303u);
    return cv + 4u * fv;
}

Q4_DEV void q4kf_tile_regs_c3_s(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t f0, uint32_t f1, int odd,
                                uint32_t (&av0)[4], uint32_t (&av1)[4]) {
    av0[0] = q4kf_sreg_c3_s(c0, c1, c2, f0, f1, odd, 0);
    av0[1] = q4kf_sreg_c3_s(c0, c1, c2, f0, f1, odd, 4);
    av0[2] = q4kf_sreg_c3_s(c0, c1, c2, f0, f1, odd, 1);
    av0[3] = q4kf_sreg_c3_s(c0, c1, c2, f0, f1, odd, 5);
    av1[0] = q4kf_sreg_c3_s(c0, c1, c2, f0, f1, odd, 2);
    av1[1] = q4kf_sreg_c3_s(c0, c1, c2, f0, f1, odd, 6);
    av1[2] = q4kf_sreg_c3_s(c0, c1, c2, f0, f1, odd, 3);
    av1[3] = q4kf_sreg_c3_s(c0, c1, c2, f0, f1, odd, 7);
}

// Streaming 4-word band decoder for code 2 (t3: kSc == 0, kS == 12, W == 24): band j only touches
// w[(3*j - 1) % 24], w[3*j], w[3*j + 1], w[3*j + 2] (4 words instead of all 24).
Q4_DEV uint32_t q4kf_sreg_c2(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, int s) {
    uint32_t x;
    if (s == 0) {
        x = q4_funnelshift_l(v1, v0, 12);
    } else if (s == 1) {
        x = q4_funnelshift_l(v1, v0, 24);
    } else if (s == 2) {
        x = q4_funnelshift_l(v2, v1, 4);
    } else if (s == 3) {
        x = q4_funnelshift_l(v2, v1, 16);
    } else if (s == 4) {
        x = q4_funnelshift_l(v2, v1, 28);
    } else if (s == 5) {
        x = q4_funnelshift_l(v3, v2, 8);
    } else if (s == 6) {
        x = q4_funnelshift_l(v3, v2, 20);
    } else {
        x = v3;
    }
    const uint32_t r1 = x * q4kf_ksy(s & 3);
    return (r1 & 0x87878787u) * 0x11u + r1;
}

Q4_DEV void q4kf_tile_regs_c2(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, uint32_t (&av0)[4],
                              uint32_t (&av1)[4]) {
    av0[0] = q4kf_sreg_c2(v0, v1, v2, v3, 0);
    av0[1] = q4kf_sreg_c2(v0, v1, v2, v3, 4);
    av0[2] = q4kf_sreg_c2(v0, v1, v2, v3, 1);
    av0[3] = q4kf_sreg_c2(v0, v1, v2, v3, 5);
    av1[0] = q4kf_sreg_c2(v0, v1, v2, v3, 2);
    av1[1] = q4kf_sreg_c2(v0, v1, v2, v3, 6);
    av1[2] = q4kf_sreg_c2(v0, v1, v2, v3, 3);
    av1[3] = q4kf_sreg_c2(v0, v1, v2, v3, 7);
}

// ================================================================================================================
// 4. Shared fused A8 epilogue: dequant + in-warp inverse FWHT + output signs + q4k_mm_store

Q4_DEV void q4kf_fwht_out(const q4_item & it, float (&z)[4], int lane, int bo) {
    if (bo >= 2) {
        float a = z[0], b = z[1];
        z[0] = a + b;
        z[1] = a - b;
        a    = z[2];
        b    = z[3];
        z[2] = a + b;
        z[3] = a - b;
    }
    if (bo >= 4) {
        float a = z[0], b = z[2];
        z[0] = a + b;
        z[2] = a - b;
        a    = z[1];
        b    = z[3];
        z[1] = a + b;
        z[3] = a - b;
    }
    Q4_UNROLL
    for (int dl = 1; dl < 32; dl <<= 1) {
        if (4 * dl >= bo) {
            break;
        }
        const uint32_t up = (lane & dl) ? 1u : 0u;
        Q4_UNROLL
        for (int q = 0; q < 4; ++q) {
            const float y = q4_shfl_xor(it, z[q], dl);
            z[q]          = y + q4kf_fneg_if(z[q], up);
        }
    }
}

template <bool DENSE_ONLY = false, bool BF16_OUT = false>
Q4_DEV void q4kf_epi_store(const q4_item & it, const q4a_mm & mm, int ob, int n, int lane, int bo, uint32_t sv0,
                           uint32_t sv1, uint32_t sb, float cx, float mg, q4_i4 v) {
    float z[4] = {
        ((float) v.x - cx) * (mg * q4_f16_lo(sv0)),
        ((float) v.y - cx) * (mg * q4_f16_hi(sv0)),
        ((float) v.z - cx) * (mg * q4_f16_lo(sv1)),
        ((float) v.w - cx) * (mg * q4_f16_hi(sv1)),
    };
    q4kf_fwht_out(it, z, lane, bo);
    const int   row0 = ob * 128 + 4 * lane;
    const float o0   = q4kf_fneg_if(z[0], (sb >> 0) & 1u);
    const float o1   = q4kf_fneg_if(z[1], (sb >> 1) & 1u);
    const float o2   = q4kf_fneg_if(z[2], (sb >> 2) & 1u);
    const float o3   = q4kf_fneg_if(z[3], (sb >> 3) & 1u);
    if constexpr (BF16_OUT) {
        q4kf_st_u2(reinterpret_cast<uint16_t *>(mm.y) + (int64_t) n * mm.ldy + row0, q4_pack_bf16x2_fast(o0, o1),
                   q4_pack_bf16x2_fast(o2, o3));
    } else if constexpr (DENSE_ONLY) {
        q4_st_f4(mm.y + (int64_t) n * mm.ldy + row0, q4_f4{ o0, o1, o2, o3 });
    } else if (mm.cols == nullptr && mm.y2 == nullptr && mm.col_scale == nullptr && mm.epi == q4_epi_none &&
               (mm.ldy & 3) == 0 && (((uintptr_t) mm.y & 15u) == 0u)) {
        q4_st_f4(mm.y + (int64_t) n * mm.ldy + row0, q4_f4{ o0, o1, o2, o3 });
    } else {
        q4k_mm_store<q4::T_F32>(mm, row0 + 0, n, o0);
        q4k_mm_store<q4::T_F32>(mm, row0 + 1, n, o1);
        q4k_mm_store<q4::T_F32>(mm, row0 + 2, n, o2);
        q4k_mm_store<q4::T_F32>(mm, row0 + 3, n, o3);
    }
}

// ================================================================================================================
// 5. IMMA A8 Decode / Verify / Small-Tile Product (T <= 16, sm_80+)

struct q4a_fitq_imma {
    q4a_mm           mm;
    const uint8_t *  span          = nullptr;  // weight record (device)
    uint32_t         off_s_row     = 0;
    uint32_t         off_out_signs = 0;
    uint32_t         off_payload   = 0;
    float            g_scale       = 0.0f;     // (packed ? unit : 1.0f) / (127.0f * sqrt(rot_in) * sqrt(rot_out))
    float            centre        = 0.0f;     // c256 / 256.0f (plain8: 128.0f)
    int32_t          K             = 0;
    int32_t          rot_out       = 1;
    const int32_t *  rows_map      = nullptr;  // view block -> stored block of 128 rows (else identity)
    const int8_t *   xq            = nullptr;  // [T][K]
    const float *    xamax         = nullptr;  // [T]
    const int32_t *  xsum          = nullptr;  // [T]
    const int8_t *   zero_x        = nullptr;  // [K] zeroed buffer for padded token slots
    const int32_t *  tok_in        = nullptr;  // optional [T]: activation row index into xq/xamax/xsum (else identity)
    int32_t          tok_div       = 0;        // when > 0 with mm.cols != nullptr: activation row = mm.cols[slot] / tok_div
    int32_t          ks            = 1;
    int32_t *        acc           = nullptr;  // ks > 1: [T_pad][N] zero-initialized, self-zeroed
    uint32_t *       cnt           = nullptr;  // ks > 1: [N / 128] zero-initialized, self-zeroed
};

struct q4a_fitq_imma_group {
    q4a_mm                 mm;
    const uint8_t * const * experts      = nullptr;
    const int32_t *        codes         = nullptr;
    const float *          units         = nullptr;
    uint32_t               off_s_row     = 0;
    uint32_t               off_out_signs = 0;
    uint32_t               off_payload   = 0;
    float                  inv_rot       = 0.0f;  // 1.0f / (127.0f * sqrt(rot_in) * sqrt(rot_out))
    int32_t                K             = 0;
    int32_t                rot_out       = 1;
    const int8_t *         xq            = nullptr;
    const float *          xamax         = nullptr;
    const int32_t *        xsum          = nullptr;
    const int8_t *         zero_x        = nullptr;
    const int32_t *        tok_in        = nullptr;  // optional [n_local]: unique-token xq index for gate_up
    int32_t                tok_div       = 0;        // when > 0 with mm.cols != nullptr: row = mm.cols[slot] / tok_div
    const int32_t *        d_meta        = nullptr;  // optional device [2]: {n_local, n_tiles}
    bool                   dense_out     = false;    // true: store contiguously to y + c0 * ldy (ignore cols)
    bool                   bf16_out      = false;    // true: dense_out writes compact BF16 rows to mm.y
    int32_t                ks            = 1;
    int32_t                t_pad         = 8;
    int32_t *              acc           = nullptr;
    uint32_t *             cnt           = nullptr;
};

Q4_DEV q4a_fitq_imma q4kf_imma_group_item(const q4a_fitq_imma_group & g, int z) {
    const int e    = g.mm.tiles[3 * z];
    const int c0   = g.mm.tiles[3 * z + 1];
    const int nc   = g.mm.tiles[3 * z + 2];
    const int code = g.codes[e];
    q4a_fitq_imma r;
    r.mm            = g.mm;
    r.mm.T          = nc;
    if (g.dense_out) {
        r.mm.cols = nullptr;
        if (g.bf16_out) {
            r.mm.y = reinterpret_cast<float *>(reinterpret_cast<uint16_t *>(g.mm.y) + (int64_t) c0 * g.mm.ldy);
        } else {
            r.mm.y = g.mm.y + (int64_t) c0 * g.mm.ldy;
        }
    } else {
        r.mm.cols = g.mm.cols + c0;
    }
    r.mm.tiles      = nullptr;
    r.mm.col_expert = nullptr;
    r.span          = g.experts[e];
    r.off_s_row     = g.off_s_row;
    r.off_out_signs = g.off_out_signs;
    r.off_payload   = g.off_payload;
    r.g_scale       = (code >= 0 ? g.units[e] : 1.0f) * g.inv_rot;
    r.centre        = q4k_fitq_centre(code);
    r.K             = g.K;
    r.rot_out       = g.rot_out;
    r.rows_map      = nullptr;
    if (g.tok_in != nullptr) {
        r.xq      = g.xq;
        r.xamax   = g.xamax;
        r.xsum    = g.xsum;
        r.tok_in  = g.tok_in + c0;
        r.tok_div = 0;
    } else if (g.tok_div > 0) {
        r.xq      = g.xq;
        r.xamax   = g.xamax;
        r.xsum    = g.xsum;
        r.tok_in  = nullptr;
        r.tok_div = g.tok_div;
    } else {
        r.xq      = g.xq + (int64_t) c0 * g.K;
        r.xamax   = g.xamax + c0;
        r.xsum    = g.xsum + c0;
        r.tok_in  = nullptr;
        r.tok_div = 0;
    }
    r.zero_x        = g.zero_x;
    r.ks            = g.ks;
    r.acc           = g.acc != nullptr ? (g.acc + (int64_t) z * g.t_pad * g.mm.w.n_out) : nullptr;
    r.cnt           = g.cnt != nullptr ? (g.cnt + (int64_t) z * (g.mm.w.n_out / 128)) : nullptr;
    return r;
}

#if defined(Q4_CUDA_MMA_SM80)

Q4_DEV void q4kf_prefetch_l2(const void * ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#else
    (void) ptr;
#endif
}

template <int CODE, int NT_TILES>
Q4_DEV void q4kf_imma_warp(const q4a_fitq_imma & a, int nt, int sb, int kt0, int kt1, int kstep, int lane, int * red) {
    constexpr int W   = q4kf_code_words<CODE>::W;
    constexpr int WCH = W / 4;
    constexpr int NLINES = WCH * 4;
    const int     g   = lane >> 2;
    const int     t   = lane & 3;
    const int     kt_tot = a.K / 64;
    int           acc[8][NT_TILES][4];
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) {
        Q4_UNROLL
        for (int n = 0; n < NT_TILES; ++n) {
            Q4_UNROLL
            for (int r = 0; r < 4; ++r) {
                acc[j][n][r] = 0;
            }
        }
    }
    const int8_t * xp[NT_TILES];
    Q4_UNROLL
    for (int n = 0; n < NT_TILES; ++n) {
        const int slot = 8 * n + g;
        const int xr   = slot < nt
                             ? (a.tok_in != nullptr ? a.tok_in[slot]
                                                    : (a.tok_div > 0 ? (a.mm.cols[slot] / a.tok_div) : slot))
                             : 0;
        xp[n]          = slot < nt ? (a.xq + (int64_t) xr * a.K + 16 * t) : (a.zero_x + 16 * t);
    }
    const uint32_t * wbase0 = reinterpret_cast<const uint32_t *>(a.span + a.off_payload) +
                              (uint64_t) sb * (uint64_t) kt_tot * (uint64_t) WCH * 32u * 4u;
    const uint32_t * wbase  = wbase0 + (uint64_t) lane * 4u;
    auto prefetch_kt = [&](int kt_next) {
        if (kt_next < kt1) {
            const uint32_t * pn = wbase0 + (uint64_t) kt_next * (uint64_t) WCH * 32u * 4u;
            if constexpr (NLINES <= 32) {
                if (lane < NLINES) {
                    q4kf_prefetch_l2(pn + (uint64_t) lane * 32u);
                }
            } else {
                q4kf_prefetch_l2(pn + (uint64_t) lane * 32u);
                if (lane + 32 < NLINES) {
                    q4kf_prefetch_l2(pn + (uint64_t) (lane + 32) * 32u);
                }
            }
        }
    };
    auto load = [&](int kt, uint32_t (&w)[W], q4_u4 (&b)[NT_TILES]) {
        const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32u * 4u;
        Q4_UNROLL
        for (int c = 0; c < WCH; ++c) {
            const q4_u4 x = q4_ldg_stream_u4(p + (uint64_t) c * 32u * 4u);
            w[4 * c] = x.x; w[4 * c + 1] = x.y; w[4 * c + 2] = x.z; w[4 * c + 3] = x.w;
        }
        Q4_UNROLL
        for (int n = 0; n < NT_TILES; ++n) {
            b[n] = q4_ldg_u4(xp[n] + kt * 64);
        }
    };
    auto compute = [&](const uint32_t (&w)[W], const q4_u4 (&b)[NT_TILES]) {
        Q4_UNROLL
        for (int f = 0; f < 2; ++f) {
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                uint32_t av[4];
                q4kf_tile_regs<CODE>(w, j, f, av);
                Q4_UNROLL
                for (int n = 0; n < NT_TILES; ++n) {
                    q4_mma_u8s8_m16n8k32(acc[j][n], av, f ? b[n].z : b[n].x, f ? b[n].w : b[n].y);
                }
            }
        }
    };
    if constexpr (CODE < 0) {
        // Streaming 2-stage pipeline for plain8 (W = 64): holds 16 regs of weights instead of 64, lifting occupancy
        // from 3 -> 5-6 CTAs/SM on out_proj / o_proj / lm_head with zero stack spill and identical MMA sequence.
        for (int kt = kt0; kt < kt1; kt += kstep) {
            const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32u * 4u;
            q4_u4            bq[NT_TILES];
            Q4_UNROLL
            for (int n = 0; n < NT_TILES; ++n) {
                bq[n] = q4_ldg_u4(xp[n] + kt * 64);
            }
            q4_u4 u0[2], u1[2];
            u0[0] = q4_ldg_stream_u4(p + (uint64_t) 0u * 32u * 4u);
            u1[0] = q4_ldg_stream_u4(p + (uint64_t) 1u * 32u * 4u);
            prefetch_kt(kt + kstep);
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const int cur = j & 1;
                const int nxt = cur ^ 1;
                if (j + 1 < 8) {
                    u0[nxt] = q4_ldg_stream_u4(p + (uint64_t) (2 * (j + 1)) * 32u * 4u);
                    u1[nxt] = q4_ldg_stream_u4(p + (uint64_t) (2 * (j + 1) + 1) * 32u * 4u);
                }
                const uint32_t av0[4] = { u0[cur].x, u1[cur].x, u0[cur].y, u1[cur].y };
                const uint32_t av1[4] = { u0[cur].z, u1[cur].z, u0[cur].w, u1[cur].w };
                Q4_UNROLL
                for (int n = 0; n < NT_TILES; ++n) {
                    q4_mma_u8s8_m16n8k32(acc[j][n], av0, bq[n].x, bq[n].y);
                    q4_mma_u8s8_m16n8k32(acc[j][n], av1, bq[n].z, bq[n].w);
                }
            }
        }
    } else if constexpr (CODE == 6) {
        // Streaming fine pipeline for code 6 (W = 48 -> 16 coarse + 8 fine regs) + next-kt L2 prefetch.
        for (int kt = kt0; kt < kt1; kt += kstep) {
            const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32u * 4u;
            uint32_t         wc[16];
            Q4_UNROLL
            for (int c = 0; c < 4; ++c) {
                const q4_u4 x = q4_ldg_stream_u4(p + (uint64_t) c * 32u * 4u);
                wc[4 * c] = x.x; wc[4 * c + 1] = x.y; wc[4 * c + 2] = x.z; wc[4 * c + 3] = x.w;
            }
            q4_u4 fv[2];
            fv[0] = q4_ldg_stream_u4(p + (uint64_t) 4u * 32u * 4u);
            q4_u4 bq[NT_TILES];
            Q4_UNROLL
            for (int n = 0; n < NT_TILES; ++n) {
                bq[n] = q4_ldg_u4(xp[n] + kt * 64);
            }
            prefetch_kt(kt + kstep);
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const int cur = j & 1;
                const int nxt = cur ^ 1;
                if (j + 1 < 8) {
                    fv[nxt] = q4_ldg_stream_u4(p + (uint64_t) (4 + j + 1) * 32u * 4u);
                }
                uint32_t av0[4], av1[4];
                q4kf_tile_regs_c456<6>(wc[(2 * j - 1) & 15], wc[2 * j], wc[2 * j + 1], fv[cur].x, fv[cur].y, fv[cur].z,
                                       fv[cur].w, av0, av1);
                Q4_UNROLL
                for (int n = 0; n < NT_TILES; ++n) {
                    q4_mma_u8s8_m16n8k32(acc[j][n], av0, bq[n].x, bq[n].y);
                    q4_mma_u8s8_m16n8k32(acc[j][n], av1, bq[n].z, bq[n].w);
                }
            }
        }
    } else if constexpr (CODE == 5) {
        // Streaming half-tile fine pipeline for code 5 (W = 40 -> 16 coarse + 12 fine regs) + next-kt L2 prefetch.
        for (int kt = kt0; kt < kt1; kt += kstep) {
            const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32u * 4u;
            uint32_t         wc[16];
            Q4_UNROLL
            for (int c = 0; c < 4; ++c) {
                const q4_u4 x = q4_ldg_stream_u4(p + (uint64_t) c * 32u * 4u);
                wc[4 * c] = x.x; wc[4 * c + 1] = x.y; wc[4 * c + 2] = x.z; wc[4 * c + 3] = x.w;
            }
            q4_u4 bq[NT_TILES];
            Q4_UNROLL
            for (int n = 0; n < NT_TILES; ++n) {
                bq[n] = q4_ldg_u4(xp[n] + kt * 64);
            }
            prefetch_kt(kt + kstep);
            Q4_UNROLL
            for (int h = 0; h < 2; ++h) {
                uint32_t fw[12];
                Q4_UNROLL
                for (int c = 0; c < 3; ++c) {
                    const q4_u4 x = q4_ldg_stream_u4(p + (uint64_t) (4 + 3 * h + c) * 32u * 4u);
                    fw[4 * c] = x.x; fw[4 * c + 1] = x.y; fw[4 * c + 2] = x.z; fw[4 * c + 3] = x.w;
                }
                Q4_UNROLL
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = 4 * h + jj;
                    uint32_t  av0[4], av1[4];
                    q4kf_tile_regs_c456<5>(wc[(2 * j - 1) & 15], wc[2 * j], wc[2 * j + 1], fw[3 * jj], fw[3 * jj + 1],
                                           fw[3 * jj + 2], 0u, av0, av1);
                    Q4_UNROLL
                    for (int n = 0; n < NT_TILES; ++n) {
                        q4_mma_u8s8_m16n8k32(acc[j][n], av0, bq[n].x, bq[n].y);
                        q4_mma_u8s8_m16n8k32(acc[j][n], av1, bq[n].z, bq[n].w);
                    }
                }
            }
        }
    } else if constexpr (CODE == 4) {
        // Double-buffered fine pipeline for code 4 (W = 32 -> 16 coarse + 8 fine regs) + next-kt L2 prefetch.
        for (int kt = kt0; kt < kt1; kt += kstep) {
            const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32u * 4u;
            uint32_t         wc[16];
            Q4_UNROLL
            for (int c = 0; c < 4; ++c) {
                const q4_u4 x = q4_ldg_stream_u4(p + (uint64_t) c * 32u * 4u);
                wc[4 * c] = x.x; wc[4 * c + 1] = x.y; wc[4 * c + 2] = x.z; wc[4 * c + 3] = x.w;
            }
            q4_u4 fv[2];
            fv[0] = q4_ldg_stream_u4(p + (uint64_t) 4u * 32u * 4u);
            q4_u4 bq[NT_TILES];
            Q4_UNROLL
            for (int n = 0; n < NT_TILES; ++n) {
                bq[n] = q4_ldg_u4(xp[n] + kt * 64);
            }
            prefetch_kt(kt + kstep);
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const int cur = k & 1;
                const int nxt = cur ^ 1;
                if (k + 1 < 4) {
                    fv[nxt] = q4_ldg_stream_u4(p + (uint64_t) (4 + k + 1) * 32u * 4u);
                }
                const int j0 = 2 * k;
                const int j1 = 2 * k + 1;
                uint32_t  av0[4], av1[4];
                q4kf_tile_regs_c456<4>(wc[(2 * j0 - 1) & 15], wc[2 * j0], wc[2 * j0 + 1], fv[cur].x, fv[cur].y, 0u, 0u,
                                       av0, av1);
                Q4_UNROLL
                for (int n = 0; n < NT_TILES; ++n) {
                    q4_mma_u8s8_m16n8k32(acc[j0][n], av0, bq[n].x, bq[n].y);
                    q4_mma_u8s8_m16n8k32(acc[j0][n], av1, bq[n].z, bq[n].w);
                }
                q4kf_tile_regs_c456<4>(wc[(2 * j1 - 1) & 15], wc[2 * j1], wc[2 * j1 + 1], fv[cur].z, fv[cur].w, 0u, 0u,
                                       av0, av1);
                Q4_UNROLL
                for (int n = 0; n < NT_TILES; ++n) {
                    q4_mma_u8s8_m16n8k32(acc[j1][n], av0, bq[n].x, bq[n].y);
                    q4_mma_u8s8_m16n8k32(acc[j1][n], av1, bq[n].z, bq[n].w);
                }
            }
        }
    } else if constexpr (CODE == 3) {
        // Double-buffered fine pipeline for code 3 (W = 28 -> 12 coarse + 8 fine regs) + next-kt L2 prefetch.
        for (int kt = kt0; kt < kt1; kt += kstep) {
            const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32u * 4u;
            uint32_t         wc[12];
            Q4_UNROLL
            for (int c = 0; c < 3; ++c) {
                const q4_u4 x = q4_ldg_stream_u4(p + (uint64_t) c * 32u * 4u);
                wc[4 * c] = x.x; wc[4 * c + 1] = x.y; wc[4 * c + 2] = x.z; wc[4 * c + 3] = x.w;
            }
            q4_u4 fv[2];
            fv[0] = q4_ldg_stream_u4(p + (uint64_t) 3u * 32u * 4u);
            q4_u4 bq[NT_TILES];
            Q4_UNROLL
            for (int n = 0; n < NT_TILES; ++n) {
                bq[n] = q4_ldg_u4(xp[n] + kt * 64);
            }
            prefetch_kt(kt + kstep);
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const int cur = k & 1;
                const int nxt = cur ^ 1;
                if (k + 1 < 4) {
                    fv[nxt] = q4_ldg_stream_u4(p + (uint64_t) (3 + k + 1) * 32u * 4u);
                }
                const int j0 = 2 * k;
                const int j1 = 2 * k + 1;
                uint32_t  av0[4], av1[4];
                q4kf_tile_regs_c3(wc, fv[cur].x, fv[cur].y, j0, av0, av1);
                Q4_UNROLL
                for (int n = 0; n < NT_TILES; ++n) {
                    q4_mma_u8s8_m16n8k32(acc[j0][n], av0, bq[n].x, bq[n].y);
                    q4_mma_u8s8_m16n8k32(acc[j0][n], av1, bq[n].z, bq[n].w);
                }
                q4kf_tile_regs_c3(wc, fv[cur].z, fv[cur].w, j1, av0, av1);
                Q4_UNROLL
                for (int n = 0; n < NT_TILES; ++n) {
                    q4_mma_u8s8_m16n8k32(acc[j1][n], av0, bq[n].x, bq[n].y);
                    q4_mma_u8s8_m16n8k32(acc[j1][n], av1, bq[n].z, bq[n].w);
                }
            }
        }
    } else if constexpr (CODE == 2) {
        // Streaming 3-chunk pipeline for code 2 (t3, W = 24 -> 12 weight regs instead of 24) + next-kt L2 prefetch.
        for (int kt = kt0; kt < kt1; kt += kstep) {
            const uint32_t * p  = wbase + (uint64_t) kt * (uint64_t) WCH * 32u * 4u;
            const q4_u4      u5 = q4_ldg_stream_u4(p + (uint64_t) 5u * 32u * 4u);
            const q4_u4      u0 = q4_ldg_stream_u4(p + (uint64_t) 0u * 32u * 4u);
            const q4_u4      u1 = q4_ldg_stream_u4(p + (uint64_t) 1u * 32u * 4u);
            q4_u4            bq[NT_TILES];
            Q4_UNROLL
            for (int n = 0; n < NT_TILES; ++n) {
                bq[n] = q4_ldg_u4(xp[n] + kt * 64);
            }
            prefetch_kt(kt + kstep);
            auto emit_c2 = [&](int j, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
                uint32_t av0[4], av1[4];
                q4kf_tile_regs_c2(v0, v1, v2, v3, av0, av1);
                Q4_UNROLL
                for (int n = 0; n < NT_TILES; ++n) {
                    q4_mma_u8s8_m16n8k32(acc[j][n], av0, bq[n].x, bq[n].y);
                    q4_mma_u8s8_m16n8k32(acc[j][n], av1, bq[n].z, bq[n].w);
                }
            };
            const q4_u4 u2 = q4_ldg_stream_u4(p + (uint64_t) 2u * 32u * 4u);
            emit_c2(0, u5.w, u0.x, u0.y, u0.z);
            emit_c2(1, u0.z, u0.w, u1.x, u1.y);
            const q4_u4 u3 = q4_ldg_stream_u4(p + (uint64_t) 3u * 32u * 4u);
            emit_c2(2, u1.y, u1.z, u1.w, u2.x);
            emit_c2(3, u2.x, u2.y, u2.z, u2.w);
            const q4_u4 u4 = q4_ldg_stream_u4(p + (uint64_t) 4u * 32u * 4u);
            emit_c2(4, u2.w, u3.x, u3.y, u3.z);
            emit_c2(5, u3.z, u3.w, u4.x, u4.y);
            emit_c2(6, u4.y, u4.z, u4.w, u5.x);
            emit_c2(7, u5.x, u5.y, u5.z, u5.w);
        }
    } else if constexpr (W <= 20 && NT_TILES == 1) {
        uint32_t wd[2][W];
        q4_u4    bq[2][NT_TILES];
        if (kt0 < kt1) {
            load(kt0, wd[0], bq[0]);
        }
        for (int kt = kt0; kt < kt1; kt += 2 * kstep) {
            const int k2 = kt + kstep;
            if (k2 < kt1) {
                load(k2, wd[1], bq[1]);
            }
            compute(wd[0], bq[0]);
            if (k2 < kt1) {
                if (k2 + kstep < kt1) {
                    load(k2 + kstep, wd[0], bq[0]);
                }
                compute(wd[1], bq[1]);
            }
        }
    } else {
        uint32_t wd[W];
        q4_u4    bq[NT_TILES];
        for (int kt = kt0; kt < kt1; kt += kstep) {
            load(kt, wd, bq);
            prefetch_kt(kt + kstep);
            compute(wd, bq);
        }
    }
    Q4_UNROLL
    for (int n = 0; n < NT_TILES; ++n) {
        Q4_UNROLL
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c;
            if (col < nt) {
                Q4_UNROLL
                for (int q = 0; q < 4; ++q) {
                    q4_st_i4(red + col * q4kf_imma_rstr + ((16 * g + 4 * q) ^ q4kf_rsw(col)),
                             q4_i4{ acc[2 * q][n][c], acc[2 * q][n][2 + c], acc[2 * q + 1][n][c],
                                    acc[2 * q + 1][n][2 + c] });
                }
            }
        }
    }
}

template <int CODE, int NT_TILES, bool KS1 = false>
Q4_DEV void q4k_fitq_imma_mv_impl(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & a, int ob, int ks_idx,
                                  int dyn_code) {
    if (a.span == nullptr) {
        return;
    }
    constexpr int PL   = 8 * NT_TILES * q4kf_imma_rstr;
    int *         red  = reinterpret_cast<int *>(lds);
    uint32_t *    flag = reinterpret_cast<uint32_t *>(red + q4kf_imma_wpc * PL);
    const int     tid  = it.tid();
    const int     w    = q4_warp_id(it);
    const int     lane = q4_lane(it);
    const int     nt   = a.mm.T;
    const int     sb   = a.rows_map != nullptr ? a.rows_map[ob] : ob;
    const int     kt   = a.K / 64;
    int           kt0, kt1;
    if constexpr (KS1) {
        kt0 = 0;
        kt1 = kt;
    } else {
        const int base_k = kt / a.ks;
        const int rem_k  = kt % a.ks;
        kt0              = ks_idx * base_k + (ks_idx < rem_k ? ks_idx : rem_k);
        kt1              = kt0 + base_k + (ks_idx < rem_k ? 1 : 0);
        if (kt0 >= kt1) {
            return;
        }
    }
    auto run_warp = [&](auto code_tag) {
        constexpr int C = decltype(code_tag)::value;
        if constexpr (NT_TILES == 2) {
            if (nt > 8) {
                q4kf_imma_warp<C, 2>(a, nt, sb, kt0 + w, kt1, q4kf_imma_wpc, lane, red + w * PL);
            } else {
                q4kf_imma_warp<C, 1>(a, nt, sb, kt0 + w, kt1, q4kf_imma_wpc, lane, red + w * PL);
            }
        } else {
            q4kf_imma_warp<C, 1>(a, nt, sb, kt0 + w, kt1, q4kf_imma_wpc, lane, red + w * PL);
        }
    };
    if constexpr (CODE >= -1) {
        run_warp(std::integral_constant<int, CODE>{});
    } else if constexpr (CODE == -2) {
        switch (dyn_code) {
            case 2: run_warp(std::integral_constant<int, 2>{}); break;
            case 3: run_warp(std::integral_constant<int, 3>{}); break;
            case 4: run_warp(std::integral_constant<int, 4>{}); break;
            case 5: run_warp(std::integral_constant<int, 5>{}); break;
            default: run_warp(std::integral_constant<int, 6>{}); break;
        }
    } else {
        switch (dyn_code) {
            case 0: run_warp(std::integral_constant<int, 0>{}); break;
            case 1: run_warp(std::integral_constant<int, 1>{}); break;
            case 2: run_warp(std::integral_constant<int, 2>{}); break;
            case 3: run_warp(std::integral_constant<int, 3>{}); break;
            case 4: run_warp(std::integral_constant<int, 4>{}); break;
            case 5: run_warp(std::integral_constant<int, 5>{}); break;
            case 6: run_warp(std::integral_constant<int, 6>{}); break;
            default: run_warp(std::integral_constant<int, -1>{}); break;
        }
    }
    q4_sync(it);
    const int        srow0 = sb * 128 + 4 * lane;
    const uint32_t * srp   = reinterpret_cast<const uint32_t *>(a.span + a.off_s_row + (uint64_t) srow0 * 2u);
    const uint32_t * osg   = a.rot_out > 1 ? reinterpret_cast<const uint32_t *>(a.span + a.off_out_signs) : nullptr;
    if constexpr (KS1) {
        const uint32_t sv0   = srp[0];
        const uint32_t sv1   = srp[1];
        const uint32_t sbits = osg != nullptr ? ((osg[srow0 >> 5] >> (srow0 & 31)) & 15u) : 0u;
        for (int n = w; n < nt; n += q4kf_imma_wpc) {
            q4_i4 vsum{ 0, 0, 0, 0 };
            Q4_UNROLL
            for (int k = 0; k < q4kf_imma_wpc; ++k) {
                const q4_i4 p = q4_ld_i4(red + k * PL + n * q4kf_imma_rstr + ((4 * lane) ^ q4kf_rsw(n)));
                vsum.x += p.x;
                vsum.y += p.y;
                vsum.z += p.z;
                vsum.w += p.w;
            }
            const int   xr = a.tok_in != nullptr ? a.tok_in[n]
                                                 : (a.tok_div > 0 ? (a.mm.cols[n] / a.tok_div) : n);
            const float cx = a.centre * (float) a.xsum[xr];
            const float mg = a.xamax[xr] * a.g_scale;
            q4kf_epi_store(it, a.mm, ob, n, lane, a.rot_out, sv0, sv1, sbits, cx, mg, vsum);
        }
        return;
    }
    const bool direct = (a.ks == 1);
    uint32_t   sv0 = 0u, sv1 = 0u, sbits = 0u;
    if (direct) {
        sv0   = srp[0];
        sv1   = srp[1];
        sbits = osg != nullptr ? ((osg[srow0 >> 5] >> (srow0 & 31)) & 15u) : 0u;
    }
    for (int n = w; n < nt; n += q4kf_imma_wpc) {
        q4_i4 vsum{ 0, 0, 0, 0 };
        Q4_UNROLL
        for (int k = 0; k < q4kf_imma_wpc; ++k) {
            const q4_i4 p = q4_ld_i4(red + k * PL + n * q4kf_imma_rstr + ((4 * lane) ^ q4kf_rsw(n)));
            vsum.x += p.x;
            vsum.y += p.y;
            vsum.z += p.z;
            vsum.w += p.w;
        }
        if (direct) {
            const int   xr = a.tok_in != nullptr ? a.tok_in[n]
                                                 : (a.tok_div > 0 ? (a.mm.cols[n] / a.tok_div) : n);
            const float cx = a.centre * (float) a.xsum[xr];
            const float mg = a.xamax[xr] * a.g_scale;
            q4kf_epi_store(it, a.mm, ob, n, lane, a.rot_out, sv0, sv1, sbits, cx, mg, vsum);
        } else {
            int * pa = a.acc + (int64_t) n * a.mm.w.n_out + ob * 128 + 4 * lane;
            q4_red_add_i32(pa + 0, vsum.x);
            q4_red_add_i32(pa + 1, vsum.y);
            q4_red_add_i32(pa + 2, vsum.z);
            q4_red_add_i32(pa + 3, vsum.w);
        }
    }
    if (!direct) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
        __threadfence();
#endif
        q4_sync(it);
        if (tid == 0) {
            const unsigned add = (unsigned) (kt1 - kt0);
            *flag              = (q4_arrive_acq_rel_u32(a.cnt + ob, add) + add == (unsigned) kt) ? 1u : 0u;
        }
        q4_sync(it);
        if (*flag) {
            sv0   = srp[0];
            sv1   = srp[1];
            sbits = osg != nullptr ? ((osg[srow0 >> 5] >> (srow0 & 31)) & 15u) : 0u;
            for (int n = w; n < nt; n += q4kf_imma_wpc) {
                int *       pa   = a.acc + (int64_t) n * a.mm.w.n_out + ob * 128 + 4 * lane;
                const q4_i4 vsum = q4_ld_cg_i4(pa);
                q4_st_cg_i4(pa, q4_i4{ 0, 0, 0, 0 });
                const int   xr = a.tok_in != nullptr ? a.tok_in[n]
                                                     : (a.tok_div > 0 ? (a.mm.cols[n] / a.tok_div) : n);
                const float cx = a.centre * (float) a.xsum[xr];
                const float mg = a.xamax[xr] * a.g_scale;
                q4kf_epi_store(it, a.mm, ob, n, lane, a.rot_out, sv0, sv1, sbits, cx, mg, vsum);
            }
            if (tid == 0) {
                q4_st_release_gpu_u32(a.cnt + ob, 0u);
            }
        }
    }
}

template <int CODE, int NT_TILES, bool KS1 = false>
Q4_DEV void q4k_fitq_imma_mv(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & a, int ob, int ks_idx) {
    q4k_fitq_imma_mv_impl<CODE, NT_TILES, KS1>(it, lds, a, ob, ks_idx, CODE);
}

template <bool C26_ONLY, int NT_TILES, bool KS1 = false>
Q4_DEV void q4k_fitq_imma_mv_dyn(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & a, int ob, int ks_idx,
                                 int code) {
    q4k_fitq_imma_mv_impl<C26_ONLY ? -2 : -3, NT_TILES, KS1>(it, lds, a, ob, ks_idx, code);
}

// ================================================================================================================
// 6. IMMA A8 Prompt GEMM:
//    - q4k_fitq_imma_gemm_tile<CODE> : 128 rows x 64 tokens, 4 warps (128 threads), CK = 64, 24 KiB smem (grouped/small T)
//    - q4k_fitq_imma_gemm256<CODE>   : 128 rows x 128 tokens, 8 warps (256 threads), CK = 64, 32 KiB smem (dense T >= 64)

template <int CODE>
Q4_DEV void q4kf_decode_pair_a(const uint32_t * wbase, int tile, int w, int lane, uint32_t * dstA) {
    constexpr int    W   = q4kf_code_words<CODE>::W;
    constexpr int    WCH = W / 4;
    const uint32_t * p   = wbase + (uint64_t) tile * (uint64_t) WCH * 32u * 4u;
    const int        j0  = 2 * w;
    const int        j1  = 2 * w + 1;
    if constexpr (CODE < 0) {
        const q4_u4 u0 = q4_ldg_stream_u4(p + (uint64_t) (4 * w + 0) * 32u * 4u);
        const q4_u4 u1 = q4_ldg_stream_u4(p + (uint64_t) (4 * w + 1) * 32u * 4u);
        const q4_u4 u2 = q4_ldg_stream_u4(p + (uint64_t) (4 * w + 2) * 32u * 4u);
        const q4_u4 u3 = q4_ldg_stream_u4(p + (uint64_t) (4 * w + 3) * 32u * 4u);
        q4_st_u4(dstA + ((j0 * 2 + 0) * 32 + lane) * 4, q4_u4{ u0.x, u1.x, u0.y, u1.y });
        q4_st_u4(dstA + ((j0 * 2 + 1) * 32 + lane) * 4, q4_u4{ u0.z, u1.z, u0.w, u1.w });
        q4_st_u4(dstA + ((j1 * 2 + 0) * 32 + lane) * 4, q4_u4{ u2.x, u3.x, u2.y, u3.y });
        q4_st_u4(dstA + ((j1 * 2 + 1) * 32 + lane) * 4, q4_u4{ u2.z, u3.z, u2.w, u3.w });
    } else if constexpr (CODE >= 4 && CODE <= 6) {
        const uint32_t c_prev = p[(uint64_t) ((w - 1) & 3) * 32u * 4u + 3u];
        const q4_u4    c_cur  = q4_ldg_stream_u4(p + (uint64_t) w * 32u * 4u);
        uint32_t       a0[4], a1[4], b0[4], b1[4];
        if constexpr (CODE == 4) {
            const q4_u4 fv = q4_ldg_stream_u4(p + (uint64_t) (4 + w) * 32u * 4u);
            q4kf_tile_regs_c456<4>(c_prev, c_cur.x, c_cur.y, fv.x, fv.y, 0u, 0u, a0, a1);
            q4kf_tile_regs_c456<4>(c_cur.y, c_cur.z, c_cur.w, fv.z, fv.w, 0u, 0u, b0, b1);
        } else if constexpr (CODE == 5) {
            const int   ch0 = 4 + 3 * (w >> 1) + (w & 1);
            const q4_u4 fa  = q4_ldg_stream_u4(p + (uint64_t) ch0 * 32u * 4u);
            const q4_u4 fb  = q4_ldg_stream_u4(p + (uint64_t) (ch0 + 1) * 32u * 4u);
            if ((w & 1) == 0) {
                q4kf_tile_regs_c456<5>(c_prev, c_cur.x, c_cur.y, fa.x, fa.y, fa.z, 0u, a0, a1);
                q4kf_tile_regs_c456<5>(c_cur.y, c_cur.z, c_cur.w, fa.w, fb.x, fb.y, 0u, b0, b1);
            } else {
                q4kf_tile_regs_c456<5>(c_prev, c_cur.x, c_cur.y, fa.z, fa.w, fb.x, 0u, a0, a1);
                q4kf_tile_regs_c456<5>(c_cur.y, c_cur.z, c_cur.w, fb.y, fb.z, fb.w, 0u, b0, b1);
            }
        } else {  // CODE == 6
            const q4_u4 fa = q4_ldg_stream_u4(p + (uint64_t) (4 + 2 * w) * 32u * 4u);
            const q4_u4 fb = q4_ldg_stream_u4(p + (uint64_t) (5 + 2 * w) * 32u * 4u);
            q4kf_tile_regs_c456<6>(c_prev, c_cur.x, c_cur.y, fa.x, fa.y, fa.z, fa.w, a0, a1);
            q4kf_tile_regs_c456<6>(c_cur.y, c_cur.z, c_cur.w, fb.x, fb.y, fb.z, fb.w, b0, b1);
        }
        q4_st_u4(dstA + ((j0 * 2 + 0) * 32 + lane) * 4, q4_u4{ a0[0], a0[1], a0[2], a0[3] });
        q4_st_u4(dstA + ((j0 * 2 + 1) * 32 + lane) * 4, q4_u4{ a1[0], a1[1], a1[2], a1[3] });
        q4_st_u4(dstA + ((j1 * 2 + 0) * 32 + lane) * 4, q4_u4{ b0[0], b0[1], b0[2], b0[3] });
        q4_st_u4(dstA + ((j1 * 2 + 1) * 32 + lane) * 4, q4_u4{ b1[0], b1[1], b1[2], b1[3] });
    } else if constexpr (CODE == 3) {
        uint32_t wc[12];
        Q4_UNROLL
        for (int c = 0; c < 3; ++c) {
            const q4_u4 v = q4_ldg_stream_u4(p + (uint64_t) c * 32u * 4u);
            wc[4 * c] = v.x; wc[4 * c + 1] = v.y; wc[4 * c + 2] = v.z; wc[4 * c + 3] = v.w;
        }
        const q4_u4 fv = q4_ldg_stream_u4(p + (uint64_t) (3 + w) * 32u * 4u);
        uint32_t    a0[4], a1[4], b0[4], b1[4];
        q4kf_tile_regs_c3(wc, fv.x, fv.y, j0, a0, a1);
        q4kf_tile_regs_c3(wc, fv.z, fv.w, j1, b0, b1);
        q4_st_u4(dstA + ((j0 * 2 + 0) * 32 + lane) * 4, q4_u4{ a0[0], a0[1], a0[2], a0[3] });
        q4_st_u4(dstA + ((j0 * 2 + 1) * 32 + lane) * 4, q4_u4{ a1[0], a1[1], a1[2], a1[3] });
        q4_st_u4(dstA + ((j1 * 2 + 0) * 32 + lane) * 4, q4_u4{ b0[0], b0[1], b0[2], b0[3] });
        q4_st_u4(dstA + ((j1 * 2 + 1) * 32 + lane) * 4, q4_u4{ b1[0], b1[1], b1[2], b1[3] });
    } else {  // CODE == 0, 1, 2
        uint32_t wd[W];
        Q4_UNROLL
        for (int c = 0; c < WCH; ++c) {
            const q4_u4 v = q4_ldg_stream_u4(p + (uint64_t) c * 32u * 4u);
            wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
        }
        uint32_t av[4];
        q4kf_tile_regs<CODE>(wd, j0, 0, av);
        q4_st_u4(dstA + ((j0 * 2 + 0) * 32 + lane) * 4, q4_u4{ av[0], av[1], av[2], av[3] });
        q4kf_tile_regs<CODE>(wd, j0, 1, av);
        q4_st_u4(dstA + ((j0 * 2 + 1) * 32 + lane) * 4, q4_u4{ av[0], av[1], av[2], av[3] });
        q4kf_tile_regs<CODE>(wd, j1, 0, av);
        q4_st_u4(dstA + ((j1 * 2 + 0) * 32 + lane) * 4, q4_u4{ av[0], av[1], av[2], av[3] });
        q4kf_tile_regs<CODE>(wd, j1, 1, av);
        q4_st_u4(dstA + ((j1 * 2 + 1) * 32 + lane) * 4, q4_u4{ av[0], av[1], av[2], av[3] });
    }
}

template <int CODE>
Q4_DEV void q4k_fitq_imma_gemm_tile(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & a, int ob, int tb0,
                                    int nth) {
    if (a.span == nullptr || nth <= 0) {
        return;
    }
    constexpr int W    = q4kf_code_words<CODE>::W;
    constexpr int WCH  = W / 4;
    constexpr int CPR  = q4kf_imma_ck / 16;   // 4
    constexpr int M8   = q4kf_imma_tok / 32;  // 2
    const int     tid  = it.tid();
    const int     lane = q4_lane(it);
    const int     w    = q4_warp_id(it);
    const int     g    = lane >> 2;
    const int     t    = lane & 3;
    const int     wr   = w & 1;   // row tiles 4*wr .. 4*wr + 3
    const int     wc   = w >> 1;  // token cols 32*wc .. 32*wc + 31
    const int     sb   = a.rows_map != nullptr ? a.rows_map[ob] : ob;
    const int     nch  = a.K / 64;
    const bool    wact = (32 * wc < nth);

    auto sA = [&](int c) -> uint32_t * { return reinterpret_cast<uint32_t *>(lds + (c & 1) * q4kf_imma_a_bytes); };
    auto sB = [&](int c) -> uint8_t * {
        return lds + 2 * q4kf_imma_a_bytes + (c & 1) * q4kf_imma_b_bytes;
    };
    auto swiz = [](int r, int c4) -> int { return c4 ^ (r & 3); };
    auto xrow = [&](int tok) -> int {
        const int s = tb0 + tok;
        return a.tok_in != nullptr ? a.tok_in[s] : (a.tok_div > 0 ? (a.mm.cols[s] / a.tok_div) : s);
    };

    // Preload epilogue scales/signs/per-token stats (2 half-passes: lane 0..7 -> pass 0, lane 8..15 -> pass 1)
    const int        srow0 = sb * 128 + 4 * lane;
    const uint32_t * srp   = reinterpret_cast<const uint32_t *>(a.span + a.off_s_row + (uint64_t) srow0 * 2u);
    const uint32_t   sv0   = srp[0];
    const uint32_t   sv1   = srp[1];
    const uint32_t * osg   = a.rot_out > 1 ? reinterpret_cast<const uint32_t *>(a.span + a.off_out_signs) : nullptr;
    const uint32_t   sbits = osg != nullptr ? ((osg[srow0 >> 5] >> (srow0 & 31)) & 15u) : 0u;
    float            tcx   = 0.0f;
    float            tmg   = 0.0f;
    if (lane < 16) {
        const int tok = (lane < 8) ? (8 * w + lane) : (32 + 8 * w + (lane - 8));
        if (tok < nth) {
            const int xr = xrow(tok);
            tcx          = a.centre * (float) a.xsum[xr];
            tmg          = a.xamax[xr] * a.g_scale;
        }
    }

    const uint32_t * wbase = reinterpret_cast<const uint32_t *>(a.span + a.off_payload) +
                             (uint64_t) sb * (uint64_t) nch * (uint64_t) WCH * 32u * 4u + (uint64_t) lane * 4u;

    const int       r0  = tid / CPR;  // 0..31
    const int       c16 = tid % CPR;  // 0..3
    const uint8_t * gsrc[M8];
    uint32_t        rv = 0u;
    Q4_UNROLL
    for (int m = 0; m < M8; ++m) {
        const int row = r0 + 32 * m;
        const int xr  = row < nth ? xrow(row) : 0;
        gsrc[m]       = reinterpret_cast<const uint8_t *>(a.xq) + (int64_t) xr * a.K + 16 * c16;
        rv |= (row < nth ? 1u : 0u) << m;
    }
    auto stage_b = [&](int c) {
        uint8_t * b = sB(c);
        Q4_UNROLL
        for (int m = 0; m < M8; ++m) {
            const int r = r0 + 32 * m;
            q4_cp_async16(b + r * q4kf_imma_ck + 16 * swiz(r, c16), gsrc[m] + q4kf_imma_ck * c,
                          ((rv >> m) & 1u) ? 16 : 0);
        }
        q4_cp_async_commit();
    };

    int acc[4][4][4];
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        Q4_UNROLL
        for (int n = 0; n < 4; ++n) {
            Q4_UNROLL
            for (int r = 0; r < 4; ++r) {
                acc[i][n][r] = 0;
            }
        }
    }

    stage_b(0);
    q4kf_decode_pair_a<CODE>(wbase, 0, w, lane, sA(0));

    for (int c = 0; c < nch; ++c) {
        q4_cp_async_wait0();
        q4_sync(it);
        if (c + 1 < nch) {
            stage_b(c + 1);
        }
        if (wact) {
            const uint32_t * a4 = sA(c) + ((4 * wr) * q4kf_imma_kc * 32 + lane) * 4;
            q4_u4            bb[4];
            Q4_UNROLL
            for (int n = 0; n < 4; ++n) {
                const int r = 32 * wc + 8 * n + g;
                bb[n]       = q4_ld_u4(sB(c) + r * q4kf_imma_ck + 16 * swiz(r, t));
            }
            Q4_UNROLL
            for (int f = 0; f < 2; ++f) {
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const q4_u4    av    = q4_ld_u4(a4 + (i * q4kf_imma_kc + f) * 32 * 4);
                    const uint32_t ar[4] = { av.x, av.y, av.z, av.w };
                    Q4_UNROLL
                    for (int n = 0; n < 4; ++n) {
                        q4_mma_u8s8_m16n8k32(acc[i][n], ar, f ? bb[n].z : bb[n].x, f ? bb[n].w : bb[n].y);
                    }
                }
            }
        }
        if (c + 1 < nch) {
            q4kf_decode_pair_a<CODE>(wbase, c + 1, w, lane, sA(c + 1));
        }
    }

    // 2-pass 32-token epilogue: sI[32][132] = 16896 B <= 24576 B (24 KiB smem total)
    int *     sI      = reinterpret_cast<int *>(lds);
    const int n_pass  = nth > 32 ? 2 : 1;
    for (int pass = 0; pass < n_pass; ++pass) {
        q4_sync(it);
        if (wc == pass && wact) {
            const int t_base = 32 * pass;
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                Q4_UNROLL
                for (int n = 0; n < 4; ++n) {
                    Q4_UNROLL
                    for (int r = 0; r < 4; ++r) {
                        const int R   = q4kf_mrow(4 * wr + i, g, r >> 1);
                        const int tok = t_base + 8 * n + 2 * t + (r & 1);
                        if (tok < nth) {
                            sI[(tok - t_base) * 132 + R] = acc[i][n][r];
                        }
                    }
                }
            }
        }
        q4_sync(it);
        for (int tt = 0; tt < 8; ++tt) {
            const int tok = 32 * pass + 8 * w + tt;
            if (tok >= nth) {
                break;
            }
            const q4_i4 v  = q4_ld_i4(sI + (8 * w + tt) * 132 + 4 * lane);
            const float cx = q4_shfl(it, tcx, pass * 8 + tt);
            const float mg = q4_shfl(it, tmg, pass * 8 + tt);
            q4kf_epi_store(it, a.mm, ob, tb0 + tok, lane, a.rot_out, sv0, sv1, sbits, cx, mg, v);
        }
    }
}

// 8-warp (256-thread) 128 rows x 128 tokens x 64 K-step dense prompt GEMM (32 KiB smem, <= 128 regs/thread).
// Each warp w in [0..7] decodes 1/8th of the tile (band j = w) with only 5..8 registers of prefetched raw weights.
// Decode band j (0..7) directly from cooperatively cp.async-staged raw tile sW[WCH][32][4] into dstA.
// Supports ALL codes (-1..6), zero global loads, zero bank conflicts (128-bit LDS.128 per lane), and minimal live regs.
template <int CODE>
Q4_DEV void q4kf_decode_j_from_sw(const uint32_t * sw_tile, int j, int lane, uint32_t * dstA) {
    const uint32_t * sw = sw_tile + (size_t) lane * 4u;
    if constexpr (CODE < 0) {
        const q4_u4 u0 = q4_ld_u4(sw + (size_t) (2 * j) * 128u);
        const q4_u4 u1 = q4_ld_u4(sw + (size_t) (2 * j + 1) * 128u);
        q4_st_u4(dstA + ((j * 2 + 0) * 32 + lane) * 4, q4_u4{ u0.x, u1.x, u0.y, u1.y });
        q4_st_u4(dstA + ((j * 2 + 1) * 32 + lane) * 4, q4_u4{ u0.z, u1.z, u0.w, u1.w });
    } else if constexpr (CODE >= 4 && CODE <= 6) {
        const int   k     = j >> 1;
        const q4_u4 c_cur = q4_ld_u4(sw + (size_t) k * 128u);
        uint32_t    c0, c1, c2;
        if ((j & 1) == 0) {
            c0 = q4_ld_u4(sw + (size_t) ((k - 1) & 3) * 128u).w;
            c1 = c_cur.x;
            c2 = c_cur.y;
        } else {
            c0 = c_cur.y;
            c1 = c_cur.z;
            c2 = c_cur.w;
        }
        uint32_t f0 = 0u, f1 = 0u, f2 = 0u, f3 = 0u;
        if constexpr (CODE == 4) {
            const q4_u4 fv = q4_ld_u4(sw + (size_t) (4 + k) * 128u);
            f0             = (j & 1) ? fv.z : fv.x;
            f1             = (j & 1) ? fv.w : fv.y;
        } else if constexpr (CODE == 5) {
            const int bch = 4 + 3 * (j >> 2);
            const int r   = j & 3;
            if (r == 0) {
                const q4_u4 fa = q4_ld_u4(sw + (size_t) bch * 128u);
                f0 = fa.x; f1 = fa.y; f2 = fa.z;
            } else if (r == 1) {
                const q4_u4 fa = q4_ld_u4(sw + (size_t) bch * 128u);
                const q4_u4 fb = q4_ld_u4(sw + (size_t) (bch + 1) * 128u);
                f0 = fa.w; f1 = fb.x; f2 = fb.y;
            } else if (r == 2) {
                const q4_u4 fa = q4_ld_u4(sw + (size_t) (bch + 1) * 128u);
                const q4_u4 fb = q4_ld_u4(sw + (size_t) (bch + 2) * 128u);
                f0 = fa.z; f1 = fa.w; f2 = fb.x;
            } else {
                const q4_u4 fb = q4_ld_u4(sw + (size_t) (bch + 2) * 128u);
                f0 = fb.y; f1 = fb.z; f2 = fb.w;
            }
        } else {  // CODE == 6
            const q4_u4 fv = q4_ld_u4(sw + (size_t) (4 + j) * 128u);
            f0 = fv.x; f1 = fv.y; f2 = fv.z; f3 = fv.w;
        }
        uint32_t av0[4], av1[4];
        q4kf_tile_regs_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, av0, av1);
        q4_st_u4(dstA + ((j * 2 + 0) * 32 + lane) * 4, q4_u4{ av0[0], av0[1], av0[2], av0[3] });
        q4_st_u4(dstA + ((j * 2 + 1) * 32 + lane) * 4, q4_u4{ av1[0], av1[1], av1[2], av1[3] });
    } else if constexpr (CODE == 3) {
        // Streaming 3-word coarse fetch (j is warp-uniform 0..7 -> zero warp divergence, zero stack frame)
        uint32_t c0, c1, c2;
        if (j == 0) {
            const q4_u4 p2 = q4_ld_u4(sw + 2u * 128u);
            const q4_u4 p0 = q4_ld_u4(sw);
            c0 = p2.w; c1 = p0.x; c2 = p0.y;
        } else if (j == 1) {
            const q4_u4 p0 = q4_ld_u4(sw);
            c0 = p0.x; c1 = p0.y; c2 = p0.z;
        } else if (j == 2) {
            const q4_u4 p0 = q4_ld_u4(sw);
            const q4_u4 p1 = q4_ld_u4(sw + 128u);
            c0 = p0.z; c1 = p0.w; c2 = p1.x;
        } else if (j == 3) {
            const q4_u4 p0 = q4_ld_u4(sw);
            const q4_u4 p1 = q4_ld_u4(sw + 128u);
            c0 = p0.w; c1 = p1.x; c2 = p1.y;
        } else if (j == 4) {
            const q4_u4 p1 = q4_ld_u4(sw + 128u);
            c0 = p1.y; c1 = p1.z; c2 = p1.w;
        } else if (j == 5) {
            const q4_u4 p1 = q4_ld_u4(sw + 128u);
            const q4_u4 p2 = q4_ld_u4(sw + 2u * 128u);
            c0 = p1.z; c1 = p1.w; c2 = p2.x;
        } else if (j == 6) {
            const q4_u4 p2 = q4_ld_u4(sw + 2u * 128u);
            c0 = p2.x; c1 = p2.y; c2 = p2.z;
        } else {
            const q4_u4 p2 = q4_ld_u4(sw + 2u * 128u);
            c0 = p2.y; c1 = p2.z; c2 = p2.w;
        }
        const q4_u4 fv = q4_ld_u4(sw + (size_t) (3 + (j >> 1)) * 128u);
        uint32_t    av0[4], av1[4];
        q4kf_tile_regs_c3_s(c0, c1, c2, (j & 1) ? fv.z : fv.x, (j & 1) ? fv.w : fv.y, j & 1, av0, av1);
        q4_st_u4(dstA + ((j * 2 + 0) * 32 + lane) * 4, q4_u4{ av0[0], av0[1], av0[2], av0[3] });
        q4_st_u4(dstA + ((j * 2 + 1) * 32 + lane) * 4, q4_u4{ av1[0], av1[1], av1[2], av1[3] });
    } else if constexpr (CODE == 2) {
        const int bch = 3 * (j >> 2);
        const int r   = j & 3;
        uint32_t  v0, v1, v2, v3;
        if (r == 0) {
            const q4_u4 pa = q4_ld_u4(sw + (size_t) ((bch + 5) % 6) * 128u);
            const q4_u4 pb = q4_ld_u4(sw + (size_t) bch * 128u);
            v0 = pa.w; v1 = pb.x; v2 = pb.y; v3 = pb.z;
        } else if (r == 1) {
            const q4_u4 pa = q4_ld_u4(sw + (size_t) bch * 128u);
            const q4_u4 pb = q4_ld_u4(sw + (size_t) (bch + 1) * 128u);
            v0 = pa.z; v1 = pa.w; v2 = pb.x; v3 = pb.y;
        } else if (r == 2) {
            const q4_u4 pa = q4_ld_u4(sw + (size_t) (bch + 1) * 128u);
            const q4_u4 pb = q4_ld_u4(sw + (size_t) (bch + 2) * 128u);
            v0 = pa.y; v1 = pa.z; v2 = pa.w; v3 = pb.x;
        } else {
            const q4_u4 pb = q4_ld_u4(sw + (size_t) (bch + 2) * 128u);
            v0 = pb.x; v1 = pb.y; v2 = pb.z; v3 = pb.w;
        }
        uint32_t av0[4], av1[4];
        q4kf_tile_regs_c2(v0, v1, v2, v3, av0, av1);
        q4_st_u4(dstA + ((j * 2 + 0) * 32 + lane) * 4, q4_u4{ av0[0], av0[1], av0[2], av0[3] });
        q4_st_u4(dstA + ((j * 2 + 1) * 32 + lane) * 4, q4_u4{ av1[0], av1[1], av1[2], av1[3] });
    } else {  // CODE == 0, 1
        constexpr int W   = q4kf_code_words<CODE>::W;
        constexpr int WCH = W / 4;
        uint32_t      wd[W];
        Q4_UNROLL
        for (int ch = 0; ch < WCH; ++ch) {
            const q4_u4 v = q4_ld_u4(sw + (size_t) ch * 128u);
            wd[4 * ch] = v.x; wd[4 * ch + 1] = v.y; wd[4 * ch + 2] = v.z; wd[4 * ch + 3] = v.w;
        }
        uint32_t av[4];
        q4kf_tile_regs<CODE>(wd, j, 0, av);
        q4_st_u4(dstA + ((j * 2 + 0) * 32 + lane) * 4, q4_u4{ av[0], av[1], av[2], av[3] });
        q4kf_tile_regs<CODE>(wd, j, 1, av);
        q4_st_u4(dstA + ((j * 2 + 1) * 32 + lane) * 4, q4_u4{ av[0], av[1], av[2], av[3] });
    }
}

// Unified 32 KiB 8-warp (256-thread) 128x128x64 IMMA GEMM body:
//   smem layout (32768 B exact -> 2 CTAs/SM even under 64 KiB carveout, 32+ KiB L1 free):
//     sA   [0     ..  8192): single-buffered decoded A (8 KiB)
//     sB0  [8192  .. 16384): double-buffered swizzled B stage 0 (8 KiB)
//     sB1  [16384 .. 24576): double-buffered swizzled B stage 1 (8 KiB)
//     sW   [24576 .. 32768): single-buffered raw compressed W (<= 8 KiB for ALL codes -1..6)
//   During run_mma(c), cp.async16 concurrently fills sW (c+1) and sB((c+1)&1) -> 100% DRAM overlap!
//   CODE_SPEC >= -1: compile-time specialized code; CODE_SPEC == -2: runtime c26 (2..6); CODE_SPEC == -3: runtime all (-1..6).
template <int CODE_SPEC, bool ALLOW_HALF = true, bool DENSE_ONLY = false, bool BF16_OUT = false>
Q4_DEV void q4k_fitq_imma_gemm256_impl(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & a, int ob, int tb0,
                                       int nth, int dyn_code) {
    if (a.span == nullptr || nth <= 0) {
        return;
    }
    constexpr int CPR      = q4kf_imma_ck / 16;      // 4
    constexpr int M8       = q4kf_imma_tok256 / 64;  // 2
    const int     tid      = it.tid();
    const int     lane     = q4_lane(it);
    const int     w        = q4_warp_id(it);  // 0..7
    const int     g        = lane >> 2;
    const int     t        = lane & 3;
    const bool    half_tok = ALLOW_HALF ? (nth <= 64) : false;
    const int     wr       = half_tok ? (w & 3) : (w & 1);   // half_tok: 4x32 rows; full: 2x64 rows
    const int     wc       = half_tok ? (w >> 2) : (w >> 1); // half_tok: 2x32 toks; full: 4x32 toks
    const int     r_base   = half_tok ? (2 * wr) : (4 * wr);
    const int     sb       = a.rows_map != nullptr ? a.rows_map[ob] : ob;
    const int     nch      = a.K / 64;
    const bool    wact     = (32 * wc < nth);

    const int wch = [&]() -> int {
        if constexpr (CODE_SPEC >= -1) {
            return q4kf_code_words<CODE_SPEC>::W / 4;
        } else if constexpr (CODE_SPEC == -2) {
            return dyn_code == 2 ? 6 : dyn_code == 3 ? 7 : dyn_code == 4 ? 8 : dyn_code == 5 ? 10 : 12;
        } else {
            return dyn_code < 0  ? 16
                 : dyn_code == 0 ? 4
                 : dyn_code == 1 ? 5
                 : dyn_code == 2 ? 6
                 : dyn_code == 3 ? 7
                 : dyn_code == 4 ? 8
                 : dyn_code == 5 ? 10
                                 : 12;
        }
    }();

    auto             sA = [&](int c) -> uint32_t * {
        return reinterpret_cast<uint32_t *>(lds + (c & 1) * q4kf_imma_a_bytes);        // [0 .. 16384)
    };
    auto             sB = [&](int c) -> uint8_t * {
        return lds + 2 * q4kf_imma_a_bytes + (c & 1) * q4kf_imma_b256_bytes;           // [16384 .. 32768)
    };
    constexpr int    SW_STRIDE_U32 = (CODE_SPEC == -1 || CODE_SPEC == -3) ? (8192 / 4) : (6144 / 4);
    auto             sW = [&](int c) -> uint32_t * {
        return reinterpret_cast<uint32_t *>(lds + 2 * q4kf_imma_a_bytes + 2 * q4kf_imma_b256_bytes) +
               (c & 1) * SW_STRIDE_U32;                                                // [32768 .. 45056/49152)
    };

    auto xrow = [&](int tok) -> int {
        const int s = tb0 + tok;
        return a.tok_in != nullptr ? a.tok_in[s] : (a.tok_div > 0 ? (a.mm.cols[s] / a.tok_div) : s);
    };

    const uint32_t * w_tile_base = reinterpret_cast<const uint32_t *>(a.span + a.off_payload) +
                                   (uint64_t) sb * (uint64_t) nch * (uint64_t) wch * 32u * 4u;

    const int       r0  = tid / CPR;  // 0..63
    const int       c16 = tid % CPR;  // 0..3
    const uint8_t * gsrc[M8];
    uint32_t        rv = 0u;
    Q4_UNROLL
    for (int m = 0; m < M8; ++m) {
        const int row = r0 + 64 * m;
        const int xr  = row < nth ? xrow(row) : 0;
        gsrc[m]       = reinterpret_cast<const uint8_t *>(a.xq) + (int64_t) xr * a.K + 16 * c16;
        rv |= (row < nth ? 1u : 0u) << m;
    }

    auto stage_b_nocommit = [&](int c) {
        uint8_t * b = sB(c);
        Q4_UNROLL
        for (int m = 0; m < M8; ++m) {
            if (m == 1 && half_tok) {
                continue;
            }
            const int r = r0 + 64 * m;
            q4_cp_async16(b + r * q4kf_imma_ck + 16 * c16, gsrc[m] + q4kf_imma_ck * c,
                          ((rv >> m) & 1u) ? 16 : 0);
        }
    };
    auto stage_w_nocommit = [&](int c) {
        const uint32_t * src = w_tile_base + (uint64_t) c * (uint64_t) wch * 32u * 4u;
        uint32_t *       dst = sW(c);
        if constexpr (CODE_SPEC >= -1) {
            constexpr int NCH = (q4kf_code_words<CODE_SPEC>::W / 4) * 32;
            if constexpr (NCH <= 256) {
                if (tid < NCH) {
                    q4_cp_async16(dst + tid * 4, src + tid * 4, 16);
                }
            } else if constexpr (NCH == 512) {
                q4_cp_async16(dst + tid * 4, src + tid * 4, 16);
                q4_cp_async16(dst + (tid + 256) * 4, src + (tid + 256) * 4, 16);
            } else {
                q4_cp_async16(dst + tid * 4, src + tid * 4, 16);
                if (tid + 256 < NCH) {
                    q4_cp_async16(dst + (tid + 256) * 4, src + (tid + 256) * 4, 16);
                }
            }
        } else {
            const int n_chunks = wch * 32;
            if (tid < n_chunks) {
                q4_cp_async16(dst + tid * 4, src + tid * 4, 16);
            }
            if (tid + 256 < n_chunks) {
                q4_cp_async16(dst + (tid + 256) * 4, src + (tid + 256) * 4, 16);
            }
        }
    };
    auto decode_w = [&](int c) {
        const uint32_t * swc = sW(c);
        uint32_t *       dac = sA(c);
        if constexpr (CODE_SPEC >= -1) {
            q4kf_decode_j_from_sw<CODE_SPEC>(swc, w, lane, dac);
        } else if constexpr (CODE_SPEC == -2) {
            switch (dyn_code) {
                case 2: q4kf_decode_j_from_sw<2>(swc, w, lane, dac); break;
                case 3: q4kf_decode_j_from_sw<3>(swc, w, lane, dac); break;
                case 4: q4kf_decode_j_from_sw<4>(swc, w, lane, dac); break;
                case 5: q4kf_decode_j_from_sw<5>(swc, w, lane, dac); break;
                default: q4kf_decode_j_from_sw<6>(swc, w, lane, dac); break;
            }
        } else {
            switch (dyn_code) {
                case 0: q4kf_decode_j_from_sw<0>(swc, w, lane, dac); break;
                case 1: q4kf_decode_j_from_sw<1>(swc, w, lane, dac); break;
                case 2: q4kf_decode_j_from_sw<2>(swc, w, lane, dac); break;
                case 3: q4kf_decode_j_from_sw<3>(swc, w, lane, dac); break;
                case 4: q4kf_decode_j_from_sw<4>(swc, w, lane, dac); break;
                case 5: q4kf_decode_j_from_sw<5>(swc, w, lane, dac); break;
                case 6: q4kf_decode_j_from_sw<6>(swc, w, lane, dac); break;
                default: q4kf_decode_j_from_sw<-1>(swc, w, lane, dac); break;
            }
        }
    };

    int acc[4][4][4];
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        Q4_UNROLL
        for (int n = 0; n < 4; ++n) {
            Q4_UNROLL
            for (int r = 0; r < 4; ++r) {
                acc[i][n][r] = 0;
            }
        }
    }

    auto run_mma = [&](int c) {
        if (!wact) {
            return;
        }
        const uint32_t * a4 = sA(c) + (r_base * q4kf_imma_kc * 32 + lane) * 4;
        const uint8_t *  bc = sB(c);
        q4_u4            bb[4];
        Q4_UNROLL
        for (int n = 0; n < 4; ++n) {
            const int r = 32 * wc + 8 * n + g;
            bb[n]       = q4_ld_u4(bc + r * q4kf_imma_ck + 16 * t);
        }
        Q4_UNROLL
        for (int f = 0; f < 2; ++f) {
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const q4_u4    av    = q4_ld_u4(a4 + (i * q4kf_imma_kc + f) * 32 * 4);
                const uint32_t ar[4] = { av.x, av.y, av.z, av.w };
                Q4_UNROLL
                for (int n = 0; n < 4; ++n) {
                    q4_mma_u8s8_m16n8k32(acc[i][n], ar, f ? bb[n].z : bb[n].x, f ? bb[n].w : bb[n].y);
                }
            }
            if (!half_tok) {
                Q4_UNROLL
                for (int i = 2; i < 4; ++i) {
                    const q4_u4    av    = q4_ld_u4(a4 + (i * q4kf_imma_kc + f) * 32 * 4);
                    const uint32_t ar[4] = { av.x, av.y, av.z, av.w };
                    Q4_UNROLL
                    for (int n = 0; n < 4; ++n) {
                        q4_mma_u8s8_m16n8k32(acc[i][n], ar, f ? bb[n].z : bb[n].x, f ? bb[n].w : bb[n].y);
                    }
                }
            }
        }
    };

    // 1-barrier double-buffered pipeline: sA[2], sB[2], sW[2] -> run_mma(c) + decode_w(c+1) + stage_b(c+1) + stage_w(c+2)
    // all execute concurrently in a single barrier window!
    stage_b_nocommit(0);
    stage_w_nocommit(0);
    q4_cp_async_commit();
    q4_cp_async_wait0();
    q4_sync(it);
    if (nch > 1) {
        stage_w_nocommit(1);
        q4_cp_async_commit();
    }
    decode_w(0);
    if (nch > 1) {
        q4_cp_async_wait0();
    }
    q4_sync(it);

    for (int c = 0; c < nch; ++c) {
        if (c + 1 < nch) {
            stage_b_nocommit(c + 1);
            if (c + 2 < nch) {
                stage_w_nocommit(c + 2);
            }
            q4_cp_async_commit();
        }
        run_mma(c);
        if (c + 1 < nch) {
            decode_w(c + 1);
            q4_cp_async_wait0();
            q4_sync(it);
        }
    }

    // Hoisted epilogue metadata loads (not live during the K-loop -> eliminates register spills!)
    const int        srow0 = sb * 128 + 4 * lane;
    const uint32_t * srp   = reinterpret_cast<const uint32_t *>(a.span + a.off_s_row + (uint64_t) srow0 * 2u);
    const uint32_t   sv0   = srp[0];
    const uint32_t   sv1   = srp[1];
    const uint32_t * osg   = a.rot_out > 1 ? reinterpret_cast<const uint32_t *>(a.span + a.off_out_signs) : nullptr;
    const uint32_t   sbits = osg != nullptr ? ((osg[srow0 >> 5] >> (srow0 & 31)) & 15u) : 0u;
    float            tcx   = 0.0f;
    float            tmg   = 0.0f;
    if (lane < 16) {
        const int tok = (lane < 8) ? (8 * w + lane) : (64 + 8 * w + (lane - 8));
        if (tok < nth) {
            const int xr = xrow(tok);
            tcx          = a.centre * (float) a.xsum[xr];
            tmg          = a.xamax[xr] * a.g_scale;
        }
    }

    // 1-pass (nth <= 64) or 2-pass (nth > 64) 64-token swizzled epilogue: sI[64][128] = 32768 B == 32 KiB exact
    int *     sI     = reinterpret_cast<int *>(lds);
    const int n_pass = half_tok ? 1 : 2;
    Q4_UNROLL_N(1)
    for (int pass = 0; pass < n_pass; ++pass) {
        q4_sync(it);
        if ((half_tok || (wc >> 1) == pass) && wact) {
            const int t_base = 64 * pass;
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                Q4_UNROLL
                for (int n = 0; n < 4; ++n) {
                    Q4_UNROLL
                    for (int r = 0; r < 4; ++r) {
                        const int R   = q4kf_mrow(r_base + i, g, r >> 1);
                        const int tok = 32 * wc + 8 * n + 2 * t + (r & 1);
                        if (tok < nth) {
                            const int lt                      = tok - t_base;
                            sI[lt * 128 + (R ^ q4kf_rsw(lt))] = acc[i][n][r];
                        }
                    }
                }
            }
            if (!half_tok) {
                Q4_UNROLL
                for (int i = 2; i < 4; ++i) {
                    Q4_UNROLL
                    for (int n = 0; n < 4; ++n) {
                        Q4_UNROLL
                        for (int r = 0; r < 4; ++r) {
                            const int R   = q4kf_mrow(r_base + i, g, r >> 1);
                            const int tok = 32 * wc + 8 * n + 2 * t + (r & 1);
                            if (tok < nth) {
                                const int lt                      = tok - t_base;
                                sI[lt * 128 + (R ^ q4kf_rsw(lt))] = acc[i][n][r];
                            }
                        }
                    }
                }
            }
        }
        q4_sync(it);
        for (int tt = 0; tt < 8; ++tt) {
            const int lt  = 8 * w + tt;
            const int tok = 64 * pass + lt;
            if (tok >= nth) {
                break;
            }
            const q4_i4 v  = q4_ld_i4(sI + lt * 128 + ((4 * lane) ^ q4kf_rsw(lt)));
            const float cx = q4_shfl(it, tcx, pass * 8 + tt);
            const float mg = q4_shfl(it, tmg, pass * 8 + tt);
            q4kf_epi_store<DENSE_ONLY, BF16_OUT>(it, a.mm, ob, tb0 + tok, lane, a.rot_out, sv0, sv1, sbits, cx, mg, v);
        }
    }
}

template <int CODE, bool ALLOW_HALF = false, bool DENSE_ONLY = false, bool BF16_OUT = false>
Q4_DEV void q4k_fitq_imma_gemm256(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & a, int ob, int tb0,
                                  int nth) {
    q4k_fitq_imma_gemm256_impl<CODE, ALLOW_HALF, DENSE_ONLY, BF16_OUT>(it, lds, a, ob, tb0, nth, CODE);
}

// Grouped prompt dispatcher: 4-warp 128x64 tile (small T) and 8-warp 128x128 tile (prefill T >= 256).
template <int CODE>
Q4_DEV void q4k_fitq_imma_gpre_code(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & r, int ob) {
    q4k_fitq_imma_gemm_tile<CODE>(it, lds, r, ob, 0, r.mm.T);
}

template <int CODE, bool BF16_OUT = false>
Q4_DEV void q4k_fitq_imma_gpre256_code(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & r, int ob) {
    q4k_fitq_imma_gemm256_impl<CODE, true, BF16_OUT, BF16_OUT>(it, lds, r, ob, 0, r.mm.T, CODE);
}

template <bool C26_ONLY, bool BF16_OUT = false>
Q4_DEV void q4k_fitq_imma_gpre256_dyn(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & r, int ob,
                                      int code) {
    q4k_fitq_imma_gemm256_impl<C26_ONLY ? -2 : -3, true, BF16_OUT, BF16_OUT>(it, lds, r, ob, 0, r.mm.T, code);
}

#else

template <int CODE, int NT_TILES, bool KS1 = false>
Q4_DEV void q4k_fitq_imma_mv(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & a, int ob, int ks_idx) {
    (void) it; (void) lds; (void) a; (void) ob; (void) ks_idx;
}

template <bool C26_ONLY, int NT_TILES, bool KS1 = false>
Q4_DEV void q4k_fitq_imma_mv_dyn(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & a, int ob, int ks_idx,
                                 int code) {
    (void) it; (void) lds; (void) a; (void) ob; (void) ks_idx; (void) code;
}

template <int CODE>
Q4_DEV void q4k_fitq_imma_gemm_tile(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & a, int ob, int tb0,
                                    int nth) {
    (void) it; (void) lds; (void) a; (void) ob; (void) tb0; (void) nth;
}

template <int CODE, bool ALLOW_HALF = false, bool DENSE_ONLY = false, bool BF16_OUT = false>
Q4_DEV void q4k_fitq_imma_gemm256(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & a, int ob, int tb0,
                                  int nth) {
    (void) it; (void) lds; (void) a; (void) ob; (void) tb0; (void) nth;
}

template <int CODE>
Q4_DEV void q4k_fitq_imma_gpre_code(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & r, int ob) {
    (void) it; (void) lds; (void) r; (void) ob;
}

template <int CODE, bool BF16_OUT = false>
Q4_DEV void q4k_fitq_imma_gpre256_code(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & r, int ob) {
    (void) it; (void) lds; (void) r; (void) ob;
}

template <bool C26_ONLY, bool BF16_OUT = false>
Q4_DEV void q4k_fitq_imma_gpre256_dyn(const q4_item & it, unsigned char * lds, const q4a_fitq_imma & r, int ob,
                                      int code) {
    (void) it; (void) lds; (void) r; (void) ob; (void) code;
}

#endif
