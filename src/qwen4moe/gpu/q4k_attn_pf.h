// Project Maya - qwen4moe
//
// gpu/q4k_attn_pf.h - tiled causal FP22 WMMA Flash Attention kernel for batched prompt reading on NVIDIA sm_70+.
//
// Geometry (hd = 256, grp = 8 GQA heads per KV head):
//   - One 256-thread (8-warp) CTA processes BQ = 4 tokens x grp = 8 heads = 32 query rows for one KV head g.
//   - Uses hi/lo FP16 split (hi = f16(v), lo = f16((v - hi) * 2048) -> ~22-bit mantissa) for Q, P, and (when
//     kv_type == F32) K and V. For Q8_0 / F16 KV, K and V are already exact in FP16 so K_lo = V_lo = 0 with zero
//     extra KV reads.
//   - Streams KV in tiles of BK = 32 cells:
//       1. Loads K_hi[32][256] (direct Q8_0 / F16 / F32 dequant, 1 thread per 32-element Q8_0 block) into KV_f16.
//       2. Split-K=2 FP22 WMMA QK^T across 8 warps -> wbuf[8][256] (plus K_lo pass for F32 KV).
//       3. Online softmax in FP32 (1 warp per 4 rows, warp-shuffle max & sum) -> FP22 P (P_hi + P_lo, scaled by
//          32768 for full FP16 dynamic range) + row_alpha[32].
//       4. Loads V_hi[32][256] into KV_f16.
//       5. 8-warp FP22 WMMA PV (reusing loaded V fragments in registers for P_hi and P_lo, plus V_lo pass for F32
//          KV) -> rescales and accumulates into per-thread registers o_reg[2][2][8] via wbuf[warp].
//   - Applies final o / l * sigmoid(gate) directly from registers (1 single launch, no part buffer, no merge).
//   - Handles dense layers (kp == 0, including M-RoPE pin mask), dense-causal QSA (n_sel == (rank + 1) / kp),
//     and sparse QSA fallback (n_sel < (rank + 1) / kp, e.g. context > 8K).

#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4k_attn.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#    include <mma.h>
#elif defined(Q4_GPU_HIP)
#    include "q4k_amd_mma.h"
typedef uint32_t q4_attnpf_v4u __attribute__((ext_vector_type(4)));
#endif

#define Q4_ATTNPF_NT 256
#define Q4_ATTNPF_BQ 4
#define Q4_ATTNPF_GRP 8
#define Q4_ATTNPF_BM 32
#define Q4_ATTNPF_BK 32
#define Q4_ATTNPF_HD 256
#define Q4_ATTNPF_QSTR 264  // 256 + 8 halfs (16-byte aligned, bank-conflict-free)
#define Q4_ATTNPF_PSTR 40   // 32 + 8 halfs (16-byte aligned)
#define Q4_ATTNPF_VSTR 40   // 32 + 8 halfs for transposed Vt[256][40] (16-byte aligned)

template <bool Q_SPLIT>
constexpr size_t q4k_attn_pf_lds() {
#if defined(Q4_GPU_HIP)
    // AMD wave32 WMMA keeps Q_hi in registers; KV_f16 holds K[32][264] or Vt[256][40] (10240 halfs),
    // plus Q_lo[32][264] when Q_SPLIT (F32 KV), P_hi/P_lo[32][40], wbuf[4][256], and scalars.
    // Total <= 31.3 KiB for Q_SPLIT=false (2 CTAs/WGP on RDNA3/3.5), <= 48.2 KiB for Q_SPLIT=true.
    constexpr size_t kv_halfs = (size_t) Q4_ATTNPF_HD * Q4_ATTNPF_VSTR;  // 10240 >= 32*264=8448
    constexpr size_t qlo_halfs = Q_SPLIT ? (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR : 0u;
    return (kv_halfs + qlo_halfs + (size_t) 2 * Q4_ATTNPF_BM * Q4_ATTNPF_PSTR) * sizeof(uint16_t) +
           (size_t) (4 * 256 + 3 * Q4_ATTNPF_BM) * sizeof(float) +
           (size_t) (Q4_ATTNPF_BK * 3 + Q4_ATTNPF_BQ * 3 + Q4_ATTNPF_BQ + 4) * sizeof(int32_t) +
           (size_t) (2 * Q4_ATTNPF_BK) * sizeof(void *) + 128u;
#else
    // Q_hi[32][264] (+ Q_lo[32][264] if Q_SPLIT) + KV_f16[32][264] + P_hi[32][40] + P_lo[32][40] + wbuf + scalars
    constexpr int n_qkv = Q_SPLIT ? 3 : 2;
    return (size_t) (n_qkv * Q4_ATTNPF_BM * Q4_ATTNPF_QSTR + 2 * Q4_ATTNPF_BM * Q4_ATTNPF_PSTR) * sizeof(uint16_t) +
           (size_t) (8 * 256 + 3 * Q4_ATTNPF_BM) * sizeof(float) +
           (size_t) (Q4_ATTNPF_BK * 3 + Q4_ATTNPF_BQ * 3 + Q4_ATTNPF_BQ + 4) * sizeof(int32_t) +
           (size_t) (2 * Q4_ATTNPF_BK) * sizeof(void *) + 128u;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

Q4_DEV void q4k_attnpf_load_kv_row(uint16_t * dst_row, const uint8_t * src_row, uint32_t kt, int b) {
    // b in [0..7]: loads 32 elements [b*32 .. b*32+31] into dst_row + b*32
    __half * out = reinterpret_cast<__half *>(dst_row) + b * 32;
    if (!src_row) {
        const uint4 z  = make_uint4(0u, 0u, 0u, 0u);
        uint4 *     d4 = reinterpret_cast<uint4 *>(out);
        d4[0] = z;
        d4[1] = z;
        d4[2] = z;
        d4[3] = z;
        return;
    }
    if (kt == q4a_kv_q8_0) {
        const uint16_t * bp16 = reinterpret_cast<const uint16_t *>(src_row + b * 34);
        const float      d    = __half2float(__ushort_as_half(bp16[0]));
        __half2 *        o2   = reinterpret_cast<__half2 *>(out);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const uint16_t p = bp16[1 + j];
            const int      x0 = (int) (int8_t) (p & 0xffu);
            const int      x1 = (int) (int8_t) (p >> 8);
            o2[j]             = __floats2half2_rn((float) x0 * d, (float) x1 * d);
        }
    } else if (kt == q4a_kv_f16) {
        const uint4 * s4 = reinterpret_cast<const uint4 *>(src_row + b * 64);
        uint4 *       d4 = reinterpret_cast<uint4 *>(out);
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
    } else {
        const float4 * s4 = reinterpret_cast<const float4 *>(src_row + b * 128);
        __half2 *      o2 = reinterpret_cast<__half2 *>(out);
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            const float4 v = s4[j];
            o2[2 * j]      = __floats2half2_rn(v.x, v.y);
            o2[2 * j + 1]  = __floats2half2_rn(v.z, v.w);
        }
    }
}

Q4_DEV void q4k_attnpf_load_kv_f32_lo(uint16_t * dst_row, const uint8_t * src_row, int b) {
    // Loads the FP22 residual lo = f16((v - f16(v)) * 2048.0f) for F32 KV rows
    __half * out = reinterpret_cast<__half *>(dst_row) + b * 32;
    if (!src_row) {
        const uint4 z  = make_uint4(0u, 0u, 0u, 0u);
        uint4 *     d4 = reinterpret_cast<uint4 *>(out);
        d4[0] = z;
        d4[1] = z;
        d4[2] = z;
        d4[3] = z;
        return;
    }
    const float4 * s4 = reinterpret_cast<const float4 *>(src_row + b * 128);
    __half2 *      o2 = reinterpret_cast<__half2 *>(out);
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) {
        const float4 v   = s4[j];
        const __half h0  = __float2half_rn(v.x);
        const __half h1  = __float2half_rn(v.y);
        const __half h2  = __float2half_rn(v.z);
        const __half h3  = __float2half_rn(v.w);
        o2[2 * j]        = __floats2half2_rn((v.x - __half2float(h0)) * 2048.0f,
                                             (v.y - __half2float(h1)) * 2048.0f);
        o2[2 * j + 1]    = __floats2half2_rn((v.z - __half2float(h2)) * 2048.0f,
                                             (v.w - __half2float(h3)) * 2048.0f);
    }
}

#elif defined(Q4_MMA_AMD_WMMA)

Q4_DEV void q4k_attnpf_amd_load_k_row(uint16_t * dst_row, const uint8_t * src_row, uint32_t kt, int b) {
    uint16_t * out = dst_row + b * 32;
    if (!src_row) {
        const q4_attnpf_v4u z  = {0u, 0u, 0u, 0u};
        q4_attnpf_v4u *     d4 = reinterpret_cast<q4_attnpf_v4u *>(out);
        d4[0] = z;
        d4[1] = z;
        d4[2] = z;
        d4[3] = z;
        return;
    }
    if (kt == q4a_kv_q8_0) {
        const uint8_t * bp = src_row + b * 34;
        const float     d  = q4_f16_to_f32((uint16_t) (bp[0] | ((uint16_t) bp[1] << 8)));
        const int8_t *  q  = reinterpret_cast<const int8_t *>(bp + 2);
        uint32_t *      o2 = reinterpret_cast<uint32_t *>(out);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const uint32_t h0 = q4_f32_to_f16((float) q[2 * j] * d);
            const uint32_t h1 = q4_f32_to_f16((float) q[2 * j + 1] * d);
            o2[j]             = h0 | (h1 << 16);
        }
    } else if (kt == q4a_kv_f16) {
        const q4_attnpf_v4u * s4 = reinterpret_cast<const q4_attnpf_v4u *>(src_row + b * 64);
        q4_attnpf_v4u *       d4 = reinterpret_cast<q4_attnpf_v4u *>(out);
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
    } else {
        const float * s = reinterpret_cast<const float *>(src_row + b * 128);
        uint32_t *    o2 = reinterpret_cast<uint32_t *>(out);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const uint32_t h0 = q4_f32_to_f16(s[2 * j]);
            const uint32_t h1 = q4_f32_to_f16(s[2 * j + 1]);
            o2[j]             = h0 | (h1 << 16);
        }
    }
}

Q4_DEV void q4k_attnpf_amd_load_k_f32_lo(uint16_t * dst_row, const uint8_t * src_row, int b) {
    uint16_t * out = dst_row + b * 32;
    if (!src_row) {
        const q4_attnpf_v4u z  = {0u, 0u, 0u, 0u};
        q4_attnpf_v4u *     d4 = reinterpret_cast<q4_attnpf_v4u *>(out);
        d4[0] = z;
        d4[1] = z;
        d4[2] = z;
        d4[3] = z;
        return;
    }
    const float * s  = reinterpret_cast<const float *>(src_row + b * 128);
    uint32_t *    o2 = reinterpret_cast<uint32_t *>(out);
    Q4_UNROLL
    for (int j = 0; j < 16; ++j) {
        const float    v0 = s[2 * j];
        const float    v1 = s[2 * j + 1];
        const uint16_t h0 = q4_f32_to_f16(v0);
        const uint16_t h1 = q4_f32_to_f16(v1);
        const uint32_t l0 = q4_f32_to_f16((v0 - q4_f16_to_f32(h0)) * 2048.0f);
        const uint32_t l1 = q4_f32_to_f16((v1 - q4_f16_to_f32(h1)) * 2048.0f);
        o2[j]             = l0 | (l1 << 16);
    }
}

// Bank-conflict-free transposed load of V[32][256] -> Vt[256][40]:
// wave b (0..7) handles dims [b*32 .. b*32+31]; lane c (0..31) handles cell c, writing consecutive c across the wave.
Q4_DEV void q4k_attnpf_amd_load_vt(uint16_t * Vt, const uint8_t * src_row, uint32_t kt, int b, int c) {
    uint16_t * base = Vt + (size_t) (b * 32) * Q4_ATTNPF_VSTR + c;
    if (!src_row) {
        Q4_UNROLL
        for (int j = 0; j < 32; ++j) {
            base[(size_t) j * Q4_ATTNPF_VSTR] = 0;
        }
        return;
    }
    if (kt == q4a_kv_q8_0) {
        const uint8_t * bp = src_row + b * 34;
        const float     d  = q4_f16_to_f32((uint16_t) (bp[0] | ((uint16_t) bp[1] << 8)));
        const int8_t *  q  = reinterpret_cast<const int8_t *>(bp + 2);
        Q4_UNROLL
        for (int j = 0; j < 32; ++j) {
            base[(size_t) j * Q4_ATTNPF_VSTR] = q4_f32_to_f16((float) q[j] * d);
        }
    } else if (kt == q4a_kv_f16) {
        const uint16_t * s = reinterpret_cast<const uint16_t *>(src_row + b * 64);
        Q4_UNROLL
        for (int j = 0; j < 32; ++j) {
            base[(size_t) j * Q4_ATTNPF_VSTR] = s[j];
        }
    } else {
        const float * s = reinterpret_cast<const float *>(src_row + b * 128);
        Q4_UNROLL
        for (int j = 0; j < 32; ++j) {
            base[(size_t) j * Q4_ATTNPF_VSTR] = q4_f32_to_f16(s[j]);
        }
    }
}

Q4_DEV void q4k_attnpf_amd_load_vt_f32_lo(uint16_t * Vt, const uint8_t * src_row, int b, int c) {
    uint16_t * base = Vt + (size_t) (b * 32) * Q4_ATTNPF_VSTR + c;
    if (!src_row) {
        Q4_UNROLL
        for (int j = 0; j < 32; ++j) {
            base[(size_t) j * Q4_ATTNPF_VSTR] = 0;
        }
        return;
    }
    const float * s = reinterpret_cast<const float *>(src_row + b * 128);
    Q4_UNROLL
    for (int j = 0; j < 32; ++j) {
        const float    v = s[j];
        const uint16_t h = q4_f32_to_f16(v);
        base[(size_t) j * Q4_ATTNPF_VSTR] = q4_f32_to_f16((v - q4_f16_to_f32(h)) * 2048.0f);
    }
}

#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

Q4_DEV uint32_t q4k_attnpf_smem_u32(const void * p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

Q4_DEV void q4k_attnpf_ldmatrix_x2(uint32_t & r0, uint32_t & r1, const void * ptr) {
    const uint32_t addr = q4k_attnpf_smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}

Q4_DEV void q4k_attnpf_ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
    const uint32_t addr = q4k_attnpf_smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

Q4_DEV void q4k_attnpf_ldmatrix_x4_trans(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
    const uint32_t addr = q4k_attnpf_smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

Q4_DEV void q4k_attnpf_mma_f32(float & d0, float & d1, float & d2, float & d3,
                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                 uint32_t b0, uint32_t b1,
                                 float c0, float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// One 32-cell KV tile for sm_80+: Load K -> MMA QK^T -> (Load V + Softmax) -> MMA PV directly into o_reg[8][4].
// mask_mode: 0 = dense causal (+ optional M-RoPE pin), 1 = sparse union pools (umask[lane/kp]), 2 = sparse tail.
template <bool Q_SPLIT, int MASK_MODE>
Q4_DEV void q4k_attnpf_sm80_tile(const q4_item & it, const q4a_attn & a, uint32_t kt, int nc, int c0,
                                 const uint16_t * Q_hi, const uint16_t * Q_lo, uint16_t * KV_f16,
                                 uint16_t * P_hi, uint16_t * P_lo, float * smS, float * row_m, float * row_l,
                                 float * row_a, const uint8_t ** kr, const uint8_t ** vr, const int32_t * cpos,
                                 const int32_t * qpos, const int32_t * qrank, const int32_t * q_tail0,
                                 const uint8_t * umask, float (&o_reg)[8][4]) {
    const int   tid  = it.tid();
    const int   warp = tid >> 5;
    const int   lane = tid & 31;
    const int   w_m  = warp >> 2;  // 0..1 -> 16 rows
    const int   w_n  = warp & 3;   // 0..3 -> 8 cols in QK^T, 64 dims in PV
    const int   y0   = w_m * 16;
    const float ninf = q4k_ninf();

    // 1. Load K_hi[32][256] into KV_f16
    q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
    q4_sync(it);

    // 2. QK^T via mma.sync.m16n8k16: each warp computes [16][8] across all dk = 0..255 (no split-K reduction!)
    {
        float d_hi[4];
        d_hi[0] = 0.0f;
        d_hi[1] = 0.0f;
        d_hi[2] = 0.0f;
        d_hi[3] = 0.0f;
        const int row_a = y0 + (lane & 15);
        const int col_a = (lane >> 4) * 8;
        const int row_b = w_n * 8 + (lane & 7);
        const int col_b = ((lane >> 3) & 1) * 8;

        if constexpr (Q_SPLIT) {
            float d_lo[4];
            d_lo[0] = 0.0f;
            d_lo[1] = 0.0f;
            d_lo[2] = 0.0f;
            d_lo[3] = 0.0f;
            Q4_UNROLL
            for (int dk = 0; dk < Q4_ATTNPF_HD; dk += 16) {
                uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3, b0, b1;
                q4k_attnpf_ldmatrix_x4(ah0, ah1, ah2, ah3, Q_hi + row_a * Q4_ATTNPF_QSTR + dk + col_a);
                q4k_attnpf_ldmatrix_x2(b0, b1, KV_f16 + row_b * Q4_ATTNPF_QSTR + dk + col_b);
                q4k_attnpf_mma_f32(d_hi[0], d_hi[1], d_hi[2], d_hi[3], ah0, ah1, ah2, ah3, b0, b1,
                                   d_hi[0], d_hi[1], d_hi[2], d_hi[3]);
                q4k_attnpf_ldmatrix_x4(al0, al1, al2, al3, Q_lo + row_a * Q4_ATTNPF_QSTR + dk + col_a);
                q4k_attnpf_mma_f32(d_lo[0], d_lo[1], d_lo[2], d_lo[3], al0, al1, al2, al3, b0, b1,
                                   d_lo[0], d_lo[1], d_lo[2], d_lo[3]);
            }
            if (kt == q4a_kv_f32) {
                q4_sync(it);
                q4k_attnpf_load_kv_f32_lo(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], tid & 7);
                q4_sync(it);
                Q4_UNROLL
                for (int dk = 0; dk < Q4_ATTNPF_HD; dk += 16) {
                    uint32_t ah0, ah1, ah2, ah3, b0, b1;
                    q4k_attnpf_ldmatrix_x4(ah0, ah1, ah2, ah3, Q_hi + row_a * Q4_ATTNPF_QSTR + dk + col_a);
                    q4k_attnpf_ldmatrix_x2(b0, b1, KV_f16 + row_b * Q4_ATTNPF_QSTR + dk + col_b);
                    q4k_attnpf_mma_f32(d_lo[0], d_lo[1], d_lo[2], d_lo[3], ah0, ah1, ah2, ah3, b0, b1,
                                       d_lo[0], d_lo[1], d_lo[2], d_lo[3]);
                }
            }
            Q4_UNROLL
            for (int t = 0; t < 4; ++t) {
                d_hi[t] = d_hi[t] + d_lo[t] * (1.0f / 2048.0f);
            }
        } else {
            Q4_UNROLL
            for (int dk = 0; dk < Q4_ATTNPF_HD; dk += 16) {
                uint32_t ah0, ah1, ah2, ah3, b0, b1;
                q4k_attnpf_ldmatrix_x4(ah0, ah1, ah2, ah3, Q_hi + row_a * Q4_ATTNPF_QSTR + dk + col_a);
                q4k_attnpf_ldmatrix_x2(b0, b1, KV_f16 + row_b * Q4_ATTNPF_QSTR + dk + col_b);
                q4k_attnpf_mma_f32(d_hi[0], d_hi[1], d_hi[2], d_hi[3], ah0, ah1, ah2, ah3, b0, b1,
                                   d_hi[0], d_hi[1], d_hi[2], d_hi[3]);
            }
        }
        const int r0 = y0 + (lane >> 2);
        const int r1 = r0 + 8;
        const int c  = w_n * 8 + (lane & 3) * 2;
        smS[r0 * 33 + c]     = d_hi[0];
        smS[r0 * 33 + c + 1] = d_hi[1];
        smS[r1 * 33 + c]     = d_hi[2];
        smS[r1 * 33 + c + 1] = d_hi[3];
    }
    q4_sync(it);

    // 3. Load V_hi[32][256] into KV_f16 + 4. Online Softmax over smS (no SMEM overlap, combined in 1 barrier!)
    q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);

    {
        const int     cell   = c0 + lane;
        const int     cp0    = (MASK_MODE == 0 && a.kp == 0 && lane < nc) ? cpos[lane * 3 + 0] : 0;
        const int     cp1    = (MASK_MODE == 0 && a.kp == 0 && lane < nc) ? cpos[lane * 3 + 1] : 0;
        const int     cp2    = (MASK_MODE == 0 && a.kp == 0 && lane < nc) ? cpos[lane * 3 + 2] : 0;
        const uint8_t um_bit = (MASK_MODE == 1 && lane < nc) ? umask[lane / a.kp] : 0u;

        Q4_UNROLL
        for (int ri = 0; ri < 4; ++ri) {
            const int r = warp * 4 + ri;
            const int q = r >> 3;
            bool      ok;
            if constexpr (MASK_MODE == 0) {
                const int rk = qrank[q];
                ok           = (lane < nc) && (cell <= rk);
                if (ok && a.kp == 0) {
                    const int p0 = qpos[q * 3 + 0];
                    const int p1 = qpos[q * 3 + 1];
                    const int p2 = qpos[q * 3 + 2];
                    if (cp0 > p0 || (cp0 == p0 && (cp1 > p1 || (cp1 == p1 && cp2 > p2)))) {
                        ok = false;
                    }
                }
            } else if constexpr (MASK_MODE == 1) {
                ok = (lane < nc) && (((um_bit >> q) & 1u) != 0u);
            } else {
                ok = (lane < nc) && (cell >= q_tail0[q]) && (cell <= qrank[q]);
            }
            const float s      = ok ? (smS[r * 33 + lane] * a.scale) : ninf;
            float       m_tile = s;
            Q4_UNROLL
            for (int off = 16; off >= 1; off >>= 1) {
                m_tile = fmaxf(m_tile, q4_shfl_xor(it, m_tile, off));
            }
            const float m_old = row_m[r];
            const float m_new = fmaxf(m_old, m_tile);
            float       alpha = 0.0f;
            float       pv    = 0.0f;
            if (m_new > ninf) {
                alpha = (m_old > ninf) ? expf(m_old - m_new) : 0.0f;
                pv    = (s > ninf) ? expf(s - m_new) : 0.0f;
            }
            float l_tile = pv;
            Q4_UNROLL
            for (int off = 16; off >= 1; off >>= 1) {
                l_tile = l_tile + q4_shfl_xor(it, l_tile, off);
            }
            const float  ps = pv * 32768.0f;
            const __half ph = __float2half_rn(ps);
            reinterpret_cast<__half *>(P_hi + r * Q4_ATTNPF_PSTR)[lane] = ph;
            if constexpr (Q_SPLIT) {
                const __half pl = __float2half_rn((ps - __half2float(ph)) * 2048.0f);
                reinterpret_cast<__half *>(P_lo + r * Q4_ATTNPF_PSTR)[lane] = pl;
            }
            if (lane == 0) {
                row_m[r] = m_new;
                row_l[r] = row_l[r] * alpha + l_tile;
                row_a[r] = alpha;
            }
        }
    }
    q4_sync(it);

    // 5. PV via mma.sync.m16n8k16 + ldmatrix.trans directly in o_reg[8][4] (ZERO wbuf, ZERO internal syncs!)
    {
        const int   r0     = y0 + (lane >> 2);
        const int   r1     = r0 + 8;
        const float a0     = row_a[r0];
        const float a1     = row_a[r1];
        const int   d_base = w_n * 64;
        Q4_UNROLL
        for (int nt = 0; nt < 8; ++nt) {
            o_reg[nt][0] = o_reg[nt][0] * a0;
            o_reg[nt][1] = o_reg[nt][1] * a0;
            o_reg[nt][2] = o_reg[nt][2] * a1;
            o_reg[nt][3] = o_reg[nt][3] * a1;
        }

        const int row_a = y0 + (lane & 15);
        const int col_a = (lane >> 4) * 8;
        const int row_b = lane & 15;
        const int col_b = (lane >> 4) * 8;

        // Preload P_hi (and P_lo when Q_SPLIT) fragments for c16 = 0 and c16 = 16 once
        uint32_t ph0_0, ph0_1, ph0_2, ph0_3, ph1_0, ph1_1, ph1_2, ph1_3;
        uint32_t pl0_0 = 0, pl0_1 = 0, pl0_2 = 0, pl0_3 = 0, pl1_0 = 0, pl1_1 = 0, pl1_2 = 0, pl1_3 = 0;
        q4k_attnpf_ldmatrix_x4(ph0_0, ph0_1, ph0_2, ph0_3, P_hi + row_a * Q4_ATTNPF_PSTR + 0 + col_a);
        q4k_attnpf_ldmatrix_x4(ph1_0, ph1_1, ph1_2, ph1_3, P_hi + row_a * Q4_ATTNPF_PSTR + 16 + col_a);
        if constexpr (Q_SPLIT) {
            q4k_attnpf_ldmatrix_x4(pl0_0, pl0_1, pl0_2, pl0_3, P_lo + row_a * Q4_ATTNPF_PSTR + 0 + col_a);
            q4k_attnpf_ldmatrix_x4(pl1_0, pl1_1, pl1_2, pl1_3, P_lo + row_a * Q4_ATTNPF_PSTR + 16 + col_a);
        }

        Q4_UNROLL
        for (int nt2 = 0; nt2 < 4; ++nt2) {
            const int d_off = d_base + nt2 * 16;
            float     hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;
            float     hi4 = 0.0f, hi5 = 0.0f, hi6 = 0.0f, hi7 = 0.0f;

            uint32_t b0_0, b0_1, b0_2, b0_3, b1_0, b1_1, b1_2, b1_3;
            q4k_attnpf_ldmatrix_x4_trans(b0_0, b0_1, b0_2, b0_3, KV_f16 + row_b * Q4_ATTNPF_QSTR + d_off + col_b);
            q4k_attnpf_ldmatrix_x4_trans(b1_0, b1_1, b1_2, b1_3,
                                         KV_f16 + (16 + row_b) * Q4_ATTNPF_QSTR + d_off + col_b);

            q4k_attnpf_mma_f32(hi0, hi1, hi2, hi3, ph0_0, ph0_1, ph0_2, ph0_3, b0_0, b0_1, hi0, hi1, hi2, hi3);
            q4k_attnpf_mma_f32(hi4, hi5, hi6, hi7, ph0_0, ph0_1, ph0_2, ph0_3, b0_2, b0_3, hi4, hi5, hi6, hi7);
            q4k_attnpf_mma_f32(hi0, hi1, hi2, hi3, ph1_0, ph1_1, ph1_2, ph1_3, b1_0, b1_1, hi0, hi1, hi2, hi3);
            q4k_attnpf_mma_f32(hi4, hi5, hi6, hi7, ph1_0, ph1_1, ph1_2, ph1_3, b1_2, b1_3, hi4, hi5, hi6, hi7);

            if constexpr (Q_SPLIT) {
                float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
                float lo4 = 0.0f, lo5 = 0.0f, lo6 = 0.0f, lo7 = 0.0f;
                q4k_attnpf_mma_f32(lo0, lo1, lo2, lo3, pl0_0, pl0_1, pl0_2, pl0_3, b0_0, b0_1, lo0, lo1, lo2, lo3);
                q4k_attnpf_mma_f32(lo4, lo5, lo6, lo7, pl0_0, pl0_1, pl0_2, pl0_3, b0_2, b0_3, lo4, lo5, lo6, lo7);
                q4k_attnpf_mma_f32(lo0, lo1, lo2, lo3, pl1_0, pl1_1, pl1_2, pl1_3, b1_0, b1_1, lo0, lo1, lo2, lo3);
                q4k_attnpf_mma_f32(lo4, lo5, lo6, lo7, pl1_0, pl1_1, pl1_2, pl1_3, b1_2, b1_3, lo4, lo5, lo6, lo7);
                hi0 = hi0 + lo0 * (1.0f / 2048.0f);
                hi1 = hi1 + lo1 * (1.0f / 2048.0f);
                hi2 = hi2 + lo2 * (1.0f / 2048.0f);
                hi3 = hi3 + lo3 * (1.0f / 2048.0f);
                hi4 = hi4 + lo4 * (1.0f / 2048.0f);
                hi5 = hi5 + lo5 * (1.0f / 2048.0f);
                hi6 = hi6 + lo6 * (1.0f / 2048.0f);
                hi7 = hi7 + lo7 * (1.0f / 2048.0f);
            }

            o_reg[2 * nt2][0]     = o_reg[2 * nt2][0] + hi0 * (1.0f / 32768.0f);
            o_reg[2 * nt2][1]     = o_reg[2 * nt2][1] + hi1 * (1.0f / 32768.0f);
            o_reg[2 * nt2][2]     = o_reg[2 * nt2][2] + hi2 * (1.0f / 32768.0f);
            o_reg[2 * nt2][3]     = o_reg[2 * nt2][3] + hi3 * (1.0f / 32768.0f);
            o_reg[2 * nt2 + 1][0] = o_reg[2 * nt2 + 1][0] + hi4 * (1.0f / 32768.0f);
            o_reg[2 * nt2 + 1][1] = o_reg[2 * nt2 + 1][1] + hi5 * (1.0f / 32768.0f);
            o_reg[2 * nt2 + 1][2] = o_reg[2 * nt2 + 1][2] + hi6 * (1.0f / 32768.0f);
            o_reg[2 * nt2 + 1][3] = o_reg[2 * nt2 + 1][3] + hi7 * (1.0f / 32768.0f);
        }

        if (kt == q4a_kv_f32) {
            q4_sync(it);
            q4k_attnpf_load_kv_f32_lo(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], tid & 7);
            q4_sync(it);
            Q4_UNROLL
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                const int d_off = d_base + nt2 * 16;
                float     lo0   = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
                float     lo4   = 0.0f, lo5 = 0.0f, lo6 = 0.0f, lo7 = 0.0f;
                uint32_t  b0_0, b0_1, b0_2, b0_3, b1_0, b1_1, b1_2, b1_3;
                q4k_attnpf_ldmatrix_x4_trans(b0_0, b0_1, b0_2, b0_3, KV_f16 + row_b * Q4_ATTNPF_QSTR + d_off + col_b);
                q4k_attnpf_ldmatrix_x4_trans(b1_0, b1_1, b1_2, b1_3,
                                             KV_f16 + (16 + row_b) * Q4_ATTNPF_QSTR + d_off + col_b);
                q4k_attnpf_mma_f32(lo0, lo1, lo2, lo3, ph0_0, ph0_1, ph0_2, ph0_3, b0_0, b0_1, lo0, lo1, lo2, lo3);
                q4k_attnpf_mma_f32(lo4, lo5, lo6, lo7, ph0_0, ph0_1, ph0_2, ph0_3, b0_2, b0_3, lo4, lo5, lo6, lo7);
                q4k_attnpf_mma_f32(lo0, lo1, lo2, lo3, ph1_0, ph1_1, ph1_2, ph1_3, b1_0, b1_1, lo0, lo1, lo2, lo3);
                q4k_attnpf_mma_f32(lo4, lo5, lo6, lo7, ph1_0, ph1_1, ph1_2, ph1_3, b1_2, b1_3, lo4, lo5, lo6, lo7);
                o_reg[2 * nt2][0]     = o_reg[2 * nt2][0] + lo0 * (1.0f / (2048.0f * 32768.0f));
                o_reg[2 * nt2][1]     = o_reg[2 * nt2][1] + lo1 * (1.0f / (2048.0f * 32768.0f));
                o_reg[2 * nt2][2]     = o_reg[2 * nt2][2] + lo2 * (1.0f / (2048.0f * 32768.0f));
                o_reg[2 * nt2][3]     = o_reg[2 * nt2][3] + lo3 * (1.0f / (2048.0f * 32768.0f));
                o_reg[2 * nt2 + 1][0] = o_reg[2 * nt2 + 1][0] + lo4 * (1.0f / (2048.0f * 32768.0f));
                o_reg[2 * nt2 + 1][1] = o_reg[2 * nt2 + 1][1] + lo5 * (1.0f / (2048.0f * 32768.0f));
                o_reg[2 * nt2 + 1][2] = o_reg[2 * nt2 + 1][2] + lo6 * (1.0f / (2048.0f * 32768.0f));
                o_reg[2 * nt2 + 1][3] = o_reg[2 * nt2 + 1][3] + lo7 * (1.0f / (2048.0f * 32768.0f));
            }
        }
    }
    q4_sync(it);
}

#endif  // __CUDA_ARCH__ >= 800

template <int NT, bool Q_SPLIT>
Q4_DEV void q4k_attn_pf(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(NT == Q4_ATTNPF_NT, "q4k_attn_pf: NT is 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const q4_step & st = *a.seq.step;
    const int       t0 = it.bx() * Q4_ATTNPF_BQ;
    if (t0 >= st.T) {
        return;
    }
    const int      g    = it.by();
    const int      tid  = it.tid();
    const int      warp = tid >> 5;
    const int      lane = tid & 31;
    const uint32_t kt   = a.kv.kv_type;
    const float    ninf = q4k_ninf();

    unsigned char *  p      = lds;
    uint16_t *       Q_hi   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR);
    uint16_t *       Q_lo   = Q_SPLIT ? q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR) : nullptr;
    uint16_t *       KV_f16 = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR);
    uint16_t *       P_hi   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR);
    uint16_t *       P_lo   = Q_SPLIT ? q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR) : nullptr;
    float *          smS    = q4_lds_take<float>(p, (size_t) Q4_ATTNPF_BM * 33u);
    float *          row_m  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    float *          row_l  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    float *          row_a  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    const uint8_t ** kr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    const uint8_t ** vr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    int32_t *        cpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BK * 3);
    int32_t *        qpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ * 3);
    int32_t *        qrank  = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    int32_t *        flags  = q4_lds_take<int32_t>(p, 4);
    uint8_t *        umask  = q4_lds_take<uint8_t>(p, Q4_ATTNPF_BK);
    int32_t *        qnsel  = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    int32_t *        qtail0 = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    const int32_t ** qpl    = q4_lds_take<const int32_t *>(p, Q4_ATTNPF_BQ);

    // Load Q[32][256] into Q_hi (+ Q_lo if Q_SPLIT)
    {
        const int r   = tid >> 3;
        const int b   = tid & 7;
        const int q   = r >> 3;
        const int h   = g * Q4_ATTNPF_GRP + (r & 7);
        const int t   = t0 + q;
        __half2 * oh2 = reinterpret_cast<__half2 *>(Q_hi + r * Q4_ATTNPF_QSTR + b * 32);
        __half2 * ol2 = Q_SPLIT ? reinterpret_cast<__half2 *>(Q_lo + r * Q4_ATTNPF_QSTR + b * 32) : nullptr;
        if (t < st.T) {
            const float4 * s4 = reinterpret_cast<const float4 *>(
                a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + b * 32);
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const float4 v  = s4[j];
                const __half h0 = __float2half_rn(v.x);
                const __half h1 = __float2half_rn(v.y);
                const __half h2 = __float2half_rn(v.z);
                const __half h3 = __float2half_rn(v.w);
                oh2[2 * j]      = __halves2half2(h0, h1);
                oh2[2 * j + 1]  = __halves2half2(h2, h3);
                if constexpr (Q_SPLIT) {
                    ol2[2 * j] = __floats2half2_rn((v.x - __half2float(h0)) * 2048.0f,
                                                   (v.y - __half2float(h1)) * 2048.0f);
                    ol2[2 * j + 1] = __floats2half2_rn((v.z - __half2float(h2)) * 2048.0f,
                                                       (v.w - __half2float(h3)) * 2048.0f);
                }
            }
        } else {
            const uint4 z   = make_uint4(0u, 0u, 0u, 0u);
            uint4 *     dh4 = reinterpret_cast<uint4 *>(oh2);
            dh4[0] = z; dh4[1] = z; dh4[2] = z; dh4[3] = z;
            if constexpr (Q_SPLIT) {
                uint4 * dl4 = reinterpret_cast<uint4 *>(ol2);
                dl4[0] = z; dl4[1] = z; dl4[2] = z; dl4[3] = z;
            }
        }
    }

    if (tid < Q4_ATTNPF_BM) {
        row_m[tid] = ninf;
        row_l[tid] = 0.0f;
        row_a[tid] = 0.0f;
    }
    if (tid == 0) {
        flags[0] = 0;
        flags[1] = -1;
    }
    q4_sync(it);

    if (tid < Q4_ATTNPF_BQ) {
        const int t = t0 + tid;
        if (t < st.T) {
            const int rk = st.n0 + t;
            qrank[tid]   = rk;
            if (a.kp == 0) {
                const int32_t * pin = q4a_pin(a.seq) + (int64_t) t * 4;
                qpos[tid * 3 + 0]   = pin[0];
                qpos[tid * 3 + 1]   = pin[1];
                qpos[tid * 3 + 2]   = pin[2];
                qnsel[tid]          = 0;
                qtail0[tid]         = 1;
                qpl[tid]            = nullptr;
            } else {
                const int n_s = a.n_sel[t];
                const int nt  = (rk + 1) % a.kp;
                qnsel[tid]    = n_s;
                qtail0[tid]   = rk + 1 - nt;
                qpl[tid]      = a.pools + (int64_t) t * a.ld_pools;
                if (n_s != (rk + 1) / a.kp) {
                    atomicOr(&flags[0], 1);
                }
            }
            atomicMax(&flags[1], rk);
        } else {
            qrank[tid]  = -1;
            qnsel[tid]  = 0;
            qtail0[tid] = 1;
            qpl[tid]    = nullptr;
        }
    }
    q4_sync(it);

    const int any_sparse = flags[0];
    const int rank_max   = flags[1];
    if (rank_max < 0) {
        return;
    }

    const bool tc_sparse_ok = any_sparse && a.kp > 0 && a.kp <= Q4_ATTNPF_BK && (Q4_ATTNPF_BK % a.kp == 0);
    if (!any_sparse || tc_sparse_ok) {
        float o_reg[8][4];
        Q4_UNROLL
        for (int nt = 0; nt < 8; ++nt) {
            o_reg[nt][0] = 0.0f;
            o_reg[nt][1] = 0.0f;
            o_reg[nt][2] = 0.0f;
            o_reg[nt][3] = 0.0f;
        }

        if (!any_sparse) {
            for (int c0 = 0; c0 <= rank_max; c0 += Q4_ATTNPF_BK) {
                const int nc = (rank_max + 1 - c0) < Q4_ATTNPF_BK ? (rank_max + 1 - c0) : Q4_ATTNPF_BK;
                if (tid < Q4_ATTNPF_BK) {
                    if (tid < nc) {
                        const int cell = c0 + tid;
                        kr[tid]        = q4a_k_row(a.kv, st.slot, cell, g);
                        vr[tid]        = q4a_v_row(a.kv, st.slot, cell, g);
                        if (a.kp == 0) {
                            const int32_t * cp = q4a_cell_pos(a.kv, st.slot, cell);
                            cpos[tid * 3 + 0]  = cp[0];
                            cpos[tid * 3 + 1]  = cp[1];
                            cpos[tid * 3 + 2]  = cp[2];
                        }
                    } else {
                        kr[tid] = nullptr;
                        vr[tid] = nullptr;
                    }
                }
                q4_sync(it);
                q4k_attnpf_sm80_tile<Q_SPLIT, 0>(it, a, kt, nc, c0, Q_hi, Q_lo, KV_f16, P_hi, P_lo, smS, row_m, row_l,
                                                 row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_reg);
            }
        } else {
            // Union-of-Pools Tensor-Core Sparse QSA Attention
            const int       kp      = a.kp;
            const int       mp      = Q4_ATTNPF_BK / kp;
            int             sp_idx  = 0;
            const int       sp_nsel = (warp == 0 && lane < Q4_ATTNPF_BQ) ? qnsel[lane] : 0;
            const int32_t * sp_pl   = (warp == 0 && lane < Q4_ATTNPF_BQ) ? qpl[lane] : nullptr;

            for (;;) {
                if (warp == 0) {
                    int       p_cnt   = 0;
                    int       my_pool = -1;
                    const int lane_b  = lane / kp;
                    for (int b = 0; b < mp; ++b) {
                        const int cand  = (lane < Q4_ATTNPF_BQ && sp_idx < sp_nsel) ? sp_pl[sp_idx] : 0x7fffffff;
                        int       min_p = cand;
                        min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 1));
                        min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 2));
                        min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 4));
                        min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 8));
                        min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 16));
                        if (min_p == 0x7fffffff) {
                            break;
                        }
                        int m4 = (lane < Q4_ATTNPF_BQ && cand == min_p) ? (1 << lane) : 0;
                        m4     = m4 | q4_shfl_xor(it, m4, 1);
                        m4     = m4 | q4_shfl_xor(it, m4, 2);
                        if (lane < Q4_ATTNPF_BQ && cand == min_p) {
                            ++sp_idx;
                        }
                        if (lane_b == b) {
                            my_pool = min_p;
                        }
                        if (lane == 0) {
                            umask[b] = (uint8_t) m4;
                        }
                        ++p_cnt;
                    }
                    if (lane == 0) {
                        flags[2] = p_cnt;
                    }
                    if (lane_b < p_cnt) {
                        const int cell = my_pool * kp + (lane - lane_b * kp);
                        kr[lane]       = q4a_k_row(a.kv, st.slot, cell, g);
                        vr[lane]       = q4a_v_row(a.kv, st.slot, cell, g);
                    } else {
                        kr[lane] = nullptr;
                        vr[lane] = nullptr;
                    }
                }
                q4_sync(it);
                const int p_cnt = flags[2];
                if (p_cnt == 0) {
                    break;
                }
                q4k_attnpf_sm80_tile<Q_SPLIT, 1>(it, a, kt, p_cnt * kp, 0, Q_hi, Q_lo, KV_f16, P_hi, P_lo, smS, row_m,
                                                 row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_reg);
            }

            // Final causal tail tile across tokens with non-empty tail [qtail0[q] .. qrank[q]]
            int tail_lo = 0x7fffffff;
            int tail_hi = -1;
            Q4_UNROLL
            for (int q = 0; q < Q4_ATTNPF_BQ; ++q) {
                if (qtail0[q] <= qrank[q]) {
                    if (qtail0[q] < tail_lo) {
                        tail_lo = qtail0[q];
                    }
                    if (qrank[q] > tail_hi) {
                        tail_hi = qrank[q];
                    }
                }
            }
            for (int tc0 = tail_lo; tc0 <= tail_hi; tc0 += Q4_ATTNPF_BK) {
                const int nc = (tail_hi + 1 - tc0) < Q4_ATTNPF_BK ? (tail_hi + 1 - tc0) : Q4_ATTNPF_BK;
                if (tid < Q4_ATTNPF_BK) {
                    if (tid < nc) {
                        const int cell = tc0 + tid;
                        kr[tid]        = q4a_k_row(a.kv, st.slot, cell, g);
                        vr[tid]        = q4a_v_row(a.kv, st.slot, cell, g);
                    } else {
                        kr[tid] = nullptr;
                        vr[tid] = nullptr;
                    }
                }
                q4_sync(it);
                q4k_attnpf_sm80_tile<Q_SPLIT, 2>(it, a, kt, nc, tc0, Q_hi, Q_lo, KV_f16, P_hi, P_lo, smS, row_m, row_l,
                                                 row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_reg);
            }
        }

        // 6. Finalize directly from registers via coalesced float2 writes
        const int   w_m    = warp >> 2;
        const int   w_d    = warp & 3;
        const int   d_base = w_d * 64;
        const int   r0     = w_m * 16 + (lane >> 2);
        const int   r1     = r0 + 8;
        const int   q0     = r0 >> 3;
        const int   q1     = r1 >> 3;
        const int   t_r0   = t0 + q0;
        const int   t_r1   = t0 + q1;
        const int   h0     = g * Q4_ATTNPF_GRP + (r0 & 7);
        const int   h1     = g * Q4_ATTNPF_GRP + (r1 & 7);
        const float il0    = row_l[r0] > 0.0f ? (1.0f / row_l[r0]) : 0.0f;
        const float il1    = row_l[r1] > 0.0f ? (1.0f / row_l[r1]) : 0.0f;
        Q4_UNROLL
        for (int nt = 0; nt < 8; ++nt) {
            const int d = d_base + nt * 8 + (lane & 3) * 2;
            if (t_r0 < st.T) {
                const int64_t off  = ((int64_t) t_r0 * a.nh + h0) * Q4_ATTNPF_HD + d;
                const float   att0 = o_reg[nt][0] * il0;
                const float   att1 = o_reg[nt][1] * il0;
                if (a.pregate) {
                    *reinterpret_cast<float2 *>(a.pregate + off) = make_float2(att0, att1);
                }
                const float2 g2 = *reinterpret_cast<const float2 *>(a.gate + off);
                *reinterpret_cast<float2 *>(a.out + off) =
                    make_float2(att0 * q4x_sigmoid(g2.x), att1 * q4x_sigmoid(g2.y));
            }
            if (t_r1 < st.T) {
                const int64_t off  = ((int64_t) t_r1 * a.nh + h1) * Q4_ATTNPF_HD + d;
                const float   att0 = o_reg[nt][2] * il1;
                const float   att1 = o_reg[nt][3] * il1;
                if (a.pregate) {
                    *reinterpret_cast<float2 *>(a.pregate + off) = make_float2(att0, att1);
                }
                const float2 g2 = *reinterpret_cast<const float2 *>(a.gate + off);
                *reinterpret_cast<float2 *>(a.out + off) =
                    make_float2(att0 * q4x_sigmoid(g2.x), att1 * q4x_sigmoid(g2.y));
            }
        }
        return;
    }

    // Scalar fallback only when kp > BK or BK % kp != 0
    {
        const int kp = a.kp;
        for (int q = 0; q < Q4_ATTNPF_BQ; ++q) {
            const int t = t0 + q;
            if (t >= st.T) {
                break;
            }
            const int       rk     = st.n0 + t;
            const int       n_sel  = a.n_sel[t];
            const int       n_tail = (rk + 1) % kp;
            const int       n_kept = n_sel * kp + n_tail;
            const int32_t * pl     = a.pools + (int64_t) t * a.ld_pools;

            const int     h_loc = warp;
            const int     h     = g * Q4_ATTNPF_GRP + h_loc;
            float         qv[8], ov[8];
            const float * qsrc = a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD;
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                qv[j] = qsrc[j * 32 + lane];
                ov[j] = 0.0f;
            }
            float m_cur = ninf;
            float l_cur = 0.0f;

            for (int e0 = 0; e0 < n_kept; e0 += Q4_ATTNPF_BK) {
                const int nc = (n_kept - e0) < Q4_ATTNPF_BK ? (n_kept - e0) : Q4_ATTNPF_BK;
                if (tid < Q4_ATTNPF_BK) {
                    if (tid < nc) {
                        const int e    = e0 + tid;
                        const int cell = e < n_sel * kp ? pl[e / kp] * kp + e % kp
                                                        : rk + 1 - n_tail + (e - n_sel * kp);
                        kr[tid] = q4a_k_row(a.kv, st.slot, cell, g);
                        vr[tid] = q4a_v_row(a.kv, st.slot, cell, g);
                    } else {
                        kr[tid] = nullptr;
                        vr[tid] = nullptr;
                    }
                }
                q4_sync(it);
                q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
                q4_sync(it);

                float scores[Q4_ATTNPF_BK];
                float m_tile = ninf;
                for (int c = 0; c < nc; ++c) {
                    const __half * krow = reinterpret_cast<const __half *>(KV_f16 + c * Q4_ATTNPF_QSTR);
                    float          dot  = 0.0f;
                    Q4_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        dot = fmaf(qv[j], __half2float(krow[j * 32 + lane]), dot);
                    }
                    Q4_UNROLL
                    for (int off = 16; off >= 1; off >>= 1) {
                        dot = dot + q4_shfl_xor(it, dot, off);
                    }
                    const float sc = dot * a.scale;
                    scores[c]      = sc;
                    m_tile         = fmaxf(m_tile, sc);
                }
                q4_sync(it);
                q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);
                q4_sync(it);

                const float m_new = fmaxf(m_cur, m_tile);
                const float alpha = (m_cur > ninf) ? expf(m_cur - m_new) : 0.0f;
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    ov[j] = ov[j] * alpha;
                }
                float l_tile = 0.0f;
                for (int c = 0; c < nc; ++c) {
                    const float    w    = expf(scores[c] - m_new);
                    l_tile              = l_tile + w;
                    const __half * vrow = reinterpret_cast<const __half *>(KV_f16 + c * Q4_ATTNPF_QSTR);
                    Q4_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        ov[j] = fmaf(w, __half2float(vrow[j * 32 + lane]), ov[j]);
                    }
                }
                m_cur = m_new;
                l_cur = l_cur * alpha + l_tile;
                q4_sync(it);
            }

            const int64_t base = ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD;
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const int   d   = j * 32 + lane;
                const float att = ov[j] / l_cur;
                if (a.pregate) {
                    a.pregate[base + d] = att;
                }
                a.out[base + d] = att * q4x_sigmoid(a.gate[base + d]);
            }
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const q4_step & st = *a.seq.step;
    const int       t0 = it.bx() * Q4_ATTNPF_BQ;
    if (t0 >= st.T) {
        return;
    }
    const int      g    = it.by();
    const int      tid  = it.tid();
    const int      warp = tid >> 5;
    const int      lane = tid & 31;
    const uint32_t kt   = a.kv.kv_type;
    const float    ninf = q4k_ninf();

    // Carve SMEM (16-byte aligned)
    unsigned char *  p      = lds;
    uint16_t *       Q_hi   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR);
    uint16_t *       Q_lo   = Q_SPLIT ? q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR) : nullptr;
    uint16_t *       KV_f16 = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR);
    uint16_t *       P_hi   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR);
    uint16_t *       P_lo   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR);
    float *          wbuf   = q4_lds_take<float>(p, 8u * 256u);
    float *          row_m  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    float *          row_l  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    float *          row_a  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    const uint8_t ** kr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    const uint8_t ** vr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    int32_t *        cpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BK * 3);
    int32_t *        qpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ * 3);
    int32_t *        qrank  = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    int32_t *        flags  = q4_lds_take<int32_t>(p, 4);

    // Load Q[32][256] into Q_hi + Q_lo (8 threads per row, 32 floats per thread via float4)
    {
        const int r   = tid >> 3;
        const int b   = tid & 7;
        const int q   = r >> 3;
        const int h   = g * Q4_ATTNPF_GRP + (r & 7);
        const int t   = t0 + q;
        __half2 * oh2 = reinterpret_cast<__half2 *>(Q_hi + r * Q4_ATTNPF_QSTR + b * 32);
        __half2 * ol2 = Q_SPLIT ? reinterpret_cast<__half2 *>(Q_lo + r * Q4_ATTNPF_QSTR + b * 32) : nullptr;
        if (t < st.T) {
            const float4 * s4 = reinterpret_cast<const float4 *>(
                a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + b * 32);
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const float4 v  = s4[j];
                const __half h0 = __float2half_rn(v.x);
                const __half h1 = __float2half_rn(v.y);
                const __half h2 = __float2half_rn(v.z);
                const __half h3 = __float2half_rn(v.w);
                oh2[2 * j]      = __halves2half2(h0, h1);
                oh2[2 * j + 1]  = __halves2half2(h2, h3);
                if constexpr (Q_SPLIT) {
                    ol2[2 * j]     = __floats2half2_rn((v.x - __half2float(h0)) * 2048.0f,
                                                       (v.y - __half2float(h1)) * 2048.0f);
                    ol2[2 * j + 1] = __floats2half2_rn((v.z - __half2float(h2)) * 2048.0f,
                                                       (v.w - __half2float(h3)) * 2048.0f);
                }
            }
        } else {
            const uint4 z   = make_uint4(0u, 0u, 0u, 0u);
            uint4 *     dh4 = reinterpret_cast<uint4 *>(oh2);
            dh4[0] = z; dh4[1] = z; dh4[2] = z; dh4[3] = z;
            if constexpr (Q_SPLIT) {
                uint4 * dl4 = reinterpret_cast<uint4 *>(ol2);
                dl4[0] = z; dl4[1] = z; dl4[2] = z; dl4[3] = z;
            }
        }
    }

    if (tid < Q4_ATTNPF_BM) {
        row_m[tid] = ninf;
        row_l[tid] = 0.0f;
        row_a[tid] = 0.0f;
    }
    if (tid == 0) {
        flags[0] = 0;   // any_sparse
        flags[1] = -1;  // rank_max
    }
    q4_sync(it);

    if (tid < Q4_ATTNPF_BQ) {
        const int t = t0 + tid;
        if (t < st.T) {
            const int rk = st.n0 + t;
            qrank[tid]   = rk;
            if (a.kp == 0) {
                const int32_t * pin = q4a_pin(a.seq) + (int64_t) t * 4;
                qpos[tid * 3 + 0]   = pin[0];
                qpos[tid * 3 + 1]   = pin[1];
                qpos[tid * 3 + 2]   = pin[2];
            } else {
                if (a.n_sel[t] != (rk + 1) / a.kp) {
                    atomicOr(&flags[0], 1);
                }
            }
            atomicMax(&flags[1], rk);
        } else {
            qrank[tid] = -1;
        }
    }
    q4_sync(it);

    const int any_sparse = flags[0];
    const int rank_max   = flags[1];
    if (rank_max < 0) {
        return;
    }

    if (!any_sparse) {
        float o_reg[2][2][8];
        Q4_UNROLL
        for (int rm = 0; rm < 2; ++rm) {
            Q4_UNROLL
            for (int cn = 0; cn < 2; ++cn) {
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    o_reg[rm][cn][k] = 0.0f;
                }
            }
        }

        const int qk_tile = warp & 3;           // 0..3 -> (rm, cn) in 2x2
        const int qk_rm   = qk_tile >> 1;       // 0..1
        const int qk_cn   = qk_tile & 1;        // 0..1
        const int qk_d0   = (warp >> 2) * 128;  // split-K=2: warps 0..3 -> 0..127, warps 4..7 -> 128..255

        for (int c0 = 0; c0 <= rank_max; c0 += Q4_ATTNPF_BK) {
            const int nc = (rank_max + 1 - c0) < Q4_ATTNPF_BK ? (rank_max + 1 - c0) : Q4_ATTNPF_BK;

            if (tid < Q4_ATTNPF_BK) {
                if (tid < nc) {
                    const int cell = c0 + tid;
                    kr[tid]        = q4a_k_row(a.kv, st.slot, cell, g);
                    vr[tid]        = q4a_v_row(a.kv, st.slot, cell, g);
                    if (a.kp == 0) {
                        const int32_t * cp = q4a_cell_pos(a.kv, st.slot, cell);
                        cpos[tid * 3 + 0]  = cp[0];
                        cpos[tid * 3 + 1]  = cp[1];
                        cpos[tid * 3 + 2]  = cp[2];
                    }
                } else {
                    kr[tid] = nullptr;
                    vr[tid] = nullptr;
                }
            }
            q4_sync(it);

            // 1. Load K_hi[32][256] into KV_f16
            q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
            q4_sync(it);

            // 2. QK^T via split-K=2 WMMA -> wbuf[warp][256]
            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_hi;
                wmma::fill_fragment(acc_hi, 0.0f);
                const __half * qah = reinterpret_cast<const __half *>(Q_hi + (qk_rm * 16) * Q4_ATTNPF_QSTR + qk_d0);
                const __half * kb  = reinterpret_cast<const __half *>(KV_f16 + (qk_cn * 16) * Q4_ATTNPF_QSTR + qk_d0);
                if constexpr (Q_SPLIT) {
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_lo;
                    wmma::fill_fragment(acc_lo, 0.0f);
                    const __half * qal = reinterpret_cast<const __half *>(Q_lo + (qk_rm * 16) * Q4_ATTNPF_QSTR + qk_d0);
                    Q4_UNROLL
                    for (int dk = 0; dk < 128; dk += 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                        wmma::load_matrix_sync(fb, kb + dk, Q4_ATTNPF_QSTR);
                        wmma::load_matrix_sync(fa, qah + dk, Q4_ATTNPF_QSTR);
                        wmma::mma_sync(acc_hi, fa, fb, acc_hi);
                        wmma::load_matrix_sync(fa, qal + dk, Q4_ATTNPF_QSTR);
                        wmma::mma_sync(acc_lo, fa, fb, acc_lo);
                    }
                    if (kt == q4a_kv_f32) {
                        q4_sync(it);
                        q4k_attnpf_load_kv_f32_lo(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], tid & 7);
                        q4_sync(it);
                        Q4_UNROLL
                        for (int dk = 0; dk < 128; dk += 16) {
                            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                            wmma::load_matrix_sync(fa, qah + dk, Q4_ATTNPF_QSTR);
                            wmma::load_matrix_sync(fb, kb + dk, Q4_ATTNPF_QSTR);
                            wmma::mma_sync(acc_lo, fa, fb, acc_lo);
                        }
                    }
                    Q4_UNROLL
                    for (int t = 0; t < acc_hi.num_elements; ++t) {
                        acc_hi.x[t] = acc_hi.x[t] + acc_lo.x[t] * (1.0f / 2048.0f);
                    }
                } else {
                    Q4_UNROLL
                    for (int dk = 0; dk < 128; dk += 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                        wmma::load_matrix_sync(fa, qah + dk, Q4_ATTNPF_QSTR);
                        wmma::load_matrix_sync(fb, kb + dk, Q4_ATTNPF_QSTR);
                        wmma::mma_sync(acc_hi, fa, fb, acc_hi);
                    }
                }
                wmma::store_matrix_sync(wbuf + warp * 256, acc_hi, 16, wmma::mem_row_major);
            }
            q4_sync(it);

            // 3. Load V_hi[32][256] into KV_f16 (K is no longer needed!)
            q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);

            // 4. Online softmax in FP32 -> FP22 P (P_hi + P_lo)
            {
                const int cell = c0 + lane;
                const int cp0  = (a.kp == 0 && lane < nc) ? cpos[lane * 3 + 0] : 0;
                const int cp1  = (a.kp == 0 && lane < nc) ? cpos[lane * 3 + 1] : 0;
                const int cp2  = (a.kp == 0 && lane < nc) ? cpos[lane * 3 + 2] : 0;

                Q4_UNROLL
                for (int ri = 0; ri < 4; ++ri) {
                    const int r  = warp * 4 + ri;
                    const int q  = r >> 3;
                    const int rk = qrank[q];
                    bool      ok = (lane < nc) && (cell <= rk);
                    if (ok && a.kp == 0) {
                        const int p0 = qpos[q * 3 + 0];
                        const int p1 = qpos[q * 3 + 1];
                        const int p2 = qpos[q * 3 + 2];
                        if (cp0 > p0 || (cp0 == p0 && (cp1 > p1 || (cp1 == p1 && cp2 > p2)))) {
                            ok = false;
                        }
                    }
                    float s = ninf;
                    if (ok) {
                        const int ti = ((r >> 4) << 1) | (lane >> 4);
                        const int lo = (r & 15) * 16 + (lane & 15);
                        s            = (wbuf[ti * 256 + lo] + wbuf[(ti + 4) * 256 + lo]) * a.scale;
                    }
                    float m_tile = s;
                    Q4_UNROLL
                    for (int off = 16; off >= 1; off >>= 1) {
                        m_tile = fmaxf(m_tile, q4_shfl_xor(it, m_tile, off));
                    }
                    const float m_old = row_m[r];
                    const float m_new = fmaxf(m_old, m_tile);
                    float       alpha = 0.0f;
                    float       pv    = 0.0f;
                    if (m_new > ninf) {
                        alpha = (m_old > ninf) ? expf(m_old - m_new) : 0.0f;
                        pv    = (s > ninf) ? expf(s - m_new) : 0.0f;
                    }
                    float l_tile = pv;
                    Q4_UNROLL
                    for (int off = 16; off >= 1; off >>= 1) {
                        l_tile += q4_shfl_xor(it, l_tile, off);
                    }
                    const float  ps = pv * 32768.0f;
                    const __half ph = __float2half_rn(ps);
                    const __half pl = __float2half_rn((ps - __half2float(ph)) * 2048.0f);
                    reinterpret_cast<__half *>(P_hi + r * Q4_ATTNPF_PSTR)[lane] = ph;
                    reinterpret_cast<__half *>(P_lo + r * Q4_ATTNPF_PSTR)[lane] = pl;
                    if (lane == 0) {
                        row_m[r] = m_new;
                        row_l[r] = row_l[r] * alpha + l_tile;
                        row_a[r] = alpha;
                    }
                }
            }
            q4_sync(it);

            // 5. FP22 PV via 8-warp WMMA: warp owns d = warp*32 .. warp*32+31 across all 32 rows
            {
                const int      d_base  = warp * 32;
                float *        wb      = wbuf + warp * 256;
                const __half * ph_base = reinterpret_cast<const __half *>(P_hi);
                const __half * pl_base = reinterpret_cast<const __half *>(P_lo);
                const __half * v_base  = reinterpret_cast<const __half *>(KV_f16);

                Q4_UNROLL
                for (int cn = 0; cn < 2; ++cn) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
                    wmma::load_matrix_sync(fb0, v_base + 0 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);
                    wmma::load_matrix_sync(fb1, v_base + 16 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);

                    Q4_UNROLL
                    for (int rm = 0; rm < 2; ++rm) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
                        wmma::fragment<wmma::accumulator, 16, 16, 16, float>                acc_hi, acc_lo;
                        wmma::fill_fragment(acc_hi, 0.0f);
                        wmma::fill_fragment(acc_lo, 0.0f);

                        wmma::load_matrix_sync(fa0, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 0, Q4_ATTNPF_PSTR);
                        wmma::load_matrix_sync(fa1, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 16, Q4_ATTNPF_PSTR);
                        wmma::mma_sync(acc_hi, fa0, fb0, acc_hi);
                        wmma::mma_sync(acc_hi, fa1, fb1, acc_hi);

                        wmma::load_matrix_sync(fa0, pl_base + (rm * 16) * Q4_ATTNPF_PSTR + 0, Q4_ATTNPF_PSTR);
                        wmma::load_matrix_sync(fa1, pl_base + (rm * 16) * Q4_ATTNPF_PSTR + 16, Q4_ATTNPF_PSTR);
                        wmma::mma_sync(acc_lo, fa0, fb0, acc_lo);
                        wmma::mma_sync(acc_lo, fa1, fb1, acc_lo);

                        Q4_UNROLL
                        for (int t = 0; t < acc_hi.num_elements; ++t) {
                            acc_hi.x[t] = (acc_hi.x[t] + acc_lo.x[t] * (1.0f / 2048.0f)) * (1.0f / 32768.0f);
                        }
                        wmma::store_matrix_sync(wb, acc_hi, 16, wmma::mem_row_major);
                        q4_sync(it);

                        Q4_UNROLL
                        for (int k = 0; k < 8; ++k) {
                            const int idx    = k * 32 + lane;
                            const int r      = rm * 16 + (idx >> 4);
                            o_reg[rm][cn][k] = o_reg[rm][cn][k] * row_a[r] + wb[idx];
                        }
                        q4_sync(it);
                    }
                }

                // For F32 KV, also fold P_hi * V_lo / (2048 * 32768)
                if (kt == q4a_kv_f32) {
                    q4_sync(it);
                    q4k_attnpf_load_kv_f32_lo(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], tid & 7);
                    q4_sync(it);

                    Q4_UNROLL
                    for (int cn = 0; cn < 2; ++cn) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
                        wmma::load_matrix_sync(fb0, v_base + 0 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);
                        wmma::load_matrix_sync(fb1, v_base + 16 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);

                        Q4_UNROLL
                        for (int rm = 0; rm < 2; ++rm) {
                            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
                            wmma::fragment<wmma::accumulator, 16, 16, 16, float>                acc_lo;
                            wmma::fill_fragment(acc_lo, 0.0f);

                            wmma::load_matrix_sync(fa0, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 0, Q4_ATTNPF_PSTR);
                            wmma::load_matrix_sync(fa1, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 16, Q4_ATTNPF_PSTR);
                            wmma::mma_sync(acc_lo, fa0, fb0, acc_lo);
                            wmma::mma_sync(acc_lo, fa1, fb1, acc_lo);

                            wmma::store_matrix_sync(wb, acc_lo, 16, wmma::mem_row_major);
                            q4_sync(it);

                            Q4_UNROLL
                            for (int k = 0; k < 8; ++k) {
                                const int idx     = k * 32 + lane;
                                o_reg[rm][cn][k] += wb[idx] * (1.0f / (2048.0f * 32768.0f));
                            }
                            q4_sync(it);
                        }
                    }
                }
            }
            q4_sync(it);
        }

        // 6. Finalize: att = o / l, out = att * sigmoid(gate)
        const int d_base = warp * 32;
        Q4_UNROLL
        for (int rm = 0; rm < 2; ++rm) {
            Q4_UNROLL
            for (int cn = 0; cn < 2; ++cn) {
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    const int idx = k * 32 + lane;
                    const int r   = rm * 16 + (idx >> 4);
                    const int q   = r >> 3;
                    const int t   = t0 + q;
                    if (t < st.T) {
                        const int     h   = g * Q4_ATTNPF_GRP + (r & 7);
                        const int     d   = d_base + cn * 16 + (idx & 15);
                        const int64_t off = ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + d;
                        const float   att = o_reg[rm][cn][k] / row_l[r];
                        if (a.pregate) {
                            a.pregate[off] = att;
                        }
                        a.out[off] = att * q4x_sigmoid(a.gate[off]);
                    }
                }
            }
        }
        return;
    }

    // Sparse QSA fallback (kp > 0 and at least one token has n_sel < (rank + 1) / kp, i.e., context > 8K).
    const int kp = a.kp;
    for (int q = 0; q < Q4_ATTNPF_BQ; ++q) {
        const int t = t0 + q;
        if (t >= st.T) {
            break;
        }
        const int       rk     = st.n0 + t;
        const int       n_sel  = a.n_sel[t];
        const int       n_tail = (rk + 1) % kp;
        const int       n_kept = n_sel * kp + n_tail;
        const int32_t * pl     = a.pools + (int64_t) t * a.ld_pools;

        const int     h_loc = warp;
        const int     h     = g * Q4_ATTNPF_GRP + h_loc;
        float         qv[8], ov[8];
        const float * qsrc = a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            qv[j] = qsrc[j * 32 + lane];
            ov[j] = 0.0f;
        }
        float m_cur = ninf;
        float l_cur = 0.0f;

        for (int e0 = 0; e0 < n_kept; e0 += Q4_ATTNPF_BK) {
            const int nc = (n_kept - e0) < Q4_ATTNPF_BK ? (n_kept - e0) : Q4_ATTNPF_BK;
            if (tid < Q4_ATTNPF_BK) {
                if (tid < nc) {
                    const int e    = e0 + tid;
                    const int cell = e < n_sel * kp ? pl[e / kp] * kp + e % kp
                                                    : rk + 1 - n_tail + (e - n_sel * kp);
                    kr[tid] = q4a_k_row(a.kv, st.slot, cell, g);
                    vr[tid] = q4a_v_row(a.kv, st.slot, cell, g);
                } else {
                    kr[tid] = nullptr;
                    vr[tid] = nullptr;
                }
            }
            q4_sync(it);

            q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
            q4_sync(it);

            float scores[Q4_ATTNPF_BK];
            float m_tile = ninf;
            for (int c = 0; c < nc; ++c) {
                const __half * krow = reinterpret_cast<const __half *>(KV_f16 + c * Q4_ATTNPF_QSTR);
                float          dot  = 0.0f;
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(qv[j], __half2float(krow[j * 32 + lane]), dot);
                }
                Q4_UNROLL
                for (int off = 16; off >= 1; off >>= 1) {
                    dot += q4_shfl_xor(it, dot, off);
                }
                const float sc = dot * a.scale;
                scores[c]      = sc;
                m_tile         = fmaxf(m_tile, sc);
            }

            q4_sync(it);
            q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);
            q4_sync(it);

            const float m_new = fmaxf(m_cur, m_tile);
            const float alpha = (m_cur > ninf) ? expf(m_cur - m_new) : 0.0f;
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                ov[j] *= alpha;
            }
            float l_tile = 0.0f;
            for (int c = 0; c < nc; ++c) {
                const float    w    = expf(scores[c] - m_new);
                l_tile             += w;
                const __half * vrow = reinterpret_cast<const __half *>(KV_f16 + c * Q4_ATTNPF_QSTR);
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    ov[j] = fmaf(w, __half2float(vrow[j * 32 + lane]), ov[j]);
                }
            }
            m_cur = m_new;
            l_cur = l_cur * alpha + l_tile;
            q4_sync(it);
        }

        const int64_t base = ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            const int   d   = j * 32 + lane;
            const float att = ov[j] / l_cur;
            if (a.pregate) {
                a.pregate[base + d] = att;
            }
            a.out[base + d] = att * q4x_sigmoid(a.gate[base + d]);
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    const q4_step & st = *a.seq.step;
    const int       t0 = it.bx() * Q4_ATTNPF_BQ;
    if (t0 >= st.T) {
        return;
    }
    const int      g    = it.by();
    const int      tid  = it.tid();
    const int      warp = tid >> 5;
    const int      lane = tid & 31;
    const int      row  = lane & 15;
    const int      hi   = lane >> 4;
    const uint32_t kt   = a.kv.kv_type;
    const float    ninf = q4k_ninf();

    // Carve LDS (16-byte aligned)
    unsigned char *  p      = lds;
    uint16_t *       KV_f16 = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_HD * Q4_ATTNPF_VSTR);
    uint16_t *       Q_lo   = Q_SPLIT ? q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR) : nullptr;
    uint16_t *       P_hi   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR);
    uint16_t *       P_lo   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR);
    float *          wbuf   = q4_lds_take<float>(p, 4u * 256u);
    float *          row_m  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    float *          row_l  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    float *          row_a  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    const uint8_t ** kr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    const uint8_t ** vr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    int32_t *        cpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BK * 3);
    int32_t *        qpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ * 3);
    int32_t *        qrank  = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    int32_t *        flags  = q4_lds_take<int32_t>(p, 4);

    if (tid < Q4_ATTNPF_BM) {
        row_m[tid] = ninf;
        row_l[tid] = 0.0f;
        row_a[tid] = 0.0f;
    }
    if (tid == 0) {
        flags[0] = 0;   // any_sparse
        flags[1] = -1;  // rank_max
    }
    q4_sync(it);

    if (tid < Q4_ATTNPF_BQ) {
        const int t = t0 + tid;
        if (t < st.T) {
            const int rk = st.n0 + t;
            qrank[tid]   = rk;
            if (a.kp == 0) {
                const int32_t * pin = q4a_pin(a.seq) + (int64_t) t * 4;
                qpos[tid * 3 + 0]   = pin[0];
                qpos[tid * 3 + 1]   = pin[1];
                qpos[tid * 3 + 2]   = pin[2];
            } else {
                if (a.n_sel[t] != (rk + 1) / a.kp) {
                    atomicOr(&flags[0], 1);
                }
            }
            atomicMax(&flags[1], rk);
        } else {
            qrank[tid] = -1;
        }
    }

    // Load Q_lo[32][256] into LDS when Q_SPLIT (F32 KV)
    if constexpr (Q_SPLIT) {
        const int  r   = tid >> 3;
        const int  b   = tid & 7;
        const int  q   = r >> 3;
        const int  h   = g * Q4_ATTNPF_GRP + (r & 7);
        const int  t   = t0 + q;
        uint16_t * out = Q_lo + r * Q4_ATTNPF_QSTR + b * 32;
        if (t < st.T) {
            const float * s  = a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + b * 32;
            uint32_t *    o2 = reinterpret_cast<uint32_t *>(out);
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                const float    v0 = s[2 * j];
                const float    v1 = s[2 * j + 1];
                const uint16_t h0 = q4_f32_to_f16(v0);
                const uint16_t h1 = q4_f32_to_f16(v1);
                const uint32_t l0 = q4_f32_to_f16((v0 - q4_f16_to_f32(h0)) * 2048.0f);
                const uint32_t l1 = q4_f32_to_f16((v1 - q4_f16_to_f32(h1)) * 2048.0f);
                o2[j]             = l0 | (l1 << 16);
            }
        } else {
            const q4_attnpf_v4u z  = {0u, 0u, 0u, 0u};
            q4_attnpf_v4u *     d4 = reinterpret_cast<q4_attnpf_v4u *>(out);
            d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
        }
    }
    q4_sync(it);

    const int any_sparse = flags[0];
    const int rank_max   = flags[1];
    if (rank_max < 0) {
        return;
    }

    if (!any_sparse) {
        const int qk_tile = warp & 3;           // 0..3 -> (rm, cn) in 2x2
        const int qk_rm   = qk_tile >> 1;       // 0..1
        const int qk_cn   = qk_tile & 1;        // 0..1
        const int qk_d0   = (warp >> 2) * 128;  // split-K=2: warps 0..3 -> 0..127, warps 4..7 -> 128..255

        // Keep this warp's 16 query rows x 128 dims (Q_hi) in registers across all KV tiles!
        q4_wmma_h16 qf[8];
        {
            const int r = qk_rm * 16 + row;
            const int q = r >> 3;
            const int h = g * Q4_ATTNPF_GRP + (r & 7);
            const int t = t0 + q;
            if (t < st.T) {
                const float * s = a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + qk_d0;
                Q4_UNROLL
                for (int dk = 0; dk < 8; ++dk) {
                    q4_wmma_h16 v;
                    Q4_UNROLL
                    for (int j = 0; j < 16; ++j) {
                        v[j] = (_Float16) s[dk * 16 + j];
                    }
                    qf[dk] = v;
                }
            } else {
                Q4_UNROLL
                for (int dk = 0; dk < 8; ++dk) {
                    qf[dk] = q4_wmma_h16{};
                }
            }
        }

        q4_wmma_f8 o_reg[2][2];
        Q4_UNROLL
        for (int rm = 0; rm < 2; ++rm) {
            Q4_UNROLL
            for (int cn = 0; cn < 2; ++cn) {
                o_reg[rm][cn] = q4_wmma_f8{};
            }
        }

        for (int c0 = 0; c0 <= rank_max; c0 += Q4_ATTNPF_BK) {
            const int nc = (rank_max + 1 - c0) < Q4_ATTNPF_BK ? (rank_max + 1 - c0) : Q4_ATTNPF_BK;

            if (tid < Q4_ATTNPF_BK) {
                if (tid < nc) {
                    const int cell = c0 + tid;
                    kr[tid]        = q4a_k_row(a.kv, st.slot, cell, g);
                    vr[tid]        = q4a_v_row(a.kv, st.slot, cell, g);
                    if (a.kp == 0) {
                        const int32_t * cp = q4a_cell_pos(a.kv, st.slot, cell);
                        cpos[tid * 3 + 0]  = cp[0];
                        cpos[tid * 3 + 1]  = cp[1];
                        cpos[tid * 3 + 2]  = cp[2];
                    }
                } else {
                    kr[tid] = nullptr;
                    vr[tid] = nullptr;
                }
            }
            q4_sync(it);

            // 1. Load K_hi[32][256] into KV_f16
            q4k_attnpf_amd_load_k_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
            q4_sync(it);

            // 2. QK^T via split-K=2 wave32 WMMA -> wbuf[0..3][256]
            {
                q4_wmma_f8 acc_hi = q4_wmma_f8{};
                const uint16_t * kb = KV_f16 + (size_t) (qk_cn * 16 + row) * Q4_ATTNPF_QSTR + qk_d0;
                if constexpr (Q_SPLIT) {
                    q4_wmma_f8       acc_lo = q4_wmma_f8{};
                    const uint16_t * qal    = Q_lo + (size_t) (qk_rm * 16 + row) * Q4_ATTNPF_QSTR + qk_d0;
                    Q4_UNROLL
                    for (int dk = 0; dk < 8; ++dk) {
                        const q4_wmma_h16 fb = q4p_frag(kb + dk * 16);
                        acc_hi               = q4p_mma(qf[dk], fb, acc_hi, hi);
                        acc_lo               = q4p_mma(q4p_frag(qal + dk * 16), fb, acc_lo, hi);
                    }
                    if (kt == q4a_kv_f32) {
                        q4_sync(it);
                        q4k_attnpf_amd_load_k_f32_lo(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], tid & 7);
                        q4_sync(it);
                        Q4_UNROLL
                        for (int dk = 0; dk < 8; ++dk) {
                            acc_lo = q4p_mma(qf[dk], q4p_frag(kb + dk * 16), acc_lo, hi);
                        }
                    }
                    Q4_UNROLL
                    for (int i = 0; i < 8; ++i) {
                        acc_hi[i] = acc_hi[i] + acc_lo[i] * (1.0f / 2048.0f);
                    }
                } else {
                    Q4_UNROLL_N(1)
                    for (int dk = 0; dk < 8; ++dk) {
                        acc_hi = q4p_mma(qf[dk], q4p_frag(kb + dk * 16), acc_hi, hi);
                    }
                }

                // Reduce split-K=2 using wbuf[0..3][256] (only 4 KiB!)
                float * wb = wbuf + qk_tile * 256;
                if (warp >= 4) {
                    Q4_UNROLL
                    for (int i = 0; i < 8; ++i) {
                        wb[q4p_mma_row(i, hi) * 16 + row] = acc_hi[i];
                    }
                }
                q4_sync(it);
                if (warp < 4) {
                    Q4_UNROLL
                    for (int i = 0; i < 8; ++i) {
                        const int off = q4p_mma_row(i, hi) * 16 + row;
                        wb[off]       = acc_hi[i] + wb[off];
                    }
                }
            }
            q4_sync(it);

            // 3. Load V_hi transposed into KV_f16 as Vt[256][40] (K is no longer needed!)
            q4k_attnpf_amd_load_vt(KV_f16, vr[lane], kt, warp, lane);

            // 4. Online softmax in FP32 -> FP22 P (P_hi + P_lo)
            {
                const int cell = c0 + lane;
                const int cp0  = (a.kp == 0 && lane < nc) ? cpos[lane * 3 + 0] : 0;
                const int cp1  = (a.kp == 0 && lane < nc) ? cpos[lane * 3 + 1] : 0;
                const int cp2  = (a.kp == 0 && lane < nc) ? cpos[lane * 3 + 2] : 0;

                Q4_UNROLL
                for (int ri = 0; ri < 4; ++ri) {
                    const int r  = warp * 4 + ri;
                    const int q  = r >> 3;
                    const int rk = qrank[q];
                    bool      ok = (lane < nc) && (cell <= rk);
                    if (ok && a.kp == 0) {
                        const int p0 = qpos[q * 3 + 0];
                        const int p1 = qpos[q * 3 + 1];
                        const int p2 = qpos[q * 3 + 2];
                        if (cp0 > p0 || (cp0 == p0 && (cp1 > p1 || (cp1 == p1 && cp2 > p2)))) {
                            ok = false;
                        }
                    }
                    float s = ninf;
                    if (ok) {
                        const int ti = ((r >> 4) << 1) | (lane >> 4);
                        const int lo = (r & 15) * 16 + (lane & 15);
                        s            = wbuf[ti * 256 + lo] * a.scale;
                    }
                    float m_tile = s;
                    Q4_UNROLL
                    for (int off = 16; off >= 1; off >>= 1) {
                        m_tile = q4_max(m_tile, q4_shfl_xor(it, m_tile, off));
                    }
                    const float m_old = row_m[r];
                    const float m_new = q4_max(m_old, m_tile);
                    float       alpha = 0.0f;
                    float       pv    = 0.0f;
                    if (m_new > ninf) {
                        alpha = (m_old > ninf) ? expf(m_old - m_new) : 0.0f;
                        pv    = (s > ninf) ? expf(s - m_new) : 0.0f;
                    }
                    float l_tile = pv;
                    Q4_UNROLL
                    for (int off = 16; off >= 1; off >>= 1) {
                        l_tile += q4_shfl_xor(it, l_tile, off);
                    }
                    const float    ps = pv * 32768.0f;
                    const uint16_t ph = q4_f32_to_f16(ps);
                    const uint16_t pl = q4_f32_to_f16((ps - q4_f16_to_f32(ph)) * 2048.0f);
                    P_hi[r * Q4_ATTNPF_PSTR + lane] = ph;
                    P_lo[r * Q4_ATTNPF_PSTR + lane] = pl;
                    if (lane == 0) {
                        row_m[r] = m_new;
                        row_l[r] = row_l[r] * alpha + l_tile;
                        row_a[r] = alpha;
                    }
                }
            }
            q4_sync(it);

            // 5. FP22 PV via 8-warp wave32 WMMA: direct register accumulation into o_reg[2][2] (no wbuf syncs!)
            {
                const int d_base = warp * 32;
                Q4_UNROLL
                for (int rm = 0; rm < 2; ++rm) {
                    float a_sc[8];
                    Q4_UNROLL
                    for (int i = 0; i < 8; ++i) {
                        a_sc[i] = row_a[rm * 16 + q4p_mma_row(i, hi)];
                    }
                    Q4_UNROLL
                    for (int cn = 0; cn < 2; ++cn) {
                        Q4_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            o_reg[rm][cn][i] *= a_sc[i];
                        }
                    }
                }

                Q4_UNROLL_N(1)
                for (int cn = 0; cn < 2; ++cn) {
                    const uint16_t *  vp  = KV_f16 + (size_t) (d_base + cn * 16 + row) * Q4_ATTNPF_VSTR;
                    const q4_wmma_h16 fb0 = q4p_frag(vp + 0);
                    const q4_wmma_h16 fb1 = q4p_frag(vp + 16);

                    Q4_UNROLL_N(1)
                    for (int rm = 0; rm < 2; ++rm) {
                        const int  pr = rm * 16 + row;
                        q4_wmma_f8 ah = q4p_mma(q4p_frag(P_hi + pr * Q4_ATTNPF_PSTR + 0), fb0, q4_wmma_f8{}, hi);
                        ah            = q4p_mma(q4p_frag(P_hi + pr * Q4_ATTNPF_PSTR + 16), fb1, ah, hi);
                        q4_wmma_f8 al = q4p_mma(q4p_frag(P_lo + pr * Q4_ATTNPF_PSTR + 0), fb0, q4_wmma_f8{}, hi);
                        al            = q4p_mma(q4p_frag(P_lo + pr * Q4_ATTNPF_PSTR + 16), fb1, al, hi);
                        Q4_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            o_reg[rm][cn][i] += (ah[i] + al[i] * (1.0f / 2048.0f)) * (1.0f / 32768.0f);
                        }
                    }
                }

                if (kt == q4a_kv_f32) {
                    q4_sync(it);
                    q4k_attnpf_amd_load_vt_f32_lo(KV_f16, vr[lane], warp, lane);
                    q4_sync(it);

                    Q4_UNROLL
                    for (int cn = 0; cn < 2; ++cn) {
                        const uint16_t * vp  = KV_f16 + (size_t) (d_base + cn * 16 + row) * Q4_ATTNPF_VSTR;
                        const q4_wmma_h16 fb0 = q4p_frag(vp + 0);
                        const q4_wmma_h16 fb1 = q4p_frag(vp + 16);

                        Q4_UNROLL
                        for (int rm = 0; rm < 2; ++rm) {
                            const int  pr = rm * 16 + row;
                            q4_wmma_f8 al = q4p_mma(q4p_frag(P_hi + pr * Q4_ATTNPF_PSTR + 0), fb0, q4_wmma_f8{}, hi);
                            al            = q4p_mma(q4p_frag(P_hi + pr * Q4_ATTNPF_PSTR + 16), fb1, al, hi);
                            Q4_UNROLL
                            for (int i = 0; i < 8; ++i) {
                                o_reg[rm][cn][i] += al[i] * (1.0f / (2048.0f * 32768.0f));
                            }
                        }
                    }
                }
            }
            q4_sync(it);
        }

        // 6. Finalize: att = o / l, out = att * sigmoid(gate) (coalesced along head dim d!)
        const int d_base = warp * 32;
        Q4_UNROLL
        for (int rm = 0; rm < 2; ++rm) {
            Q4_UNROLL
            for (int cn = 0; cn < 2; ++cn) {
                const int d = d_base + cn * 16 + row;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int r = rm * 16 + q4p_mma_row(i, hi);
                    const int q = r >> 3;
                    const int t = t0 + q;
                    if (t < st.T) {
                        const int     h   = g * Q4_ATTNPF_GRP + (r & 7);
                        const int64_t off = ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + d;
                        const float   att = o_reg[rm][cn][i] / row_l[r];
                        if (a.pregate) {
                            a.pregate[off] = att;
                        }
                        a.out[off] = att * q4x_sigmoid(a.gate[off]);
                    }
                }
            }
        }
        return;
    }

    // Sparse QSA fallback (kp > 0 and at least one token has n_sel < (rank + 1) / kp, i.e., context > 8K).
    const int kp = a.kp;
    for (int q = 0; q < Q4_ATTNPF_BQ; ++q) {
        const int t = t0 + q;
        if (t >= st.T) {
            break;
        }
        const int       rk     = st.n0 + t;
        const int       n_sel  = a.n_sel[t];
        const int       n_tail = (rk + 1) % kp;
        const int       n_kept = n_sel * kp + n_tail;
        const int32_t * pl     = a.pools + (int64_t) t * a.ld_pools;

        const int     h_loc = warp;
        const int     h     = g * Q4_ATTNPF_GRP + h_loc;
        float         qv[8], ov[8];
        const float * qsrc = a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            qv[j] = qsrc[j * 32 + lane];
            ov[j] = 0.0f;
        }
        float m_cur = ninf;
        float l_cur = 0.0f;

        for (int e0 = 0; e0 < n_kept; e0 += Q4_ATTNPF_BK) {
            const int nc = (n_kept - e0) < Q4_ATTNPF_BK ? (n_kept - e0) : Q4_ATTNPF_BK;
            if (tid < Q4_ATTNPF_BK) {
                if (tid < nc) {
                    const int e    = e0 + tid;
                    const int cell = e < n_sel * kp ? pl[e / kp] * kp + e % kp
                                                    : rk + 1 - n_tail + (e - n_sel * kp);
                    kr[tid] = q4a_k_row(a.kv, st.slot, cell, g);
                    vr[tid] = q4a_v_row(a.kv, st.slot, cell, g);
                } else {
                    kr[tid] = nullptr;
                    vr[tid] = nullptr;
                }
            }
            q4_sync(it);

            q4k_attnpf_amd_load_k_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
            q4_sync(it);

            float * scores = wbuf + warp * Q4_ATTNPF_BK;
            float   m_tile = ninf;
            for (int c = 0; c < nc; ++c) {
                const uint16_t * krow = KV_f16 + c * Q4_ATTNPF_QSTR;
                float            dot  = 0.0f;
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    dot = q4_fma(qv[j], q4_f16_to_f32(krow[j * 32 + lane]), dot);
                }
                Q4_UNROLL
                for (int off = 16; off >= 1; off >>= 1) {
                    dot += q4_shfl_xor(it, dot, off);
                }
                const float sc = dot * a.scale;
                if (lane == 0) {
                    scores[c] = sc;
                }
                m_tile = q4_max(m_tile, sc);
            }

            q4_sync(it);
            q4k_attnpf_amd_load_k_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);
            q4_sync(it);

            const float m_new = q4_max(m_cur, m_tile);
            const float alpha = (m_cur > ninf) ? expf(m_cur - m_new) : 0.0f;
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                ov[j] *= alpha;
            }
            float l_tile = 0.0f;
            for (int c = 0; c < nc; ++c) {
                const float      w    = expf(scores[c] - m_new);
                l_tile               += w;
                const uint16_t * vrow = KV_f16 + c * Q4_ATTNPF_QSTR;
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    ov[j] = q4_fma(w, q4_f16_to_f32(vrow[j * 32 + lane]), ov[j]);
                }
            }
            m_cur = m_new;
            l_cur = l_cur * alpha + l_tile;
            q4_sync(it);
        }

        const int64_t base = ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            const int   d   = j * 32 + lane;
            const float att = ov[j] / l_cur;
            if (a.pregate) {
                a.pregate[base + d] = att;
            }
            a.out[base + d] = att * q4x_sigmoid(a.gate[base + d]);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ============================================================================================================
// sm_80+ BQ=16 (BM=128, NT=256) cp.async double-buffered register-softmax FlashAttention-2 prefill kernel
// ============================================================================================================
// Geometry: 8 warps (256 threads), BQ = 16 tokens x 8 GQA heads = BM = 128 rows, BK = 32 keys, HD = 256.
// XOR-swizzled stride-256 SMEM (0 bank conflicts, no +8 padding) fits BOTH KV_k and KV_v in 99 KiB opt-in SMEM:
//   Q_hi[128][256] (64 KiB) + KV_k[32][256] (16 KiB) + KV_v[32][256] (16 KiB) + metadata (~2 KiB) = 100,064 B.
// Pipelining: ONLY 2 CTA barriers per tile!
//   - V(cur) cp.async into KV_v overlaps 100% with QK^T (on KV_k) + register softmax (+ sparse next-tile union).
//   - K(next) cp.async into KV_k overlaps 100% with PV (on KV_v).
// Warp w (0..7) owns 16 rows (tokens q0 = 2*w and q1 = 2*w+1, all 8 heads each) across ALL 256 output dims.

#define Q4_ATTNPF_NT16 256
#define Q4_ATTNPF_BQ16 16
#define Q4_ATTNPF_BM16 128

constexpr size_t q4k_attn_pf_bq16_lds() {
    // cpos[2][32*3] (768 B) aliases kr[2][32]+vr[2][32] (1024 B) in dense mode.
    return (size_t) (Q4_ATTNPF_BM16 * Q4_ATTNPF_HD + 2 * Q4_ATTNPF_BK * Q4_ATTNPF_HD) * sizeof(uint16_t) +
           (size_t) (4 * Q4_ATTNPF_BK + Q4_ATTNPF_BQ16) * sizeof(void *) +
           (size_t) (Q4_ATTNPF_BQ16 * 3 + Q4_ATTNPF_BQ16 * 3 + 8) * sizeof(int32_t) +
           (size_t) (2 * Q4_ATTNPF_BK) * sizeof(uint16_t) + 64u;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

Q4_DEV uint32_t q4k_attnpf_pack_h2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h2);
}

// 16-byte (8-half) chunk XOR swizzle for stride-256 half matrix: 0 bank conflicts for uint4/cp.async & ldmatrix.
Q4_DEV int q4k_attnpf_swz256(int row, int col) {
    return (row << 8) + (col ^ ((row & 7) << 3));
}

Q4_DEV void q4k_attnpf_cp_async16(void * dst_smem, const void * src_gmem) {
    const uint32_t addr = q4k_attnpf_smem_u32(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(src_gmem));
}

Q4_DEV void q4k_attnpf_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

Q4_DEV void q4k_attnpf_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n");
}

Q4_DEV void q4k_attnpf_load_kv_row_swz_async(uint16_t * dst_mat, int row, const uint8_t * src_row, uint32_t kt, int b) {
    const int cbase = b << 5;
    if (!src_row) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<uint4 *>(dst_mat + q4k_attnpf_swz256(row, cbase + (j << 3))) = z;
        }
        return;
    }
    if (kt == q4a_kv_f16) {
        const uint8_t * s = src_row + (b << 6);
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            q4k_attnpf_cp_async16(dst_mat + q4k_attnpf_swz256(row, cbase + (j << 3)), s + (j << 4));
        }
    } else {
        // q4a_kv_q8_0
        const uint16_t * bp16 = reinterpret_cast<const uint16_t *>(src_row + b * 34);
        const float      d    = __half2float(__ushort_as_half(bp16[0]));
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            uint32_t h[4];
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const uint16_t p  = bp16[1 + j * 4 + m];
                const int      x0 = (int) (int8_t) (p & 0xffu);
                const int      x1 = (int) (int8_t) (p >> 8);
                h[m]              = q4k_attnpf_pack_h2((float) x0 * d, (float) x1 * d);
            }
            *reinterpret_cast<uint4 *>(dst_mat + q4k_attnpf_swz256(row, cbase + (j << 3))) =
                make_uint4(h[0], h[1], h[2], h[3]);
        }
    }
}

// Compute QK^T (reading KV_k) + register softmax + rescale o_reg, producing packed P fragments ph0/ph1.
template <int MASK_MODE>
Q4_DEV void q4k_attnpf_bq16_qkt_softmax(const q4_item & it, const q4a_attn & a, int nc, int c0,
                                        const uint16_t * Q_hi, const uint16_t * KV_k, const int32_t * cpos,
                                        const int32_t * qpos, int rk0, int rk1, int qt0, int qt1,
                                        const uint16_t * umask, bool warp_active, float & row_m0, float & row_m1,
                                        float & row_l0, float & row_l1, float (&o_reg)[32][4],
                                        uint32_t & ph0_0, uint32_t & ph0_1, uint32_t & ph0_2, uint32_t & ph0_3,
                                        uint32_t & ph1_0, uint32_t & ph1_1, uint32_t & ph1_2, uint32_t & ph1_3) {
    if (!warp_active) {
        return;
    }
    const int   tid  = it.tid();
    const int   warp = tid >> 5;
    const int   lane = tid & 31;
    const int   y0   = warp * 16;
    const int   q0   = warp * 2;
    const int   q1   = warp * 2 + 1;
    const float ninf = q4k_ninf();

    // 1. QK^T: S[16][32] = Q_hi[y0..y0+15][0..255] @ KV_k[0..31][0..255]^T via software-pipelined ldmatrix.x4
    float s_reg[4][4];
    Q4_UNROLL
    for (int nt = 0; nt < 4; ++nt) {
        s_reg[nt][0] = 0.0f;
        s_reg[nt][1] = 0.0f;
        s_reg[nt][2] = 0.0f;
        s_reg[nt][3] = 0.0f;
    }
    const int row_a = y0 + (lane & 15);
    const int col_a = (lane >> 4) << 3;
    const int row_b = ((lane >> 4) << 3) + (lane & 7);
    const int col_b = ((lane >> 3) & 1) << 3;

    uint32_t ah0, ah1, ah2, ah3;
    uint32_t b0_0, b0_1, b0_2, b0_3;
    q4k_attnpf_ldmatrix_x4(ah0, ah1, ah2, ah3, Q_hi + q4k_attnpf_swz256(row_a, col_a));
    q4k_attnpf_ldmatrix_x4(b0_0, b0_1, b0_2, b0_3, KV_k + q4k_attnpf_swz256(row_b, col_b));

    Q4_UNROLL
    for (int dk = 0; dk < Q4_ATTNPF_HD; dk += 16) {
        uint32_t b1_0, b1_1, b1_2, b1_3;
        q4k_attnpf_ldmatrix_x4(b1_0, b1_1, b1_2, b1_3, KV_k + q4k_attnpf_swz256(16 + row_b, dk + col_b));
        q4k_attnpf_mma_f32(s_reg[0][0], s_reg[0][1], s_reg[0][2], s_reg[0][3], ah0, ah1, ah2, ah3, b0_0, b0_1,
                           s_reg[0][0], s_reg[0][1], s_reg[0][2], s_reg[0][3]);
        q4k_attnpf_mma_f32(s_reg[1][0], s_reg[1][1], s_reg[1][2], s_reg[1][3], ah0, ah1, ah2, ah3, b0_2, b0_3,
                           s_reg[1][0], s_reg[1][1], s_reg[1][2], s_reg[1][3]);
        uint32_t nah0 = 0u, nah1 = 0u, nah2 = 0u, nah3 = 0u;
        if (dk + 16 < Q4_ATTNPF_HD) {
            q4k_attnpf_ldmatrix_x4(nah0, nah1, nah2, nah3, Q_hi + q4k_attnpf_swz256(row_a, dk + 16 + col_a));
            q4k_attnpf_ldmatrix_x4(b0_0, b0_1, b0_2, b0_3, KV_k + q4k_attnpf_swz256(row_b, dk + 16 + col_b));
        }
        q4k_attnpf_mma_f32(s_reg[2][0], s_reg[2][1], s_reg[2][2], s_reg[2][3], ah0, ah1, ah2, ah3, b1_0, b1_1,
                           s_reg[2][0], s_reg[2][1], s_reg[2][2], s_reg[2][3]);
        q4k_attnpf_mma_f32(s_reg[3][0], s_reg[3][1], s_reg[3][2], s_reg[3][3], ah0, ah1, ah2, ah3, b1_2, b1_3,
                           s_reg[3][0], s_reg[3][1], s_reg[3][2], s_reg[3][3]);
        ah0 = nah0;
        ah1 = nah1;
        ah2 = nah2;
        ah3 = nah3;
    }

    // 2. Register-only mask + online softmax
    const int qp00 = (MASK_MODE == 0 && a.kp == 0) ? qpos[q0 * 3 + 0] : 0;
    const int qp01 = (MASK_MODE == 0 && a.kp == 0) ? qpos[q0 * 3 + 1] : 0;
    const int qp02 = (MASK_MODE == 0 && a.kp == 0) ? qpos[q0 * 3 + 2] : 0;
    const int qp10 = (MASK_MODE == 0 && a.kp == 0) ? qpos[q1 * 3 + 0] : 0;
    const int qp11 = (MASK_MODE == 0 && a.kp == 0) ? qpos[q1 * 3 + 1] : 0;
    const int qp12 = (MASK_MODE == 0 && a.kp == 0) ? qpos[q1 * 3 + 2] : 0;
    const int l3   = (lane & 3) * 2;

    float m_tile0 = ninf;
    float m_tile1 = ninf;
    Q4_UNROLL
    for (int nt = 0; nt < 4; ++nt) {
        const int      c_a   = nt * 8 + l3;
        const uint16_t um_k4 = (MASK_MODE == 1 && a.kp == 4) ? umask[(nt << 1) + ((lane & 2) >> 1)] : 0u;
        Q4_UNROLL
        for (int sub = 0; sub < 2; ++sub) {
            const int col  = c_a + sub;
            const int cell = c0 + col;
            bool      ok0, ok1;
            if constexpr (MASK_MODE == 0) {
                ok0 = (col < nc) && (cell <= rk0);
                ok1 = (col < nc) && (cell <= rk1);
                if (a.kp == 0 && (ok0 || ok1)) {
                    const int cp0 = cpos[col * 3 + 0];
                    const int cp1 = cpos[col * 3 + 1];
                    const int cp2 = cpos[col * 3 + 2];
                    if (ok0 && (cp0 > qp00 || (cp0 == qp00 && (cp1 > qp01 || (cp1 == qp01 && cp2 > qp02))))) {
                        ok0 = false;
                    }
                    if (ok1 && (cp0 > qp10 || (cp0 == qp10 && (cp1 > qp11 || (cp1 == qp11 && cp2 > qp12))))) {
                        ok1 = false;
                    }
                }
            } else if constexpr (MASK_MODE == 1) {
                const uint16_t um = (col < nc) ? (a.kp == 4 ? um_k4 : umask[col / a.kp]) : 0u;
                ok0               = (col < nc) && (((um >> q0) & 1u) != 0u);
                ok1               = (col < nc) && (((um >> q1) & 1u) != 0u);
            } else {
                ok0 = (col < nc) && (cell >= qt0) && (cell <= rk0);
                ok1 = (col < nc) && (cell >= qt1) && (cell <= rk1);
            }
            const float sv0    = ok0 ? (s_reg[nt][sub] * a.scale) : ninf;
            const float sv1    = ok1 ? (s_reg[nt][2 + sub] * a.scale) : ninf;
            s_reg[nt][sub]     = sv0;
            s_reg[nt][2 + sub] = sv1;
            m_tile0            = fmaxf(m_tile0, sv0);
            m_tile1            = fmaxf(m_tile1, sv1);
        }
    }
    m_tile0 = fmaxf(m_tile0, q4_shfl_xor(it, m_tile0, 1));
    m_tile0 = fmaxf(m_tile0, q4_shfl_xor(it, m_tile0, 2));
    m_tile1 = fmaxf(m_tile1, q4_shfl_xor(it, m_tile1, 1));
    m_tile1 = fmaxf(m_tile1, q4_shfl_xor(it, m_tile1, 2));

    const float m_new0 = fmaxf(row_m0, m_tile0);
    const float m_new1 = fmaxf(row_m1, m_tile1);
    const float alpha0 = (m_new0 > ninf && row_m0 > ninf) ? __expf(row_m0 - m_new0) : 0.0f;
    const float alpha1 = (m_new1 > ninf && row_m1 > ninf) ? __expf(row_m1 - m_new1) : 0.0f;

    float l_tile0 = 0.0f;
    float l_tile1 = 0.0f;
    Q4_UNROLL
    for (int nt = 0; nt < 4; ++nt) {
        Q4_UNROLL
        for (int sub = 0; sub < 2; ++sub) {
            const float p0     = (m_new0 > ninf && s_reg[nt][sub] > ninf) ? __expf(s_reg[nt][sub] - m_new0) : 0.0f;
            const float p1     = (m_new1 > ninf && s_reg[nt][2 + sub] > ninf) ? __expf(s_reg[nt][2 + sub] - m_new1) : 0.0f;
            s_reg[nt][sub]     = p0;
            s_reg[nt][2 + sub] = p1;
            l_tile0            = l_tile0 + p0;
            l_tile1            = l_tile1 + p1;
        }
    }
    l_tile0 = l_tile0 + q4_shfl_xor(it, l_tile0, 1);
    l_tile0 = l_tile0 + q4_shfl_xor(it, l_tile0, 2);
    l_tile1 = l_tile1 + q4_shfl_xor(it, l_tile1, 1);
    l_tile1 = l_tile1 + q4_shfl_xor(it, l_tile1, 2);

    row_m0 = m_new0;
    row_m1 = m_new1;
    row_l0 = row_l0 * alpha0 + l_tile0;
    row_l1 = row_l1 * alpha1 + l_tile1;

    ph0_0 = q4k_attnpf_pack_h2(s_reg[0][0] * 32768.0f, s_reg[0][1] * 32768.0f);
    ph0_1 = q4k_attnpf_pack_h2(s_reg[0][2] * 32768.0f, s_reg[0][3] * 32768.0f);
    ph0_2 = q4k_attnpf_pack_h2(s_reg[1][0] * 32768.0f, s_reg[1][1] * 32768.0f);
    ph0_3 = q4k_attnpf_pack_h2(s_reg[1][2] * 32768.0f, s_reg[1][3] * 32768.0f);
    ph1_0 = q4k_attnpf_pack_h2(s_reg[2][0] * 32768.0f, s_reg[2][1] * 32768.0f);
    ph1_1 = q4k_attnpf_pack_h2(s_reg[2][2] * 32768.0f, s_reg[2][3] * 32768.0f);
    ph1_2 = q4k_attnpf_pack_h2(s_reg[3][0] * 32768.0f, s_reg[3][1] * 32768.0f);
    ph1_3 = q4k_attnpf_pack_h2(s_reg[3][2] * 32768.0f, s_reg[3][3] * 32768.0f);

    Q4_UNROLL
    for (int nt = 0; nt < 32; ++nt) {
        o_reg[nt][0] = o_reg[nt][0] * alpha0;
        o_reg[nt][1] = o_reg[nt][1] * alpha0;
        o_reg[nt][2] = o_reg[nt][2] * alpha1;
        o_reg[nt][3] = o_reg[nt][3] * alpha1;
    }
}

// Compute PV: O[16][256] += P[16][32] @ KV_v[32][256] directly into o_reg[32][4] (software-pipelined ldmatrix.x4.trans).
Q4_DEV void q4k_attnpf_bq16_pv(int lane, const uint16_t * KV_v, bool warp_active,
                               uint32_t ph0_0, uint32_t ph0_1, uint32_t ph0_2, uint32_t ph0_3,
                               uint32_t ph1_0, uint32_t ph1_1, uint32_t ph1_2, uint32_t ph1_3,
                               float (&o_reg)[32][4]) {
    if (!warp_active) {
        return;
    }
    const int row_b = lane & 15;
    const int col_b = (lane >> 4) << 3;
    uint32_t  a0, a1, a2, a3;
    q4k_attnpf_ldmatrix_x4_trans(a0, a1, a2, a3, KV_v + q4k_attnpf_swz256(row_b, col_b));
    Q4_UNROLL
    for (int nt2 = 0; nt2 < 16; ++nt2) {
        const int d_off = nt2 * 16;
        uint32_t  b0, b1, b2, b3;
        q4k_attnpf_ldmatrix_x4_trans(b0, b1, b2, b3, KV_v + q4k_attnpf_swz256(16 + row_b, d_off + col_b));
        q4k_attnpf_mma_f32(o_reg[2 * nt2][0], o_reg[2 * nt2][1], o_reg[2 * nt2][2], o_reg[2 * nt2][3], ph0_0, ph0_1,
                           ph0_2, ph0_3, a0, a1, o_reg[2 * nt2][0], o_reg[2 * nt2][1], o_reg[2 * nt2][2],
                           o_reg[2 * nt2][3]);
        q4k_attnpf_mma_f32(o_reg[2 * nt2 + 1][0], o_reg[2 * nt2 + 1][1], o_reg[2 * nt2 + 1][2], o_reg[2 * nt2 + 1][3],
                           ph0_0, ph0_1, ph0_2, ph0_3, a2, a3, o_reg[2 * nt2 + 1][0], o_reg[2 * nt2 + 1][1],
                           o_reg[2 * nt2 + 1][2], o_reg[2 * nt2 + 1][3]);
        if (nt2 + 1 < 16) {
            q4k_attnpf_ldmatrix_x4_trans(a0, a1, a2, a3, KV_v + q4k_attnpf_swz256(row_b, d_off + 16 + col_b));
        }
        q4k_attnpf_mma_f32(o_reg[2 * nt2][0], o_reg[2 * nt2][1], o_reg[2 * nt2][2], o_reg[2 * nt2][3], ph1_0, ph1_1,
                           ph1_2, ph1_3, b0, b1, o_reg[2 * nt2][0], o_reg[2 * nt2][1], o_reg[2 * nt2][2],
                           o_reg[2 * nt2][3]);
        q4k_attnpf_mma_f32(o_reg[2 * nt2 + 1][0], o_reg[2 * nt2 + 1][1], o_reg[2 * nt2 + 1][2], o_reg[2 * nt2 + 1][3],
                           ph1_0, ph1_1, ph1_2, ph1_3, b2, b3, o_reg[2 * nt2 + 1][0], o_reg[2 * nt2 + 1][1],
                           o_reg[2 * nt2 + 1][2], o_reg[2 * nt2 + 1][3]);
    }
}

// Warp-0 union-of-pools merge for BQ=16 tokens (writes one slot of double-buffered kr/vr/umask/p_cnt).
Q4_DEV void q4k_attnpf_bq16_union_step(const q4_item & it, const q4a_attn & a, int slot, int g, int lane, int kp,
                                       int mp, int sp_nsel, const int32_t * sp_pl, int & sp_idx, int & sp_cand,
                                       const uint8_t ** kr_dst, const uint8_t ** vr_dst, uint16_t * umask_dst,
                                       int32_t * p_cnt_dst) {
    int       p_cnt   = 0;
    int       my_pool = -1;
    const int lane_b  = kp == 4 ? (lane >> 2) : (lane / kp);
    for (int b = 0; b < mp; ++b) {
        int min_p = sp_cand;
        min_p     = q4_min(min_p, q4_shfl_xor(it, min_p, 1));
        min_p     = q4_min(min_p, q4_shfl_xor(it, min_p, 2));
        min_p     = q4_min(min_p, q4_shfl_xor(it, min_p, 4));
        min_p     = q4_min(min_p, q4_shfl_xor(it, min_p, 8));
        min_p     = q4_min(min_p, q4_shfl_xor(it, min_p, 16));
        if (min_p == 0x7fffffff) {
            break;
        }
        const bool     hit = (lane < Q4_ATTNPF_BQ16) && (sp_cand == min_p);
        const uint32_t m16 = (uint32_t) (q4_ballot(it, hit) & 0xffffu);
        if (hit) {
            ++sp_idx;
            sp_cand = (sp_idx < sp_nsel) ? sp_pl[sp_idx] : 0x7fffffff;
        }
        if (lane_b == b) {
            my_pool = min_p;
        }
        if (lane == 0) {
            umask_dst[b] = (uint16_t) m16;
        }
        ++p_cnt;
    }
    if (lane == 0) {
        *p_cnt_dst = p_cnt;
    }
    if (lane_b < p_cnt) {
        const int cell = my_pool * kp + (lane - lane_b * kp);
        kr_dst[lane]   = q4a_k_row(a.kv, slot, cell, g);
        vr_dst[lane]   = q4a_v_row(a.kv, slot, cell, g);
    } else {
        kr_dst[lane] = nullptr;
        vr_dst[lane] = nullptr;
    }
}

#endif  // __CUDA_ARCH__ >= 800

template <int NT>
Q4_DEV void q4k_attn_pf_bq16(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(NT == Q4_ATTNPF_NT16, "q4k_attn_pf_bq16: NT is 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const q4_step & st = *a.seq.step;
    const int       t0 = it.bx() * Q4_ATTNPF_BQ16;
    if (t0 >= st.T) {
        return;
    }
    const int      g    = it.by();
    const int      tid  = it.tid();
    const int      warp = tid >> 5;
    const int      lane = tid & 31;
    const uint32_t kt   = a.kv.kv_type;
    const float    ninf = q4k_ninf();

    unsigned char *  p        = lds;
    uint16_t *       Q_hi     = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM16 * Q4_ATTNPF_HD);
    uint16_t *       KV_k     = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BK * Q4_ATTNPF_HD);
    uint16_t *       KV_v     = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BK * Q4_ATTNPF_HD);
    const uint8_t ** kr_all   = q4_lds_take<const uint8_t *>(p, 2 * Q4_ATTNPF_BK);
    const uint8_t ** vr_all   = q4_lds_take<const uint8_t *>(p, 2 * Q4_ATTNPF_BK);
    const int32_t ** qpl      = q4_lds_take<const int32_t *>(p, Q4_ATTNPF_BQ16);
    int32_t *        qpos     = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ16 * 3);
    int32_t *        qrank    = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ16);
    int32_t *        qnsel    = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ16);
    int32_t *        qtail0   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ16);
    int32_t *        flags    = q4_lds_take<int32_t>(p, 8);
    uint16_t *       umask_al = q4_lds_take<uint16_t>(p, 2 * Q4_ATTNPF_BK);
    // In dense M-RoPE mode (a.kp == 0), kr_all + vr_all (1024 B) hold cpos[2][32*3] (768 B).
    int32_t * cpos_all = reinterpret_cast<int32_t *>(kr_all);

    // Load Q[128][256] into XOR-swizzled Q_hi (4 iterations x 256 threads x 32 floats)
    Q4_UNROLL
    for (int u = 0; u < 4; ++u) {
        const int idx   = tid + u * NT;
        const int r     = idx >> 3;
        const int b     = idx & 7;
        const int q     = r >> 3;
        const int h     = g * Q4_ATTNPF_GRP + (r & 7);
        const int t     = t0 + q;
        const int cbase = b << 5;
        if (t < st.T) {
            const float4 * s4 = reinterpret_cast<const float4 *>(
                a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + cbase);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const float4 v0 = s4[2 * j];
                const float4 v1 = s4[2 * j + 1];
                *reinterpret_cast<uint4 *>(Q_hi + q4k_attnpf_swz256(r, cbase + (j << 3))) =
                    make_uint4(q4k_attnpf_pack_h2(v0.x, v0.y), q4k_attnpf_pack_h2(v0.z, v0.w),
                               q4k_attnpf_pack_h2(v1.x, v1.y), q4k_attnpf_pack_h2(v1.z, v1.w));
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<uint4 *>(Q_hi + q4k_attnpf_swz256(r, cbase + (j << 3))) = z;
            }
        }
    }

    if (tid == 0) {
        flags[0] = 0;
        flags[1] = -1;
        flags[2] = 0;
        flags[3] = 0;
    }
    q4_sync(it);

    if (tid < Q4_ATTNPF_BQ16) {
        const int t = t0 + tid;
        if (t < st.T) {
            const int rk = st.n0 + t;
            qrank[tid]   = rk;
            if (a.kp == 0) {
                const int32_t * pin = q4a_pin(a.seq) + (int64_t) t * 4;
                qpos[tid * 3 + 0]   = pin[0];
                qpos[tid * 3 + 1]   = pin[1];
                qpos[tid * 3 + 2]   = pin[2];
                qnsel[tid]          = 0;
                qtail0[tid]         = 1;
                qpl[tid]            = nullptr;
            } else {
                const int n_s = a.n_sel[t];
                const int nt  = (rk + 1) % a.kp;
                qnsel[tid]    = n_s;
                qtail0[tid]   = rk + 1 - nt;
                qpl[tid]      = a.pools + (int64_t) t * a.ld_pools;
                if (n_s != (rk + 1) / a.kp) {
                    atomicOr(&flags[0], 1);
                }
            }
            atomicMax(&flags[1], rk);
        } else {
            qrank[tid]  = -1;
            qnsel[tid]  = 0;
            qtail0[tid] = 1;
            qpl[tid]    = nullptr;
        }
    }
    q4_sync(it);

    const int any_sparse = flags[0];
    const int rank_max   = flags[1];
    if (rank_max < 0) {
        return;
    }

    const int q0    = warp * 2;
    const int q1    = warp * 2 + 1;
    const int rk0   = qrank[q0];
    const int rk1   = qrank[q1];
    const int qt0   = qtail0[q0];
    const int qt1   = qtail0[q1];
    const int kv_r  = tid >> 3;
    const int kv_b  = tid & 7;
    float     row_m0 = ninf;
    float     row_m1 = ninf;
    float     row_l0 = 0.0f;
    float     row_l1 = 0.0f;
    float     o_reg[32][4];
    Q4_UNROLL
    for (int nt = 0; nt < 32; ++nt) {
        o_reg[nt][0] = 0.0f;
        o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f;
        o_reg[nt][3] = 0.0f;
    }

    if (!any_sparse) {
        // Prologue: load K(0) into KV_k (+ cpos[0] if dense M-RoPE)
        {
            const uint8_t * ksrc = (kv_r <= rank_max) ? q4a_k_row(a.kv, st.slot, kv_r, g) : nullptr;
            q4k_attnpf_load_kv_row_swz_async(KV_k, kv_r, ksrc, kt, kv_b);
            if (a.kp == 0 && tid < Q4_ATTNPF_BK && tid <= rank_max) {
                const int32_t * cp = q4a_cell_pos(a.kv, st.slot, tid);
                cpos_all[tid * 3 + 0] = cp[0];
                cpos_all[tid * 3 + 1] = cp[1];
                cpos_all[tid * 3 + 2] = cp[2];
            }
            if (kt == q4a_kv_f16) {
                q4k_attnpf_cp_async_commit();
                q4k_attnpf_cp_async_wait0();
            }
            q4_sync(it);
        }

        const int rk_max = rk1 >= 0 ? rk1 : rk0;
        int       buf    = 0;
        for (int c0 = 0; c0 <= rank_max; c0 += Q4_ATTNPF_BK, buf ^= 1) {
            const int  nc       = (rank_max + 1 - c0) < Q4_ATTNPF_BK ? (rank_max + 1 - c0) : Q4_ATTNPF_BK;
            const bool has_next = (c0 + Q4_ATTNPF_BK) <= rank_max;
            const int  nxt      = buf ^ 1;

            // 1. Issue async V(c0) into KV_v (overlapped with QK^T + softmax!)
            {
                const int       cell = c0 + kv_r;
                const uint8_t * vsrc = (kv_r < nc) ? q4a_v_row(a.kv, st.slot, cell, g) : nullptr;
                q4k_attnpf_load_kv_row_swz_async(KV_v, kv_r, vsrc, kt, kv_b);
                if (kt == q4a_kv_f16) {
                    q4k_attnpf_cp_async_commit();
                }
            }

            // 2. QK^T (on KV_k) + register softmax + rescale o_reg
            const bool warp_active = (rk_max >= 0) && (c0 <= rk_max);
            uint32_t   ph0_0 = 0u, ph0_1 = 0u, ph0_2 = 0u, ph0_3 = 0u;
            uint32_t   ph1_0 = 0u, ph1_1 = 0u, ph1_2 = 0u, ph1_3 = 0u;
            q4k_attnpf_bq16_qkt_softmax<0>(it, a, nc, c0, Q_hi, KV_k, cpos_all + buf * (Q4_ATTNPF_BK * 3), qpos, rk0,
                                           rk1, qt0, qt1, nullptr, warp_active, row_m0, row_m1, row_l0, row_l1, o_reg,
                                           ph0_0, ph0_1, ph0_2, ph0_3, ph1_0, ph1_1, ph1_2, ph1_3);

            if (a.kp == 0 && has_next && tid < Q4_ATTNPF_BK) {
                const int ncell = c0 + Q4_ATTNPF_BK + tid;
                if (ncell <= rank_max) {
                    const int32_t * cp = q4a_cell_pos(a.kv, st.slot, ncell);
                    int32_t *       cd = cpos_all + nxt * (Q4_ATTNPF_BK * 3);
                    cd[tid * 3 + 0]    = cp[0];
                    cd[tid * 3 + 1]    = cp[1];
                    cd[tid * 3 + 2]    = cp[2];
                }
            }

            // Barrier 1: KV_v ready AND all warps finished reading KV_k
            if (kt == q4a_kv_f16) {
                q4k_attnpf_cp_async_wait0();
            }
            q4_sync(it);

            // 3. Issue async K(next) into KV_k (overlapped with PV!)
            if (has_next) {
                const int       ncell = c0 + Q4_ATTNPF_BK + kv_r;
                const uint8_t * ksrc  = (ncell <= rank_max) ? q4a_k_row(a.kv, st.slot, ncell, g) : nullptr;
                q4k_attnpf_load_kv_row_swz_async(KV_k, kv_r, ksrc, kt, kv_b);
                if (kt == q4a_kv_f16) {
                    q4k_attnpf_cp_async_commit();
                }
            }

            // 4. PV (on KV_v)
            q4k_attnpf_bq16_pv(lane, KV_v, warp_active, ph0_0, ph0_1, ph0_2, ph0_3, ph1_0, ph1_1, ph1_2, ph1_3, o_reg);

            // Barrier 2: KV_k(next) ready AND all warps finished reading KV_v
            if (has_next) {
                if (kt == q4a_kv_f16) {
                    q4k_attnpf_cp_async_wait0();
                }
                q4_sync(it);
            }
        }
    } else {
        // Union-of-Pools Tensor-Core Sparse QSA Attention across BQ=16 tokens (2-barrier double-buffered pipeline!)
        const int       kp      = a.kp;
        const int       mp      = Q4_ATTNPF_BK / kp;
        int             sp_idx  = 0;
        const int       sp_nsel = (warp == 0 && lane < Q4_ATTNPF_BQ16) ? qnsel[lane] : 0;
        const int32_t * sp_pl   = (warp == 0 && lane < Q4_ATTNPF_BQ16) ? qpl[lane] : nullptr;
        int             sp_cand = (warp == 0 && lane < Q4_ATTNPF_BQ16 && sp_nsel > 0) ? sp_pl[0] : 0x7fffffff;

        // Prologue: merge tile 0 into slot 0 and load K(0) into KV_k
        if (warp == 0) {
            q4k_attnpf_bq16_union_step(it, a, st.slot, g, lane, kp, mp, sp_nsel, sp_pl, sp_idx, sp_cand, kr_all,
                                       vr_all, umask_al, &flags[2]);
        }
        q4_sync(it);
        if (flags[2] > 0) {
            q4k_attnpf_load_kv_row_swz_async(KV_k, kv_r, kr_all[kv_r], kt, kv_b);
            if (kt == q4a_kv_f16) {
                q4k_attnpf_cp_async_commit();
                q4k_attnpf_cp_async_wait0();
            }
            q4_sync(it);
        }

        int buf = 0;
        for (;; buf ^= 1) {
            const int p_cnt = flags[2 + buf];
            if (p_cnt == 0) {
                break;
            }
            const int        nxt     = buf ^ 1;
            const uint8_t ** vr_cur  = vr_all + buf * Q4_ATTNPF_BK;
            const uint16_t * um_cur  = umask_al + buf * Q4_ATTNPF_BK;

            // 1. Issue async V(cur) into KV_v
            q4k_attnpf_load_kv_row_swz_async(KV_v, kv_r, vr_cur[kv_r], kt, kv_b);
            if (kt == q4a_kv_f16) {
                q4k_attnpf_cp_async_commit();
            }

            // 2. Check warp activity & run QK^T (on KV_k) + register softmax
            uint32_t um_or = 0u;
            for (int b = 0; b < p_cnt; ++b) {
                um_or |= (uint32_t) um_cur[b];
            }
            const bool warp_active = (((um_or >> q0) & 3u) != 0u);
            uint32_t   ph0_0 = 0u, ph0_1 = 0u, ph0_2 = 0u, ph0_3 = 0u;
            uint32_t   ph1_0 = 0u, ph1_1 = 0u, ph1_2 = 0u, ph1_3 = 0u;
            q4k_attnpf_bq16_qkt_softmax<1>(it, a, p_cnt * kp, 0, Q_hi, KV_k, nullptr, qpos, rk0, rk1, qt0, qt1, um_cur,
                                           warp_active, row_m0, row_m1, row_l0, row_l1, o_reg, ph0_0, ph0_1, ph0_2,
                                           ph0_3, ph1_0, ph1_1, ph1_2, ph1_3);

            // 3. Warp 0 merges NEXT tile pools into slot nxt (overlapped with V(cur) DMA, zero extra barrier!)
            if (warp == 0) {
                q4k_attnpf_bq16_union_step(it, a, st.slot, g, lane, kp, mp, sp_nsel, sp_pl, sp_idx, sp_cand,
                                           kr_all + nxt * Q4_ATTNPF_BK, vr_all + nxt * Q4_ATTNPF_BK,
                                           umask_al + nxt * Q4_ATTNPF_BK, &flags[2 + nxt]);
            }

            // Barrier 1: KV_v ready, kr[nxt]/flags[2+nxt] ready, AND all warps finished reading KV_k
            if (kt == q4a_kv_f16) {
                q4k_attnpf_cp_async_wait0();
            }
            q4_sync(it);

            // 4. Issue async K(nxt) into KV_k (overlapped with PV!)
            const int p_next = flags[2 + nxt];
            if (p_next > 0) {
                const uint8_t ** kr_nxt = kr_all + nxt * Q4_ATTNPF_BK;
                q4k_attnpf_load_kv_row_swz_async(KV_k, kv_r, kr_nxt[kv_r], kt, kv_b);
                if (kt == q4a_kv_f16) {
                    q4k_attnpf_cp_async_commit();
                }
            }

            // 5. PV (on KV_v)
            q4k_attnpf_bq16_pv(lane, KV_v, warp_active, ph0_0, ph0_1, ph0_2, ph0_3, ph1_0, ph1_1, ph1_2, ph1_3, o_reg);

            // Barrier 2: KV_k(nxt) ready AND all warps finished reading KV_v
            if (p_next > 0) {
                if (kt == q4a_kv_f16) {
                    q4k_attnpf_cp_async_wait0();
                }
                q4_sync(it);
            }
        }

        // Causal tail tiles across tokens with non-empty tail [qtail0[q] .. qrank[q]]
        int tail_lo = 0x7fffffff;
        int tail_hi = -1;
        Q4_UNROLL
        for (int q = 0; q < Q4_ATTNPF_BQ16; ++q) {
            if (qtail0[q] <= qrank[q]) {
                if (qtail0[q] < tail_lo) {
                    tail_lo = qtail0[q];
                }
                if (qrank[q] > tail_hi) {
                    tail_hi = qrank[q];
                }
            }
        }
        if (tail_lo <= tail_hi) {
            q4_sync(it);  // ensure prior PV finished reading KV_v before reusing KV_k/KV_v
            for (int tc0 = tail_lo; tc0 <= tail_hi; tc0 += Q4_ATTNPF_BK) {
                const int       nc   = (tail_hi + 1 - tc0) < Q4_ATTNPF_BK ? (tail_hi + 1 - tc0) : Q4_ATTNPF_BK;
                const int       cell = tc0 + kv_r;
                const uint8_t * ksrc = (kv_r < nc) ? q4a_k_row(a.kv, st.slot, cell, g) : nullptr;
                const uint8_t * vsrc = (kv_r < nc) ? q4a_v_row(a.kv, st.slot, cell, g) : nullptr;
                q4k_attnpf_load_kv_row_swz_async(KV_k, kv_r, ksrc, kt, kv_b);
                if (kt == q4a_kv_f16) {
                    q4k_attnpf_cp_async_commit();
                    q4k_attnpf_cp_async_wait0();
                }
                q4_sync(it);
                q4k_attnpf_load_kv_row_swz_async(KV_v, kv_r, vsrc, kt, kv_b);
                if (kt == q4a_kv_f16) {
                    q4k_attnpf_cp_async_commit();
                }
                const bool warp_active = ((rk0 >= qt0) || (rk1 >= qt1));
                uint32_t   ph0_0 = 0u, ph0_1 = 0u, ph0_2 = 0u, ph0_3 = 0u;
                uint32_t   ph1_0 = 0u, ph1_1 = 0u, ph1_2 = 0u, ph1_3 = 0u;
                q4k_attnpf_bq16_qkt_softmax<2>(it, a, nc, tc0, Q_hi, KV_k, nullptr, qpos, rk0, rk1, qt0, qt1, nullptr,
                                               warp_active, row_m0, row_m1, row_l0, row_l1, o_reg, ph0_0, ph0_1, ph0_2,
                                               ph0_3, ph1_0, ph1_1, ph1_2, ph1_3);
                if (kt == q4a_kv_f16) {
                    q4k_attnpf_cp_async_wait0();
                }
                q4_sync(it);
                q4k_attnpf_bq16_pv(lane, KV_v, warp_active, ph0_0, ph0_1, ph0_2, ph0_3, ph1_0, ph1_1, ph1_2, ph1_3,
                                   o_reg);
                if (tc0 + Q4_ATTNPF_BK <= tail_hi) {
                    q4_sync(it);
                }
            }
        }
    }

    // Finalize directly from registers via coalesced float2 writes
    const int   t_r0 = t0 + q0;
    const int   t_r1 = t0 + q1;
    const int   h    = g * Q4_ATTNPF_GRP + (lane >> 2);
    const float il0  = row_l0 > 0.0f ? (1.0f / (row_l0 * 32768.0f)) : 0.0f;
    const float il1  = row_l1 > 0.0f ? (1.0f / (row_l1 * 32768.0f)) : 0.0f;
    Q4_UNROLL
    for (int nt = 0; nt < 32; ++nt) {
        const int d = nt * 8 + (lane & 3) * 2;
        if (t_r0 < st.T) {
            const int64_t off  = ((int64_t) t_r0 * a.nh + h) * Q4_ATTNPF_HD + d;
            const float   att0 = o_reg[nt][0] * il0;
            const float   att1 = o_reg[nt][1] * il0;
            if (a.pregate) {
                *reinterpret_cast<float2 *>(a.pregate + off) = make_float2(att0, att1);
            }
            const float2 g2 = *reinterpret_cast<const float2 *>(a.gate + off);
            *reinterpret_cast<float2 *>(a.out + off) =
                make_float2(att0 * q4x_sigmoid(g2.x), att1 * q4x_sigmoid(g2.y));
        }
        if (t_r1 < st.T) {
            const int64_t off  = ((int64_t) t_r1 * a.nh + h) * Q4_ATTNPF_HD + d;
            const float   att0 = o_reg[nt][2] * il1;
            const float   att1 = o_reg[nt][3] * il1;
            if (a.pregate) {
                *reinterpret_cast<float2 *>(a.pregate + off) = make_float2(att0, att1);
            }
            const float2 g2 = *reinterpret_cast<const float2 *>(a.gate + off);
            *reinterpret_cast<float2 *>(a.out + off) =
                make_float2(att0 * q4x_sigmoid(g2.x), att1 * q4x_sigmoid(g2.y));
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

bool q4g_attn_pf_supported(const q4a_attn & a);
void q4g_attn_pf(q4g_stream_t s, const q4a_attn & a);
void q4g_attn_pf_check();
