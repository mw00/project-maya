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

template <bool Q_SPLIT, bool FAST_P = false>
constexpr size_t q4k_attn_pf_lds() {
#if defined(Q4_GPU_HIP)
    // AMD wave32 WMMA keeps Q_hi in registers; KV_f16 holds K[32][264] or Vt[256][40] (10240 halfs),
    // plus Q_lo[32][264] and P_lo[32][40] only when Q_SPLIT (F32 KV), P_hi[32][40], wbuf[4][256], and scalars.
    // Total <= 29 KiB for Q_SPLIT=false (2 CTAs/WGP on RDNA3/3.5/4), <= 48.5 KiB for Q_SPLIT=true.
    constexpr size_t kv_halfs  = (size_t) Q4_ATTNPF_HD * Q4_ATTNPF_VSTR;  // 10240 >= 32*264=8448
    constexpr size_t qlo_halfs = Q_SPLIT ? (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR : 0u;
    constexpr size_t p_halfs   = (size_t) (Q_SPLIT ? 2 : 1) * Q4_ATTNPF_BM * Q4_ATTNPF_PSTR;
    return (kv_halfs + qlo_halfs + p_halfs) * sizeof(uint16_t) +
           (size_t) (4 * 256 + 3 * Q4_ATTNPF_BM) * sizeof(float) +
           (size_t) (Q4_ATTNPF_BK * 3 + Q4_ATTNPF_BQ * 3 + Q4_ATTNPF_BQ * 3 + 4) * sizeof(int32_t) +
           (size_t) Q4_ATTNPF_BK + (size_t) (2 * Q4_ATTNPF_BK + Q4_ATTNPF_BQ) * sizeof(void *) + 160u;
#else
    // Q_hi[32][264] (+ Q_lo[32][264] if Q_SPLIT) + KV_f16[32][264] + P_hi[32][40] (+ P_lo if Q_SPLIT || !FAST_P)
    constexpr int n_qkv = Q_SPLIT ? 3 : 2;
    constexpr int n_p   = (Q_SPLIT || !FAST_P) ? 2 : 1;
    return (size_t) (n_qkv * Q4_ATTNPF_BM * Q4_ATTNPF_QSTR + n_p * Q4_ATTNPF_BM * Q4_ATTNPF_PSTR) * sizeof(uint16_t) +
           (size_t) (8 * 256 + 3 * Q4_ATTNPF_BM) * sizeof(float) +
           (size_t) (Q4_ATTNPF_BK * 3 + Q4_ATTNPF_BQ * 3 + Q4_ATTNPF_BQ * 3 + 4) * sizeof(int32_t) +
           (size_t) Q4_ATTNPF_BK + (size_t) (2 * Q4_ATTNPF_BK + Q4_ATTNPF_BQ) * sizeof(void *) + 160u;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

template <bool FAST_P = false>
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
        if constexpr (FAST_P) {
            const __half2 dh2   = __half2half2(__ushort_as_half(bp16[0]));
            const __half2 c1152 = __float2half2_rn(1152.0f);
            auto          dec2  = [&](int idx) -> uint32_t {
                const uint32_t u  = (uint32_t) bp16[1 + idx] ^ 0x8080u;
                const uint32_t hb = __byte_perm(u, 0x0064u, 0x4140u);
                const __half2  h2 = *reinterpret_cast<const __half2 *>(&hb);
                const __half2  r2 = __hmul2(__hsub2(h2, c1152), dh2);
                return *reinterpret_cast<const uint32_t *>(&r2);
            };
            uint4 * d4 = reinterpret_cast<uint4 *>(out);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                d4[j] = make_uint4(dec2(4 * j + 0), dec2(4 * j + 1), dec2(4 * j + 2), dec2(4 * j + 3));
            }
        } else {
            __half2 * o2 = reinterpret_cast<__half2 *>(out);
            const float d = __half2float(__ushort_as_half(bp16[0]));
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                const uint16_t p  = bp16[1 + j];
                const int      x0 = (int) (int8_t) (p & 0xffu);
                const int      x1 = (int) (int8_t) (p >> 8);
                o2[j]             = __floats2half2_rn((float) x0 * d, (float) x1 * d);
            }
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

template <class T, bool FAST_P> struct q4_attnpf_gptr { using type = const T *; };
#    if defined(__HIP_DEVICE_COMPILE__)
template <class T> struct q4_attnpf_gptr<T, true> { using type = const T __attribute__((address_space(1))) *; };
#    endif

template <class T, bool FAST_P>
Q4_DEV typename q4_attnpf_gptr<T, FAST_P>::type q4_attnpf_as_ptr(const uint8_t * p) {
    if constexpr (FAST_P) {
        return reinterpret_cast<typename q4_attnpf_gptr<T, FAST_P>::type>(reinterpret_cast<uintptr_t>(p));
    } else {
        return reinterpret_cast<const T *>(p);
    }
}

template <bool FAST_P = false>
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
        const auto  bp16 = q4_attnpf_as_ptr<uint16_t, FAST_P>(src_row + b * 34);
        const float d    = q4_f16_to_f32(bp16[0]);
        uint32_t *  o2   = reinterpret_cast<uint32_t *>(out);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const uint16_t p  = bp16[1 + j];
            const int      x0 = (int) (int8_t) (p & 0xffu);
            const int      x1 = (int) (int8_t) (p >> 8);
            o2[j]             = q4p_pack_h2_amd((float) x0 * d, (float) x1 * d);
        }
    } else if (kt == q4a_kv_f16) {
        const auto      s4 = q4_attnpf_as_ptr<q4_attnpf_v4u, FAST_P>(src_row + b * 64);
        q4_attnpf_v4u * d4 = reinterpret_cast<q4_attnpf_v4u *>(out);
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
    } else {
        const auto s  = q4_attnpf_as_ptr<float, FAST_P>(src_row + b * 128);
        uint32_t * o2 = reinterpret_cast<uint32_t *>(out);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            o2[j] = q4p_pack_h2_amd(s[2 * j], s[2 * j + 1]);
        }
    }
}

template <bool FAST_P = false>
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
    const auto s  = q4_attnpf_as_ptr<float, FAST_P>(src_row + b * 128);
    uint32_t * o2 = reinterpret_cast<uint32_t *>(out);
    Q4_UNROLL
    for (int j = 0; j < 16; ++j) {
        const float    v0 = s[2 * j];
        const float    v1 = s[2 * j + 1];
        const _Float16 h0 = (_Float16) v0;
        const _Float16 h1 = (_Float16) v1;
        o2[j]             = q4p_pack_h2_amd((v0 - (float) h0) * 2048.0f, (v1 - (float) h1) * 2048.0f);
    }
}

// Bank-conflict-free transposed load of V[32][256] -> Vt[256][40]:
// wave b (0..7) handles dims [b*32 .. b*32+31]; lane c (0..31) handles cell c, writing consecutive c across the wave.
template <bool FAST_P = false>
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
        const auto  bp16 = q4_attnpf_as_ptr<uint16_t, FAST_P>(src_row + b * 34);
        const float d    = q4_f16_to_f32(bp16[0]);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const uint16_t p  = bp16[1 + j];
            const int      x0 = (int) (int8_t) (p & 0xffu);
            const int      x1 = (int) (int8_t) (p >> 8);
            base[(size_t) (2 * j) * Q4_ATTNPF_VSTR]     = q4p_f16_fast((float) x0 * d);
            base[(size_t) (2 * j + 1) * Q4_ATTNPF_VSTR] = q4p_f16_fast((float) x1 * d);
        }
    } else if (kt == q4a_kv_f16) {
        const auto s = q4_attnpf_as_ptr<uint16_t, FAST_P>(src_row + b * 64);
        Q4_UNROLL
        for (int j = 0; j < 32; ++j) {
            base[(size_t) j * Q4_ATTNPF_VSTR] = s[j];
        }
    } else {
        const auto s = q4_attnpf_as_ptr<float, FAST_P>(src_row + b * 128);
        Q4_UNROLL
        for (int j = 0; j < 32; ++j) {
            base[(size_t) j * Q4_ATTNPF_VSTR] = q4p_f16_fast(s[j]);
        }
    }
}

template <bool FAST_P = false>
Q4_DEV void q4k_attnpf_amd_load_vt_f32_lo(uint16_t * Vt, const uint8_t * src_row, int b, int c) {
    uint16_t * base = Vt + (size_t) (b * 32) * Q4_ATTNPF_VSTR + c;
    if (!src_row) {
        Q4_UNROLL
        for (int j = 0; j < 32; ++j) {
            base[(size_t) j * Q4_ATTNPF_VSTR] = 0;
        }
        return;
    }
    const auto s = q4_attnpf_as_ptr<float, FAST_P>(src_row + b * 128);
    Q4_UNROLL
    for (int j = 0; j < 32; ++j) {
        const float    v                  = s[j];
        const _Float16 h                  = (_Float16) v;
        base[(size_t) j * Q4_ATTNPF_VSTR] = q4p_f16_fast((v - (float) h) * 2048.0f);
    }
}

// One 32-cell KV tile for AMD wave32 WMMA (gfx11 / gfx12):
// mask_mode: 0 = dense causal (+ optional M-RoPE pin), 1 = sparse union pools (umask[lane/kp]), 2 = sparse tail.
template <bool Q_SPLIT, int MASK_MODE, bool FAST_P = false>
Q4_DEV void q4k_attnpf_amd_tile(const q4_item & it, const q4a_attn & a, uint32_t kt, int nc, int c0,
                                const q4_wmma_frag (&qf)[8], const uint16_t * Q_lo, uint16_t * KV_f16,
                                uint16_t * P_hi, uint16_t * P_lo, float * wbuf, float * row_m, float * row_l,
                                float * row_a, const uint8_t ** kr, const uint8_t ** vr, const int32_t * cpos,
                                const int32_t * qpos, const int32_t * qrank, const int32_t * q_tail0,
                                const uint8_t * umask, q4_wmma_f8 (&o_reg)[2][2]) {
    const int   tid     = it.tid();
    const int   warp    = tid >> 5;
    const int   lane    = tid & 31;
    const int   row     = lane & 15;
    const int   hi      = lane >> 4;
    const int   qk_tile = warp & 3;
    const int   qk_rm   = qk_tile >> 1;
    const int   qk_cn   = qk_tile & 1;
    const int   qk_d0   = (warp >> 2) * 128;
    const float ninf    = q4k_ninf();

    // 1. Load K_hi[32][256] into KV_f16
    q4k_attnpf_amd_load_k_row<FAST_P>(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
    q4_sync(it);

    // 2. QK^T via split-K=2 wave32 WMMA -> wbuf[0..3][256]
    {
        q4_wmma_f8 acc_hi = q4_wmma_f8{};
        const int  k_row  = qk_cn * 16 + row;
        if constexpr (Q_SPLIT) {
            q4_wmma_f8 acc_lo = q4_wmma_f8{};
            const int  q_row  = qk_rm * 16 + row;
            Q4_UNROLL
            for (int dk = 0; dk < 8; ++dk) {
                const q4_wmma_frag fb = q4p_frag_str(KV_f16, k_row, Q4_ATTNPF_QSTR, qk_d0 + dk * 16, hi);
                acc_hi                = q4p_mma_fast(qf[dk], fb, acc_hi);
                acc_lo = q4p_mma_fast(q4p_frag_str(Q_lo, q_row, Q4_ATTNPF_QSTR, qk_d0 + dk * 16, hi), fb, acc_lo);
            }
            if (kt == q4a_kv_f32) {
                q4_sync(it);
                q4k_attnpf_amd_load_k_f32_lo<FAST_P>(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], tid & 7);
                q4_sync(it);
                Q4_UNROLL
                for (int dk = 0; dk < 8; ++dk) {
                    acc_lo = q4p_mma_fast(qf[dk], q4p_frag_str(KV_f16, k_row, Q4_ATTNPF_QSTR, qk_d0 + dk * 16, hi),
                                          acc_lo);
                }
            }
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                acc_hi[i] = acc_hi[i] + acc_lo[i] * (1.0f / 2048.0f);
            }
        } else if constexpr (FAST_P) {
            Q4_UNROLL
            for (int dk = 0; dk < 8; ++dk) {
                acc_hi = q4p_mma_fast(qf[dk], q4p_frag_str(KV_f16, k_row, Q4_ATTNPF_QSTR, qk_d0 + dk * 16, hi), acc_hi);
            }
        } else {
            Q4_UNROLL_N(1)
            for (int dk = 0; dk < 8; ++dk) {
                acc_hi = q4p_mma_fast(qf[dk], q4p_frag_str(KV_f16, k_row, Q4_ATTNPF_QSTR, qk_d0 + dk * 16, hi), acc_hi);
            }
        }

        // Reduce split-K=2 using wbuf[0..3][256] (only 4 KiB)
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
    q4k_attnpf_amd_load_vt<FAST_P>(KV_f16, vr[lane], kt, warp, lane);

    // 4. Online softmax in FP32 -> P_hi (+ P_lo only if Q_SPLIT)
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
            const float    ps                = pv * 32768.0f;
            const _Float16 ph                = (_Float16) ps;
            P_hi[r * Q4_ATTNPF_PSTR + lane]  = __builtin_bit_cast(uint16_t, ph);
            if constexpr (Q_SPLIT) {
                P_lo[r * Q4_ATTNPF_PSTR + lane] = q4p_f16_fast((ps - (float) ph) * 2048.0f);
            }
            if (lane == 0) {
                row_m[r] = m_new;
                row_l[r] = row_l[r] * alpha + l_tile;
                row_a[r] = alpha;
            }
        }
    }
    q4_sync(it);

    // 5. PV via 8-warp wave32 WMMA: direct register accumulation into o_reg[2][2]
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

        if constexpr (FAST_P) {
            Q4_UNROLL
            for (int cn = 0; cn < 2; ++cn) {
                const int          vr0 = d_base + cn * 16 + row;
                const q4_wmma_frag fb0 = q4p_frag_str(KV_f16, vr0, Q4_ATTNPF_VSTR, 0, hi);
                const q4_wmma_frag fb1 = q4p_frag_str(KV_f16, vr0, Q4_ATTNPF_VSTR, 16, hi);

                Q4_UNROLL
                for (int rm = 0; rm < 2; ++rm) {
                    const int  pr = rm * 16 + row;
                    q4_wmma_f8 ah = q4p_mma_fast(q4p_frag_str(P_hi, pr, Q4_ATTNPF_PSTR, 0, hi), fb0, q4_wmma_f8{});
                    ah            = q4p_mma_fast(q4p_frag_str(P_hi, pr, Q4_ATTNPF_PSTR, 16, hi), fb1, ah);
                    if constexpr (Q_SPLIT) {
                        q4_wmma_f8 al = q4p_mma_fast(q4p_frag_str(P_lo, pr, Q4_ATTNPF_PSTR, 0, hi), fb0, q4_wmma_f8{});
                        al            = q4p_mma_fast(q4p_frag_str(P_lo, pr, Q4_ATTNPF_PSTR, 16, hi), fb1, al);
                        Q4_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            o_reg[rm][cn][i] += (ah[i] + al[i] * (1.0f / 2048.0f)) * (1.0f / 32768.0f);
                        }
                    } else {
                        Q4_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            o_reg[rm][cn][i] += ah[i] * (1.0f / 32768.0f);
                        }
                    }
                }
            }
        } else {
            Q4_UNROLL_N(1)
            for (int cn = 0; cn < 2; ++cn) {
                const int          vr0 = d_base + cn * 16 + row;
                const q4_wmma_frag fb0 = q4p_frag_str(KV_f16, vr0, Q4_ATTNPF_VSTR, 0, hi);
                const q4_wmma_frag fb1 = q4p_frag_str(KV_f16, vr0, Q4_ATTNPF_VSTR, 16, hi);

                Q4_UNROLL_N(1)
                for (int rm = 0; rm < 2; ++rm) {
                    const int  pr = rm * 16 + row;
                    q4_wmma_f8 ah = q4p_mma_fast(q4p_frag_str(P_hi, pr, Q4_ATTNPF_PSTR, 0, hi), fb0, q4_wmma_f8{});
                    ah            = q4p_mma_fast(q4p_frag_str(P_hi, pr, Q4_ATTNPF_PSTR, 16, hi), fb1, ah);
                    if constexpr (Q_SPLIT) {
                        q4_wmma_f8 al = q4p_mma_fast(q4p_frag_str(P_lo, pr, Q4_ATTNPF_PSTR, 0, hi), fb0, q4_wmma_f8{});
                        al            = q4p_mma_fast(q4p_frag_str(P_lo, pr, Q4_ATTNPF_PSTR, 16, hi), fb1, al);
                        Q4_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            o_reg[rm][cn][i] += (ah[i] + al[i] * (1.0f / 2048.0f)) * (1.0f / 32768.0f);
                        }
                    } else {
                        Q4_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            o_reg[rm][cn][i] += ah[i] * (1.0f / 32768.0f);
                        }
                    }
                }
            }
        }

        if (kt == q4a_kv_f32) {
            q4_sync(it);
            q4k_attnpf_amd_load_vt_f32_lo<FAST_P>(KV_f16, vr[lane], warp, lane);
            q4_sync(it);

            Q4_UNROLL
            for (int cn = 0; cn < 2; ++cn) {
                const int          vr0 = d_base + cn * 16 + row;
                const q4_wmma_frag fb0 = q4p_frag_str(KV_f16, vr0, Q4_ATTNPF_VSTR, 0, hi);
                const q4_wmma_frag fb1 = q4p_frag_str(KV_f16, vr0, Q4_ATTNPF_VSTR, 16, hi);

                Q4_UNROLL
                for (int rm = 0; rm < 2; ++rm) {
                    const int  pr = rm * 16 + row;
                    q4_wmma_f8 al = q4p_mma_fast(q4p_frag_str(P_hi, pr, Q4_ATTNPF_PSTR, 0, hi), fb0, q4_wmma_f8{});
                    al            = q4p_mma_fast(q4p_frag_str(P_hi, pr, Q4_ATTNPF_PSTR, 16, hi), fb1, al);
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
template <bool Q_SPLIT, int MASK_MODE, bool FAST_P = false>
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
    q4k_attnpf_load_kv_row<FAST_P>(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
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
    q4k_attnpf_load_kv_row<FAST_P>(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);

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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800

// One 32-cell KV tile for sm_70/sm_75: Load K -> split-K=2 WMMA QK^T -> (Load V + Softmax) -> 8-warp WMMA PV.
// MASK_MODE: 0 = dense causal (+ optional M-RoPE pin), 1 = sparse union-of-pools (umask[lane/kp]), 2 = sparse tail.
template <bool Q_SPLIT, int MASK_MODE, bool FAST_P = false>
Q4_DEV void q4k_attnpf_sm70_tile(const q4_item & it, const q4a_attn & a, uint32_t kt, int nc, int c0,
                                 const uint16_t * Q_hi, const uint16_t * Q_lo, uint16_t * KV_f16,
                                 uint16_t * P_hi, uint16_t * P_lo, float * wbuf, float * row_m, float * row_l,
                                 float * row_a, const uint8_t ** kr, const uint8_t ** vr, const int32_t * cpos,
                                 const int32_t * qpos, const int32_t * qrank, const int32_t * q_tail0,
                                 const uint8_t * umask, float (&o_reg)[2][2][8]) {
    namespace wmma            = nvcuda::wmma;
    constexpr bool use_p_lo   = Q_SPLIT || !FAST_P;
    const int      tid        = it.tid();
    const int      warp       = tid >> 5;
    const int      lane       = tid & 31;
    const float    ninf       = q4k_ninf();
    const int      qk_tile    = warp & 3;
    const int      qk_rm      = qk_tile >> 1;
    const int      qk_cn      = qk_tile & 1;
    const int      qk_d0      = (warp >> 2) * 128;

    // 1. Load K_hi[32][256] into KV_f16
    q4k_attnpf_load_kv_row<FAST_P>(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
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

    // 3. Load V_hi[32][256] into KV_f16 + 4. Online softmax in FP32 -> P_hi (+ P_lo)
    q4k_attnpf_load_kv_row<FAST_P>(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);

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
            reinterpret_cast<__half *>(P_hi + r * Q4_ATTNPF_PSTR)[lane] = ph;
            if constexpr (use_p_lo) {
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

    // 5. PV via 8-warp WMMA: warp owns d = warp*32 .. warp*32+31 across all 32 rows
    {
        const int      d_base  = warp * 32;
        float *        wb      = wbuf + warp * 256;
        const __half * ph_base = reinterpret_cast<const __half *>(P_hi);
        const __half * pl_base = use_p_lo ? reinterpret_cast<const __half *>(P_lo) : nullptr;
        const __half * v_base  = reinterpret_cast<const __half *>(KV_f16);

        Q4_UNROLL
        for (int cn = 0; cn < 2; ++cn) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
            wmma::load_matrix_sync(fb0, v_base + 0 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);
            wmma::load_matrix_sync(fb1, v_base + 16 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);

            Q4_UNROLL
            for (int rm = 0; rm < 2; ++rm) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float>                acc_hi;
                wmma::fill_fragment(acc_hi, 0.0f);

                wmma::load_matrix_sync(fa0, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 0, Q4_ATTNPF_PSTR);
                wmma::load_matrix_sync(fa1, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 16, Q4_ATTNPF_PSTR);
                wmma::mma_sync(acc_hi, fa0, fb0, acc_hi);
                wmma::mma_sync(acc_hi, fa1, fb1, acc_hi);

                if constexpr (use_p_lo) {
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_lo;
                    wmma::fill_fragment(acc_lo, 0.0f);
                    wmma::load_matrix_sync(fa0, pl_base + (rm * 16) * Q4_ATTNPF_PSTR + 0, Q4_ATTNPF_PSTR);
                    wmma::load_matrix_sync(fa1, pl_base + (rm * 16) * Q4_ATTNPF_PSTR + 16, Q4_ATTNPF_PSTR);
                    wmma::mma_sync(acc_lo, fa0, fb0, acc_lo);
                    wmma::mma_sync(acc_lo, fa1, fb1, acc_lo);

                    Q4_UNROLL
                    for (int t = 0; t < acc_hi.num_elements; ++t) {
                        acc_hi.x[t] = (acc_hi.x[t] + acc_lo.x[t] * (1.0f / 2048.0f)) * (1.0f / 32768.0f);
                    }
                } else {
                    Q4_UNROLL
                    for (int t = 0; t < acc_hi.num_elements; ++t) {
                        acc_hi.x[t] = acc_hi.x[t] * (1.0f / 32768.0f);
                    }
                }
                wmma::store_matrix_sync(wb, acc_hi, 16, wmma::mem_row_major);
                if constexpr (FAST_P) {
                    q4_warp_sync(it);
                } else {
                    q4_sync(it);
                }

                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    const int idx    = k * 32 + lane;
                    const int r      = rm * 16 + (idx >> 4);
                    o_reg[rm][cn][k] = o_reg[rm][cn][k] * row_a[r] + wb[idx];
                }
                if constexpr (FAST_P) {
                    q4_warp_sync(it);
                } else {
                    q4_sync(it);
                }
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

#endif  // __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700

Q4_DEV void q4k_attnpf_load_kv_row_v70(uint16_t * dst_row, const uint8_t * src_row, uint32_t kt, int b) {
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
        const uint16_t * bp16  = reinterpret_cast<const uint16_t *>(src_row + b * 34);
        const __half2    dh2   = __half2half2(__ushort_as_half(bp16[0]));
        const __half2    c1152 = __float2half2_rn(1152.0f);
        uint4 *          d4    = reinterpret_cast<uint4 *>(out);
        auto             conv2 = [&](uint32_t p16) -> uint32_t {
            const uint32_t u  = p16 ^ 0x8080u;
            const uint32_t hb = __byte_perm(u, 0x0064u, 0x4140u);
            const __half2  h2 = *reinterpret_cast<const __half2 *>(&hb);
            const __half2  r2 = __hmul2(__hsub2(h2, c1152), dh2);
            return *reinterpret_cast<const uint32_t *>(&r2);
        };
        if ((((uintptr_t) (bp16 + 1)) & 3u) == 0u) {
            const uint32_t * qp = reinterpret_cast<const uint32_t *>(bp16 + 1);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const uint32_t w0 = qp[2 * j];
                const uint32_t w1 = qp[2 * j + 1];
                d4[j]             = make_uint4(conv2(w0 & 0xffffu), conv2(w0 >> 16), conv2(w1 & 0xffffu), conv2(w1 >> 16));
            }
        } else {
            const uint32_t * qp = reinterpret_cast<const uint32_t *>(bp16);
            uint32_t         prev = qp[0] >> 16;
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const uint32_t w0 = qp[2 * j + 1];
                const uint32_t w1 = qp[2 * j + 2];
                const uint32_t p0 = prev;
                const uint32_t p1 = w0 & 0xffffu;
                const uint32_t p2 = w0 >> 16;
                const uint32_t p3 = w1 & 0xffffu;
                prev              = w1 >> 16;
                d4[j]             = make_uint4(conv2(p0), conv2(p1), conv2(p2), conv2(p3));
            }
        }
    } else if (kt == q4a_kv_f16) {
        const uint4 * s4 = reinterpret_cast<const uint4 *>(src_row + b * 64);
        uint4 *       d4 = reinterpret_cast<uint4 *>(out);
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
    } else {
        q4k_attnpf_load_kv_row<true>(dst_row, src_row, kt, b);
    }
}

// Volta sm_70 fast tile (Q_SPLIT=false, FAST_P=true):
// Accumulates PV directly in WMMA accumulator fragments o_frag[2][2] (kept scaled by 32768 until final epilogue),
// eliminating 4x wbuf stores, 8x warp barriers, 32x wbuf loads, 28x row_a loads, and acc_hi register pressure per tile.
template <int MASK_MODE>
Q4_DEV void q4k_attnpf_sm70_fast_tile(
    const q4_item & it, const q4a_attn & a, uint32_t kt, int nc, int c0, int t0, int T_step,
    const uint16_t * Q_hi, uint16_t * KV_f16, uint16_t * P_hi, float * wbuf, float * row_m, float * row_l,
    float * row_a, const uint8_t ** kr, const uint8_t ** vr, const int32_t * cpos, const int32_t * qpos,
    const int32_t * qrank, const int32_t * q_tail0, const uint8_t * umask,
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> (&o_frag)[2][2]) {
    namespace wmma       = nvcuda::wmma;
    const int   tid      = it.tid();
    const int   warp     = tid >> 5;
    const int   lane     = tid & 31;
    const float ninf     = q4k_ninf();
    const int   qk_tile  = warp & 3;
    const int   qk_rm    = qk_tile >> 1;
    const int   qk_cn    = qk_tile & 1;
    const int   qk_d0    = (warp >> 2) * 128;

    // 1. Load K_hi[32][256] into KV_f16 with 128-bit SMEM stores
    q4k_attnpf_load_kv_row_v70(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
    q4_sync(it);

    // 2. QK^T via split-K=2 WMMA -> wbuf[warp][256]
    {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_hi;
        wmma::fill_fragment(acc_hi, 0.0f);
        const __half * qah = reinterpret_cast<const __half *>(Q_hi + (qk_rm * 16) * Q4_ATTNPF_QSTR + qk_d0);
        const __half * kb  = reinterpret_cast<const __half *>(KV_f16 + (qk_cn * 16) * Q4_ATTNPF_QSTR + qk_d0);
        Q4_UNROLL
        for (int dk = 0; dk < 128; dk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, qah + dk, Q4_ATTNPF_QSTR);
            wmma::load_matrix_sync(fb, kb + dk, Q4_ATTNPF_QSTR);
            wmma::mma_sync(acc_hi, fa, fb, acc_hi);
        }
        wmma::store_matrix_sync(wbuf + warp * 256, acc_hi, 16, wmma::mem_row_major);
    }
    q4_sync(it);

    // 3. Load V_hi[32][256] into KV_f16 + 4. Online softmax in FP32 -> P_hi (scaled by 32768)
    q4k_attnpf_load_kv_row_v70(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);

    {
        const bool all_ok = (MASK_MODE == 0 && a.kp != 0 && nc == Q4_ATTNPF_BK && (t0 + Q4_ATTNPF_BQ - 1) < T_step &&
                             (c0 + Q4_ATTNPF_BK - 1) <= qrank[0]);
        if (all_ok) {
            Q4_UNROLL
            for (int ri = 0; ri < 4; ++ri) {
                const int   r    = warp * 4 + ri;
                const int   ti   = ((r >> 4) << 1) | (lane >> 4);
                const int   lo   = (r & 15) * 16 + (lane & 15);
                const float s    = (wbuf[ti * 256 + lo] + wbuf[(ti + 4) * 256 + lo]) * a.scale;
                float       mt   = s;
                Q4_UNROLL
                for (int off = 16; off >= 1; off >>= 1) {
                    mt = fmaxf(mt, q4_shfl_xor(it, mt, off));
                }
                const float m_old = row_m[r];
                const float m_new = fmaxf(m_old, mt);
                const float alpha = (m_old > ninf) ? expf(m_old - m_new) : 0.0f;
                const float pv    = expf(s - m_new);
                float       lt    = pv;
                Q4_UNROLL
                for (int off = 16; off >= 1; off >>= 1) {
                    lt += q4_shfl_xor(it, lt, off);
                }
                reinterpret_cast<__half *>(P_hi + r * Q4_ATTNPF_PSTR)[lane] = __float2half_rn(pv * 32768.0f);
                if (lane == 0) {
                    row_m[r] = m_new;
                    row_l[r] = row_l[r] * alpha + lt;
                    row_a[r] = alpha;
                }
            }
        } else {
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
                reinterpret_cast<__half *>(P_hi + r * Q4_ATTNPF_PSTR)[lane] = __float2half_rn(pv * 32768.0f);
                if (lane == 0) {
                    row_m[r] = m_new;
                    row_l[r] = row_l[r] * alpha + l_tile;
                    row_a[r] = alpha;
                }
            }
        }
    }
    q4_sync(it);

    // 5. Register-direct PV via 8-warp WMMA directly into o_frag[2][2] (ZERO wbuf, ZERO internal syncs!)
    // Verified sm_70 WMMA 16x16 accumulator lane layout:
    //   x[0,1,4,5] -> row r0_loc = (lane&1) | ((lane&16)>>2) | ((lane&4)<<1)
    //   x[2,3,6,7] -> row r0_loc + 2
    {
        const int   r0_loc = (lane & 1) | ((lane & 16) >> 2) | ((lane & 4) << 1);
        const float a00    = row_a[r0_loc];
        const float a01    = row_a[r0_loc + 2];
        const float a10    = row_a[16 + r0_loc];
        const float a11    = row_a[16 + r0_loc + 2];

        const int      d_base  = warp * 32;
        const __half * ph_base = reinterpret_cast<const __half *>(P_hi);
        const __half * v_base  = reinterpret_cast<const __half *>(KV_f16);

        Q4_UNROLL
        for (int cn = 0; cn < 2; ++cn) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
            wmma::load_matrix_sync(fb0, v_base + 0 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);
            wmma::load_matrix_sync(fb1, v_base + 16 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);
            Q4_UNROLL
            for (int rm = 0; rm < 2; ++rm) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float>                acc_hi;
                wmma::fill_fragment(acc_hi, 0.0f);
                wmma::load_matrix_sync(fa0, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 0, Q4_ATTNPF_PSTR);
                wmma::load_matrix_sync(fa1, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 16, Q4_ATTNPF_PSTR);
                wmma::mma_sync(acc_hi, fa0, fb0, acc_hi);
                wmma::mma_sync(acc_hi, fa1, fb1, acc_hi);
                const float ar0 = (rm == 0) ? a00 : a10;
                const float ar1 = (rm == 0) ? a01 : a11;
                o_frag[rm][cn].x[0] = o_frag[rm][cn].x[0] * ar0 + acc_hi.x[0];
                o_frag[rm][cn].x[1] = o_frag[rm][cn].x[1] * ar0 + acc_hi.x[1];
                o_frag[rm][cn].x[2] = o_frag[rm][cn].x[2] * ar1 + acc_hi.x[2];
                o_frag[rm][cn].x[3] = o_frag[rm][cn].x[3] * ar1 + acc_hi.x[3];
                o_frag[rm][cn].x[4] = o_frag[rm][cn].x[4] * ar0 + acc_hi.x[4];
                o_frag[rm][cn].x[5] = o_frag[rm][cn].x[5] * ar0 + acc_hi.x[5];
                o_frag[rm][cn].x[6] = o_frag[rm][cn].x[6] * ar1 + acc_hi.x[6];
                o_frag[rm][cn].x[7] = o_frag[rm][cn].x[7] * ar1 + acc_hi.x[7];
            }
        }
    }
    q4_sync(it);
}

#endif  // __CUDA_ARCH__ == 700

template <int NT, bool Q_SPLIT, bool FAST_P = false>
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
                q4k_attnpf_sm80_tile<Q_SPLIT, 0, FAST_P>(it, a, kt, nc, c0, Q_hi, Q_lo, KV_f16, P_hi, P_lo, smS, row_m,
                                                         row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_reg);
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
                q4k_attnpf_sm80_tile<Q_SPLIT, 1, FAST_P>(it, a, kt, p_cnt * kp, 0, Q_hi, Q_lo, KV_f16, P_hi, P_lo, smS,
                                                         row_m, row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask,
                                                         o_reg);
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
                q4k_attnpf_sm80_tile<Q_SPLIT, 2, FAST_P>(it, a, kt, nc, tc0, Q_hi, Q_lo, KV_f16, P_hi, P_lo, smS, row_m,
                                                         row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_reg);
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
    constexpr bool   use_p_lo = Q_SPLIT || !FAST_P;
    unsigned char *  p        = lds;
    uint16_t *       Q_hi     = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR);
    uint16_t *       Q_lo     = Q_SPLIT ? q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR) : nullptr;
    uint16_t *       KV_f16   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR);
    uint16_t *       P_hi     = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR);
    uint16_t *       P_lo     = use_p_lo ? q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR) : nullptr;
    float *          wbuf   = q4_lds_take<float>(p, 8u * 256u);
    float *          row_m  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    float *          row_l  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    float *          row_a  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    const uint8_t ** kr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    const uint8_t ** vr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    int32_t *        cpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BK * 3);
    int32_t *        qpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ * 3);
    int32_t *        qrank  = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    int32_t *        qnsel  = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    int32_t *        qtail0 = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    const int32_t ** qpl    = q4_lds_take<const int32_t *>(p, Q4_ATTNPF_BQ);
    uint8_t *        umask  = q4_lds_take<uint8_t>(p, Q4_ATTNPF_BK);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        if constexpr (!Q_SPLIT && FAST_P) {
            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[2][2];
                Q4_UNROLL
                for (int rm = 0; rm < 2; ++rm) {
                    Q4_UNROLL
                    for (int cn = 0; cn < 2; ++cn) {
                        wmma::fill_fragment(o_frag[rm][cn], 0.0f);
                    }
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
                        q4k_attnpf_sm70_fast_tile<0>(it, a, kt, nc, c0, t0, st.T, Q_hi, KV_f16, P_hi, wbuf, row_m,
                                                     row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_frag);
                    }
                } else {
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
                        q4k_attnpf_sm70_fast_tile<1>(it, a, kt, p_cnt * kp, 0, t0, st.T, Q_hi, KV_f16, P_hi, wbuf,
                                                     row_m, row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask,
                                                     o_frag);
                    }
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
                        q4k_attnpf_sm70_fast_tile<2>(it, a, kt, nc, tc0, t0, st.T, Q_hi, KV_f16, P_hi, wbuf, row_m,
                                                     row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_frag);
                    }
                }

                // 6. Direct-register finalize using verified sm_70 WMMA accumulator lane layout
                const int d_base = warp * 32;
                const int r0_loc = (lane & 1) | ((lane & 16) >> 2) | ((lane & 4) << 1);
                const int c0_loc = (lane & 2) | (lane & 8);
                auto emit_pair   = [&](int r, int d, float v0, float v1, float il) {
                    const int t = t0 + (r >> 3);
                    if (t < st.T) {
                        const int     h    = g * Q4_ATTNPF_GRP + (r & 7);
                        const int64_t off  = ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + d;
                        const float   att0 = v0 * il;
                        const float   att1 = v1 * il;
                        if (a.pregate) {
                            *reinterpret_cast<float2 *>(a.pregate + off) = make_float2(att0, att1);
                        }
                        const float2 gv = *reinterpret_cast<const float2 *>(a.gate + off);
                        *reinterpret_cast<float2 *>(a.out + off) =
                            make_float2(att0 * q4x_sigmoid(gv.x), att1 * q4x_sigmoid(gv.y));
                    }
                };
                Q4_UNROLL
                for (int rm = 0; rm < 2; ++rm) {
                    const int   ra  = rm * 16 + r0_loc;
                    const int   rb  = ra + 2;
                    const float ila = row_l[ra] > 0.0f ? ((1.0f / 32768.0f) / row_l[ra]) : 0.0f;
                    const float ilb = row_l[rb] > 0.0f ? ((1.0f / 32768.0f) / row_l[rb]) : 0.0f;
                    Q4_UNROLL
                    for (int cn = 0; cn < 2; ++cn) {
                        const int dc = d_base + cn * 16 + c0_loc;
                        emit_pair(ra, dc, o_frag[rm][cn].x[0], o_frag[rm][cn].x[1], ila);
                        emit_pair(rb, dc, o_frag[rm][cn].x[2], o_frag[rm][cn].x[3], ilb);
                        emit_pair(ra, dc + 4, o_frag[rm][cn].x[4], o_frag[rm][cn].x[5], ila);
                        emit_pair(rb, dc + 4, o_frag[rm][cn].x[6], o_frag[rm][cn].x[7], ilb);
                    }
                }
                return;
            }
        } else {
#endif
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
                q4k_attnpf_sm70_tile<Q_SPLIT, 0, FAST_P>(it, a, kt, nc, c0, Q_hi, Q_lo, KV_f16, P_hi, P_lo, wbuf,
                                                         row_m, row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask,
                                                         o_reg);
            }
        } else {
            // Union-of-Pools Tensor-Core Sparse QSA Attention (sm_70 / sm_75)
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
                q4k_attnpf_sm70_tile<Q_SPLIT, 1, FAST_P>(it, a, kt, p_cnt * kp, 0, Q_hi, Q_lo, KV_f16, P_hi, P_lo,
                                                         wbuf, row_m, row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0,
                                                         umask, o_reg);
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
                q4k_attnpf_sm70_tile<Q_SPLIT, 2, FAST_P>(it, a, kt, nc, tc0, Q_hi, Q_lo, KV_f16, P_hi, P_lo, wbuf,
                                                         row_m, row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask,
                                                         o_reg);
            }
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
                        const float   il  = row_l[r] > 0.0f ? (1.0f / row_l[r]) : 0.0f;
                        const float   att = o_reg[rm][cn][k] * il;
                        if (a.pregate) {
                            a.pregate[off] = att;
                        }
                        a.out[off] = att * q4x_sigmoid(a.gate[off]);
                    }
                }
            }
        }
        return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
        }
#endif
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
            float * scores = wbuf + warp * Q4_ATTNPF_BK;
#else
            float scores[Q4_ATTNPF_BK];
#endif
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
    uint16_t *       P_lo   = Q_SPLIT ? q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR) : nullptr;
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
    uint8_t *        umask  = q4_lds_take<uint8_t>(p, Q4_ATTNPF_BK);
    int32_t *        qnsel  = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    int32_t *        qtail0 = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    const int32_t ** qpl    = q4_lds_take<const int32_t *>(p, Q4_ATTNPF_BQ);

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
                const _Float16 h0 = (_Float16) v0;
                const _Float16 h1 = (_Float16) v1;
                o2[j]             = q4p_pack_h2_amd((v0 - (float) h0) * 2048.0f, (v1 - (float) h1) * 2048.0f);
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

    const bool tc_sparse_ok = any_sparse && a.kp > 0 && a.kp <= Q4_ATTNPF_BK && (Q4_ATTNPF_BK % a.kp == 0);
    if (!any_sparse || tc_sparse_ok) {
        const int qk_tile = warp & 3;           // 0..3 -> (rm, cn) in 2x2
        const int qk_rm   = qk_tile >> 1;       // 0..1
        const int qk_d0   = (warp >> 2) * 128;  // split-K=2: warps 0..3 -> 0..127, warps 4..7 -> 128..255

        // Keep this warp's 16 query rows x 128 dims (Q_hi) in registers across all KV tiles!
        q4_wmma_frag qf[8];
        {
            const int r = qk_rm * 16 + row;
            const int q = r >> 3;
            const int h = g * Q4_ATTNPF_GRP + (r & 7);
            const int t = t0 + q;
            if (t < st.T) {
                const float * s = a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + qk_d0;
                Q4_UNROLL
                for (int dk = 0; dk < 8; ++dk) {
                    q4_wmma_frag v;
#    if Q4_MMA_AMD_WMMA == 12
                    Q4_UNROLL
                    for (int j = 0; j < 8; ++j) {
                        v[j] = (_Float16) s[dk * 16 + 8 * hi + j];
                    }
#    else
                    Q4_UNROLL
                    for (int j = 0; j < 16; ++j) {
                        v[j] = (_Float16) s[dk * 16 + j];
                    }
#    endif
                    qf[dk] = v;
                }
            } else {
                Q4_UNROLL
                for (int dk = 0; dk < 8; ++dk) {
                    qf[dk] = q4_wmma_frag{};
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
                q4k_attnpf_amd_tile<Q_SPLIT, 0, FAST_P>(it, a, kt, nc, c0, qf, Q_lo, KV_f16, P_hi, P_lo, wbuf, row_m,
                                                        row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_reg);
            }
        } else {
            // Union-of-Pools wave32 WMMA Sparse QSA Attention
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
                q4k_attnpf_amd_tile<Q_SPLIT, 1, FAST_P>(it, a, kt, p_cnt * kp, 0, qf, Q_lo, KV_f16, P_hi, P_lo, wbuf,
                                                        row_m, row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask,
                                                        o_reg);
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
                q4k_attnpf_amd_tile<Q_SPLIT, 2, FAST_P>(it, a, kt, nc, tc0, qf, Q_lo, KV_f16, P_hi, P_lo, wbuf, row_m,
                                                        row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_reg);
            }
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

// FlashAttention-2 register-resident P prefill kernel for CUDA sm_80+ (BQ = 16 -> BM = 128 rows/CTA, BK = 32,
// Q_SPLIT = false, FAST_P = true): 4x fewer KV loads/dequants than BQ = 4, zero smS/P_hi SMEM, zero softmax barriers.
#define Q4_ATTNPF_FA2_BQ 16
#define Q4_ATTNPF_FA2_BM 128

constexpr size_t q4k_attn_pf_fa2_lds() {
    return (size_t) ((size_t) Q4_ATTNPF_FA2_BM * Q4_ATTNPF_QSTR + (size_t) Q4_ATTNPF_BK * Q4_ATTNPF_QSTR) *
               sizeof(uint16_t) +
           (size_t) (Q4_ATTNPF_BK * 3 + Q4_ATTNPF_FA2_BQ * 4) * sizeof(int32_t) +
           (size_t) (2 * Q4_ATTNPF_BK) * sizeof(void *) + 256u;
}

// A wider union of sparse pools changes the order of the online softmax.
// Keep those groups on the four-query kernel. The last live query sees the
// most pools, and n_sel is min(visible, n_top) with a common n_top.
Q4_DEV bool q4k_attnpf_fa2_dense(const q4a_attn & a, int t) {
    const q4_step & st = *a.seq.step;
    if (t >= st.T) {
        return false;
    }
    const int end = q4_min(st.T, (t / Q4_ATTNPF_FA2_BQ + 1) * Q4_ATTNPF_FA2_BQ);
    return a.kp == 0 || a.n_sel[end - 1] == (st.n0 + end) / a.kp;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

Q4_DEV uint32_t q4k_attnpf_fa2_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

Q4_DEV void q4k_attnpf_fa2_tile(const q4_item & it, const q4a_attn & a, uint32_t kt, int nc, int c0,
                                const uint16_t * Q_hi, uint16_t * KV_f16, const uint8_t ** kr, const uint8_t ** vr,
                                const int32_t * cpos, const int32_t * qpos, const int32_t * qrank,
                                float (&o_reg)[32][4], float & m0, float & m1, float & l0, float & l1) {
    const int   tid  = it.tid();
    const int   warp = tid >> 5;
    const int   lane = tid & 31;
    const int   y0   = warp * 16;
    const int   q0   = warp * 2;
    const int   q1   = q0 + 1;
    const float ninf = q4k_ninf();

    // 1. Load K[32][256] into KV_f16 (256 threads: 1 thread per 32-elem Q8_0 block)
    q4k_attnpf_load_kv_row<true>(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
    q4_sync(it);

    // 2. QK^T: [16][256] x [32][256]^T -> d[4][4] (16 rows x 32 cols directly in warp registers)
    float d[4][4];
    Q4_UNROLL
    for (int nt = 0; nt < 4; ++nt) {
        d[nt][0] = 0.0f;
        d[nt][1] = 0.0f;
        d[nt][2] = 0.0f;
        d[nt][3] = 0.0f;
    }
    {
        const int row_a  = y0 + (lane & 15);
        const int col_a  = (lane >> 4) * 8;
        const int row_b0 = (lane & 15);
        const int row_b1 = 16 + (lane & 15);
        const int col_b  = (lane >> 4) * 8;
        uint32_t  a_p[2][4], k0_p[2][4], k1_p[2][4];
        q4k_attnpf_ldmatrix_x4(a_p[0][0], a_p[0][1], a_p[0][2], a_p[0][3], Q_hi + row_a * Q4_ATTNPF_QSTR + col_a);
        q4k_attnpf_ldmatrix_x4(k0_p[0][0], k0_p[0][1], k0_p[0][2], k0_p[0][3], KV_f16 + row_b0 * Q4_ATTNPF_QSTR + col_b);
        q4k_attnpf_ldmatrix_x4(k1_p[0][0], k1_p[0][1], k1_p[0][2], k1_p[0][3], KV_f16 + row_b1 * Q4_ATTNPF_QSTR + col_b);
        Q4_UNROLL
        for (int dk = 0; dk < Q4_ATTNPF_HD; dk += 16) {
            const int cur = (dk >> 4) & 1;
            const int nxt = cur ^ 1;
            if (dk + 16 < Q4_ATTNPF_HD) {
                q4k_attnpf_ldmatrix_x4(a_p[nxt][0], a_p[nxt][1], a_p[nxt][2], a_p[nxt][3],
                                       Q_hi + row_a * Q4_ATTNPF_QSTR + dk + 16 + col_a);
                q4k_attnpf_ldmatrix_x4(k0_p[nxt][0], k0_p[nxt][1], k0_p[nxt][2], k0_p[nxt][3],
                                       KV_f16 + row_b0 * Q4_ATTNPF_QSTR + dk + 16 + col_b);
                q4k_attnpf_ldmatrix_x4(k1_p[nxt][0], k1_p[nxt][1], k1_p[nxt][2], k1_p[nxt][3],
                                       KV_f16 + row_b1 * Q4_ATTNPF_QSTR + dk + 16 + col_b);
            }
            q4k_attnpf_mma_f32(d[0][0], d[0][1], d[0][2], d[0][3], a_p[cur][0], a_p[cur][1], a_p[cur][2], a_p[cur][3],
                               k0_p[cur][0], k0_p[cur][2], d[0][0], d[0][1], d[0][2], d[0][3]);
            q4k_attnpf_mma_f32(d[1][0], d[1][1], d[1][2], d[1][3], a_p[cur][0], a_p[cur][1], a_p[cur][2], a_p[cur][3],
                               k0_p[cur][1], k0_p[cur][3], d[1][0], d[1][1], d[1][2], d[1][3]);
            q4k_attnpf_mma_f32(d[2][0], d[2][1], d[2][2], d[2][3], a_p[cur][0], a_p[cur][1], a_p[cur][2], a_p[cur][3],
                               k1_p[cur][0], k1_p[cur][2], d[2][0], d[2][1], d[2][2], d[2][3]);
            q4k_attnpf_mma_f32(d[3][0], d[3][1], d[3][2], d[3][3], a_p[cur][0], a_p[cur][1], a_p[cur][2], a_p[cur][3],
                               k1_p[cur][1], k1_p[cur][3], d[3][0], d[3][1], d[3][2], d[3][3]);
        }
    }
    q4_sync(it);

    // 3. Load V[32][256] into KV_f16 + 4. Register-resident Online Softmax (overlapped with V load)
    q4k_attnpf_load_kv_row<true>(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);

    float s0[8], s1[8];
    {
        const int   c_base = (lane & 3) * 2;
        const float sc     = a.scale;
        const bool full = a.kp != 0 && nc == Q4_ATTNPF_BK && c0 + nc - 1 <= qrank[q0] && c0 + nc - 1 <= qrank[q1];
        auto visible = [&](int cl, int q) {
            if (cl >= nc || c0 + cl > qrank[q]) {
                return false;
            }
            if (a.kp != 0) {
                return true;
            }
            const int32_t * cp = cpos + cl * 3;
            const int32_t * qp = qpos + q * 3;
            return cp[0] < qp[0] || (cp[0] == qp[0] && (cp[1] < qp[1] || (cp[1] == qp[1] && cp[2] <= qp[2])));
        };
        Q4_UNROLL
        for (int nt = 0; nt < 4; ++nt) {
            Q4_UNROLL
            for (int sub = 0; sub < 2; ++sub) {
                const int cl     = nt * 8 + c_base + sub;
                s0[2 * nt + sub] = (full || visible(cl, q0)) ? d[nt][sub] * sc : ninf;
                s1[2 * nt + sub] = (full || visible(cl, q1)) ? d[nt][2 + sub] * sc : ninf;
            }
        }
    }

    float mt0 = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3])), fmaxf(fmaxf(s0[4], s0[5]), fmaxf(s0[6], s0[7])));
    float mt1 = fmaxf(fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[2], s1[3])), fmaxf(fmaxf(s1[4], s1[5]), fmaxf(s1[6], s1[7])));
    mt0       = fmaxf(mt0, q4_shfl_xor(it, mt0, 1));
    mt0       = fmaxf(mt0, q4_shfl_xor(it, mt0, 2));
    mt1       = fmaxf(mt1, q4_shfl_xor(it, mt1, 1));
    mt1       = fmaxf(mt1, q4_shfl_xor(it, mt1, 2));

    const float m0_new = fmaxf(m0, mt0);
    const float m1_new = fmaxf(m1, mt1);
    const float alpha0 = (m0_new > ninf && m0 > ninf) ? ((m0_new == m0) ? 1.0f : expf(m0 - m0_new)) : 0.0f;
    const float alpha1 = (m1_new > ninf && m1 > ninf) ? ((m1_new == m1) ? 1.0f : expf(m1 - m1_new)) : 0.0f;

    float p0[8], p1[8];
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        p0[k] = (m0_new > ninf && s0[k] > ninf) ? expf(s0[k] - m0_new) : 0.0f;
        p1[k] = (m1_new > ninf && s1[k] > ninf) ? expf(s1[k] - m1_new) : 0.0f;
    }
    // Preserve the 32-column reduction order (16, 8, 4, 2, 1) of q4k_attnpf_sm80_tile.
    // Each lane owns pairs of adjacent columns spaced eight columns apart.
    auto tile_sum = [&](const float * p) {
        float even = (p[0] + p[4]) + (p[2] + p[6]);
        float odd  = (p[1] + p[5]) + (p[3] + p[7]);
        even += q4_shfl_xor(it, even, 2);
        odd  += q4_shfl_xor(it, odd, 2);
        even += q4_shfl_xor(it, even, 1);
        odd  += q4_shfl_xor(it, odd, 1);
        return even + odd;
    };
    l0        = l0 * alpha0 + tile_sum(p0);
    l1        = l1 * alpha1 + tile_sum(p1);
    m0        = m0_new;
    m1        = m1_new;

    const uint32_t pa0 = q4k_attnpf_fa2_pack_h2(p0[0] * 32768.0f, p0[1] * 32768.0f);
    const uint32_t pa1 = q4k_attnpf_fa2_pack_h2(p1[0] * 32768.0f, p1[1] * 32768.0f);
    const uint32_t pa2 = q4k_attnpf_fa2_pack_h2(p0[2] * 32768.0f, p0[3] * 32768.0f);
    const uint32_t pa3 = q4k_attnpf_fa2_pack_h2(p1[2] * 32768.0f, p1[3] * 32768.0f);
    const uint32_t pb0 = q4k_attnpf_fa2_pack_h2(p0[4] * 32768.0f, p0[5] * 32768.0f);
    const uint32_t pb1 = q4k_attnpf_fa2_pack_h2(p1[4] * 32768.0f, p1[5] * 32768.0f);
    const uint32_t pb2 = q4k_attnpf_fa2_pack_h2(p0[6] * 32768.0f, p0[7] * 32768.0f);
    const uint32_t pb3 = q4k_attnpf_fa2_pack_h2(p1[6] * 32768.0f, p1[7] * 32768.0f);

    if (alpha0 != 1.0f || alpha1 != 1.0f) {
        Q4_UNROLL
        for (int nt = 0; nt < 32; ++nt) {
            o_reg[nt][0] = o_reg[nt][0] * alpha0;
            o_reg[nt][1] = o_reg[nt][1] * alpha0;
            o_reg[nt][2] = o_reg[nt][2] * alpha1;
            o_reg[nt][3] = o_reg[nt][3] * alpha1;
        }
    }
    q4_sync(it);

    // 5. PV: [16][32] x [32][256]. Finish each 32-cell product before adding
    // it to the FP32 running sum; carrying the sum through MMA loses low bits.
    {
        const int row_b = lane & 15;
        const int col_b = (lane >> 4) * 8;
        uint32_t  b0_p[2][4], b1_p[2][4];
        q4k_attnpf_ldmatrix_x4_trans(b0_p[0][0], b0_p[0][1], b0_p[0][2], b0_p[0][3],
                                     KV_f16 + row_b * Q4_ATTNPF_QSTR + col_b);
        q4k_attnpf_ldmatrix_x4_trans(b1_p[0][0], b1_p[0][1], b1_p[0][2], b1_p[0][3],
                                     KV_f16 + (16 + row_b) * Q4_ATTNPF_QSTR + col_b);
        Q4_UNROLL
        for (int nt2 = 0; nt2 < 16; ++nt2) {
            const int cur = nt2 & 1;
            const int nxt = cur ^ 1;
            if (nt2 + 1 < 16) {
                const int d_nxt = (nt2 + 1) * 16;
                q4k_attnpf_ldmatrix_x4_trans(b0_p[nxt][0], b0_p[nxt][1], b0_p[nxt][2], b0_p[nxt][3],
                                             KV_f16 + row_b * Q4_ATTNPF_QSTR + d_nxt + col_b);
                q4k_attnpf_ldmatrix_x4_trans(b1_p[nxt][0], b1_p[nxt][1], b1_p[nxt][2], b1_p[nxt][3],
                                             KV_f16 + (16 + row_b) * Q4_ATTNPF_QSTR + d_nxt + col_b);
            }
            Q4_UNROLL
            for (int j = 0; j < 2; ++j) {
                float v[4];
                q4k_attnpf_mma_f32(v[0], v[1], v[2], v[3], pa0, pa1, pa2, pa3,
                                   b0_p[cur][2 * j], b0_p[cur][2 * j + 1], 0.0f, 0.0f, 0.0f, 0.0f);
                q4k_attnpf_mma_f32(v[0], v[1], v[2], v[3], pb0, pb1, pb2, pb3,
                                   b1_p[cur][2 * j], b1_p[cur][2 * j + 1], v[0], v[1], v[2], v[3]);
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    o_reg[2 * nt2 + j][k] += v[k] * (1.0f / 32768.0f);
                }
            }
        }
    }
    q4_sync(it);
}

#endif  // __CUDA_ARCH__ >= 800

Q4_DEV void q4k_attn_pf_fa2(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const q4_step & st     = *a.seq.step;
    const int       n_qblk = (a.seq.T_cap + Q4_ATTNPF_FA2_BQ - 1) / Q4_ATTNPF_FA2_BQ;
    const int       qblk   = n_qblk - 1 - it.bx();
    const int       t0     = qblk * Q4_ATTNPF_FA2_BQ;
    if (!q4k_attnpf_fa2_dense(a, t0)) {
        return;
    }
    const int      g    = it.by();
    const int      tid  = it.tid();
    const int      warp = tid >> 5;
    const int      lane = tid & 31;
    const uint32_t kt   = a.kv.kv_type;
    const float    ninf = q4k_ninf();

    unsigned char *  p      = lds;
    uint16_t *       Q_hi   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_FA2_BM * Q4_ATTNPF_QSTR);
    uint16_t *       KV_f16 = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BK * Q4_ATTNPF_QSTR);
    const uint8_t ** kr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    const uint8_t ** vr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    int32_t *        cpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BK * 3);
    int32_t *        qpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_FA2_BQ * 3);
    int32_t *        qrank  = q4_lds_take<int32_t>(p, Q4_ATTNPF_FA2_BQ);

    // Load Q[128][256] into Q_hi (4 rows of 32 elements per thread)
    {
        const int b = tid & 7;
        Q4_UNROLL
        for (int ri = 0; ri < 4; ++ri) {
            const int r   = ri * 32 + (tid >> 3);
            const int q   = r >> 3;
            const int h   = g * Q4_ATTNPF_GRP + (r & 7);
            const int t   = t0 + q;
            __half2 * oh2 = reinterpret_cast<__half2 *>(Q_hi + r * Q4_ATTNPF_QSTR + b * 32);
            if (t < st.T) {
                const float4 * s4 = reinterpret_cast<const float4 *>(
                    a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + b * 32);
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    const float4 v  = s4[j];
                    oh2[2 * j]      = __floats2half2_rn(v.x, v.y);
                    oh2[2 * j + 1]  = __floats2half2_rn(v.z, v.w);
                }
            } else {
                const uint4 z   = make_uint4(0u, 0u, 0u, 0u);
                uint4 *     dh4 = reinterpret_cast<uint4 *>(oh2);
                dh4[0] = z; dh4[1] = z; dh4[2] = z; dh4[3] = z;
            }
        }
    }

    if (tid < Q4_ATTNPF_FA2_BQ) {
        const int t = t0 + tid;
        qrank[tid]  = t < st.T ? st.n0 + t : -1;
        if (a.kp == 0) {
            const int32_t * pin = t < st.T ? q4a_pin(a.seq) + (int64_t) t * 4 : nullptr;
            qpos[tid * 3 + 0]   = pin ? pin[0] : 0;
            qpos[tid * 3 + 1]   = pin ? pin[1] : 0;
            qpos[tid * 3 + 2]   = pin ? pin[2] : 0;
        }
    }
    q4_sync(it);

    const int rank_max = st.n0 + q4_min(t0 + Q4_ATTNPF_FA2_BQ, st.T) - 1;

    float o_reg[32][4];
    Q4_UNROLL
    for (int nt = 0; nt < 32; ++nt) {
        o_reg[nt][0] = 0.0f;
        o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f;
        o_reg[nt][3] = 0.0f;
    }
    float m0 = ninf;
    float m1 = ninf;
    float l0 = 0.0f;
    float l1 = 0.0f;

    for (int c0 = 0; c0 <= rank_max; c0 += Q4_ATTNPF_BK) {
        const int nc = q4_min(rank_max + 1 - c0, Q4_ATTNPF_BK);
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
        q4k_attnpf_fa2_tile(it, a, kt, nc, c0, Q_hi, KV_f16, kr, vr, cpos, qpos, qrank, o_reg, m0, m1, l0, l1);
    }

    // 6. Finalize directly from registers via coalesced float2 writes
    const int   r0   = warp * 16 + (lane >> 2);
    const int   r1   = r0 + 8;
    const int   t_r0 = t0 + (r0 >> 3);
    const int   t_r1 = t0 + (r1 >> 3);
    const int   h0   = g * Q4_ATTNPF_GRP + (r0 & 7);
    const int   h1   = g * Q4_ATTNPF_GRP + (r1 & 7);
    const float il0  = l0 > 0.0f ? (1.0f / l0) : 0.0f;
    const float il1  = l1 > 0.0f ? (1.0f / l1) : 0.0f;
    Q4_UNROLL
    for (int nt = 0; nt < 32; ++nt) {
        const int d = nt * 8 + (lane & 3) * 2;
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
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

bool q4g_attn_pf_supported(const q4a_attn & a, bool kernels2 = false);
void q4g_attn_pf(q4g_stream_t s, const q4a_attn & a, bool kernels2 = false);
void q4g_attn_pf_check();
