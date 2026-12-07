// Project Maya - qwen4moe
//
// q4s_xmx.h - Intel Xe2 matrix-unit (XMX) prompt GEMMs (docs/qwen4moe/GPU_DESIGN.md 4.3, 4.7, 5.6):
//   1. Two-stage pre-decoded F16/FP22 dense GEMM (q4s_xmx_gemm_tc): decodes X and W slabs once via q4k_tc_x_to_f16 /
//      q4k_tc_w_to_f16, then runs 128 x 64 XMX joint_matrix<8, 16, 16> with coalesced col-major epilogue stores.
//   2. Two-stage grouped MoE prefill GEMM (q4s_xmx_pf_tc): converts X once via q4k_tc_x_to_f16, then runs 128 x 64
//      BK=64 XMX with single-pass superblock scale bounds (q4k_pftc_fast_bound), 3-entry F16 LUT decode
//      (q4k_pftc_decode32), and coalesced col-major epilogue stores.
//   3. The hyper-connection stream mixer's gate GEMM (q4s_xmx_hc_mix_tc): the F16 128 x 64 hgemm of w_up against
//      the low-rank projection into a gate buffer, then the sigmoid-gated stream mean (q4k_tc_hc_mix_gate<256>).
//   4. Legacy single-launch wrappers (q4s_xmx_gemm / q4s_xmx_pf_gemm) preserved for standalone unit tests.

#pragma once

#include "../gpu/q4a_attn.h"
#include "../gpu/q4a_hc.h"
#include "../gpu/q4k_attn.h"
#include "../gpu/q4k_gemm.h"
#include "../gpu/q4k_gemm_tc.h"
#include "../gpu/q4k_pf_tc.h"
#include "../gpu/q4k_pfil.h"

#define Q4_SYCL_XMX_RK 64
#define Q4_SYCL_XMX_WS (Q4_SYCL_XMX_RK + 8)
#define Q4_SYCL_XMX_XS (64 + 8)
#define Q4_SYCL_XMX_TILES 2

#define Q4_SYCL_TC_BM 128
#define Q4_SYCL_TC_BN 128
#define Q4_SYCL_TC_FP22_BN 64
#define Q4_SYCL_TC_BK 64
#define Q4_SYCL_TC_STRA 72  // 64 + 8 halfs (144 B, 16-byte aligned, bank-conflict-free)
#define Q4_SYCL_TC_STRB 72  // 64 + 8 halfs (144 B, 16-byte aligned, bank-conflict-free)

#define Q4_SYCL_PF_BM 128
#define Q4_SYCL_PF_BN 64
#define Q4_SYCL_PF_BK 64
#define Q4_SYCL_PF_STR 72   // 64 + 8 halfs (144 B, bank-conflict-free)

#define Q4_SYCL_APF_NT 256
#define Q4_SYCL_APF_BQ 4
#define Q4_SYCL_APF_GRP 8
#define Q4_SYCL_APF_BM 32
#define Q4_SYCL_APF_BK 32
#define Q4_SYCL_APF_HD 256
#define Q4_SYCL_APF_QSTR 264  // 256 + 8 halfs (16-byte aligned, bank-conflict-free)
#define Q4_SYCL_APF_KSTR 40   // 32 + 8 halfs (16-byte aligned, bank-conflict-free)
#define Q4_SYCL_APF_PSTR 40   // 32 + 8 halfs (16-byte aligned, bank-conflict-free)

#if defined(Q4_SYCL_HAS_XMX) || defined(Q4_SYCL_XMX)
bool   q4s_xmx_ready(sycl::queue & q);
void   q4s_xmx_gemm(sycl::queue & q, const q4a_mm & a);
void   q4s_xmx_pf_gemm(sycl::queue & q, const q4a_mm & a);
size_t q4s_xmx_gemm_tc_bytes(const q4a_mm & a, bool fp22);
void   q4s_xmx_gemm_tc(sycl::queue & q, const q4a_mm & a, void * scratch, size_t scratch_bytes, bool fp22, bool reuse_x = false);
size_t q4s_xmx_pf_tc_bytes(const q4a_mm & a, int32_t n_exp_hint = 0);
size_t q4s_xmx_pf_tc_min_bytes(const q4a_mm & a, int32_t n_exp_hint = 0);
void   q4s_xmx_pf_tc(sycl::queue & q, const q4a_mm & a, void * scratch, size_t scratch_bytes, bool reuse_x = false,
                     int32_t n_exp_hint = 0);
size_t q4s_xmx_hc_mix_tc_bytes(const q4a_hc_mix & a);
void   q4s_xmx_hc_mix_tc(sycl::queue & q, const q4a_hc_mix & a, void * scratch, size_t scratch_bytes);
bool   q4s_xmx_attn_pf_supported(sycl::queue & q, const q4a_attn & a);
void   q4s_xmx_attn_pf(sycl::queue & q, const q4a_attn & a);
void   q4s_xmx_check(sycl::queue & q);
#else
inline bool   q4s_xmx_ready(sycl::queue &) { return false; }
inline void   q4s_xmx_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_gemm: not built"); }
inline void   q4s_xmx_pf_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_pf_gemm: not built"); }
inline size_t q4s_xmx_gemm_tc_bytes(const q4a_mm &, bool) { return 0; }
inline void   q4s_xmx_gemm_tc(sycl::queue &, const q4a_mm &, void *, size_t, bool, bool = false) {
    throw q4::error("q4s_xmx_gemm_tc: not built");
}
inline size_t q4s_xmx_pf_tc_bytes(const q4a_mm &, int32_t = 0) { return 0; }
inline size_t q4s_xmx_pf_tc_min_bytes(const q4a_mm &, int32_t = 0) { return 0; }
inline void   q4s_xmx_pf_tc(sycl::queue &, const q4a_mm &, void *, size_t, bool = false, int32_t = 0) {
    throw q4::error("q4s_xmx_pf_tc: not built");
}
inline size_t q4s_xmx_hc_mix_tc_bytes(const q4a_hc_mix &) { return 0; }
inline void   q4s_xmx_hc_mix_tc(sycl::queue &, const q4a_hc_mix &, void *, size_t) {
    throw q4::error("q4s_xmx_hc_mix_tc: not built");
}
inline bool   q4s_xmx_attn_pf_supported(sycl::queue &, const q4a_attn &) { return false; }
inline void   q4s_xmx_attn_pf(sycl::queue &, const q4a_attn &) {
    throw q4::error("q4s_xmx_attn_pf: not built");
}
inline void q4s_xmx_check(sycl::queue &) {}
#endif

#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16

#    include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace q4s_xmx {

template <class T> inline T * take32(unsigned char *& p, size_t n) {
    uintptr_t a = (uintptr_t) p;
    a           = (a + 31u) & ~(uintptr_t) 31u;
    T * r       = reinterpret_cast<T *>(a);
    p           = reinterpret_cast<unsigned char *>(a) + ((n * sizeof(T) + 31u) & ~(size_t) 31u);
    return r;
}

struct tc_gemm_args {
    q4a_mm           mm;
    const uint16_t * w16;
    const uint16_t * w16_lo;
    const float *    inv_wr;
    const uint16_t * x16;
    const uint16_t * x16_lo;
    const float *    inv_cs;
    int32_t          row_off;
    int32_t          n_rows;
    int32_t          nr_pad;
    int32_t          t_pad;
    int32_t          ldk;
    int32_t          is_f8;
};

struct tc_hcmix_args {
    const uint16_t * w16;
    const float *    inv_wr;
    const uint16_t * x16;
    const float *    inv_cs;
    const float *    xn;
    float *          mixed;
    int32_t          ldx;
    int32_t          ldm;
    int32_t          n_embd;
    int32_t          T;
    int32_t          t_pad;
    int32_t          ldk;
    float            alpha;
};

inline uint16_t xmx_f32_to_f16(float f) {
    return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f));
}

inline void xmx_split_f16(float vs, uint16_t & hi, uint16_t & lo) {
    const sycl::half h = static_cast<sycl::half>(vs);
    hi                 = sycl::bit_cast<uint16_t>(h);
    lo                 = sycl::bit_cast<uint16_t>(static_cast<sycl::half>((vs - static_cast<float>(h)) * 2048.0f));
}

// Fast vectorized SYCL Stage 1: X[T, n_in] -> X_hi[t_pad, ldk] (+ X_lo when SPLIT) + inv_cs[T], zero-padding rows
// [T .. t_pad - 1] and cols [n_in .. ldk - 1] so direct-global 2D block loads never read out of bounds.
template <bool SPLIT>
inline void xmx_x_to_f16_body(const q4_item & it, unsigned char * lds, const q4a_tc_x & a) {
    const int  t      = it.bx();
    const int  tid    = it.tid();
    const int  n      = a.n_in;
    const int  ldk    = a.ldk;
    uint16_t * dst    = a.x16 + (int64_t) t * ldk;
    uint16_t * dst_lo = SPLIT ? (a.x16_lo + (int64_t) t * ldk) : nullptr;
    if (t >= a.T) {
        uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
        uint32_t * dl32 = SPLIT ? reinterpret_cast<uint32_t *>(dst_lo) : nullptr;
        const int  ldk2 = ldk >> 1;
        for (int k = tid; k < ldk2; k += Q4_TC_NT) {
            d32[k] = 0u;
            if constexpr (SPLIT) {
                dl32[k] = 0u;
            }
        }
        return;
    }
    const float * src = a.x + (int64_t) t * a.ldx;
    float *       sm  = q4_lds_take<float>(lds, 16);

    if (n <= 8192 && (n & 3) == 0) {
        const bool a16 = (((uintptr_t) src & 15u) == 0u);
        float      rv[32];
        float      m  = 0.0f;
        int        ni = 0;
        for (int k = tid * 4; k < n; k += Q4_TC_NT * 4) {
            float v0, v1, v2, v3;
            if (a16) {
                const q4f_w4 u = q4f_ld16(src + k);
                v0             = q4_as_f32(u.v[0]);
                v1             = q4_as_f32(u.v[1]);
                v2             = q4_as_f32(u.v[2]);
                v3             = q4_as_f32(u.v[3]);
            } else {
                v0 = src[k + 0];
                v1 = src[k + 1];
                v2 = src[k + 2];
                v3 = src[k + 3];
            }
            rv[ni + 0] = v0;
            rv[ni + 1] = v1;
            rv[ni + 2] = v2;
            rv[ni + 3] = v3;
            m          = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            ni += 4;
        }
        const float amax = q4k_tc_block_max(it, sm, m);
        const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (tid == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
        uint32_t * dl32 = SPLIT ? reinterpret_cast<uint32_t *>(dst_lo) : nullptr;
        int        idx  = 0;
        for (int k = tid * 4; k < n; k += Q4_TC_NT * 4) {
            const float v0 = expo != 0 ? rv[idx + 0] * sc : rv[idx + 0];
            const float v1 = expo != 0 ? rv[idx + 1] * sc : rv[idx + 1];
            const float v2 = expo != 0 ? rv[idx + 2] * sc : rv[idx + 2];
            const float v3 = expo != 0 ? rv[idx + 3] * sc : rv[idx + 3];
            if constexpr (SPLIT) {
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
                xmx_split_f16(v0, h0, l0);
                xmx_split_f16(v1, h1, l1);
                xmx_split_f16(v2, h2, l2);
                xmx_split_f16(v3, h3, l3);
                d32[(k >> 1) + 0]  = (uint32_t) h0 | ((uint32_t) h1 << 16);
                d32[(k >> 1) + 1]  = (uint32_t) h2 | ((uint32_t) h3 << 16);
                dl32[(k >> 1) + 0] = (uint32_t) l0 | ((uint32_t) l1 << 16);
                dl32[(k >> 1) + 1] = (uint32_t) l2 | ((uint32_t) l3 << 16);
            } else {
                const uint32_t h0  = xmx_f32_to_f16(v0);
                const uint32_t h1  = xmx_f32_to_f16(v1);
                const uint32_t h2  = xmx_f32_to_f16(v2);
                const uint32_t h3  = xmx_f32_to_f16(v3);
                d32[(k >> 1) + 0]  = h0 | (h1 << 16);
                d32[(k >> 1) + 1]  = h2 | (h3 << 16);
            }
            idx += 4;
        }
        for (int k = n + tid; k < ldk; k += Q4_TC_NT) {
            dst[k] = 0;
            if constexpr (SPLIT) {
                dst_lo[k] = 0;
            }
        }
        return;
    }
    q4k_tc_x_to_f16<Q4_TC_NT, SPLIT>(it, lds, a);
}

// Fast SYCL Stage 2 wrapper: handles padding rows [n_rows .. nr_pad - 1] cleanly in the same launch.
template <uint32_t TYPE, bool SPLIT>
inline void xmx_w_to_f16_body(const q4_item & it, unsigned char * lds, const q4a_tc_w & a) {
    const int rl = it.bx();
    if (rl >= a.n_rows) {
        const int  tid  = it.tid();
        const int  ldk2 = a.ldk >> 1;
        uint32_t * d32  = reinterpret_cast<uint32_t *>(a.w16 + (int64_t) rl * a.ldk);
        uint32_t * dl32 = SPLIT ? reinterpret_cast<uint32_t *>(a.w16_lo + (int64_t) rl * a.ldk) : nullptr;
        for (int k = tid; k < ldk2; k += Q4_TC_NT) {
            d32[k] = 0u;
            if constexpr (SPLIT) {
                dl32[k] = 0u;
            }
        }
        return;
    }
    q4k_tc_w_to_f16<Q4_TC_NT, TYPE, SPLIT>(it, lds, a);
}

// Direct-global 2D-block-load XMX HGEMM (ZERO SLM in K-loop, ZERO work-group barriers):
//   - F16 (!FP22): 128 x 128 tile, 16 sub-groups (4 x 4 grid, 32 x 32 per SG = 4 x 2 tiles of 8x16), KSTEP=32.
//   - FP22 (FP22): 128 x 64  tile, 16 sub-groups (4 x 4 grid, 32 x 16 per SG = 4 acc_hi + 4 acc_lo), KSTEP=32.
// A = w16[nr_pad, ldk] (row_major), B = x16[t_pad, ldk] (col_major -> zero transpose!).
template <bool FP22>
inline void xmx_hgemm_body(const q4_item & it, unsigned char * lds, const tc_gemm_args & a) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    constexpr int BM = Q4_SYCL_TC_BM;
    constexpr int BN = FP22 ? Q4_SYCL_TC_FP22_BN : Q4_SYCL_TC_BN;
    constexpr int RN = FP22 ? 1 : 2;

    const int row0 = it.bx() * BM;
    const int col0 = it.by() * BN;
    if (row0 >= a.n_rows || col0 >= a.mm.T) {
        return;
    }
    const int             tid  = it.tid();
    const int             sgi  = tid >> 4;
    const int             ln   = tid & 15;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int             sg_m = sgi & 3;
    const int             sg_n = sgi >> 2;
    const int             rt   = sg_m * 32;
    const int             ct   = sg_n * (RN * 16);
    if (row0 + rt >= a.nr_pad || col0 + ct >= a.t_pad) {
        return;
    }
    const int      ldk = a.ldk;
    const half_t * A   = reinterpret_cast<const half_t *>(a.w16);
    const half_t * B   = reinterpret_cast<const half_t *>(a.x16);

    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa[4];
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb[RN];
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc_hi[4][RN];
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc_lo[FP22 ? 4 : 1];

    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        Q4_UNROLL
        for (int n = 0; n < RN; ++n) {
            mx::joint_matrix_fill(sg, acc_hi[m][n], 0.0f);
        }
        if constexpr (FP22) {
            mx::joint_matrix_fill(sg, acc_lo[m], 0.0f);
        }
    }

    if constexpr (!FP22) {
        for (int k0 = 0; k0 < ldk; k0 += 32) {
            Q4_UNROLL
            for (int kk = 0; kk < 32; kk += 16) {
                const int k = k0 + kk;
                Q4_UNROLL
                for (int n = 0; n < RN; ++n) {
                    const half_t * pb = B + (int64_t) (col0 + ct + 16 * n) * ldk + k;
                    mx::joint_matrix_load(
                        sg, fb[n],
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(pb),
                        ldk);
                }
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    const half_t * pa = A + (int64_t) (row0 + rt + 8 * m) * ldk + k;
                    mx::joint_matrix_load(
                        sg, fa[m],
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(pa),
                        ldk);
                }
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    Q4_UNROLL
                    for (int n = 0; n < RN; ++n) {
                        mx::joint_matrix_mad(sg, acc_hi[m][n], fa[m], fb[n], acc_hi[m][n]);
                    }
                }
            }
        }
    } else {
        const half_t * Al = reinterpret_cast<const half_t *>(a.w16_lo);
        const half_t * Bl = reinterpret_cast<const half_t *>(a.x16_lo);
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>  fal;
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major> fbl;
        for (int k = 0; k < ldk; k += 16) {
            const half_t * pb = B + (int64_t) (col0 + ct) * ldk + k;
            mx::joint_matrix_load(
                sg, fb[0],
                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(pb),
                ldk);
            const half_t * pbl = Bl + (int64_t) (col0 + ct) * ldk + k;
            mx::joint_matrix_load(
                sg, fbl,
                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(pbl),
                ldk);
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const half_t * pa = A + (int64_t) (row0 + rt + 8 * m) * ldk + k;
                mx::joint_matrix_load(
                    sg, fa[m],
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        pa),
                    ldk);
                mx::joint_matrix_mad(sg, acc_hi[m][0], fa[m], fb[0], acc_hi[m][0]);
                mx::joint_matrix_mad(sg, acc_lo[m], fa[m], fbl, acc_lo[m]);
                const half_t * pal = Al + (int64_t) (row0 + rt + 8 * m) * ldk + k;
                mx::joint_matrix_load(
                    sg, fal,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        pal),
                    ldk);
                mx::joint_matrix_mad(sg, acc_lo[m], fal, fb[0], acc_lo[m]);
            }
        }
    }

    // Coalesced epilogue: 8 KiB SLM scratch (16 SGs * 128 floats; + 8 KiB for FP22)
    float *    buf    = reinterpret_cast<float *>(lds) + (size_t) sgi * 128;
    float *    buf_lo = FP22 ? (reinterpret_cast<float *>(lds) + (size_t) (16 * 128 + sgi * 128)) : nullptr;
    const bool is_f8  = a.is_f8 != 0;
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        const int   r_l = ln & 7;
        const int   gr  = row0 + rt + 8 * m + r_l;
        const float iwr = gr < a.n_rows ? a.inv_wr[gr] : 0.0f;
        Q4_UNROLL
        for (int n = 0; n < RN; ++n) {
            mx::joint_matrix_store(
                sg, acc_hi[m][n],
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(buf), 8,
                mx::layout::col_major);
            if constexpr (FP22) {
                mx::joint_matrix_store(
                    sg, acc_lo[m],
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        buf_lo),
                    8, mx::layout::col_major);
            }
            sycl::group_barrier(sg);
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int c_l = 2 * k + (ln >> 3);
                const int t   = col0 + ct + 16 * n + c_l;
                if (gr < a.n_rows && t < a.mm.T) {
                    float v = buf[c_l * 8 + r_l];
                    if constexpr (FP22) {
                        v += buf_lo[c_l * 8 + r_l] * (1.0f / 2048.0f);
                    }
                    q4k_tc_store(a.mm, a.row_off + gr, t, v * iwr * a.inv_cs[t], is_f8);
                }
            }
            sycl::group_barrier(sg);
        }
    }
}

// Fused 4-stream HC up-mix on direct-global XMX (ZERO intermediate gate buffer!):
// Each of the 16 sub-groups computes the 4 streams (m = 0..3) of the same 8 embedding channels across 32 tokens
// (tile: 32 embd channels x 128 tokens per work-group), then fuses sigmoid(gate) * xn stream mean directly in SLM.
inline void xmx_hcmix4_body(const q4_item & it, unsigned char * lds, const tc_hcmix_args & a) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    const int e0   = it.bx() * 32;
    const int col0 = it.by() * 128;
    if (e0 >= a.n_embd || col0 >= a.T) {
        return;
    }
    const int             tid  = it.tid();
    const int             sgi  = tid >> 4;
    const int             ln   = tid & 15;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int             sg_e = sgi & 3;
    const int             sg_n = sgi >> 2;
    const int             re   = e0 + sg_e * 8;
    const int             ct   = sg_n * 32;
    if (re >= a.n_embd || col0 + ct >= a.t_pad) {
        return;
    }
    const int      ldk = a.ldk;
    const int      E   = a.n_embd;
    const half_t * A   = reinterpret_cast<const half_t *>(a.w16);
    const half_t * B   = reinterpret_cast<const half_t *>(a.x16);

    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa[4];
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb[2];
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc[4][2];
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        mx::joint_matrix_fill(sg, acc[s][0], 0.0f);
        mx::joint_matrix_fill(sg, acc[s][1], 0.0f);
    }

    for (int k0 = 0; k0 < ldk; k0 += 32) {
        Q4_UNROLL
        for (int kk = 0; kk < 32; kk += 16) {
            const int k = k0 + kk;
            Q4_UNROLL
            for (int n = 0; n < 2; ++n) {
                const half_t * pb = B + (int64_t) (col0 + ct + 16 * n) * ldk + k;
                mx::joint_matrix_load(
                    sg, fb[n],
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        pb),
                    ldk);
            }
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                const half_t * pa = A + (int64_t) (s * E + re) * ldk + k;
                mx::joint_matrix_load(
                    sg, fa[s],
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        pa),
                    ldk);
            }
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                mx::joint_matrix_mad(sg, acc[s][0], fa[s], fb[0], acc[s][0]);
                mx::joint_matrix_mad(sg, acc[s][1], fa[s], fb[1], acc[s][1]);
            }
        }
    }

    // Fused epilogue: 16 SGs * 4 streams * 128 floats = 32 KiB SLM (no work-group barriers)
    float *     buf   = reinterpret_cast<float *>(lds) + (size_t) sgi * 512;
    const int   r_l   = ln & 7;
    const int   ge    = re + r_l;
    const bool  ge_ok = ge < E;
    const float iw0   = ge_ok ? a.inv_wr[0 * E + ge] * a.alpha : 0.0f;
    const float iw1   = ge_ok ? a.inv_wr[1 * E + ge] * a.alpha : 0.0f;
    const float iw2   = ge_ok ? a.inv_wr[2 * E + ge] * a.alpha : 0.0f;
    const float iw3   = ge_ok ? a.inv_wr[3 * E + ge] * a.alpha : 0.0f;

    Q4_UNROLL
    for (int n = 0; n < 2; ++n) {
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            mx::joint_matrix_store(
                sg, acc[s][n],
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    buf + (size_t) s * 128),
                8, mx::layout::col_major);
        }
        sycl::group_barrier(sg);
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int c_l = 2 * k + (ln >> 3);
            const int t   = col0 + ct + 16 * n + c_l;
            if (ge_ok && t < a.T) {
                const float   ics = a.inv_cs[t];
                const float * xnt = a.xn + (int64_t) t * a.ldx;
                const int     off = c_l * 8 + r_l;
                const float   g0  = buf[0 * 128 + off] * iw0 * ics;
                const float   g1  = buf[1 * 128 + off] * iw1 * ics;
                const float   g2  = buf[2 * 128 + off] * iw2 * ics;
                const float   g3  = buf[3 * 128 + off] * iw3 * ics;
                float         sum = xnt[0 * E + ge] * q4x_sigmoid(g0);
                sum               = sum + xnt[1 * E + ge] * q4x_sigmoid(g1);
                sum               = sum + xnt[2 * E + ge] * q4x_sigmoid(g2);
                sum               = sum + xnt[3 * E + ge] * q4x_sigmoid(g3);
                a.mixed[(int64_t) t * a.ldm + ge] = sum * 0.25f;
            }
        }
        sycl::group_barrier(sg);
    }
}

// Bucket-order X gather + F16 conversion for grouped MoE:
// Converts a.x[q4k_mm_col(a, t)] -> x16[t, ldk] + inv_cs[t] for t in [0 .. a.T - 1] and zero-pads [a.T .. t_pad - 1].
struct pf_x_args {
    const float *   x;
    const int32_t * cols;
    int32_t         ldx;
    int32_t         n_in;
    int32_t         ldk;
    int32_t         T;
    uint16_t *      x16;
    float *         inv_cs;
};

struct pf_prep_args {
    const int32_t * tiles;
    int32_t         n_tiles;
    int32_t         slab_e;
    int32_t         n_slabs;
    int32_t *       uniq_exp;
    int32_t *       tile_eloc;
    int32_t *       slab_u0;
    int32_t *       slab_un;
    int32_t *       slab_t0;
    int32_t *       slab_t1;
};

struct pf_wslab_args {
    q4_wdesc        w;
    const int32_t * uniq_exp;
    const int32_t * slab_u0;
    const int32_t * slab_un;
    uint16_t *      w16;
    float *         inv_wr;
    int32_t         slab_idx;
    int32_t         slab_e;
    int32_t         nr_pad;
    int32_t         ldk;
};

struct pf_hgemm_args {
    q4a_mm           mm;
    const uint16_t * w16;
    const float *    inv_wr;
    const uint16_t * x16;
    const float *    inv_cs;
    const int32_t *  tile_eloc;
    const int32_t *  slab_t0;
    const int32_t *  slab_t1;
    int32_t          slab_idx;
    int32_t          nr_pad;
    int32_t          ldk;
    int32_t          is_f8;
};

inline void xmx_pf_x_to_f16_body(const q4_item & it, unsigned char * lds, const pf_x_args & a) {
    const int  t   = it.bx();
    const int  tid = it.tid();
    const int  n   = a.n_in;
    const int  ldk = a.ldk;
    uint16_t * dst = a.x16 + (int64_t) t * ldk;
    if (t >= a.T) {
        uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
        const int  ldk2 = ldk >> 1;
        for (int k = tid; k < ldk2; k += Q4_TC_NT) {
            d32[k] = 0u;
        }
        if (tid == 0) {
            a.inv_cs[t] = 0.0f;
        }
        return;
    }
    const int     col = a.cols != nullptr ? a.cols[t] : t;
    const float * src = a.x + (int64_t) col * a.ldx;
    float *       sm  = q4_lds_take<float>(lds, 16);

    if (n <= 8192 && (n & 3) == 0) {
        const bool a16 = (((uintptr_t) src & 15u) == 0u);
        float      rv[32];
        float      m  = 0.0f;
        int        ni = 0;
        for (int k = tid * 4; k < n; k += Q4_TC_NT * 4) {
            float v0, v1, v2, v3;
            if (a16) {
                const q4f_w4 u = q4f_ld16(src + k);
                v0             = q4_as_f32(u.v[0]);
                v1             = q4_as_f32(u.v[1]);
                v2             = q4_as_f32(u.v[2]);
                v3             = q4_as_f32(u.v[3]);
            } else {
                v0 = src[k + 0];
                v1 = src[k + 1];
                v2 = src[k + 2];
                v3 = src[k + 3];
            }
            rv[ni + 0] = v0;
            rv[ni + 1] = v1;
            rv[ni + 2] = v2;
            rv[ni + 3] = v3;
            m          = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            ni += 4;
        }
        const float amax = q4k_tc_block_max(it, sm, m);
        const int   expo = q4k_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (tid == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        uint32_t * d32 = reinterpret_cast<uint32_t *>(dst);
        int        idx = 0;
        for (int k = tid * 4; k < n; k += Q4_TC_NT * 4) {
            const float    v0 = expo != 0 ? rv[idx + 0] * sc : rv[idx + 0];
            const float    v1 = expo != 0 ? rv[idx + 1] * sc : rv[idx + 1];
            const float    v2 = expo != 0 ? rv[idx + 2] * sc : rv[idx + 2];
            const float    v3 = expo != 0 ? rv[idx + 3] * sc : rv[idx + 3];
            const uint32_t h0 = xmx_f32_to_f16(v0);
            const uint32_t h1 = xmx_f32_to_f16(v1);
            const uint32_t h2 = xmx_f32_to_f16(v2);
            const uint32_t h3 = xmx_f32_to_f16(v3);
            d32[(k >> 1) + 0] = h0 | (h1 << 16);
            d32[(k >> 1) + 1] = h2 | (h3 << 16);
            idx += 4;
        }
        for (int k = n + tid; k < ldk; k += Q4_TC_NT) {
            dst[k] = 0;
        }
        return;
    }

    float m = 0.0f;
    for (int k = tid; k < n; k += Q4_TC_NT) {
        m = q4_max(m, q4_fabsf(src[k]));
    }
    const float amax = q4k_tc_block_max(it, sm, m);
    const int   expo = q4k_f16_expo(amax);
    const float sc   = q4k_pow2(-expo);
    if (tid == 0) {
        a.inv_cs[t] = q4k_pow2(expo);
    }
    for (int k = tid; k < n; k += Q4_TC_NT) {
        dst[k] = xmx_f32_to_f16(expo != 0 ? src[k] * sc : src[k]);
    }
    for (int k = n + tid; k < ldk; k += Q4_TC_NT) {
        dst[k] = 0;
    }
}

// Single-WG slab prep: compacts unique active experts (tiles are sorted by expert) and records per-slab ranges.
inline void xmx_pf_slab_prep_body(const q4_item & it, unsigned char * lds, const pf_prep_args & a) {
    (void) lds;
    const int tid = it.tid();
    for (int s = tid; s < a.n_slabs; s += Q4_TC_NT) {
        a.slab_u0[s] = 0;
        a.slab_un[s] = 0;
        a.slab_t0[s] = a.n_tiles;
        a.slab_t1[s] = 0;
    }
    q4_sync(it);
    if (tid == 0) {
        int n_u    = 0;
        int prev_e = -1;
        for (int ti = 0; ti < a.n_tiles; ++ti) {
            const int e    = (int) a.tiles[3 * ti + 0];
            const int ncol = (int) a.tiles[3 * ti + 2];
            if (e < 0 || ncol <= 0) {
                a.tile_eloc[ti] = -1;
                continue;
            }
            if (e != prev_e) {
                prev_e          = e;
                a.uniq_exp[n_u] = e;
                const int s     = n_u / a.slab_e;
                if (s < a.n_slabs) {
                    if (a.slab_un[s] == 0) {
                        a.slab_u0[s] = n_u;
                    }
                    a.slab_un[s] += 1;
                }
                ++n_u;
            }
            const int u     = n_u - 1;
            const int s     = u / a.slab_e;
            a.tile_eloc[ti] = u - s * a.slab_e;
            if (s < a.n_slabs) {
                if (ti < a.slab_t0[s]) {
                    a.slab_t0[s] = ti;
                }
                if (ti + 1 > a.slab_t1[s]) {
                    a.slab_t1[s] = ti + 1;
                }
            }
        }
    }
}

// Fast SLM-LUT slab weight dequant for hot IQ1/IQ2 routed-expert types (8 * (2048 / n_in) rows per WG).
template <uint32_t TYPE>
inline void xmx_pf_w_slab_iq_body(const q4_item & it, unsigned char * lds, const pf_wslab_args & a) {
    const int n_exp_s = a.slab_un[a.slab_idx];
    if (n_exp_s <= 0) {
        return;
    }
    const int u0         = a.slab_u0[a.slab_idx];
    const int tid        = it.tid();
    const int n_in       = a.w.n_in;
    const int ldk        = a.ldk;
    const int nr_pad     = a.nr_pad;
    const int n_out      = a.w.n_out;
    const int total_rows = n_exp_s * nr_pad;
    const int r_par      = 2048 / n_in;
    const int t_per_row  = n_in >> 3;
    const int r_sub      = tid / t_per_row;
    const int t_loc      = tid - r_sub * t_per_row;
    const int sb         = t_loc >> 5;
    const int ib         = (t_loc >> 2) & 7;
    const int l          = t_loc & 3;
    const int row0       = it.bx() * (8 * r_par);
    if (row0 >= total_rows) {
        return;
    }

    uint32_t * sm_iq1 = nullptr;
    uint64_t * sm_iq2 = nullptr;
    uint32_t * sm_sgn = nullptr;
    if constexpr (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M) {
        sm_iq1 = q4_lds_take<uint32_t>(lds, 2048u);
        for (int i = tid; i < 2048; i += Q4_TC_NT) {
            sm_iq1[i] = iq1s_grid_gpu[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        sm_iq2 = q4_lds_take<uint64_t>(lds, 256u);
        sm_sgn = q4_lds_take<uint32_t>(lds, 128u);
        sm_iq2[tid] = iq2xxs_grid[tid];
        if (tid < 128) {
            sm_sgn[tid] = ksigns_iq2xs[tid];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        sm_iq2 = q4_lds_take<uint64_t>(lds, 512u);
        sm_sgn = q4_lds_take<uint32_t>(lds, 128u);
        sm_iq2[tid]       = iq2xs_grid[tid];
        sm_iq2[tid + 256] = iq2xs_grid[tid + 256];
        if (tid < 128) {
            sm_sgn[tid] = ksigns_iq2xs[tid];
        }
    }
    q4_sync(it);
    (void) sm_iq1;
    (void) sm_iq2;
    (void) sm_sgn;

    for (int dr = 0; dr < 8; ++dr) {
        const int row_loc = row0 + dr * r_par + r_sub;
        if (row_loc >= total_rows) {
            break;
        }
        const int e_loc = row_loc / nr_pad;
        const int r     = row_loc - e_loc * nr_pad;
        const int e     = a.uniq_exp[u0 + e_loc];
        uint32_t * d32 = reinterpret_cast<uint32_t *>(a.w16 + (int64_t) row_loc * ldk + t_loc * 8);
        if (r >= n_out) {
            d32[0] = 0u;
            d32[1] = 0u;
            d32[2] = 0u;
            d32[3] = 0u;
            if (t_loc == 0) {
                a.inv_wr[row_loc] = 0.0f;
            }
            continue;
        }
        const uint8_t * base = q4d_expert(a.w, e);
        if (base == nullptr) {
            d32[0] = 0u;
            d32[1] = 0u;
            d32[2] = 0u;
            d32[3] = 0u;
            if (t_loc == 0) {
                a.inv_wr[row_loc] = 0.0f;
            }
            continue;
        }
        const uint8_t *       row = base + (uint64_t) r * a.w.row_bytes;
        const sycl::sub_group sg  = it.ndi.get_sub_group();
        float                 ws  = 0.0f;
        if ((tid & 15) == 0) {
            const float amax = q4k_pftc_fast_bound<TYPE>(row, n_in);
            const int   ex   = q4k_f16_expo(amax);
            ws               = q4k_pow2(-ex);
            if (t_loc == 0) {
                a.inv_wr[row_loc] = q4k_pow2(ex);
            }
        }
        ws = sycl::select_from_group(sg, ws, 0);

        if constexpr (TYPE == q4::T_IQ1_S) {
            const uint8_t * b     = row + (uint64_t) sb * 50;
            const float     d     = q4d_f16(q4d_le16(b));
            const uint32_t  h     = q4d_le16(b + 34 + 2 * ib);
            const float     dl    = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u) * ws;
            const float     delta = (h & 0x8000u) != 0u ? -IQ1S_DELTA : IQ1S_DELTA;
            const uint32_t  lut[3] = {
                (uint32_t) xmx_f32_to_f16(dl * (-1.0f + delta)),
                (uint32_t) xmx_f32_to_f16(dl * delta),
                (uint32_t) xmx_f32_to_f16(dl * (1.0f + delta)),
            };
            const uint32_t idx  = (uint32_t) b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8);
            const uint32_t grid = sm_iq1[idx];
            d32[0]              = lut[grid & 3u] | (lut[(grid >> 8) & 3u] << 16);
            d32[1]              = lut[(grid >> 16) & 3u] | (lut[(grid >> 24) & 3u] << 16);
            d32[2]              = lut[(grid >> 4) & 3u] | (lut[(grid >> 12) & 3u] << 16);
            d32[3]              = lut[(grid >> 20) & 3u] | (lut[(grid >> 28) & 3u] << 16);
        } else if constexpr (TYPE == q4::T_IQ1_M) {
            const uint8_t * b    = row + (uint64_t) sb * 56;
            const uint32_t  s0   = q4d_le16(b + 48);
            const uint32_t  s1   = q4d_le16(b + 50);
            const uint32_t  s2   = q4d_le16(b + 52);
            const uint32_t  s3   = q4d_le16(b + 54);
            const float     d    = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
            const uint32_t  sw   = q4d_le16(b + 48 + 2 * (ib >> 1));
            const int       rr   = l >> 1;
            const int       sh   = 6 * (ib & 1) + 3 * rr;
            const float     dl   = d * (float) (int) (2u * ((sw >> sh) & 7u) + 1u) * ws;
            const uint32_t  hq   = b[32 + 2 * ib + rr];
            const uint32_t  idx  = (uint32_t) b[4 * ib + l] | (((l & 1) != 0 ? hq << 4 : hq << 8) & 0x700u);
            const float     delta = (hq & ((l & 1) != 0 ? 0x80u : 0x08u)) != 0u ? -IQ1M_DELTA : IQ1M_DELTA;
            const uint32_t  lut[3] = {
                (uint32_t) xmx_f32_to_f16(dl * (-1.0f + delta)),
                (uint32_t) xmx_f32_to_f16(dl * delta),
                (uint32_t) xmx_f32_to_f16(dl * (1.0f + delta)),
            };
            const uint32_t grid = sm_iq1[idx];
            d32[0]              = lut[grid & 3u] | (lut[(grid >> 8) & 3u] << 16);
            d32[1]              = lut[(grid >> 16) & 3u] | (lut[(grid >> 24) & 3u] << 16);
            d32[2]              = lut[(grid >> 4) & 3u] | (lut[(grid >> 12) & 3u] << 16);
            d32[3]              = lut[(grid >> 20) & 3u] | (lut[(grid >> 28) & 3u] << 16);
        } else if constexpr (TYPE == q4::T_IQ2_XXS) {
            const uint8_t * b     = row + (uint64_t) sb * 66;
            const float     d     = q4d_f16(q4d_le16(b));
            const uint8_t * g     = b + 2 + 8 * ib;
            const uint32_t  aux   = q4d_le32(g + 4);
            const float     db    = d * (0.5f + (float) (aux >> 28)) * 0.25f * ws;
            const uint64_t  grid  = sm_iq2[g[l]];
            const uint32_t  signs = sm_sgn[(aux >> (7 * l)) & 127u];
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const uint32_t h0 = xmx_f32_to_f16(db * q4d_byte(grid, 2 * j + 0) * q4d_sign(signs, 2 * j + 0));
                const uint32_t h1 = xmx_f32_to_f16(db * q4d_byte(grid, 2 * j + 1) * q4d_sign(signs, 2 * j + 1));
                d32[j]            = h0 | (h1 << 16);
            }
        } else if constexpr (TYPE == q4::T_IQ2_XS) {
            const uint8_t * b     = row + (uint64_t) sb * 74;
            const float     d     = q4d_f16(q4d_le16(b));
            const int       rr    = l >> 1;
            const uint32_t  sc    = ((uint32_t) b[66 + ib] >> (4 * rr)) & 15u;
            const float     db    = d * (0.5f + (float) sc) * 0.25f * ws;
            const uint32_t  q     = q4d_le16(b + 2 + 2 * (4 * ib + l));
            const uint64_t  grid  = sm_iq2[q & 511u];
            const uint32_t  signs = sm_sgn[q >> 9];
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const uint32_t h0 = xmx_f32_to_f16(db * q4d_byte(grid, 2 * j + 0) * q4d_sign(signs, 2 * j + 0));
                const uint32_t h1 = xmx_f32_to_f16(db * q4d_byte(grid, 2 * j + 1) * q4d_sign(signs, 2 * j + 1));
                d32[j]            = h0 | (h1 << 16);
            }
        }
    }
}

// Generic slab weight dequant for all Q4_WTYPES: grid (nr_pad, slab_e), NT = 256.
template <uint32_t TYPE>
inline void xmx_pf_w_slab_gen_body(const q4_item & it, unsigned char * lds, const pf_wslab_args & a) {
    const int n_exp_s = a.slab_un[a.slab_idx];
    const int rl      = it.bx();
    const int e_loc   = it.by();
    if (e_loc >= n_exp_s || rl >= a.nr_pad) {
        return;
    }
    const int     e         = a.uniq_exp[a.slab_u0[a.slab_idx] + e_loc];
    const int64_t row_off_e = (int64_t) e_loc * a.nr_pad;
    if (rl >= a.w.n_out) {
        const int  tid  = it.tid();
        const int  ldk2 = a.ldk >> 1;
        uint32_t * d32  = reinterpret_cast<uint32_t *>(a.w16 + (row_off_e + rl) * a.ldk);
        for (int k = tid; k < ldk2; k += Q4_TC_NT) {
            d32[k] = 0u;
        }
        if (tid == 0) {
            a.inv_wr[row_off_e + rl] = 0.0f;
        }
        return;
    }
    const uint8_t * base = q4d_expert(a.w, e);
    if (base == nullptr) {
        const int  tid  = it.tid();
        const int  ldk2 = a.ldk >> 1;
        uint32_t * d32  = reinterpret_cast<uint32_t *>(a.w16 + (row_off_e + rl) * a.ldk);
        for (int k = tid; k < ldk2; k += Q4_TC_NT) {
            d32[k] = 0u;
        }
        if (tid == 0) {
            a.inv_wr[row_off_e + rl] = 0.0f;
        }
        return;
    }
    q4a_tc_w wa{};
    wa.w               = a.w;
    wa.w.data          = base;
    wa.w.experts       = nullptr;
    wa.w.expert_stride = 0;
    wa.row_off         = 0;
    wa.n_rows          = a.w.n_out;
    wa.ldk             = a.ldk;
    wa.w16             = a.w16 + row_off_e * a.ldk;
    wa.w16_lo          = nullptr;
    wa.inv_wr          = a.inv_wr + row_off_e;
    q4k_tc_w_to_f16<Q4_TC_NT, TYPE, false>(it, lds, wa);
}

// Direct-global 2D-block-load XMX Grouped MoE HGEMM:
//   - 128 x 64 tile, 8 sub-groups = 128 threads (4 x 2 grid, 32 x 32 per SG), ZERO SLM in K-loop, ZERO WG barriers.
//   - Single fa fragment register (zero GRF spills), per-SG early exit on partial tiles (ct >= ncol), 4 KiB epilogue SLM.
inline void xmx_pf_hgemm_body(const q4_item & it, unsigned char * lds, const pf_hgemm_args & a) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    const int ti = a.slab_t0[a.slab_idx] + it.by();
    if (ti >= a.slab_t1[a.slab_idx] || ti >= a.mm.n_tiles) {
        return;
    }
    const int e_loc = a.tile_eloc[ti];
    const int col0  = (int) a.mm.tiles[3 * ti + 1];
    const int ncol  = (int) a.mm.tiles[3 * ti + 2];
    if (e_loc < 0 || ncol <= 0 || ncol > Q4_SYCL_PF_BN) {
        return;
    }
    const int row0 = it.bx() * Q4_SYCL_PF_BM;
    if (row0 >= a.mm.w.n_out) {
        return;
    }
    const int             tid  = it.tid();
    const int             sgi  = tid >> 4;
    const int             ln   = tid & 15;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int             sg_m = sgi & 3;
    const int             sg_n = sgi >> 2;
    const int             rt   = sg_m * 32;
    const int             ct   = sg_n * 32;
    if (row0 + rt >= a.nr_pad || ct >= ncol) {
        return;
    }
    const bool     do_n1 = (ct + 16 < ncol);
    const int      ldk   = a.ldk;
    const half_t * A     = reinterpret_cast<const half_t *>(a.w16 + (int64_t) e_loc * a.nr_pad * ldk);
    const half_t * B     = reinterpret_cast<const half_t *>(a.x16);

    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb0, fb1;
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc[4][2];
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        mx::joint_matrix_fill(sg, acc[m][0], 0.0f);
        if (do_n1) {
            mx::joint_matrix_fill(sg, acc[m][1], 0.0f);
        }
    }

    if (do_n1) {
        for (int k0 = 0; k0 < ldk; k0 += 32) {
            Q4_UNROLL
            for (int kk = 0; kk < 32; kk += 16) {
                const int k = k0 + kk;
                mx::joint_matrix_load(
                    sg, fb0,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        B + (int64_t) (col0 + ct) * ldk + k),
                    ldk);
                mx::joint_matrix_load(
                    sg, fb1,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        B + (int64_t) (col0 + ct + 16) * ldk + k),
                    ldk);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    mx::joint_matrix_load(
                        sg, fa,
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(A + (int64_t) (row0 + rt + 8 * m) * ldk +
                                                                              k),
                        ldk);
                    mx::joint_matrix_mad(sg, acc[m][0], fa, fb0, acc[m][0]);
                    mx::joint_matrix_mad(sg, acc[m][1], fa, fb1, acc[m][1]);
                }
            }
        }
    } else {
        for (int k0 = 0; k0 < ldk; k0 += 32) {
            Q4_UNROLL
            for (int kk = 0; kk < 32; kk += 16) {
                const int k = k0 + kk;
                mx::joint_matrix_load(
                    sg, fb0,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        B + (int64_t) (col0 + ct) * ldk + k),
                    ldk);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    mx::joint_matrix_load(
                        sg, fa,
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(A + (int64_t) (row0 + rt + 8 * m) * ldk +
                                                                              k),
                        ldk);
                    mx::joint_matrix_mad(sg, acc[m][0], fa, fb0, acc[m][0]);
                }
            }
        }
    }

    // Coalesced epilogue: 8 SGs * 128 floats = 4 KiB SLM
    float *       buf    = reinterpret_cast<float *>(lds) + (size_t) sgi * 128;
    const float * inv_wr = a.inv_wr + (int64_t) e_loc * a.nr_pad;
    const bool    is_f8  = a.is_f8 != 0;
    const int     r_l    = ln & 7;
    const int     n_end  = do_n1 ? 2 : 1;
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        const int   gr  = row0 + rt + 8 * m + r_l;
        const float iwr = gr < a.mm.w.n_out ? inv_wr[gr] : 0.0f;
        for (int n = 0; n < n_end; ++n) {
            mx::joint_matrix_store(
                sg, acc[m][n],
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(buf), 8,
                mx::layout::col_major);
            sycl::group_barrier(sg);
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int c_l = 2 * k + (ln >> 3);
                const int c   = ct + 16 * n + c_l;
                const int t   = col0 + c;
                if (gr < a.mm.w.n_out && c < ncol && t < a.mm.T) {
                    q4k_tc_store(a.mm, gr, t, buf[c_l * 8 + r_l] * iwr * a.inv_cs[t], is_f8);
                }
            }
            sycl::group_barrier(sg);
        }
    }
}

// Legacy 64x64 single-launch body kept for standalone unit tests without scratch buffers.
template <int NT, uint32_t TYPE>
inline void xmx_tile_loop(const q4_item & it, unsigned char * lds, const q4a_mm & a, const uint8_t * base, int row0,
                          int col0, int ncol, bool grouped) {
    static_assert(Q4_SYCL_SG == 16, "q4s_xmx: sub-groups of 16 lanes");
    static_assert(NT == 256, "q4s_xmx: 16 sub-groups of 16 lanes");
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;
    const int       tid = it.tid();
    const int       n   = a.w.n_in;
    unsigned char * p   = lds;
    uint16_t *      ws  = take32<uint16_t>(p, (size_t) 64 * Q4_SYCL_XMX_WS);
    uint16_t *      xs  = take32<uint16_t>(p, (size_t) Q4_SYCL_XMX_RK * Q4_SYCL_XMX_XS);
    float *         cs  = q4_lds_take<float>(p, 64);
    float *         wr  = q4_lds_take<float>(p, 64);
    float *         cb  = q4_lds_take<float>(p, (size_t) 16 * 128);
    if (grouped) {
        q4k_pf_scales<TYPE>(it, a, base, row0, col0, ncol, cs, wr, cb);
    } else {
        q4k_gemm_scales<TYPE>(it, a, base, cs, wr, cb);
    }
    const int             sgi = tid >> 4;
    const int             ln  = tid & 15;
    const sycl::sub_group sg  = it.ndi.get_sub_group();
    const int             rt  = (sgi & 7) * 8;
    const int             ct  = (sgi >> 3) * 32;
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        frag_a;
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::row_major>       frag_b;
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> frag_c[Q4_SYCL_XMX_TILES];
    Q4_UNROLL
    for (int j = 0; j < Q4_SYCL_XMX_TILES; ++j) {
        mx::joint_matrix_fill(sg, frag_c[j], 0.0f);
    }
    for (int k0 = 0; k0 < n; k0 += Q4_SYCL_XMX_RK) {
        const int nr  = (n - k0 < Q4_SYCL_XMX_RK) ? n - k0 : Q4_SYCL_XMX_RK;
        const int r16 = (nr + 15) & ~15;
        {
            const int  r   = tid >> 2;
            const int  gr  = row0 + r;
            const int  q   = tid & 3;
            const int  per = nr >> 2;
            uint16_t * dst = ws + (size_t) r * Q4_SYCL_XMX_WS;
            if (gr < a.w.n_out && base != nullptr) {
                q4k_row_to_f16<TYPE>(base + (uint64_t) gr * a.w.row_bytes, k0 + q * per,
                                     k0 + ((q == 3) ? nr : (q + 1) * per), wr[r], dst + q * per);
            } else {
                for (int k = q * per; k < ((q == 3) ? nr : (q + 1) * per); ++k) {
                    dst[k] = 0;
                }
            }
            for (int k = nr + q; k < r16; k += 4) {
                dst[k] = 0;
            }
        }
        for (int c = sgi; c < 64; c += 16) {
            const int     t   = col0 + c;
            const bool    on  = c < ncol && t < a.T;
            const float * src = on ? a.x + (int64_t) q4k_mm_col(a, t) * a.ldx + k0 : a.x;
            const float   sc  = cs[c];
            for (int k = ln; k < r16; k += 16) {
                xs[(size_t) k * Q4_SYCL_XMX_XS + c] = (on && k < nr) ? q4_f32_to_f16(src[k] * sc) : (uint16_t) 0;
            }
        }
        q4_sync(it);
        for (int k = 0; k < nr; k += 16) {
            const half_t * wa = reinterpret_cast<const half_t *>(ws + (size_t) rt * Q4_SYCL_XMX_WS + k);
            mx::joint_matrix_load(
                sg, frag_a,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(wa),
                Q4_SYCL_XMX_WS);
            Q4_UNROLL
            for (int j = 0; j < Q4_SYCL_XMX_TILES; ++j) {
                const half_t * xb =
                    reinterpret_cast<const half_t *>(xs + (size_t) k * Q4_SYCL_XMX_XS + ct + 16 * j);
                mx::joint_matrix_load(
                    sg, frag_b,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(xb),
                    Q4_SYCL_XMX_XS);
                mx::joint_matrix_mad(sg, frag_c[j], frag_a, frag_b, frag_c[j]);
            }
        }
        q4_sync(it);
    }
    float * buf = cb + (size_t) sgi * 128;
    Q4_UNROLL
    for (int j = 0; j < Q4_SYCL_XMX_TILES; ++j) {
        mx::joint_matrix_store(
            sg, frag_c[j],
            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(buf), 8,
            mx::layout::col_major);
        sycl::group_barrier(sg);
        const int r_l = ln & 7;
        const int r   = row0 + rt + r_l;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int c_l = 2 * k + (ln >> 3);
            const int c   = ct + 16 * j + c_l;
            const int t   = col0 + c;
            if (r < a.w.n_out && c < ncol && t < a.T && base != nullptr) {
                q4k_mm_store<TYPE>(a, r, t, buf[c_l * 8 + r_l] * (1.0f / cs[c]) * (1.0f / wr[rt + r_l]));
            }
        }
        sycl::group_barrier(sg);
    }
}


// Row-major KV load: 1 thread decodes 32 elements [b*32 .. b*32+31] into dst_row + b*32
inline void xmx_apf_load_kv_row(uint16_t * dst_row, const uint8_t * src_row, uint32_t kt, int b) {
    uint32_t * o2 = reinterpret_cast<uint32_t *>(dst_row + b * 32);
    if (src_row == nullptr) {
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            o2[j] = 0u;
        }
        return;
    }
    if (kt == q4a_kv_q8_0) {
        const uint8_t * bp = src_row + b * 34;
        const float     d  = q4_f16_to_f32((uint16_t) (bp[0] | ((uint16_t) bp[1] << 8)));
        const uint8_t * qp = bp + 2;
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const uint32_t w  = q4d_le16(qp + 2 * j);
            const uint32_t h0 = xmx_f32_to_f16((float) (int8_t) (w & 0xFFu) * d);
            const uint32_t h1 = xmx_f32_to_f16((float) (int8_t) (w >> 8) * d);
            o2[j]             = h0 | (h1 << 16);
        }
    } else if (kt == q4a_kv_f16) {
        const uint8_t * sp = src_row + b * 64;
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            const q4f_w4 u = q4f_ld16(sp + j * 16);
            o2[4 * j + 0]  = u.v[0];
            o2[4 * j + 1]  = u.v[1];
            o2[4 * j + 2]  = u.v[2];
            o2[4 * j + 3]  = u.v[3];
        }
    } else {
        const float * src = reinterpret_cast<const float *>(src_row + b * 128);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const uint32_t h0 = xmx_f32_to_f16(src[2 * j]);
            const uint32_t h1 = xmx_f32_to_f16(src[2 * j + 1]);
            o2[j]             = h0 | (h1 << 16);
        }
    }
}

inline void xmx_apf_load_kv_row_f32_lo(uint16_t * dst_row, const uint8_t * src_row, int b) {
    uint32_t * o2 = reinterpret_cast<uint32_t *>(dst_row + b * 32);
    if (src_row == nullptr) {
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            o2[j] = 0u;
        }
        return;
    }
    const float * src = reinterpret_cast<const float *>(src_row + b * 128);
    Q4_UNROLL
    for (int j = 0; j < 16; ++j) {
        uint16_t h0, l0, h1, l1;
        xmx_split_f16(src[2 * j], h0, l0);
        xmx_split_f16(src[2 * j + 1], h1, l1);
        o2[j] = (uint32_t) l0 | ((uint32_t) l1 << 16);
    }
}

// One 32-cell KV tile for XMX Flash Attention (hd = 256, BM = 32 = 4 tokens x 8 GQA heads, BK = 32):
//   - Non-transposed vectorized row-major K load + col_major B in QK^T (zero transpose!).
//   - Overlapped V load + online softmax in a single work-group barrier.
//   - Single-pass F16 P when !Q_SPLIT (q8_0 / f16 KV), FP22 P + K_lo/V_lo when Q_SPLIT (f32 KV).
//   - MASK_MODE: 0 = dense causal (+ M-RoPE pin), 1 = sparse union-of-pools (umask), 2 = sparse causal tail.
template <bool Q_SPLIT, int MASK_MODE>
inline void xmx_apf_tile(const q4_item & it, const sycl::sub_group & sg, const q4a_attn & a, uint32_t kt, int nc,
                         int c0, const uint16_t * Q_hi, const uint16_t * Q_lo, uint16_t * KV_buf, uint16_t * P_hi,
                         uint16_t * P_lo, float * wbuf, float * wbuf_lo, float * row_m, float * row_l, float * row_a,
                         const uint8_t ** kr, const uint8_t ** vr, const int32_t * cpos, const int32_t * qpos,
                         const int32_t * qrank, const int32_t * qtail0, const uint8_t * umask, float (&o_reg)[4][8]) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;
    (void) Q_lo;
    (void) P_lo;
    (void) wbuf_lo;
    (void) cpos;
    (void) qpos;
    (void) qtail0;
    (void) umask;

    const int   tid   = it.tid();
    const int   sgi   = tid >> 4;
    const int   ln    = tid & 15;
    const float ninf  = q4k_ninf();
    const int   qk_m  = sgi & 3;
    const int   qk_n  = (sgi >> 2) & 1;
    const int   qk_d0 = (sgi >> 3) * 128;
    float *     wb    = wbuf + (size_t) sgi * 128;
    float *     wb_lo = Q_SPLIT ? (wbuf_lo + (size_t) sgi * 128) : nullptr;

    // 1. Load K_hi[32][256] row-major into KV_buf (coalesced 32-bit half2 stores, zero transpose)
    xmx_apf_load_kv_row(KV_buf + (size_t) (tid >> 3) * Q4_SYCL_APF_QSTR, kr[tid >> 3], kt, tid & 7);
    q4_sync(it);

    // 2. QK^T via split-K = 2 XMX (A row_major Q, B col_major K) -> wbuf[sgi][128] (8x16 row-major)
    {
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb;
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc_hi;
        mx::joint_matrix_fill(sg, acc_hi, 0.0f);
        const half_t * qah =
            reinterpret_cast<const half_t *>(Q_hi + (size_t) (qk_m * 8) * Q4_SYCL_APF_QSTR + qk_d0);
        const half_t * kb =
            reinterpret_cast<const half_t *>(KV_buf + (size_t) (qk_n * 16) * Q4_SYCL_APF_QSTR + qk_d0);

        if constexpr (Q_SPLIT) {
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc_lo;
            mx::joint_matrix_fill(sg, acc_lo, 0.0f);
            const half_t * qal =
                reinterpret_cast<const half_t *>(Q_lo + (size_t) (qk_m * 8) * Q4_SYCL_APF_QSTR + qk_d0);
            Q4_UNROLL
            for (int dk = 0; dk < 128; dk += 16) {
                mx::joint_matrix_load(
                    sg, fb,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        kb + dk),
                    Q4_SYCL_APF_QSTR);
                mx::joint_matrix_load(
                    sg, fa,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        qah + dk),
                    Q4_SYCL_APF_QSTR);
                mx::joint_matrix_mad(sg, acc_hi, fa, fb, acc_hi);
                mx::joint_matrix_load(
                    sg, fa,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        qal + dk),
                    Q4_SYCL_APF_QSTR);
                mx::joint_matrix_mad(sg, acc_lo, fa, fb, acc_lo);
            }
            if (kt == q4a_kv_f32) {
                q4_sync(it);
                xmx_apf_load_kv_row_f32_lo(KV_buf + (size_t) (tid >> 3) * Q4_SYCL_APF_QSTR, kr[tid >> 3], tid & 7);
                q4_sync(it);
                Q4_UNROLL
                for (int dk = 0; dk < 128; dk += 16) {
                    mx::joint_matrix_load(
                        sg, fa,
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            qah + dk),
                        Q4_SYCL_APF_QSTR);
                    mx::joint_matrix_load(
                        sg, fb,
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            kb + dk),
                        Q4_SYCL_APF_QSTR);
                    mx::joint_matrix_mad(sg, acc_lo, fa, fb, acc_lo);
                }
            }
            mx::joint_matrix_store(
                sg, acc_lo,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(wb_lo),
                16, mx::layout::row_major);
        } else {
            Q4_UNROLL
            for (int dk = 0; dk < 128; dk += 16) {
                mx::joint_matrix_load(
                    sg, fb,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        kb + dk),
                    Q4_SYCL_APF_QSTR);
                mx::joint_matrix_load(
                    sg, fa,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        qah + dk),
                    Q4_SYCL_APF_QSTR);
                mx::joint_matrix_mad(sg, acc_hi, fa, fb, acc_hi);
            }
        }
        mx::joint_matrix_store(
            sg, acc_hi,
            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(wb), 16,
            mx::layout::row_major);
    }
    q4_sync(it);

    // 3. Load V_hi[32][256] row-major into KV_buf + 4. Online softmax (no SLM overlap -> 1 barrier!)
    xmx_apf_load_kv_row(KV_buf + (size_t) (tid >> 3) * Q4_SYCL_APF_QSTR, vr[tid >> 3], kt, tid & 7);

    {
        const int     c_a  = ln;
        const int     c_b  = ln + 16;
        const int     cl_a = c0 + c_a;
        const int     cl_b = c0 + c_b;
        const int     a0   = (MASK_MODE == 0 && a.kp == 0 && c_a < nc) ? cpos[c_a * 3 + 0] : 0;
        const int     a1   = (MASK_MODE == 0 && a.kp == 0 && c_a < nc) ? cpos[c_a * 3 + 1] : 0;
        const int     a2   = (MASK_MODE == 0 && a.kp == 0 && c_a < nc) ? cpos[c_a * 3 + 2] : 0;
        const int     b0   = (MASK_MODE == 0 && a.kp == 0 && c_b < nc) ? cpos[c_b * 3 + 0] : 0;
        const int     b1   = (MASK_MODE == 0 && a.kp == 0 && c_b < nc) ? cpos[c_b * 3 + 1] : 0;
        const int     b2   = (MASK_MODE == 0 && a.kp == 0 && c_b < nc) ? cpos[c_b * 3 + 2] : 0;
        const uint8_t um_a = (MASK_MODE == 1 && c_a < nc) ? umask[c_a / a.kp] : 0u;
        const uint8_t um_b = (MASK_MODE == 1 && c_b < nc) ? umask[c_b / a.kp] : 0u;

        Q4_UNROLL
        for (int ri = 0; ri < 2; ++ri) {
            const int r   = sgi * 2 + ri;
            const int q   = r >> 3;
            const int rk  = qrank[q];
            const int r_l = r & 7;

            bool ok_a;
            bool ok_b;
            if constexpr (MASK_MODE == 0) {
                ok_a = (c_a < nc) && (cl_a <= rk);
                ok_b = (c_b < nc) && (cl_b <= rk);
                if (a.kp == 0) {
                    const int p0 = qpos[q * 3 + 0];
                    const int p1 = qpos[q * 3 + 1];
                    const int p2 = qpos[q * 3 + 2];
                    if (ok_a && (a0 > p0 || (a0 == p0 && (a1 > p1 || (a1 == p1 && a2 > p2))))) {
                        ok_a = false;
                    }
                    if (ok_b && (b0 > p0 || (b0 == p0 && (b1 > p1 || (b1 == p1 && b2 > p2))))) {
                        ok_b = false;
                    }
                }
            } else if constexpr (MASK_MODE == 1) {
                ok_a = (c_a < nc) && (((um_a >> q) & 1u) != 0u);
                ok_b = (c_b < nc) && (((um_b >> q) & 1u) != 0u);
            } else {
                const int tl = qtail0[q];
                ok_a         = (c_a < nc) && (cl_a >= tl) && (cl_a <= rk);
                ok_b         = (c_b < nc) && (cl_b >= tl) && (cl_b <= rk);
            }

            const int off0 = r_l * 16 + ln;
            float     s_a  = ninf;
            float     s_b  = ninf;
            if (ok_a) {
                float v = wbuf[(size_t) q * 128 + off0] + wbuf[(size_t) (q + 8) * 128 + off0];
                if constexpr (Q_SPLIT) {
                    v += (wbuf_lo[(size_t) q * 128 + off0] + wbuf_lo[(size_t) (q + 8) * 128 + off0]) *
                         (1.0f / 2048.0f);
                }
                s_a = v * a.scale;
            }
            if (ok_b) {
                float v = wbuf[(size_t) (q + 4) * 128 + off0] + wbuf[(size_t) (q + 12) * 128 + off0];
                if constexpr (Q_SPLIT) {
                    v += (wbuf_lo[(size_t) (q + 4) * 128 + off0] + wbuf_lo[(size_t) (q + 12) * 128 + off0]) *
                         (1.0f / 2048.0f);
                }
                s_b = v * a.scale;
            }

            const float m_tile = q4_max16(it, q4_max(s_a, s_b));
            const float m_old  = row_m[r];
            const float m_new  = q4_max(m_old, m_tile);
            float       alpha  = 0.0f;
            float       pv_a   = 0.0f;
            float       pv_b   = 0.0f;
            if (m_new > ninf) {
                alpha = (m_old > ninf) ? q4x_expf(m_old - m_new) : 0.0f;
                pv_a  = (s_a > ninf) ? q4x_expf(s_a - m_new) : 0.0f;
                pv_b  = (s_b > ninf) ? q4x_expf(s_b - m_new) : 0.0f;
            }
            const float l_tile = q4_sum16(it, pv_a + pv_b);
            const float psa    = pv_a * 32768.0f;
            const float psb    = pv_b * 32768.0f;
            if constexpr (Q_SPLIT) {
                uint16_t pha, pla, phb, plb;
                xmx_split_f16(psa, pha, pla);
                xmx_split_f16(psb, phb, plb);
                P_hi[(size_t) r * Q4_SYCL_APF_PSTR + c_a] = pha;
                P_hi[(size_t) r * Q4_SYCL_APF_PSTR + c_b] = phb;
                P_lo[(size_t) r * Q4_SYCL_APF_PSTR + c_a] = pla;
                P_lo[(size_t) r * Q4_SYCL_APF_PSTR + c_b] = plb;
            } else {
                P_hi[(size_t) r * Q4_SYCL_APF_PSTR + c_a] = xmx_f32_to_f16(psa);
                P_hi[(size_t) r * Q4_SYCL_APF_PSTR + c_b] = xmx_f32_to_f16(psb);
            }
            if (ln == 0) {
                row_m[r] = m_new;
                row_l[r] = row_l[r] * alpha + l_tile;
                row_a[r] = alpha;
            }
        }
    }
    q4_sync(it);

    // 5. PV via 16-subgroup XMX (single-pass F16 P when !Q_SPLIT; FP22 P + V_lo when Q_SPLIT)
    {
        const int      d_base  = sgi * 16;
        const half_t * ph_base = reinterpret_cast<const half_t *>(P_hi);
        const half_t * pl_base = Q_SPLIT ? reinterpret_cast<const half_t *>(P_lo) : nullptr;
        const half_t * v_base  = reinterpret_cast<const half_t *>(KV_buf);

        mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::row_major> fb0, fb1;
        mx::joint_matrix_load(
            sg, fb0,
            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(v_base +
                                                                                                            d_base),
            Q4_SYCL_APF_QSTR);
        mx::joint_matrix_load(
            sg, fb1,
            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                v_base + (size_t) 16 * Q4_SYCL_APF_QSTR + d_base),
            Q4_SYCL_APF_QSTR);

        Q4_UNROLL
        for (int m = 0; m < 4; ++m) {
            mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa0, fa1;
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc;

            mx::joint_matrix_fill(sg, acc, 0.0f);
            mx::joint_matrix_load(
                sg, fa0,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    ph_base + (size_t) (m * 8) * Q4_SYCL_APF_PSTR),
                Q4_SYCL_APF_PSTR);
            mx::joint_matrix_load(
                sg, fa1,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    ph_base + (size_t) (m * 8) * Q4_SYCL_APF_PSTR + 16),
                Q4_SYCL_APF_PSTR);
            mx::joint_matrix_mad(sg, acc, fa0, fb0, acc);
            mx::joint_matrix_mad(sg, acc, fa1, fb1, acc);
            mx::joint_matrix_store(
                sg, acc,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(wb), 16,
                mx::layout::row_major);
            sycl::group_barrier(sg);
            Q4_UNROLL
            for (int r_l = 0; r_l < 8; ++r_l) {
                o_reg[m][r_l] = o_reg[m][r_l] * row_a[m * 8 + r_l] + wb[r_l * 16 + ln] * (1.0f / 32768.0f);
            }
            sycl::group_barrier(sg);

            if constexpr (Q_SPLIT) {
                mx::joint_matrix_fill(sg, acc, 0.0f);
                mx::joint_matrix_load(
                    sg, fa0,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        pl_base + (size_t) (m * 8) * Q4_SYCL_APF_PSTR),
                    Q4_SYCL_APF_PSTR);
                mx::joint_matrix_load(
                    sg, fa1,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        pl_base + (size_t) (m * 8) * Q4_SYCL_APF_PSTR + 16),
                    Q4_SYCL_APF_PSTR);
                mx::joint_matrix_mad(sg, acc, fa0, fb0, acc);
                mx::joint_matrix_mad(sg, acc, fa1, fb1, acc);
                mx::joint_matrix_store(
                    sg, acc,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(wb),
                    16, mx::layout::row_major);
                sycl::group_barrier(sg);
                Q4_UNROLL
                for (int r_l = 0; r_l < 8; ++r_l) {
                    o_reg[m][r_l] += wb[r_l * 16 + ln] * (1.0f / (2048.0f * 32768.0f));
                }
                sycl::group_barrier(sg);
            }
        }

        if constexpr (Q_SPLIT) {
            if (kt == q4a_kv_f32) {
                q4_sync(it);
                xmx_apf_load_kv_row_f32_lo(KV_buf + (size_t) (tid >> 3) * Q4_SYCL_APF_QSTR, vr[tid >> 3], tid & 7);
                q4_sync(it);
                mx::joint_matrix_load(
                    sg, fb0,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        v_base + d_base),
                    Q4_SYCL_APF_QSTR);
                mx::joint_matrix_load(
                    sg, fb1,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        v_base + (size_t) 16 * Q4_SYCL_APF_QSTR + d_base),
                    Q4_SYCL_APF_QSTR);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major> fa0, fa1;
                    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc_vlo;
                    mx::joint_matrix_fill(sg, acc_vlo, 0.0f);
                    mx::joint_matrix_load(
                        sg, fa0,
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            ph_base + (size_t) (m * 8) * Q4_SYCL_APF_PSTR),
                        Q4_SYCL_APF_PSTR);
                    mx::joint_matrix_load(
                        sg, fa1,
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            ph_base + (size_t) (m * 8) * Q4_SYCL_APF_PSTR + 16),
                        Q4_SYCL_APF_PSTR);
                    mx::joint_matrix_mad(sg, acc_vlo, fa0, fb0, acc_vlo);
                    mx::joint_matrix_mad(sg, acc_vlo, fa1, fb1, acc_vlo);
                    mx::joint_matrix_store(
                        sg, acc_vlo,
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            wb),
                        16, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    Q4_UNROLL
                    for (int r_l = 0; r_l < 8; ++r_l) {
                        o_reg[m][r_l] += wb[r_l * 16 + ln] * (1.0f / (2048.0f * 32768.0f));
                    }
                    sycl::group_barrier(sg);
                }
            }
        }
    }
    q4_sync(it);
}

// Tiled causal XMX Flash Attention for batched prompt reading on Intel Xe2 (hd = 256, grp = 8, BQ = 4 -> 32 query rows,
// BK = 32 KV cells per tile, 16 sub-groups of 16 lanes). Both dense-causal and sparse QSA (4-token Union-of-Pools +
// causal tail) execute on the shared xmx_apf_tile with non-transposed col_major K, overlapped V+softmax, and
// single-pass F16 P when !Q_SPLIT (FP22 when Q_SPLIT for F32 KV).
template <bool Q_SPLIT>
inline void xmx_attn_pf_body(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    const q4_step & st = *a.seq.step;
    const int       t0 = it.bx() * Q4_SYCL_APF_BQ;
    if (t0 >= st.T) {
        return;
    }
    const int             g    = it.by();
    const int             tid  = it.tid();
    const int             sgi  = tid >> 4;
    const int             ln   = tid & 15;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint32_t        kt   = a.kv.kv_type;
    const float           ninf = q4k_ninf();

    constexpr size_t kv_halfs = (size_t) Q4_SYCL_APF_BK * Q4_SYCL_APF_QSTR;  // 32 * 264 = 8448 halfs
    unsigned char *  p        = lds;
    uint16_t *       Q_hi     = take32<uint16_t>(p, (size_t) Q4_SYCL_APF_BM * Q4_SYCL_APF_QSTR);
    uint16_t *       Q_lo     = Q_SPLIT ? take32<uint16_t>(p, (size_t) Q4_SYCL_APF_BM * Q4_SYCL_APF_QSTR) : nullptr;
    uint16_t *       KV_buf   = take32<uint16_t>(p, kv_halfs);
    uint16_t *       P_hi     = take32<uint16_t>(p, (size_t) Q4_SYCL_APF_BM * Q4_SYCL_APF_PSTR);
    uint16_t *       P_lo     = Q_SPLIT ? take32<uint16_t>(p, (size_t) Q4_SYCL_APF_BM * Q4_SYCL_APF_PSTR) : nullptr;
    float *          wbuf     = take32<float>(p, 16u * 128u);
    float *          wbuf_lo  = Q_SPLIT ? take32<float>(p, 16u * 128u) : nullptr;
    float *          row_m    = q4_lds_take<float>(p, Q4_SYCL_APF_BM);
    float *          row_l    = q4_lds_take<float>(p, Q4_SYCL_APF_BM);
    float *          row_a    = q4_lds_take<float>(p, Q4_SYCL_APF_BM);
    const uint8_t ** kr       = q4_lds_take<const uint8_t *>(p, Q4_SYCL_APF_BK);
    const uint8_t ** vr       = q4_lds_take<const uint8_t *>(p, Q4_SYCL_APF_BK);
    int32_t *        cpos     = q4_lds_take<int32_t>(p, Q4_SYCL_APF_BK * 3);
    int32_t *        qpos     = q4_lds_take<int32_t>(p, Q4_SYCL_APF_BQ * 3);
    int32_t *        qrank    = q4_lds_take<int32_t>(p, Q4_SYCL_APF_BQ);
    int32_t *        qnsel    = q4_lds_take<int32_t>(p, Q4_SYCL_APF_BQ);
    int32_t *        qtail0   = q4_lds_take<int32_t>(p, Q4_SYCL_APF_BQ);
    const int32_t ** qpl      = q4_lds_take<const int32_t *>(p, Q4_SYCL_APF_BQ);
    uint8_t *        umask    = q4_lds_take<uint8_t>(p, Q4_SYCL_APF_BK);
    int32_t *        flags    = q4_lds_take<int32_t>(p, 4);

    // Load Q[32][256] into Q_hi (+ Q_lo when Q_SPLIT): 8 threads per row, 32 floats per thread
    {
        const int  r   = tid >> 3;
        const int  b   = tid & 7;
        const int  q   = r >> 3;
        const int  h   = g * Q4_SYCL_APF_GRP + (r & 7);
        const int  t   = t0 + q;
        uint32_t * oh2 = reinterpret_cast<uint32_t *>(Q_hi + (size_t) r * Q4_SYCL_APF_QSTR + b * 32);
        uint32_t * ol2 = Q_SPLIT ? reinterpret_cast<uint32_t *>(Q_lo + (size_t) r * Q4_SYCL_APF_QSTR + b * 32) : nullptr;
        if (t < st.T) {
            const float * src = a.q + ((int64_t) t * a.nh + h) * Q4_SYCL_APF_HD + b * 32;
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const q4f_w4 u  = q4f_ld16(src + j * 4);
                const float  v0 = q4_as_f32(u.v[0]);
                const float  v1 = q4_as_f32(u.v[1]);
                const float  v2 = q4_as_f32(u.v[2]);
                const float  v3 = q4_as_f32(u.v[3]);
                if constexpr (Q_SPLIT) {
                    uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
                    xmx_split_f16(v0, h0, l0);
                    xmx_split_f16(v1, h1, l1);
                    xmx_split_f16(v2, h2, l2);
                    xmx_split_f16(v3, h3, l3);
                    oh2[2 * j + 0] = (uint32_t) h0 | ((uint32_t) h1 << 16);
                    oh2[2 * j + 1] = (uint32_t) h2 | ((uint32_t) h3 << 16);
                    ol2[2 * j + 0] = (uint32_t) l0 | ((uint32_t) l1 << 16);
                    ol2[2 * j + 1] = (uint32_t) l2 | ((uint32_t) l3 << 16);
                } else {
                    const uint32_t h0 = xmx_f32_to_f16(v0);
                    const uint32_t h1 = xmx_f32_to_f16(v1);
                    const uint32_t h2 = xmx_f32_to_f16(v2);
                    const uint32_t h3 = xmx_f32_to_f16(v3);
                    oh2[2 * j + 0]    = h0 | (h1 << 16);
                    oh2[2 * j + 1]    = h2 | (h3 << 16);
                }
            }
        } else {
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                oh2[j] = 0u;
                if constexpr (Q_SPLIT) {
                    ol2[j] = 0u;
                }
            }
        }
    }

    if (tid < Q4_SYCL_APF_BM) {
        row_m[tid] = ninf;
        row_l[tid] = 0.0f;
        row_a[tid] = 0.0f;
    }
    if (tid == 0) {
        int any_sp = 0;
        int r_max  = -1;
        Q4_UNROLL
        for (int q = 0; q < Q4_SYCL_APF_BQ; ++q) {
            const int t = t0 + q;
            if (t < st.T) {
                const int rk = st.n0 + t;
                qrank[q]     = rk;
                if (rk > r_max) {
                    r_max = rk;
                }
                if (a.kp == 0) {
                    const int32_t * pin = q4a_pin(a.seq) + (int64_t) t * 4;
                    qpos[q * 3 + 0]     = pin[0];
                    qpos[q * 3 + 1]     = pin[1];
                    qpos[q * 3 + 2]     = pin[2];
                    qnsel[q]            = 0;
                    qtail0[q]           = 1;
                    qpl[q]              = nullptr;
                } else {
                    const int n_s = a.n_sel[t];
                    const int nt  = (rk + 1) % a.kp;
                    qnsel[q]      = n_s;
                    qtail0[q]     = rk + 1 - nt;
                    qpl[q]        = a.pools + (int64_t) t * a.ld_pools;
                    if (n_s != (rk + 1) / a.kp) {
                        any_sp = 1;
                    }
                }
            } else {
                qrank[q]  = -1;
                qnsel[q]  = 0;
                qtail0[q] = 1;
                qpl[q]    = nullptr;
            }
        }
        flags[0] = any_sp;
        flags[1] = r_max;
    }
    q4_sync(it);

    const int any_sparse = flags[0];
    const int rank_max   = flags[1];
    if (rank_max < 0) {
        return;
    }

    float o_reg[4][8];
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        Q4_UNROLL
        for (int r_l = 0; r_l < 8; ++r_l) {
            o_reg[m][r_l] = 0.0f;
        }
    }

    if (!any_sparse) {
        for (int c0 = 0; c0 <= rank_max; c0 += Q4_SYCL_APF_BK) {
            const int nc = (rank_max + 1 - c0) < Q4_SYCL_APF_BK ? (rank_max + 1 - c0) : Q4_SYCL_APF_BK;
            if (tid < Q4_SYCL_APF_BK) {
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
            xmx_apf_tile<Q_SPLIT, 0>(it, sg, a, kt, nc, c0, Q_hi, Q_lo, KV_buf, P_hi, P_lo, wbuf, wbuf_lo, row_m, row_l,
                                     row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_reg);
        }
    } else {
        // 4-token Union-of-Pools Sparse QSA Attention (merges sorted pools[t] across BQ = 4 tokens into shared tiles)
        const int       kp      = a.kp;
        const int       mp      = Q4_SYCL_APF_BK / kp;
        int             sp_idx  = 0;
        const int       sp_nsel = (sgi == 0 && ln < Q4_SYCL_APF_BQ) ? qnsel[ln] : 0;
        const int32_t * sp_pl   = (sgi == 0 && ln < Q4_SYCL_APF_BQ) ? qpl[ln] : nullptr;

        for (;;) {
            if (sgi == 0) {
                int       p_cnt = 0;
                int       mp0   = -1;
                int       mp1   = -1;
                const int lb0   = ln / kp;
                const int lb1   = (ln + 16) / kp;
                for (int b = 0; b < mp; ++b) {
                    const int cand  = (ln < Q4_SYCL_APF_BQ && sp_idx < sp_nsel) ? sp_pl[sp_idx] : 0x7fffffff;
                    int       min_p = cand;
                    min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 1));
                    min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 2));
                    min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 4));
                    min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 8));
                    if (min_p == 0x7fffffff) {
                        break;
                    }
                    int m4 = (ln < Q4_SYCL_APF_BQ && cand == min_p) ? (1 << ln) : 0;
                    m4     = m4 | q4_shfl_xor(it, m4, 1);
                    m4     = m4 | q4_shfl_xor(it, m4, 2);
                    if (ln < Q4_SYCL_APF_BQ && cand == min_p) {
                        ++sp_idx;
                    }
                    if (lb0 == b) {
                        mp0 = min_p;
                    }
                    if (lb1 == b) {
                        mp1 = min_p;
                    }
                    if (ln == 0) {
                        umask[b] = (uint8_t) m4;
                    }
                    ++p_cnt;
                }
                if (ln == 0) {
                    flags[2] = p_cnt;
                }
                if (lb0 < p_cnt) {
                    const int cell0 = mp0 * kp + (ln - lb0 * kp);
                    kr[ln]          = q4a_k_row(a.kv, st.slot, cell0, g);
                    vr[ln]          = q4a_v_row(a.kv, st.slot, cell0, g);
                } else {
                    kr[ln] = nullptr;
                    vr[ln] = nullptr;
                }
                if (lb1 < p_cnt) {
                    const int cell1 = mp1 * kp + (ln + 16 - lb1 * kp);
                    kr[ln + 16]     = q4a_k_row(a.kv, st.slot, cell1, g);
                    vr[ln + 16]     = q4a_v_row(a.kv, st.slot, cell1, g);
                } else {
                    kr[ln + 16] = nullptr;
                    vr[ln + 16] = nullptr;
                }
            }
            q4_sync(it);
            const int p_cnt = flags[2];
            if (p_cnt == 0) {
                break;
            }
            xmx_apf_tile<Q_SPLIT, 1>(it, sg, a, kt, p_cnt * kp, 0, Q_hi, Q_lo, KV_buf, P_hi, P_lo, wbuf, wbuf_lo, row_m,
                                     row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_reg);
        }

        // Final causal tail across tokens with non-empty tail [qtail0[q] .. qrank[q]]
        int tail_lo = 0x7fffffff;
        int tail_hi = -1;
        Q4_UNROLL
        for (int q = 0; q < Q4_SYCL_APF_BQ; ++q) {
            if (qtail0[q] <= qrank[q]) {
                if (qtail0[q] < tail_lo) {
                    tail_lo = qtail0[q];
                }
                if (qrank[q] > tail_hi) {
                    tail_hi = qrank[q];
                }
            }
        }
        for (int tc0 = tail_lo; tc0 <= tail_hi; tc0 += Q4_SYCL_APF_BK) {
            const int nc = (tail_hi + 1 - tc0) < Q4_SYCL_APF_BK ? (tail_hi + 1 - tc0) : Q4_SYCL_APF_BK;
            if (tid < Q4_SYCL_APF_BK) {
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
            xmx_apf_tile<Q_SPLIT, 2>(it, sg, a, kt, nc, tc0, Q_hi, Q_lo, KV_buf, P_hi, P_lo, wbuf, wbuf_lo, row_m,
                                     row_l, row_a, kr, vr, cpos, qpos, qrank, qtail0, umask, o_reg);
        }
    }

    // 6. Finalize: att = o / l, out = att * sigmoid(gate) (coalesced across ln = 0..15)
    const int d_out = sgi * 16 + ln;
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        Q4_UNROLL
        for (int r_l = 0; r_l < 8; ++r_l) {
            const int r = m * 8 + r_l;
            const int q = r >> 3;
            const int t = t0 + q;
            if (t < st.T) {
                const int     h   = g * Q4_SYCL_APF_GRP + (r & 7);
                const int64_t off = ((int64_t) t * a.nh + h) * Q4_SYCL_APF_HD + d_out;
                const float   att = row_l[r] > 0.0f ? (o_reg[m][r_l] / row_l[r]) : 0.0f;
                if (a.pregate != nullptr) {
                    a.pregate[off] = att;
                }
                a.out[off] = att * q4x_sigmoid(a.gate[off]);
            }
        }
    }
}

}  // namespace q4s_xmx

template <int NT, uint32_t TYPE>
inline void q4s_xmx_body(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    const int col0 = it.by() * 64;
    const int ncol = a.T - col0 < 64 ? a.T - col0 : 64;
    q4s_xmx::xmx_tile_loop<NT, TYPE>(it, lds, a, q4d_expert(a.w, 0), it.bx() * 64, col0, ncol > 0 ? ncol : 0, false);
}

template <int NT, uint32_t TYPE>
inline void q4s_pf_xmx_body(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    const int ti = it.by();
    if (a.tiles == nullptr || ti >= a.n_tiles) {
        return;
    }
    const int e    = (int) a.tiles[3 * ti + 0];
    const int col0 = (int) a.tiles[3 * ti + 1];
    const int ncol = (int) a.tiles[3 * ti + 2];
    if (e < 0 || ncol <= 0 || ncol > 64) {
        return;
    }
    q4s_xmx::xmx_tile_loop<NT, TYPE>(it, lds, a, q4d_expert(a.w, e), it.bx() * 64, col0, ncol, true);
}

#endif  // Q4_SYCL_XMX && Q4_SYCL_SG == 16
