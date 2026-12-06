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

#include "../gpu/q4a_hc.h"
#include "../gpu/q4k_gemm.h"
#include "../gpu/q4k_gemm_tc.h"
#include "../gpu/q4k_pf_tc.h"
#include "../gpu/q4k_pfil.h"

#define Q4_SYCL_XMX_RK 64
#define Q4_SYCL_XMX_WS (Q4_SYCL_XMX_RK + 8)
#define Q4_SYCL_XMX_XS (64 + 8)
#define Q4_SYCL_XMX_TILES 2

#define Q4_SYCL_TC_BM 128
#define Q4_SYCL_TC_BN 64
#define Q4_SYCL_TC_BK 64
#define Q4_SYCL_TC_STRA 72  // 64 + 8 halfs (144 B, 16-byte aligned, bank-conflict-free)
#define Q4_SYCL_TC_STRB 72  // 64 + 8 halfs (144 B, 16-byte aligned, bank-conflict-free)

#define Q4_SYCL_PF_BM 128
#define Q4_SYCL_PF_BN 64
#define Q4_SYCL_PF_BK 64
#define Q4_SYCL_PF_STR 72   // 64 + 8 halfs (144 B, bank-conflict-free)

#if defined(Q4_SYCL_HAS_XMX) || defined(Q4_SYCL_XMX)
bool   q4s_xmx_ready(sycl::queue & q);
void   q4s_xmx_gemm(sycl::queue & q, const q4a_mm & a);
void   q4s_xmx_pf_gemm(sycl::queue & q, const q4a_mm & a);
size_t q4s_xmx_gemm_tc_bytes(const q4a_mm & a, bool fp22);
void   q4s_xmx_gemm_tc(sycl::queue & q, const q4a_mm & a, void * scratch, size_t scratch_bytes, bool fp22, bool reuse_x = false);
size_t q4s_xmx_pf_tc_bytes(const q4a_mm & a);
void   q4s_xmx_pf_tc(sycl::queue & q, const q4a_mm & a, void * scratch, size_t scratch_bytes);
size_t q4s_xmx_hc_mix_tc_bytes(const q4a_hc_mix & a);
void   q4s_xmx_hc_mix_tc(sycl::queue & q, const q4a_hc_mix & a, void * scratch, size_t scratch_bytes);
void   q4s_xmx_check(sycl::queue & q);
#else
inline bool   q4s_xmx_ready(sycl::queue &) { return false; }
inline void   q4s_xmx_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_gemm: not built"); }
inline void   q4s_xmx_pf_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_pf_gemm: not built"); }
inline size_t q4s_xmx_gemm_tc_bytes(const q4a_mm &, bool) { return 0; }
inline void   q4s_xmx_gemm_tc(sycl::queue &, const q4a_mm &, void *, size_t, bool, bool = false) {
    throw q4::error("q4s_xmx_gemm_tc: not built");
}
inline size_t q4s_xmx_pf_tc_bytes(const q4a_mm &) { return 0; }
inline void   q4s_xmx_pf_tc(sycl::queue &, const q4a_mm &, void *, size_t) {
    throw q4::error("q4s_xmx_pf_tc: not built");
}
inline size_t q4s_xmx_hc_mix_tc_bytes(const q4a_hc_mix &) { return 0; }
inline void   q4s_xmx_hc_mix_tc(sycl::queue &, const q4a_hc_mix &, void *, size_t) {
    throw q4::error("q4s_xmx_hc_mix_tc: not built");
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
    int32_t          ldk;
    int32_t          is_f8;
};

// Pure F16 / FP22 128 x 64 BK=64 XMX GEMM: 16 sub-groups of 16 lanes (4 x 4 grid), each computing 32 x 16 (4 tiles
// of 8x16). F16 uses register-prefetched double-buffered SLM (1 barrier per 64 K) and coalesced 16-byte loads for both
// A and B.
template <bool FP22>
inline void xmx_hgemm_body(const q4_item & it, unsigned char * lds, const tc_gemm_args & a) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    const int row0 = it.bx() * Q4_SYCL_TC_BM;
    const int col0 = it.by() * Q4_SYCL_TC_BN;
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
    const int             ct   = sg_n * 16;
    const int             ldk  = a.ldk;

    unsigned char * p      = lds;
    uint16_t *      smA_0  = take32<uint16_t>(p, (size_t) Q4_SYCL_TC_BM * Q4_SYCL_TC_STRA);
    uint16_t *      smB_0  = take32<uint16_t>(p, (size_t) Q4_SYCL_TC_BK * Q4_SYCL_TC_STRB);
    uint16_t *      smA_1  = take32<uint16_t>(p, (size_t) Q4_SYCL_TC_BM * Q4_SYCL_TC_STRA);
    uint16_t *      smB_1  = take32<uint16_t>(p, (size_t) Q4_SYCL_TC_BK * Q4_SYCL_TC_STRB);

    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        frag_a;
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::row_major>       frag_b;
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc_hi[4];
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc_lo[FP22 ? 4 : 1];
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        mx::joint_matrix_fill(sg, acc_hi[m], 0.0f);
        if constexpr (FP22) {
            mx::joint_matrix_fill(sg, acc_lo[m], 0.0f);
        }
    }

    // smA [128 x 64]: 2 threads per row, 32 halfs (4 x 16 B) each
    const int  ar   = tid >> 1;
    const int  ak   = (tid & 1) * 32;
    const int  gr_a = row0 + ar;
    const bool a_ok = gr_a < a.n_rows;

    // smB [64 x 64] transposed from X[T, ldk]: 4 threads per column, 16 consecutive halfs (2 x 16 B) each
    const int  bc   = tid >> 2;
    const int  bk   = (tid & 3) * 16;
    const int  t_b  = col0 + bc;
    const bool b_ok = t_b < a.mm.T;

    auto fetch_a = [&](const uint16_t * src_base, int k0, q4f_w4 & v0, q4f_w4 & v1, q4f_w4 & v2, q4f_w4 & v3) {
        if (a_ok) {
            const uint16_t * sa = src_base + (int64_t) gr_a * ldk + k0 + ak;
            v0                  = q4f_ld16(sa);
            v1                  = q4f_ld16(sa + 8);
            v2                  = q4f_ld16(sa + 16);
            v3                  = q4f_ld16(sa + 24);
        } else {
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                v0.v[i] = 0u;
                v1.v[i] = 0u;
                v2.v[i] = 0u;
                v3.v[i] = 0u;
            }
        }
    };
    auto store_a = [&](uint16_t * dst_sm, const q4f_w4 & v0, const q4f_w4 & v1, const q4f_w4 & v2, const q4f_w4 & v3) {
        uint32_t * d32 = reinterpret_cast<uint32_t *>(dst_sm + (size_t) ar * Q4_SYCL_TC_STRA + ak);
        d32[0] = v0.v[0]; d32[1] = v0.v[1]; d32[2] = v0.v[2]; d32[3] = v0.v[3];
        d32[4] = v1.v[0]; d32[5] = v1.v[1]; d32[6] = v1.v[2]; d32[7] = v1.v[3];
        d32[8] = v2.v[0]; d32[9] = v2.v[1]; d32[10] = v2.v[2]; d32[11] = v2.v[3];
        d32[12] = v3.v[0]; d32[13] = v3.v[1]; d32[14] = v3.v[2]; d32[15] = v3.v[3];
    };
    auto fetch_b = [&](const uint16_t * src_base, int k0, q4f_w4 & v0, q4f_w4 & v1) {
        if (b_ok) {
            const uint16_t * sx = src_base + (int64_t) t_b * ldk + k0 + bk;
            v0                  = q4f_ld16(sx);
            v1                  = q4f_ld16(sx + 8);
        } else {
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                v0.v[i] = 0u;
                v1.v[i] = 0u;
            }
        }
    };
    auto store_b = [&](uint16_t * dst_sm, const q4f_w4 & v0, const q4f_w4 & v1) {
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            dst_sm[(size_t) (bk + 2 * j + 0) * Q4_SYCL_TC_STRB + bc]     = (uint16_t) (v0.v[j] & 0xFFFFu);
            dst_sm[(size_t) (bk + 2 * j + 1) * Q4_SYCL_TC_STRB + bc]     = (uint16_t) (v0.v[j] >> 16);
            dst_sm[(size_t) (bk + 8 + 2 * j + 0) * Q4_SYCL_TC_STRB + bc] = (uint16_t) (v1.v[j] & 0xFFFFu);
            dst_sm[(size_t) (bk + 8 + 2 * j + 1) * Q4_SYCL_TC_STRB + bc] = (uint16_t) (v1.v[j] >> 16);
        }
    };

    if constexpr (!FP22) {
        uint16_t * smA[2] = {smA_0, smA_1};
        uint16_t * smB[2] = {smB_0, smB_1};
        if (ldk > 0) {
            q4f_w4 a0, a1, a2, a3, b0, b1;
            fetch_a(a.w16, 0, a0, a1, a2, a3);
            fetch_b(a.x16, 0, b0, b1);
            store_a(smA[0], a0, a1, a2, a3);
            store_b(smB[0], b0, b1);
        }
        q4_sync(it);

        int stage = 0;
        for (int k0 = 0; k0 < ldk; k0 += Q4_SYCL_TC_BK) {
            const int next_k = k0 + Q4_SYCL_TC_BK;
            const int nxt    = stage ^ 1;
            q4f_w4    pa0, pa1, pa2, pa3, pb0, pb1;
            if (next_k < ldk) {
                fetch_a(a.w16, next_k, pa0, pa1, pa2, pa3);
                fetch_b(a.x16, next_k, pb0, pb1);
            }
            Q4_UNROLL
            for (int k = 0; k < Q4_SYCL_TC_BK; k += 16) {
                const half_t * xb = reinterpret_cast<const half_t *>(smB[stage] + (size_t) k * Q4_SYCL_TC_STRB + ct);
                mx::joint_matrix_load(
                    sg, frag_b,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(xb),
                    Q4_SYCL_TC_STRB);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    const half_t * wa =
                        reinterpret_cast<const half_t *>(smA[stage] + (size_t) (rt + 8 * m) * Q4_SYCL_TC_STRA + k);
                    mx::joint_matrix_load(
                        sg, frag_a,
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            wa),
                        Q4_SYCL_TC_STRA);
                    mx::joint_matrix_mad(sg, acc_hi[m], frag_a, frag_b, acc_hi[m]);
                }
            }
            if (next_k < ldk) {
                store_a(smA[nxt], pa0, pa1, pa2, pa3);
                store_b(smB[nxt], pb0, pb1);
                q4_sync(it);
            }
            stage = nxt;
        }
        q4_sync(it);
    } else {
        uint16_t * smA_hi = smA_0;
        uint16_t * smB_hi = smB_0;
        uint16_t * smA_lo = smA_1;
        uint16_t * smB_lo = smB_1;
        for (int k0 = 0; k0 < ldk; k0 += Q4_SYCL_TC_BK) {
            q4f_w4 a0, a1, a2, a3, b0, b1;
            fetch_a(a.w16, k0, a0, a1, a2, a3);
            store_a(smA_hi, a0, a1, a2, a3);
            fetch_a(a.w16_lo, k0, a0, a1, a2, a3);
            store_a(smA_lo, a0, a1, a2, a3);
            fetch_b(a.x16, k0, b0, b1);
            store_b(smB_hi, b0, b1);
            fetch_b(a.x16_lo, k0, b0, b1);
            store_b(smB_lo, b0, b1);
            q4_sync(it);

            Q4_UNROLL
            for (int k = 0; k < Q4_SYCL_TC_BK; k += 16) {
                const half_t * xb = reinterpret_cast<const half_t *>(smB_hi + (size_t) k * Q4_SYCL_TC_STRB + ct);
                mx::joint_matrix_load(
                    sg, frag_b,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(xb),
                    Q4_SYCL_TC_STRB);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    const half_t * wa =
                        reinterpret_cast<const half_t *>(smA_hi + (size_t) (rt + 8 * m) * Q4_SYCL_TC_STRA + k);
                    mx::joint_matrix_load(
                        sg, frag_a,
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            wa),
                        Q4_SYCL_TC_STRA);
                    mx::joint_matrix_mad(sg, acc_hi[m], frag_a, frag_b, acc_hi[m]);
                    const half_t * wal =
                        reinterpret_cast<const half_t *>(smA_lo + (size_t) (rt + 8 * m) * Q4_SYCL_TC_STRA + k);
                    mx::joint_matrix_load(
                        sg, frag_a,
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            wal),
                        Q4_SYCL_TC_STRA);
                    mx::joint_matrix_mad(sg, acc_lo[m], frag_a, frag_b, acc_lo[m]);
                }
                const half_t * xbl = reinterpret_cast<const half_t *>(smB_lo + (size_t) k * Q4_SYCL_TC_STRB + ct);
                mx::joint_matrix_load(
                    sg, frag_b,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        xbl),
                    Q4_SYCL_TC_STRB);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    const half_t * wa =
                        reinterpret_cast<const half_t *>(smA_hi + (size_t) (rt + 8 * m) * Q4_SYCL_TC_STRA + k);
                    mx::joint_matrix_load(
                        sg, frag_a,
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            wa),
                        Q4_SYCL_TC_STRA);
                    mx::joint_matrix_mad(sg, acc_lo[m], frag_a, frag_b, acc_lo[m]);
                }
            }
            q4_sync(it);
        }
    }

    // Coalesced epilogue: reuse SLM as col-major float scratch (16 * 128 floats = 8 KiB per buffer)
    float *    buf    = reinterpret_cast<float *>(lds) + (size_t) sgi * 128;
    float *    buf_lo = FP22 ? (reinterpret_cast<float *>(lds) + (size_t) (16 * 128 + sgi * 128)) : nullptr;
    const bool is_f8  = a.is_f8 != 0;
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        mx::joint_matrix_store(
            sg, acc_hi[m],
            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(buf), 8,
            mx::layout::col_major);
        if constexpr (FP22) {
            mx::joint_matrix_store(
                sg, acc_lo[m],
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(buf_lo),
                8, mx::layout::col_major);
        }
        sycl::group_barrier(sg);
        const int   r_l = ln & 7;
        const int   gr  = row0 + rt + 8 * m + r_l;
        const float iwr = gr < a.n_rows ? a.inv_wr[gr] : 0.0f;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int c_l = 2 * k + (ln >> 3);
            const int t   = col0 + ct + c_l;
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

// Grouped MoE 128 x 64 BK=64 XMX kernel with pre-converted X_f16, single-pass superblock bounds, and coalesced stores.
template <uint32_t TYPE>
inline void xmx_pf_tc_body(const q4_item & it, unsigned char * lds, const q4a_pf_tc & a) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    const int ti = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles) {
        return;
    }
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || ncol <= 0 || ncol > Q4_SYCL_PF_BN) {
        return;
    }
    const uint8_t * base = q4d_expert(a.mm.w, e);
    const int       row0 = it.bx() * Q4_SYCL_PF_BM;
    if (base == nullptr || row0 >= a.mm.w.n_out) {
        return;
    }

    const int             tid  = it.tid();
    const int             sgi  = tid >> 4;
    const int             ln   = tid & 15;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int             sg_m = sgi & 3;
    const int             sg_n = sgi >> 2;
    const int             rt   = sg_m * 32;
    const int             ct   = sg_n * 16;
    const int             n    = a.mm.w.n_in;
    const int             ldk  = a.ldk;

    unsigned char * p       = lds;
    uint16_t *      smA     = take32<uint16_t>(p, (size_t) Q4_SYCL_PF_BM * Q4_SYCL_PF_STR);
    uint16_t *      smB     = take32<uint16_t>(p, (size_t) Q4_SYCL_PF_BK * Q4_SYCL_PF_STR);
    float *         wr      = q4_lds_take<float>(p, Q4_SYCL_PF_BM);
    float *         inv_wr  = q4_lds_take<float>(p, Q4_SYCL_PF_BM);
    float *         col_inv = q4_lds_take<float>(p, Q4_SYCL_PF_BN);
    int32_t *       col_idx = q4_lds_take<int32_t>(p, Q4_SYCL_PF_BN);

    if (tid < Q4_SYCL_PF_BM) {
        const int gr = row0 + tid;
        if (gr < a.mm.w.n_out) {
            const uint8_t * row = base + (uint64_t) gr * a.mm.w.row_bytes;
            if constexpr (TYPE == q4::T_F16) {
                wr[tid]     = 1.0f;
                inv_wr[tid] = 1.0f;
            } else {
                float amax = 0.0f;
                if constexpr (q4k_pftc_has_fast_bound<TYPE>) {
                    amax = q4k_pftc_fast_bound<TYPE>(row, n);
                } else {
                    amax = q4k_row_absmax4<TYPE>(row, 0, n);
                }
                const int ex = q4k_f16_expo(amax);
                wr[tid]      = q4k_pow2(-ex);
                inv_wr[tid]  = q4k_pow2(ex);
            }
        } else {
            wr[tid]     = 1.0f;
            inv_wr[tid] = 1.0f;
        }
    }
    if (tid < Q4_SYCL_PF_BN) {
        const int t = col0 + tid;
        if (tid < ncol && t < a.mm.T) {
            const int ct_i = q4k_mm_col(a.mm, t);
            col_idx[tid]   = ct_i;
            col_inv[tid]   = a.inv_cs[ct_i];
        } else {
            col_idx[tid] = -1;
            col_inv[tid] = 0.0f;
        }
    }
    q4_sync(it);

    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        frag_a;
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::row_major>       frag_b;
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc[4];
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        mx::joint_matrix_fill(sg, acc[m], 0.0f);
    }

    const int       r_l  = tid >> 1;          // 0..127
    const int       half = tid & 1;           // 0 or 1
    const int       gr_w = row0 + r_l;
    const uint8_t * wrow = gr_w < a.mm.w.n_out ? (base + (uint64_t) gr_w * a.mm.w.row_bytes) : nullptr;
    const float     ws_l = wr[r_l];

    for (int k0 = 0; k0 < n; k0 += Q4_SYCL_PF_BK) {
        // 2 threads per weight row decode 32 values straight into smA[128][72]
        uint16_t * dst_a = smA + (size_t) r_l * Q4_SYCL_PF_STR + half * 32;
        if (wrow != nullptr && k0 + half * 32 < n) {
            q4k_pftc_decode32<TYPE>(wrow, k0 + half * 32, n, ws_l, dst_a);
        } else {
            uint32_t * d32 = reinterpret_cast<uint32_t *>(dst_a);
            Q4_UNROLL
            for (int i = 0; i < 16; ++i) {
                d32[i] = 0u;
            }
        }

        // Coalesced gather of X_f16[col_idx[c], k0..k0+63] into smB[64][72] (K-major)
        Q4_UNROLL
        for (int c = sgi; c < Q4_SYCL_PF_BN; c += 16) {
            const int ci = col_idx[c];
            if (ci >= 0) {
                const uint16_t * sx = a.x16 + (int64_t) ci * ldk + k0;
                smB[(size_t) (ln + 0) * Q4_SYCL_PF_STR + c]  = sx[ln + 0];
                smB[(size_t) (ln + 16) * Q4_SYCL_PF_STR + c] = sx[ln + 16];
                smB[(size_t) (ln + 32) * Q4_SYCL_PF_STR + c] = sx[ln + 32];
                smB[(size_t) (ln + 48) * Q4_SYCL_PF_STR + c] = sx[ln + 48];
            } else {
                smB[(size_t) (ln + 0) * Q4_SYCL_PF_STR + c]  = 0;
                smB[(size_t) (ln + 16) * Q4_SYCL_PF_STR + c] = 0;
                smB[(size_t) (ln + 32) * Q4_SYCL_PF_STR + c] = 0;
                smB[(size_t) (ln + 48) * Q4_SYCL_PF_STR + c] = 0;
            }
        }
        q4_sync(it);

        const int nr = (n - k0 < Q4_SYCL_PF_BK) ? (n - k0) : Q4_SYCL_PF_BK;
        for (int k = 0; k < nr; k += 16) {
            const half_t * xb = reinterpret_cast<const half_t *>(smB + (size_t) k * Q4_SYCL_PF_STR + ct);
            mx::joint_matrix_load(
                sg, frag_b,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(xb),
                Q4_SYCL_PF_STR);
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const half_t * wa =
                    reinterpret_cast<const half_t *>(smA + (size_t) (rt + 8 * m) * Q4_SYCL_PF_STR + k);
                mx::joint_matrix_load(
                    sg, frag_a,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(wa),
                    Q4_SYCL_PF_STR);
                mx::joint_matrix_mad(sg, acc[m], frag_a, frag_b, acc[m]);
            }
        }
        q4_sync(it);
    }

    // Coalesced epilogue reusing smA as col-major float scratch (16 * 128 floats = 8 KiB)
    float *    buf   = reinterpret_cast<float *>(smA) + (size_t) sgi * 128;
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        mx::joint_matrix_store(
            sg, acc[m],
            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(buf), 8,
            mx::layout::col_major);
        sycl::group_barrier(sg);
        const int   r_loc = rt + 8 * m + (ln & 7);
        const int   gr    = row0 + r_loc;
        const float iwr   = inv_wr[r_loc];
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int c_l = 2 * k + (ln >> 3);
            const int c   = ct + c_l;
            const int t   = col0 + c;
            if (gr < a.mm.w.n_out && c < ncol && t < a.mm.T) {
                q4k_tc_store(a.mm, gr, t, buf[c_l * 8 + (ln & 7)] * iwr * col_inv[c], is_f8);
            }
        }
        sycl::group_barrier(sg);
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
