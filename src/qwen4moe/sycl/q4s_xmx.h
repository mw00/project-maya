// Project Maya - qwen4moe
//
// q4s_xmx.h - the Intel Xe2 matrix-unit (XMX) GEMMs (docs/qwen4moe/GPU_DESIGN.md 4.3, 4.7, 5.6): both the dense F16
// fast path (q4s_xmx_body) and the grouped MoE prefill GEMM (q4s_pf_xmx_body) on joint_matrix 8 x 16 x 16 FP16 -> FP32.
//
// Build rules (SYCL_TOOLCHAIN.md, "Limits"): 8 x 16 x 16 fp16 is Xe2's shape (bmg_g21, the B580). sycl/q4s_xmx.cpp is
// compiled with -DQ4_SYCL_XMX=1 and -fsycl-targets=intel_gpu_bmg_g21 when Q4_SYCL_TARGETS includes intel_gpu_bmg_g21,
// and linked beside the multi-target SYCL objects (spir64 + acm_g10 + bmg_g21) so Xe2 GPUs run native AOT XMX without
// compiling Xe2 matrix shapes for Xe-HPG.
//
// Tile: 16 sub-groups of 16 lanes (NT = 256); sub-group s computes 8 rows (s & 7) * 8 against 32 columns (s >> 3) * 32
// of a 64 x 64 tile, in K rounds of RK = 64 values (four 16-wide steps). Activations are staged with 16 consecutive
// lanes reading consecutive K elements of one column (coalesced), transposed into K-major SLM. 27.3 KiB SLM.

#pragma once

#include "../gpu/q4k_gemm.h"
#include "../gpu/q4k_pfil.h"

#define Q4_SYCL_XMX_RK 64
#define Q4_SYCL_XMX_WS (Q4_SYCL_XMX_RK + 8)
#define Q4_SYCL_XMX_XS (64 + 8)
#define Q4_SYCL_XMX_TILES 2

#if defined(Q4_SYCL_HAS_XMX) || defined(Q4_SYCL_XMX)
bool q4s_xmx_ready(sycl::queue & q);
void q4s_xmx_gemm(sycl::queue & q, const q4a_mm & a);
void q4s_xmx_pf_gemm(sycl::queue & q, const q4a_mm & a);
void q4s_xmx_check(sycl::queue & q);
#else
inline bool q4s_xmx_ready(sycl::queue &) { return false; }
inline void q4s_xmx_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_gemm: not built"); }
inline void q4s_xmx_pf_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_pf_gemm: not built"); }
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
    float *         cb  = q4_lds_take<float>(p, (size_t) 16 * 128);  // 2048 floats (>= 256 for scales)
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
        // Coalesced activation staging: 16 consecutive lanes read consecutive K values of one column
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
            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(buf), 16,
            mx::layout::row_major);
        sycl::group_barrier(sg);
        for (int o = ln; o < 128; o += 16) {
            const int c = ct + 16 * j + (o & 15);
            const int r = row0 + rt + (o >> 4);
            const int t = col0 + c;
            if (r < a.w.n_out && c < ncol && t < a.T && base != nullptr) {
                q4k_mm_store<TYPE>(a, r, t, buf[o] * (1.0f / cs[c]) * (1.0f / wr[rt + (o >> 4)]));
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
