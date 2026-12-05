// Project Maya - qwen4moe
//
// q4s_xmx.h - the Intel Xe2 matrix-unit (XMX) GEMM (docs/qwen4moe/GPU_DESIGN.md 4.3, 5.6): the F16 fast path of
// gpu/q4k_gemm.h with the 8 x 16 x 16 inner product on joint_matrix instead of FP32 multiplies. The staging, the
// per-row and per-column power-of-two scales and the epilogue are q4k_gemm_f16's, so the bar is the same: F(2e-3)
// against the canonical path.
//
// Build rules (SYCL_TOOLCHAIN.md, "Limits"): 8 x 16 x 16 fp16 is Xe2's shape (bmg_g21, the B580). IGC reports an
// internal compiler error for it when the same build also names intel_gpu_acm_g10 (Xe-HPG has 8 x 8 x 16), and a build
// with spir64 in its target list does not compile it either. It is therefore AOT only, and this header's body is part
// of the build only when the build says so (-DQ4_SYCL_XMX: an all-AOT build for intel_gpu_bmg_g21 with no spir64,
// 4.3). Every other build - this workspace's compile gate, a spir64 JIT, an AMD or an NVIDIA target - compiles and
// runs the F16 twin of q4k_gemm.h instead (q4k_gemm_f16), which is the path the bars are measured on, so no target is
// left without a GEMM.
//
// Tile: a work-group of 16 sub-groups of 16 lanes; sub-group s computes the 8 rows of row tile (s & 7) against the 32
// columns of column tiles (s >> 3) * 2 and + 1 of the design's 64 row x 64 column tile. K in rounds of RK = 64 values,
// four 16-wide steps. Group-local memory: 64 weight rows of (RK + 8) F16, the round's activations K-major with a
// 72-value stride (so a joint_matrix B tile is 16 x 16 row major), the two scale arrays and the sub-groups' results.
// 35.3 KiB.
//
// Specification: llama.cpp PR #33626 (MIT) - the shapes and the per-column scaling are 4.3's; the tile and the staging
// are this engine's. The code here is written for this engine.

#pragma once

#include "../gpu/q4k_gemm.h"

// values of K per round, the strides of the two staged tiles (F16), and the number of 8 x 16 tiles a sub-group does
#define Q4_SYCL_XMX_RK 64
#define Q4_SYCL_XMX_WS (Q4_SYCL_XMX_RK + 8)  // a weight row's stride
#define Q4_SYCL_XMX_XS (64 + 8)              // one K-major row of the round holds the tile's 64 columns
#define Q4_SYCL_XMX_TILES 2

#if defined(Q4_SYCL_XMX)

#    include <sycl/ext/oneapi/matrix/matrix.hpp>

// group-local memory at a 32-byte boundary (joint_matrix_load reads its rows aligned)
namespace q4s_xmx {
template <class T>
inline T * take32(unsigned char *& p, size_t n) {
    uintptr_t a = (uintptr_t) p;
    a           = (a + 31u) & ~(uintptr_t) 31u;
    T * r       = reinterpret_cast<T *>(a);
    p           = reinterpret_cast<unsigned char *>(a) + ((n * sizeof(T) + 31u) & ~(size_t) 31u);
    return r;
}
}  // namespace q4s_xmx

template <int NT, uint32_t TYPE>
void q4s_xmx_body(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(Q4_SYCL_SG == 16, "q4s_xmx_body: sub-groups of 16 lanes (sgi = tid / 16, lane = tid % 16)");
    static_assert(NT == 256, "q4s_xmx_body: 16 sub-groups of 16 lanes");
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;
    const int       tid  = it.tid();
    const int       n    = a.w.n_in;
    const uint8_t * base = q4d_expert(a.w, 0);
    unsigned char * p    = lds;
    uint16_t * ws = q4s_xmx::take32<uint16_t>(p, (size_t) 64 * Q4_SYCL_XMX_WS);              // 64 weight rows
    uint16_t * xs = q4s_xmx::take32<uint16_t>(p, (size_t) Q4_SYCL_XMX_RK * Q4_SYCL_XMX_XS);   // the round, K-major
    float *    cs = q4_lds_take<float>(p, 64);                                               // 2^-e of each column
    float *    wr = q4_lds_take<float>(p, 64);                                               // 2^-e of each row
    float *    cb = q4_lds_take<float>(p, (size_t) 16 * Q4_SYCL_XMX_TILES * 128);             // the sub-groups' results
    // the scales of the tile, as q4k_gemm_f16 computes them (cb is free until the epilogue: the partial maxima)
    q4k_gemm_scales<TYPE>(it, a, base, cs, wr, cb);
    const int            sgi = tid / 16;  // this lane's sub-group
    const sycl::sub_group sg = it.ndi.get_sub_group();
    const int            rt  = (sgi & 7) * 8;    // this sub-group's first row of the tile
    const int            ct  = (sgi >> 3) * 32;  // its first column (two 16-wide tiles)
    // the group type comes first: DPC++'s joint_matrix is <Group, T, use, Rows, Cols, layout> (matrix-unified.hpp)
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        frag_a;
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::row_major>       frag_b;
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> frag_c[Q4_SYCL_XMX_TILES];
    // joint_matrix's constructor initialises nothing: the accumulators start at zero here
    Q4_UNROLL
    for (int j = 0; j < Q4_SYCL_XMX_TILES; ++j) {
        mx::joint_matrix_fill(sg, frag_c[j], 0.0f);
    }
    for (int k0 = 0; k0 < n; k0 += Q4_SYCL_XMX_RK) {
        const int nr = (n - k0 < Q4_SYCL_XMX_RK) ? n - k0 : Q4_SYCL_XMX_RK;
        const int r16 = (nr + 15) & ~15;  // the K steps go in 16s: [nr, r16) is zeroed, not left from the last round
        {
            const int  r   = tid / 4;
            const int  gr  = it.bx() * 64 + r;
            const int  q   = tid % 4;
            const int  per = nr / 4;
            uint16_t * dst = ws + (size_t) r * Q4_SYCL_XMX_WS;
            if (gr < a.w.n_out && base != nullptr) {
                // k0 + q * per ..: the decoder indexes the row's blocks by the absolute element index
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
        // the activations, K-major: value k of column c of the tile at xs[k * XS + c]
        for (int idx = tid; idx < nr * 64; idx += NT) {
            const int     k   = idx / 64;
            const int     c   = idx % 64;
            const int     t   = it.by() * 64 + c;
            const float * src = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx + k0;
            xs[(size_t) k * Q4_SYCL_XMX_XS + c] = q4_f32_to_f16(t < a.T ? src[k] * cs[c] : 0.0f);
        }
        for (int idx = nr * 64 + tid; idx < r16 * 64; idx += NT) {
            xs[(size_t) (idx / 64) * Q4_SYCL_XMX_XS + idx % 64] = 0;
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
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        xb),
                    Q4_SYCL_XMX_XS);
                mx::joint_matrix_mad(sg, frag_c[j], frag_a, frag_b, frag_c[j]);
            }
        }
        q4_sync(it);  // the next round overwrites the tiles
    }
    const int lane = tid % 16;
    Q4_UNROLL
    for (int j = 0; j < Q4_SYCL_XMX_TILES; ++j) {
        float * buf = cb + (size_t) (sgi * Q4_SYCL_XMX_TILES + j) * 128;
        mx::joint_matrix_store(
            sg, frag_c[j],
            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(buf), 16,
            mx::layout::row_major);
        q4_sync(it);
        for (int o = lane; o < 128; o += 16) {
            const int r = it.bx() * 64 + rt + o / 16;
            const int t = it.by() * 64 + ct + 16 * j + o % 16;
            if (r < a.w.n_out && t < a.T && base != nullptr) {
                q4k_mm_store<TYPE>(a, r, t, buf[o] * (1.0f / cs[ct + 16 * j + o % 16]) * (1.0f / wr[rt + o / 16]));
            }
        }
        q4_sync(it);
    }
}

#endif  // Q4_SYCL_XMX
