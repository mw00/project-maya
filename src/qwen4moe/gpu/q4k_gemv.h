// Project Maya - qwen4moe
//
// q4k_gemv.h - the GEMV kernels, T = 1 to 8 columns (docs/qwen4moe/GPU_DESIGN.md 4.2; the argument struct q4a_mm is in
// gpu/q4a_mm.h): y[t][r] = epilogue(row r of w . x[t]) for the T columns t of x.
//
//   q4k_gemv<NT, TYPE, TC>      the canonical path: weights decoded in registers by G2's decoders (q4d<TYPE>, gpu/
//                               q4k_decode.h), FP32 products, the canonical dot order of 5.3. The 16-group g of a
//                               work-group owns row r = (NT / 16) * bx + g; lane l walks the segments s = l, l + 16, ...
//                               of Lr = q4_seg_len(n_in) values (a segment never crosses a block), decodes the Lr
//                               values of segment s and, for each column, runs one q4_fma per value in increasing order
//                               into the column's own accumulator; then q4_sum16 per column, the epilogue in the
//                               reference's order, and lane t stores column t. Bit for bit q4c_gemv_row (q4_canon.h)
//                               at every sub-group width and on every backend (class B).
//   q4k_quant_q8<NT>            the activations of the fast path, once per step: one 16-group per block of 32 values,
//                               int8 codes q = rint(x * 127 / max|x|) with the FP32 scale d = max|x| / 127 and the
//                               integer sum of the codes (exact, held in a float); row layout below (q4_q8_row_floats).
//   q4k_gemv_q8<NT, TYPE, TC>   the fast path (repeatable off): integer codes of the weights (q4q<TYPE> below, per
//                               32 values: eight packed int8 words, one or two scales, an optional offset) against the
//                               int8 activations through q4_dp4a. Not bit-exact; the bar of 4.2:
//                               |y - y_canon| <= 2^-7 * sum_i |w_i| * m_b(i) + 1e-6 * sum_i |w_i x_i| (m_b: max |x| of
//                               the block of x_i). Types: Q4_WQ8TYPES; the others take the canonical path.
//
// TC is T rounded up to 1, 2, 4 or 8: the extra columns are computed (they read the last column's x) and not stored.
// Grid (ceil(n_out / (NT / 16)), 1, 1), NT = 256: 16 rows per work-group; no group-local memory (x is read through the
// cache). The weight is a 2-D view (q4d_expert(w, 0); an absent expert 0 leaves y unwritten).
//
// Columns: column t reads x row ct = cols[t] (cols set) or t, and writes y row ct. Epilogues (q4a_mm::epi), on the dot
// v of row r, after the per-tensor scale of an F8_E4M3 weight (v * w.scale):
//   q4_epi_none            y = v
//   q4_epi_scale           y = v * alpha
//   q4_epi_col             y = v * col_scale[t] (the shared expert's sigmoid gate; t the launch column, as q4a_mm.h)
//   q4_epi_scale_silu_lo   rows < n_lo: y = q4x_silu(v * alpha); rows >= n_lo: v * alpha, into y2 row ct at column
//                          r - n_lo when y2 is set (the HC inject), else into y
//
// Specification: every projection is ggml_mul_mat of the weight with FP32 activations (llama.cpp PR #33626,
// build_lora_mm, graph.cpp:1908); the epilogues are the graph's next ops (qwen4exp.cpp:384-393, :1271). The code here
// is written for this engine.

#pragma once

#include "q4k_decode.h"

#include <cstdint>
#include <string>

// the weight types of the fast path (the integer decoders q4q<TYPE> below)
#define Q4_WQ8TYPES(X) X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS) X(IQ2_XXS) X(IQ1_S) X(Q4_0) X(IQ4_NL)

// the work-group size of every GEMV and quant_q8 launch (rule R4: the launchers launch exactly NT threads)
#define Q4_GEMV_NT 256

// floats of one q8 activation row of n values (n a multiple of 32): n int8 codes (n / 4 words), then n / 32 FP32
// scales, then n / 32 FP32 sums of the codes (integers, exact)
Q4_HD int64_t q4_q8_row_floats(int64_t n) {
    return n / 4 + 2 * (n / 32);
}

// TC of a launch of T columns: 1, 2, 4 or 8
Q4_HD int q4_gemv_tc(int T) {
    return T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
}

// ----------------------------------------------------------------------------------------------------------------
// the epilogue (both paths): v is the dot of row r with column t (t < a.T)

template <uint32_t TYPE>
Q4_DEV void q4k_mm_store(const q4a_mm & a, int r, int t, float v) {
    const int ct = a.cols != nullptr ? a.cols[t] : t;
    if (TYPE == q4::T_F8_E4M3) {
        v = v * a.w.scale;
    }
    if (a.epi == q4_epi_scale) {
        v = v * a.alpha;
    } else if (a.epi == q4_epi_col) {
        v = v * a.col_scale[t];
    } else if (a.epi == q4_epi_scale_silu_lo) {
        v = v * a.alpha;
        if (r < a.n_lo) {
            v = q4x_silu(v);
        } else if (a.y2 != nullptr) {
            a.y2[(int64_t) ct * a.ldy2 + (r - a.n_lo)] = v;
            return;
        }
    }
    a.y[(int64_t) ct * a.ldy + r] = v;
}

// the x row of column t of a launch (t >= T: the last column's, computed and not stored)
Q4_DEV int q4k_mm_col(const q4a_mm & a, int t) {
    const int tt = t < a.T ? t : a.T - 1;
    return a.cols != nullptr ? a.cols[tt] : tt;
}

// ----------------------------------------------------------------------------------------------------------------
// the canonical path

// the smallest segment length a row of whole blocks of QK values can have: q4_seg_len(QK)
template <int QK> struct q4k_min_seg {
    static constexpr int L = QK >= 512 ? 32 : QK >= 256 ? 16 : QK >= 128 ? 8 : QK >= 64 ? 4 : QK >= 32 ? 2 : 1;
};

// Lane l's part of the canonical dot of one row with TC columns, segments of L values (L = q4_seg_len(n), at least
// CH), decoded CH values at a time: CH = 32 for rows of 512 values or more (L = 32), else the smallest segment of the
// type's blocks (one body for every shorter length; how many values one decoder call returns does not change them).
// The last segment of an element-type row ends at n: when fewer than CH values are left (CH = 32, n % 32 != 0), they
// are decoded one value at a time, in order, as q4k_decode_row does.
template <uint32_t TYPE, int TC, int CH>
Q4_DEV void q4k_gemv_dot(const q4_item & it, const uint8_t * row, int n, int L, const float * const (&x)[TC],
                         float (&acc)[TC]) {
    using D        = q4d<TYPE>;
    const int nseg = (n + L - 1) / L;
    for (int s = q4_lane16(it); s < nseg; s += 16) {
        const int e0 = s * L;
        const int e1 = e0 + L < n ? e0 + L : n;
        if (CH > 1 && D::QK == 1 && e1 - e0 < CH) {  // the short tail of an element-type row
            for (int e = e0; e < e1; ++e) {
                float v1[1];
                D::template run<1>(row + (uint64_t) e * D::BYTES, 0, v1);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    acc[t] = q4_fma(v1[0], x[t][e], acc[t]);
                }
            }
            continue;
        }
        for (int e = e0; e < e1; e += CH) {
            float v[CH];
            D::template run<CH>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < CH; ++j) {
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    acc[t] = q4_fma(v[j], x[t][e + j], acc[t]);
                }
            }
        }
    }
}

#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
// The element types (F32, F16, BF16) with segments of 32 values, loaded 16 bytes at a time: the products and their
// order are q4k_gemv_dot's (one q4_fma chain a column over the lane's segments, in increasing element order), only the
// loads differ - q4d's run reads a value a byte at a time, which leaves a 16-lane group waiting on 64 to 128 loads per
// segment (a 8192 x 256 F16 matrix: 78 us for 4 MB). The caller checks that n is a multiple of 32 and that the row and
// every column of x start 16-byte aligned.
template <uint32_t TYPE>
constexpr bool q4k_gemv_vec_type = TYPE == q4::T_F32 || TYPE == q4::T_F16 || TYPE == q4::T_BF16;

template <uint32_t TYPE> Q4_DEV void q4k_gemv_vec_load(const uint8_t * row, int e0, float (&v)[32]) {
    if (TYPE == q4::T_F32) {
        const float4 * p = reinterpret_cast<const float4 *>(row + 4 * (int64_t) e0);
        Q4_UNROLL
        for (int q = 0; q < 8; ++q) {
            const float4 f = p[q];
            v[4 * q]       = f.x;
            v[4 * q + 1]   = f.y;
            v[4 * q + 2]   = f.z;
            v[4 * q + 3]   = f.w;
        }
    } else {
        const uint4 * p = reinterpret_cast<const uint4 *>(row + 2 * (int64_t) e0);
        Q4_UNROLL
        for (int q = 0; q < 4; ++q) {
            const uint4    u    = p[q];
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {  // little endian: the lower half is the earlier value
                if (TYPE == q4::T_F16) {
                    v[8 * q + 2 * k]     = q4d_f16(w[k] & 0xffffu);
                    v[8 * q + 2 * k + 1] = q4d_f16(w[k] >> 16);
                } else {
                    v[8 * q + 2 * k]     = q4_as_f32(w[k] << 16);
                    v[8 * q + 2 * k + 1] = q4_as_f32(w[k] & 0xffff0000u);
                }
            }
        }
    }
}

template <uint32_t TYPE, int TC>
Q4_DEV void q4k_gemv_dot_vec(const q4_item & it, const uint8_t * row, int n, const float * const (&x)[TC],
                             float (&acc)[TC]) {
    const int nseg = n / 32;
    for (int s = q4_lane16(it); s < nseg; s += 16) {
        const int e0 = s * 32;
        float     v[32];
        q4k_gemv_vec_load<TYPE>(row, e0, v);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float4 * xp = reinterpret_cast<const float4 *>(x[t] + e0);
            Q4_UNROLL
            for (int q = 0; q < 8; ++q) {
                const float4 xv = xp[q];
                acc[t]          = q4_fma(v[4 * q], xv.x, acc[t]);
                acc[t]          = q4_fma(v[4 * q + 1], xv.y, acc[t]);
                acc[t]          = q4_fma(v[4 * q + 2], xv.z, acc[t]);
                acc[t]          = q4_fma(v[4 * q + 3], xv.w, acc[t]);
            }
        }
    }
}

// The element types' GEMV for few rows (q4g_gemv picks it below 4096 rows): NT / 16 rows a work-group, each row's
// 16-lane group running the canonical chains (q4k_gemv_dot's products in its order: lane l's segments of 32, in
// increasing order, across the chunks), over its rows and the T columns of x staged in group memory C inputs at a
// time (C a multiple of 512: every lane's segments of a chunk lie in it) by every thread of the work-group with
// 16-byte loads. A lane of the plain kernel waits on its segments one after another - n / 512 loads in a row, which
// a matrix of 4 or 256 rows over 8192 inputs (the hyper-connections' projections) cannot hide behind other rows;
// here a chunk's loads are all in flight at once. Group memory: TC * C floats, then NT / 16 rows of C values.
// The caller checks what q4k_gemv_dot_vec needs (n a multiple of 32, at least 512, the row and every column of x
// 16-byte aligned) and that the rows' byte length is a multiple of 16.
// 16 bytes from global to group memory: an asynchronous copy where the device has them (sm_80 on: cp.async, many in
// flight a thread), a load and a store elsewhere; q4k_cp_wait waits for the thread's copies (a barrier follows)
Q4_DEV void q4k_cp16(void * lds_dst, const void * src) {
#    if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned d = (unsigned) __cvta_generic_to_shared(lds_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
#    else
    *reinterpret_cast<uint4 *>(lds_dst) = *reinterpret_cast<const uint4 *>(src);
#    endif
}

Q4_DEV void q4k_cp_wait() {
#    if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::);
#    endif
}

template <int NT, uint32_t TYPE, int TC>
Q4_DEV void q4k_gemv_lds(const q4_item & it, unsigned char * lds, const q4a_mm & a, int C) {
    static_assert(q4k_gemv_vec_type<TYPE>, "q4k_gemv_lds: the element types");
    constexpr int R   = NT / 16;
    constexpr int EB  = TYPE == q4::T_F32 ? 4 : 2;
    constexpr int SWB = 32 * EB + 16;  // a segment's weights in group memory, 16 bytes of padding after them
    constexpr int SXF = 36;            // a segment's inputs, 4 floats of padding (the lanes' reads 16 apart: no bank
                                       // conflicts)
    constexpr int UPS = 32 * EB / 16;  // 16-byte units of a segment's weights
    const int     nsc = C / 32;        // segments a chunk
    float *       xs  = reinterpret_cast<float *>(lds);                                  // [TC][nsc][SXF]
    uint8_t *     ws  = lds + (size_t) TC * (size_t) nsc * SXF * 4u;                    // [R][nsc][SWB]
    const int     tid = it.tid();
    const int     g   = q4_group16(it), l = q4_lane16(it);
    const int     r0  = it.bx() * R;
    const int     n   = a.w.n_in;
    const bool    live = r0 + g < a.w.n_out;
    const float * x[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        x[t] = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx;
    }
    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int c0 = 0; c0 < n; c0 += C) {
        const int cn = n - c0 < C ? n - c0 : C;
        const int ns = cn / 32;
        q4_sync(it);  // (the chunk before is read)
        for (int row = 0; row < R; ++row) {
            if (r0 + row >= a.w.n_out) {
                break;
            }
            const uint8_t * src = a.w.data + (uint64_t) (r0 + row) * a.w.row_bytes + (uint64_t) c0 * EB;
            uint8_t *       dst = ws + (size_t) row * nsc * SWB;
#    pragma unroll 8
            for (int u = tid; u < ns * UPS; u += NT) {
                q4k_cp16(dst + (size_t) (u / UPS) * SWB + (size_t) (u % UPS) * 16u, src + (size_t) u * 16u);
            }
        }
        for (int t = 0; t < TC && t < a.T; ++t) {
            float * dst = xs + (size_t) t * nsc * SXF;
#    pragma unroll 8
            for (int u = tid; u < ns * 8; u += NT) {
                q4k_cp16(dst + (u / 8) * SXF + (u % 8) * 4, x[t] + c0 + 4 * u);
            }
        }
        q4k_cp_wait();
        q4_sync(it);
        if (live) {
            for (int sg = l; sg < ns; sg += 16) {
                float           v[32];
                const uint8_t * wp = ws + ((size_t) g * nsc + sg) * SWB;
                if (TYPE == q4::T_F32) {
                    Q4_UNROLL
                    for (int q = 0; q < 8; ++q) {
                        const float4 f = reinterpret_cast<const float4 *>(wp)[q];
                        v[4 * q]       = f.x;
                        v[4 * q + 1]   = f.y;
                        v[4 * q + 2]   = f.z;
                        v[4 * q + 3]   = f.w;
                    }
                } else {
                    Q4_UNROLL
                    for (int q = 0; q < 4; ++q) {
                        const uint4    u    = reinterpret_cast<const uint4 *>(wp)[q];
                        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
                        Q4_UNROLL
                        for (int k = 0; k < 4; ++k) {
                            if (TYPE == q4::T_F16) {
                                v[8 * q + 2 * k]     = q4d_f16(w[k] & 0xffffu);
                                v[8 * q + 2 * k + 1] = q4d_f16(w[k] >> 16);
                            } else {
                                v[8 * q + 2 * k]     = q4_as_f32(w[k] << 16);
                                v[8 * q + 2 * k + 1] = q4_as_f32(w[k] & 0xffff0000u);
                            }
                        }
                    }
                }
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const float4 * xp = reinterpret_cast<const float4 *>(xs + ((size_t) t * nsc + sg) * SXF);
                    Q4_UNROLL
                    for (int q = 0; q < 8; ++q) {
                        const float4 xv = xp[q];
                        acc[t]          = q4_fma(v[4 * q], xv.x, acc[t]);
                        acc[t]          = q4_fma(v[4 * q + 1], xv.y, acc[t]);
                        acc[t]          = q4_fma(v[4 * q + 2], xv.z, acc[t]);
                        acc[t]          = q4_fma(v[4 * q + 3], xv.w, acc[t]);
                    }
                }
            }
        }
    }
    // every lane of the sub-group reduces (rule R5), rows past the end included
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = q4_sum16(it, acc[t]);
    }
    if (live) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (l == t && t < a.T) {
                q4k_mm_store<TYPE>(a, r0 + g, t, acc[t]);
            }
        }
    }
}

// the group memory of q4k_gemv_lds for C inputs (segments padded) and its chunk: as many inputs as 48 KB holds (a
// multiple of 512), at most n rounded up
template <int NT> inline size_t q4k_gemv_lds_bytes(uint32_t type, int TC, int C) {
    return (size_t) (C / 32) * (size_t) (TC * 36 * 4 + (NT / 16) * (32 * (type == q4::T_F32 ? 4 : 2) + 16));
}

template <int NT> inline int q4k_gemv_lds_chunk(uint32_t type, int TC, int n) {
    const size_t per = q4k_gemv_lds_bytes<NT>(type, TC, 32);
    int          c   = (int) (49152 / per) * 32 / 512 * 512;
    const int    nr  = (n + 511) / 512 * 512;
    return c < nr ? c : nr;
}
#endif

template <int NT, uint32_t TYPE, int TC>
Q4_DEV void q4k_gemv(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gemv: NT is a multiple of 64, at most Q4_NT_MAX");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_gemv: TC is 1, 2, 4 or 8");
    (void) lds;
    const int       r    = it.bx() * (NT / 16) + q4_group16(it);
    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      live = r < a.w.n_out && base != nullptr;
    const float *   x[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        x[t] = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx;
    }
    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const int       n   = a.w.n_in;
        const int       L   = q4_seg_len(n);
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
        bool vec = false;
        if constexpr (q4k_gemv_vec_type<TYPE>) {
            vec = L == 32 && n % 32 == 0 && (reinterpret_cast<uintptr_t>(row) & 15u) == 0;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                vec = vec && (reinterpret_cast<uintptr_t>(x[t]) & 15u) == 0;
            }
            if (vec) {
                q4k_gemv_dot_vec<TYPE, TC>(it, row, n, x, acc);
            }
        }
        if (vec) {
        } else
#endif
        if (L == 32) {
            q4k_gemv_dot<TYPE, TC, 32>(it, row, n, 32, x, acc);
        } else {
            q4k_gemv_dot<TYPE, TC, q4k_min_seg<q4d<TYPE>::QK>::L>(it, row, n, L, x, acc);
        }
    }
    // every lane of the sub-group reduces (rule R5), rows past the end included
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = q4_sum16(it, acc[t]);
    }
    const int l = q4_lane16(it);
    if (live) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (l == t && t < a.T) {
                q4k_mm_store<TYPE>(a, r, t, acc[t]);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the fast path: integer weight codes

// little-endian words of a weight block: q4q_ld32 at a 4-byte aligned address, q4q_ld32h at a 2-byte aligned one
// (the launcher checks that the weight starts 4-byte aligned; every block layout keeps the alignment used here)
Q4_DEV uint32_t q4q_ld32(const uint8_t * p) {
#if defined(Q4_GPU_EMU)
    uint32_t u;
    std::memcpy(&u, p, 4);
    return u;
#else
    return *(const uint32_t *) p;
#endif
}

Q4_DEV uint32_t q4q_ld16(const uint8_t * p) {
#if defined(Q4_GPU_EMU)
    uint16_t u;
    std::memcpy(&u, p, 2);
    return u;
#else
    return *(const uint16_t *) p;
#endif
}

Q4_DEV uint32_t q4q_ld32h(const uint8_t * p) {
    return q4q_ld16(p) | (q4q_ld16(p + 2) << 16);
}

// four signed n-bit fields (one per byte, n = 4 or 6, two's complement of the code minus 2^(n-1) given as code ^
// 2^(n-1)) sign-extended to int8
Q4_DEV uint32_t q4q_sext4(uint32_t x) {
    return x | (((x >> 3) & 0x01010101u) * 0xf0u);
}

Q4_DEV uint32_t q4q_sext6(uint32_t x) {
    return x | (((x >> 5) & 0x01010101u) * 0xc0u);
}

// byte j of the result is 0xff where bit j of the 4-bit mask m is set
Q4_DEV uint32_t q4q_bytemask(uint32_t m) {
    return (((m & 15u) * 0x00204081u) & 0x01010101u) * 0xffu;
}

// four kvalues_iq4nl entries of the four nibbles (n >> sh) & 15 of a word, as int8 bytes
Q4_DEV uint32_t q4q_iq4nl4(uint32_t w, int sh) {
    uint32_t c = 0;
    Q4_UNROLL
    for (int j = 0; j < 4; ++j) {
        c |= (uint32_t) (uint8_t) kvalues_iq4nl[(w >> (8 * j + sh)) & 15u] << (8 * j);
    }
    return c;
}

// q4q<TYPE>::run(block, i0, c, sc, off): the 32 values i0 .. i0 + 31 of a block (i0 % 32 == 0) as
//   value 4m + j ~ sc[k] * int8(byte j of c[m]) + off,   k = m / (8 / NS)
// (NS scales per 32 values, off only when OFF). The products are not those of q4d<TYPE>: the fast path's bar holds.
template <uint32_t TYPE> struct q4q {
    static constexpr bool ok = false;
};

// Q8_0: the codes; d
template <> struct q4q<q4::T_Q8_0> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int, int (&c)[8], float (&sc)[NS], float &) {
        sc[0] = q4d_f16(q4q_ld16(b));
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            c[m] = (int) q4q_ld32h(b + 2 + 4 * m);
        }
    }
};

// Q4_0: q - 8; d
template <> struct q4q<q4::T_Q4_0> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int, int (&c)[8], float (&sc)[NS], float &) {
        sc[0] = q4d_f16(q4q_ld16(b));
        Q4_UNROLL
        for (int m = 0; m < 4; ++m) {
            const uint32_t w = q4q_ld32h(b + 2 + 4 * m);
            c[m]             = (int) q4q_sext4((w & 0x0f0f0f0fu) ^ 0x08080808u);
            c[m + 4]         = (int) q4q_sext4(((w >> 4) & 0x0f0f0f0fu) ^ 0x08080808u);
        }
    }
};

// IQ4_NL: kvalues_iq4nl[q]; d
template <> struct q4q<q4::T_IQ4_NL> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int, int (&c)[8], float (&sc)[NS], float &) {
        sc[0] = q4d_f16(q4q_ld16(b));
        Q4_UNROLL
        for (int m = 0; m < 4; ++m) {
            const uint32_t w = q4q_ld32h(b + 2 + 4 * m);
            c[m]             = (int) q4q_iq4nl4(w, 0);
            c[m + 4]         = (int) q4q_iq4nl4(w, 4);
        }
    }
};

// Q4_K: q; d * sc, offset -(dmin * mn)
template <> struct q4q<q4::T_Q4_K> {
    static constexpr bool ok = true, OFF = true;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float & off) {
        const float d    = q4d_f16(q4q_ld16(b));
        const float dmin = q4d_f16(q4q_ld16(b + 2));
        const int   jb   = i0 >> 5;
        int         s, mn;
        q4d_k4_scale_min(b + 4, jb, s, mn);
        sc[0]               = d * (float) s;
        off                 = -(dmin * (float) mn);
        const uint8_t * qs  = b + 16 + 32 * (jb >> 1);
        const int       sh  = (jb & 1) << 2;
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            c[m] = (int) ((q4q_ld32(qs + 4 * m) >> sh) & 0x0f0f0f0fu);
        }
    }
};

// Q5_K: q (five bits); d * sc, offset -(dmin * mn)
template <> struct q4q<q4::T_Q5_K> {
    static constexpr bool ok = true, OFF = true;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float & off) {
        const float d    = q4d_f16(q4q_ld16(b));
        const float dmin = q4d_f16(q4q_ld16(b + 2));
        const int   jb   = i0 >> 5;
        int         s, mn;
        q4d_k4_scale_min(b + 4, jb, s, mn);
        sc[0]               = d * (float) s;
        off                 = -(dmin * (float) mn);
        const uint8_t * qh  = b + 16;
        const uint8_t * qs  = b + 48 + 32 * (jb >> 1);
        const int       sh  = (jb & 1) << 2;
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            c[m] = (int) (((q4q_ld32(qs + 4 * m) >> sh) & 0x0f0f0f0fu) |
                          (((q4q_ld32(qh + 4 * m) >> jb) & 0x01010101u) << 4));
        }
    }
};

// Q6_K: q - 32 (six bits); d * scale per 16 values
template <> struct q4q<q4::T_Q6_K> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 2;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const float d   = q4d_f16(q4q_ld16(b + 208));
        sc[0]           = d * (float) (int) (int8_t) b[192 + (i0 >> 4)];
        sc[1]           = d * (float) (int) (int8_t) b[193 + (i0 >> 4)];
        const int h     = i0 >> 7;
        const int qq    = (i0 >> 5) & 3;
        const uint8_t * lo = b + 64 * h + ((qq & 1) << 5);
        const uint8_t * hi = b + 128 + 32 * h;
        const int       ls = (qq >> 1) << 2;
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            const uint32_t u = ((q4q_ld32h(lo + 4 * m) >> ls) & 0x0f0f0f0fu) |
                               (((q4q_ld32h(hi + 4 * m) >> (2 * qq)) & 0x03030303u) << 4);
            c[m] = (int) q4q_sext6(u ^ 0x20202020u);
        }
    }
};

// IQ4_XS: kvalues_iq4nl[q]; d * (ls - 32)
template <> struct q4q<q4::T_IQ4_XS> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const float    d   = q4d_f16(q4q_ld16(b));
        const uint32_t shi = q4q_ld16(b + 2);
        const int      ib  = i0 >> 5;
        const uint32_t ls  = (((uint32_t) b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
        sc[0]              = d * (float) ((int) ls - 32);
        const uint8_t * qs = b + 8 + 16 * ib;
        Q4_UNROLL
        for (int m = 0; m < 4; ++m) {
            const uint32_t w = q4q_ld32(qs + 4 * m);
            c[m]             = (int) q4q_iq4nl4(w, 0);
            c[m + 4]         = (int) q4q_iq4nl4(w, 4);
        }
    }
};

// IQ2_XXS: grid bytes with their signs; d * (0.5 + s) * 0.25
template <> struct q4q<q4::T_IQ2_XXS> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const float     d   = q4d_f16(q4q_ld16(b));
        const uint8_t * g   = b + 2 + 8 * (i0 >> 5);
        const uint32_t  idx = q4q_ld32h(g);
        const uint32_t  aux = q4q_ld32h(g + 4);
        sc[0]               = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid  = iq2xxs_grid[(idx >> (8 * l)) & 0xffu];
            const uint32_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t m0    = q4q_bytemask(signs);
            const uint32_t m1    = q4q_bytemask(signs >> 4);
            // -v = (v ^ 0xff) + 1 per byte, without a carry: the grid bytes are never 0
            c[2 * l]     = (int) ((((uint32_t) grid) ^ m0) + (m0 & 0x01010101u));
            c[2 * l + 1] = (int) ((((uint32_t) (grid >> 32)) ^ m1) + (m1 & 0x01010101u));
        }
    }
};

// IQ1_S: the grid codes + 1 (0, 1, 2); d * (2s + 1), offset d * (2s + 1) * (delta - 1)
template <> struct q4q<q4::T_IQ1_S> {
    static constexpr bool ok = true, OFF = true;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float & off) {
        const float    d     = q4d_f16(q4q_ld16(b));
        const int      ib    = i0 >> 5;
        const uint32_t h     = q4q_ld16(b + 34 + 2 * ib);
        const float    dl    = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u);
        const float    delta = (h & 0x8000u) != 0u ? -IQ1S_DELTA : IQ1S_DELTA;
        sc[0]                = dl;
        off                  = dl * (delta - 1.0f);
        const uint32_t idx   = q4q_ld32h(b + 2 + 4 * ib);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t grid = iq1s_grid_gpu[((idx >> (8 * l)) & 0xffu) | (((h >> (3 * l)) & 7u) << 8)];
            c[2 * l]            = (int) (grid & 0x0f0f0f0fu);
            c[2 * l + 1]        = (int) ((grid >> 4) & 0x0f0f0f0fu);
        }
    }
};

// the activations: one 16-group per block of 32 values of a column (grid (ceil(n_in / 32 / (NT / 16)), T, 1)); lane l
// quantises values 2l and 2l + 1, lanes 2m and 2m + 1 join their codes into word m of the block
template <int NT>
Q4_DEV void q4k_quant_q8(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_quant_q8: NT is a multiple of 64, at most Q4_NT_MAX");
    (void) lds;
    const int     n    = a.w.n_in;
    const int     nb   = n / 32;
    const int     blk  = it.bx() * (NT / 16) + q4_group16(it);
    const int     l    = q4_lane16(it);
    const int     ct   = a.cols != nullptr ? a.cols[it.by()] : it.by();
    const bool    live = blk < nb;
    const float * x    = a.x + (int64_t) ct * a.ldx + 32 * blk + 2 * l;
    const float   v0   = live ? x[0] : 0.0f;
    const float   v1   = live ? x[1] : 0.0f;
    const float   m    = q4_max16(it, q4_max(q4_fabsf(v0), q4_fabsf(v1)));
    const float   id   = m > 0.0f ? 127.0f / m : 0.0f;
    const int     q0   = (int) q4_rintf(v0 * id);
    const int     q1   = (int) q4_rintf(v1 * id);
    int           s    = q0 + q1;
    Q4_UNROLL
    for (int o = 8; o > 0; o >>= 1) {
        s += q4_shfl_xor(it, s, o);
    }
    const int pair  = (q0 & 0xff) | ((q1 & 0xff) << 8);
    const int other = q4_shfl_xor(it, pair, 1);
    if (live) {
        int * row = (int *) (a.y + (int64_t) ct * a.ldy);
        if ((l & 1) == 0) {
            row[8 * blk + (l >> 1)] = pair | (int) ((uint32_t) other << 16);
        }
        if (l == 0) {
            float * ds   = (float *) (row + n / 4);
            ds[blk]      = m / 127.0f;
            ds[nb + blk] = (float) s;
        }
    }
}

template <int NT, uint32_t TYPE, int TC>
Q4_DEV void q4k_gemv_q8(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    using Q = q4q<TYPE>;
    using D = q4d<TYPE>;
    static_assert(Q::ok, "q4k_gemv_q8: no integer decoder for this type");
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gemv_q8: NT is a multiple of 64, at most Q4_NT_MAX");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_gemv_q8: TC is 1, 2, 4 or 8");
    (void) lds;
    const int       r    = it.bx() * (NT / 16) + q4_group16(it);
    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      live = r < a.w.n_out && base != nullptr;
    const int       n    = a.w.n_in;
    const int       nb   = n / 32;
    const int *     xq[TC];
    const float *   xd[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        xq[t] = (const int *) (a.x + (int64_t) q4k_mm_col(a, t) * a.ldx);
        xd[t] = (const float *) (xq[t] + n / 4);
    }
    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        for (int s = q4_lane16(it); s < nb; s += 16) {
            const int e0 = 32 * s;
            int       c[8];
            float     sc[Q::NS];
            float     off = 0.0f;
            Q::run(row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, c, sc, off);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int * q = xq[t] + 8 * s;
                float       v;
                if constexpr (Q::NS == 1) {
                    int is = 0;
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) {
                        is = q4_dp4a(c[m], q[m], is);
                    }
                    v = sc[0] * (float) is;
                } else {
                    int i0 = 0, i1 = 0;
                    Q4_UNROLL
                    for (int m = 0; m < 4; ++m) {
                        i0 = q4_dp4a(c[m], q[m], i0);
                        i1 = q4_dp4a(c[m + 4], q[m + 4], i1);
                    }
                    v = sc[0] * (float) i0 + sc[1] * (float) i1;
                }
                if constexpr (Q::OFF) {
                    v = v + off * xd[t][nb + s];
                }
                acc[t] = q4_fma(xd[t][s], v, acc[t]);
            }
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = q4_sum16(it, acc[t]);
    }
    const int l = q4_lane16(it);
    if (live) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (l == t && t < a.T) {
                q4k_mm_store<TYPE>(a, r, t, acc[t]);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// host side of the launchers (gpu/q4g_gemv.cu, sycl/q4s_gemv.cpp)

// the type has an integer decoder (the fast path)
inline bool q4q_has(uint32_t type) {
    switch (type) {
#define Q4_CASE(T) \
    case q4::T_##T: return true;
        Q4_WQ8TYPES(Q4_CASE)
#undef Q4_CASE
        default:
            return false;
    }
}

// the checks of a launch, before anything is queued; what: "gemv", "gemv_q8" or "quant_q8". Throws q4::error naming
// what is wrong.
inline void q4a_check_mm(const q4a_mm & a, const char * what) {
    const bool  quant = what[0] == 'q';
    const bool  q8    = !quant && std::string(what) == "gemv_q8";
    int         qk = 0, bytes = 0;
    std::string why;
    const bool  known = q4d_block_of(a.w.type, qk, bytes);
    if (!quant && !known) {
        why = "no decoder for this type";
    } else if (q8 && !q4q_has(a.w.type)) {
        why = "no integer decoder for this type (the canonical path reads it)";
    } else if (a.w.n_in <= 0 || a.w.n_out < 0 || (!quant && a.w.n_in % qk != 0) || ((quant || q8) && a.w.n_in % 32 != 0)) {
        why = quant || q8 ? "n_in must be a positive multiple of 32 and of the block size"
                          : "n_in must be a positive multiple of the block size";
    } else if (!quant && a.w.row_bytes != (uint64_t) (a.w.n_in / qk) * (uint64_t) bytes) {
        why = "row_bytes does not match the type and n_in";
    } else if (a.T < 1 || (!quant && a.T > 8) || a.T > 65535) {
        why = quant ? "T must be 1 to 65535" : "T must be 1 to 8 (the GEMM takes more)";
    } else if (a.tiles != nullptr || a.n_tiles != 0) {
        why = "tiles belong to the grouped GEMM";
    } else if (a.x == nullptr || a.y == nullptr || (!quant && a.w.data == nullptr && a.w.experts == nullptr)) {
        why = "missing x, y or weight";
    } else if (a.ldx < (quant ? a.w.n_in : q8 ? (int32_t) q4_q8_row_floats(a.w.n_in) : a.w.n_in) || a.ldx < 0) {
        why = "ldx is smaller than a row of x";
    } else if (quant && a.ldy < (int32_t) q4_q8_row_floats(a.w.n_in)) {
        why = "ldy is smaller than a q8 row (q4_q8_row_floats)";
    } else if (q8 && a.w.data != nullptr && ((uintptr_t) a.w.data & 3u) != 0u) {
        why = "the fast path needs a 4-byte aligned weight";
    } else if (!quant && (a.epi < q4_epi_none || a.epi > q4_epi_scale_silu_lo)) {
        why = "unknown epilogue";
    } else if (!quant && a.epi == q4_epi_col && a.col_scale == nullptr) {
        why = "q4_epi_col needs col_scale";
    } else if (!quant && a.epi == q4_epi_scale_silu_lo && (a.n_lo < 0 || a.n_lo > a.w.n_out)) {
        why = "n_lo must be 0 to n_out";
    } else if (!quant && a.epi == q4_epi_scale_silu_lo && a.y2 != nullptr &&
               (a.ldy < a.n_lo || a.ldy2 < a.w.n_out - a.n_lo)) {
        why = "ldy or ldy2 is smaller than its rows of y";
    } else if (!quant && !(a.epi == q4_epi_scale_silu_lo && a.y2 != nullptr) && a.ldy < a.w.n_out) {
        why = "ldy is smaller than a row of y";
    }
    if (!why.empty()) {
        throw q4::error(std::string(what) + ": " + why + " (type " + std::to_string(a.w.type) + ", n_in " +
                        std::to_string(a.w.n_in) + ", n_out " + std::to_string(a.w.n_out) + ", T " +
                        std::to_string(a.T) + ")");
    }
}

// the launchers (gpu/q4g_gemv.cu for CUDA, HIP and the emulation; sycl/q4s_gemv.cpp for SYCL). The q8 rows of the
// fast path: quant_q8 reads x [T][ldx] floats (n_in values per row) and writes the q8 rows into y [T][ldy floats],
// ldy >= q4_q8_row_floats(n_in); gemv_q8 reads them as its x, ldx >= q4_q8_row_floats(n_in).
#if defined(Q4_GPU_SYCL)
void q4s_gemv(sycl::queue & q, const q4a_mm & a);      // canonical, every type of Q4_WTYPES
void q4s_gemv_q8(sycl::queue & q, const q4a_mm & a);   // fast, the types of Q4_WQ8TYPES
void q4s_quant_q8(sycl::queue & q, const q4a_mm & a);  // the q8 rows of the fast path
bool q4s_gemv_supported(uint32_t type);
bool q4s_gemv_q8_supported(uint32_t type);
void q4s_gemv_check(sycl::queue & q);                  // at context creation (rule R4)
#else
void q4g_gemv(q4g_stream_t s, const q4a_mm & a);
void q4g_gemv_q8(q4g_stream_t s, const q4a_mm & a);
void q4g_quant_q8(q4g_stream_t s, const q4a_mm & a);
bool q4g_gemv_supported(uint32_t type);
bool q4g_gemv_q8_supported(uint32_t type);
void q4g_gemv_check();                                 // at context creation (rule R4)
#endif
