// Project Maya - qwen4moe
//
// q4k_hc.h - the hyper-connection kernels (docs/qwen4moe/GPU_DESIGN.md 4.6), and their test launchers' host side:
//
//   q4k_hc_up_mix<NT, TYPE>   the stream mixer: the hc gate dots of w_up (n_rank values of TYPE in their GGUF blocks,
//                             the canonical dot product of 5.3) and the sigmoid-gated sum over the streams, scaled by
//                             1/hc. Grid (ceil(n_embd/16), T), NT = 256: one 16-lane group per output element.
//   q4k_hc_combine<NT>        one block's output scattered back into the hc residual streams: w = 2*sigmoid(inject),
//                             res = blk*w + res. Grid T*hc*n_embd/256.
//
// Numerics (design 4.0, 4.6, 5.3, 5.4; rule R8): every gate is the canonical dot of n_rank values (16 lanes, segments
// of q4_seg_len(n_rank)); the stream sum is mul then add in stream order 0, 1, ..., hc-1, then one multiply by 1/hc;
// the combine is mul then add. sigmoid is q4x_sigmoid, so CUDA, HIP, SYCL and the emulation give the same bits as the
// CPU twin (tests/qwen4moe/gpu/q4c_hc.h) and, for the sigmoid alone, up to 2 ulps of the reference's exp.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_hc_mix / build_hc_combine of
// src/models/qwen4exp.cpp and the fused CPU kernels ggml_dsv4_hc_pre_gated / ggml_dsv4_hc_post of
// ggml/src/ggml-cpu/ops.cpp. The arithmetic is the unfused graph's, which is what src/qwen4moe/q4_ref.cpp computes
// (q4_ref.cpp:862 and :941); the code here is written for this engine.

#pragma once

#include "q4_gpu.h"
#include "q4a_hc.h"
#include "q4k_decode.h"  // q4d<TYPE>, q4a_mm's q4_wdesc, the ggml-common.h tables

#include "../q4_gguf.h"  // ggml type ids q4::T_*

#include <cstdint>
#include <string>

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include <mma.h>
#endif

// ----------------------------------------------------------------------------------------------------------------
// the canonical dot of one weight row, in its GGUF blocks

// One segment of n <= LR values of a row of TYPE at element e0 (a multiple of LR, so it lies inside one block),
// accumulated into the FMA chain acc: acc = fma(v, x, acc) over the segment in increasing element order. The segment is
// decoded with q4d<TYPE>::run<LR>; a last segment cut short by the row's end is decoded one value at a time (an
// element type's run<N> reads N values, not n).
template <uint32_t TYPE, int LR>
Q4_DEV float q4k_hc_seg_dot(const uint8_t * row, const float * x, int e0, int n, float acc) {
    constexpr int QK = q4d<TYPE>::QK, BYTES = q4d<TYPE>::BYTES;
    if (n == LR) {
        float v[LR];
        q4d<TYPE>::template run<LR>(row + (uint64_t) (e0 / QK) * BYTES, e0 % QK, v);
        Q4_UNROLL
        for (int j = 0; j < LR; ++j) {
            acc = q4_fma(v[j], x[e0 + j], acc);
        }
    } else {
        for (int j = 0; j < n; ++j) {  // the short tail of a row whose length is not a multiple of LR
            float    one[1];
            const int e = e0 + j;
            q4d<TYPE>::template run<1>(row + (uint64_t) (e / QK) * BYTES, e % QK, one);
            acc = q4_fma(one[0], x[e], acc);
        }
    }
    return acc;
}

// The canonical dot product (design 5.3) of a row of TYPE (n = k values in GGUF blocks) with x, by the calling group
// of 16 lanes: lane l of the group runs one FMA chain over the segments l, l + 16, ... of q4_seg_len(k) values, then
// q4_sum16. Every lane of the group gets the result: exactly q4c_dot16 of the decoded row (q4_canon.h). k = 0 (a
// group past the last output element, or an empty rank) calls the shuffle anyway and returns +0 (rule R5).
template <uint32_t TYPE>
Q4_DEV float q4k_hc_row_dot(const q4_item & it, const uint8_t * row, const float * x, int k) {
    const int lr    = q4_seg_len(k);
    float     lanes = 0.0f;  // this lane's chain
    switch (lr) {
        case 1:
            for (int s = q4_lane16(it); s < k; s += 16) {
                lanes = q4k_hc_seg_dot<TYPE, 1>(row, x, s, 1, lanes);
            }
            break;
        case 2:
            for (int s = q4_lane16(it); s * 2 < k; s += 16) {
                lanes = q4k_hc_seg_dot<TYPE, 2>(row, x, s * 2, k - s * 2 < 2 ? k - s * 2 : 2, lanes);
            }
            break;
        case 4:
            for (int s = q4_lane16(it); s * 4 < k; s += 16) {
                lanes = q4k_hc_seg_dot<TYPE, 4>(row, x, s * 4, k - s * 4 < 4 ? k - s * 4 : 4, lanes);
            }
            break;
        case 8:
            for (int s = q4_lane16(it); s * 8 < k; s += 16) {
                lanes = q4k_hc_seg_dot<TYPE, 8>(row, x, s * 8, k - s * 8 < 8 ? k - s * 8 : 8, lanes);
            }
            break;
        case 16:
            for (int s = q4_lane16(it); s * 16 < k; s += 16) {
                lanes = q4k_hc_seg_dot<TYPE, 16>(row, x, s * 16, k - s * 16 < 16 ? k - s * 16 : 16, lanes);
            }
            break;
        default:
            for (int s = q4_lane16(it); s * 32 < k; s += 16) {
                lanes = q4k_hc_seg_dot<TYPE, 32>(row, x, s * 32, k - s * 32 < 32 ? k - s * 32 : 32, lanes);
            }
            break;
    }
    return q4_sum16(it, lanes);
}

// ----------------------------------------------------------------------------------------------------------------
// the bodies

// The stream mixer (design 4.6 step 3): 16-group per output element i of one token, grid (ceil(n_embd/16), T). The
// group's lanes split each gate dot; the group's sum is the reference's stream sum (q4_ref.cpp:918-928).
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_hc_up_mix(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a) {
    // one 16-lane group per block slot: the index below is bx()*16 + q4_group16, which needs NT = 256 (16 groups,
    // the grid of design 4.6: (ceil(n_embd/16), T)). Any other NT would silently compute a partial result.
    static_assert(NT == 256, "q4k_hc_up_mix: NT = 256 (sixteen 16-lane groups, one output element each)");
    (void) lds;
    const int  i    = it.bx() * 16 + q4_group16(it);  // the output element of this 16-group
    const int  t    = it.by();                        // the token
    const bool live = i < a.n_embd;
    const int  k    = live ? a.w_up.n_in : 0;         // the same for all 16 lanes of the group
    const float * xn = a.xn + (int64_t) t * a.ldx;
    const float * lo = a.lo + (int64_t) t * a.ldl;
    float         sum = 0.0f;
    for (int s = 0; s < a.hc; ++s) {
        const uint8_t * row = a.w_up.data;
        if (live) {
            row += (uint64_t) (s * a.n_embd + i) * a.w_up.row_bytes;
        }
        const float gate = q4k_hc_row_dot<TYPE>(it, row, lo, k) * a.w_up.scale;
        if (live) {
            const float p = xn[s * a.n_embd + i] * q4x_sigmoid(gate);
            sum           = sum + p;
        }
    }
    if (live && q4_lane16(it) == 0) {  // one lane of the group: all 16 hold the same bits after q4_sum16
        a.mixed[(int64_t) t * a.ldm + i] = sum * (1.0f / (float) a.hc);
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// Each block shares its block-output slice across the four residual streams.
template <int NT>
Q4_DEV void q4k_hc_combine4(const q4_item & it, const q4a_hc_combine & a) {
    const int i = it.bx() * NT + it.tid();
    if (i >= a.n_embd / 4) {
        return;
    }
    const int t = it.by();
    const float4 b = reinterpret_cast<const float4 *>(a.blk + (int64_t) t * a.ldb)[i];
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        const float w = 2.0f * q4x_sigmoid(a.inject[(int64_t) t * 4 + s]);
        float4 * p = reinterpret_cast<float4 *>(a.res + (int64_t) t * a.ldr + (int64_t) s * a.n_embd) + i;
        const float4 r = *p;
        *p = make_float4(b.x * w + r.x, b.y * w + r.y, b.z * w + r.z, b.w * w + r.w);
    }
}
#endif

// The scatter (hc_combine, q4_ref.cpp:941-953): one thread per (token, stream, element).
template <int NT>
Q4_DEV void q4k_hc_combine(const q4_item & it, unsigned char * lds, const q4a_hc_combine & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_hc_combine: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    const int64_t g = (int64_t) it.bx() * NT + it.tid();
    const int64_t d = (int64_t) a.hc * a.n_embd;
    if (g >= (int64_t) a.T * d) {
        return;
    }
    const int64_t t = g / d;
    const int64_t r = g - t * d;
    const int64_t s = r / a.n_embd;
    const int64_t i = r - s * a.n_embd;
    const float   w = 2.0f * q4x_sigmoid(a.inject[t * a.hc + s]);
    float *       p = a.res + t * a.ldr + r;
    const float   b = a.blk[t * a.ldb + i] * w;
    *p              = b + *p;
}

// ----------------------------------------------------------------------------------------------------------------
// host side of the launchers (gpu/q4g_hc.cu, sycl/q4s_hc.cpp)

// the checks of a launch, before anything is queued: throws q4::error naming what is wrong
inline void q4a_check_hc_mix(const q4a_hc_mix & a) {
    int         qk = 0, bytes = 0;
    std::string why;
    const int64_t d = (int64_t) a.hc * a.n_embd;
    if (!q4d_block_of(a.w_up.type, qk, bytes)) {
        why = "no decoder for the gate weight's type";
    } else if (a.w_up.n_in <= 0 || a.w_up.n_in % qk != 0) {
        why = "n_in must be a positive multiple of the block size";
    } else if (a.w_up.row_bytes != (uint64_t) (a.w_up.n_in / qk) * (uint64_t) bytes) {
        why = "row_bytes does not match the type and n_in";
    } else if (a.w_up.experts != nullptr || a.w_up.expert_stride != 0) {
        why = "the gate weight is one 2-D matrix";
    } else if (a.w_up.data == nullptr) {
        why = "no gate weight";
    } else if (a.n_embd <= 0 || a.hc <= 0 || a.hc > 64 || (int64_t) a.w_up.n_out != (int64_t) a.hc * a.n_embd) {
        why = "w_up must have hc * n_embd rows";
    } else if (a.T <= 0 || a.T > 65535) {
        why = "T must be 1 .. 65535";
    } else if (a.xn == nullptr || a.ldx < d || a.lo == nullptr || a.ldl < a.w_up.n_in || a.mixed == nullptr ||
               a.ldm < a.n_embd) {
        why = "missing activation, or a leading dimension below its row";
    }
    if (!why.empty()) {
        throw q4::error("hc_up_mix: " + why + " (hc " + std::to_string(a.hc) + ", n_embd " +
                        std::to_string(a.n_embd) + ", n_rank " + std::to_string(a.w_up.n_in) + ", T " +
                        std::to_string(a.T) + ")");
    }
}

inline void q4a_check_hc_combine(const q4a_hc_combine & a) {
    std::string why;
    const int64_t d = (int64_t) a.hc * a.n_embd;
    if (a.n_embd <= 0 || a.hc <= 0 || a.hc > 64) {
        why = "hc and n_embd must be positive (hc at most 64)";
    } else if (a.T <= 0) {
        why = "T must be positive";
    } else if ((int64_t) a.T * d > (int64_t) 0x7ffffff0 * 256) {
        why = "T * hc * n_embd is too large for the grid";
    } else if (a.res == nullptr || a.ldr < d || a.blk == nullptr || a.ldb < a.n_embd || a.inject == nullptr) {
        why = "missing buffer, or a leading dimension below its row";
    }
    if (!why.empty()) {
        throw q4::error("hc_combine: " + why + " (hc " + std::to_string(a.hc) + ", n_embd " +
                        std::to_string(a.n_embd) + ", T " + std::to_string(a.T) + ")");
    }
}

// the launchers (gpu/q4g_hc.cu for CUDA, HIP and the emulation; sycl/q4s_hc.cpp for SYCL)
#if defined(Q4_GPU_SYCL)
void q4s_hc_up_mix(sycl::queue & q, const q4a_hc_mix & a);
void q4s_hc_combine(sycl::queue & q, const q4a_hc_combine & a);
void q4s_hc_check(sycl::queue & q);  // at context creation (rule R4): every instance runs NT items here
#else
// ----------------------------------------------------------------------------------------------------------------
// fast fused Qwen4Exp gated-residual HC kernels (repeatable off; CUDA, HIP and emulation)

constexpr int q4k_hc_repack_nt   = 256;
constexpr int q4k_hc_gr_dots_nt  = 64;
constexpr int q4k_hc_gr_fin_nt   = 128;
constexpr int q4k_hc_gr_unroll   = 4;
constexpr int q4k_hc_gr_jtile    = 4;
constexpr int q4k_hc_gr_ctile    = 2;

// Repacks F16 up-projection [hc * n_embd, n_rank] -> [hc, n_embd / 4, n_rank, 4] for coalesced streaming loads.
template <int NT>
Q4_DEV void q4k_hc_repack_up(const q4_item & it, unsigned char * lds, const q4a_hc_repack & a) {
    static_assert(NT == 256, "q4k_hc_repack_up: NT = 256");
    (void) lds;
    const int64_t total = (int64_t) a.hc * (int64_t) a.n_embd * (int64_t) a.n_rank;
    const int64_t idx   = (int64_t) it.bx() * NT + it.tid();
    if (idx >= total) {
        return;
    }
    const int64_t r   = idx / a.n_rank;
    const int64_t i   = idx - r * a.n_rank;
    const int64_t h   = r / a.n_embd;
    const int64_t d   = r - h * a.n_embd;
    const int64_t c   = d >> 2;
    const int64_t q   = d & 3;
    const int64_t d4  = a.n_embd >> 2;
    const int64_t dst = (((h * d4 + c) * (int64_t) a.n_rank) + i) * 4 + q;
    a.dst[dst]        = a.src[idx];
}

inline size_t q4k_hc_gr_dots_lds(int rb) {
    return (size_t) (4 * q4k_hc_gr_jtile * rb) * sizeof(float);
}

// K1: per-stream dots against down (+ inject) weights and per-stream sum-of-squares, with optional folded hc_combine.
// Processes JT = 2 consecutive ranks per block to amortize res / y_prev / norm_w reads and FOLD_APPLY across 2 ranks.
// Grid: (ceil(M / JT) * 4 + 4), NT = 64 (4 groups of 16 lanes).
template <int NT, int UNROLL, int RB, bool FOLD_APPLY>
Q4_DEV void q4k_hc_gr_dots(const q4_item & it, unsigned char * lds, const q4a_hc_fused & a) {
    static_assert(NT == 64, "q4k_hc_gr_dots: NT = 64");
    constexpr int JT   = q4k_hc_gr_jtile;
    const int     R    = RB == 1 ? 1 : a.T;
    const int     M    = a.n_rank + (a.has_inj ? 4 : 0);
    const int     n_jb = (M + JT - 1) / JT;
    const int     bid  = it.bx();
    const int     tid  = it.tid();
    const int     g16  = q4_group16(it);
    const int     l16  = q4_lane16(it);
    const int     D    = a.n_embd;
    const int     D4   = D >> 2;
    const int     D8   = D >> 3;
    float *       red  = q4_lds_take<float>(lds, (size_t) (4 * JT * RB));

    if (bid < n_jb * 4) {
        const int j0 = (bid >> 2) * JT;
        const int h  = bid & 3;
        const uint4 * f8[JT];
        bool          live_j[JT];
        Q4_UNROLL
        for (int jj = 0; jj < JT; ++jj) {
            const int j = j0 + jj;
            live_j[jj]  = j < M;
            const int je = j < M ? j : 0;
            const uint16_t * fn = (je < a.n_rank || a.inj_w == nullptr)
                                      ? a.down + ((size_t) je * 4u + (size_t) h) * (size_t) D
                                      : a.inj_w + ((size_t) (je - a.n_rank) * 4u + (size_t) h) * (size_t) D;
            f8[jj] = reinterpret_cast<const uint4 *>(fn);
        }
        const float4 * w4 = reinterpret_cast<const float4 *>(a.norm_w + (size_t) (h % a.w_groups) * (size_t) D);

        float acc[JT][RB];
        Q4_UNROLL
        for (int jj = 0; jj < JT; ++jj) {
            Q4_UNROLL
            for (int q = 0; q < RB; ++q) {
                acc[jj][q] = 0.0f;
            }
        }
        float ph_r[RB];
        if constexpr (FOLD_APPLY) {
            Q4_UNROLL
            for (int q = 0; q < RB; ++q) {
                const int r = RB == 1 ? 0 : (q < R ? q : R - 1);
                ph_r[q]     = 2.0f * q4_fast_sigmoid(a.inj_prev[(size_t) r * 4u + (size_t) h]);
            }
        }

        const int stride = NT * UNROLL;
        for (int c0 = 0; c0 < D8; c0 += stride) {
            uint4 pk[UNROLL][JT];
            Q4_UNROLL
            for (int u = 0; u < UNROLL; ++u) {
                const int c = c0 + u * NT + tid;
                Q4_UNROLL
                for (int jj = 0; jj < JT; ++jj) {
                    pk[u][jj] = (c < D8 && live_j[jj]) ? q4_ldcs_u4(f8[jj] + c) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            Q4_UNROLL
            for (int u = 0; u < UNROLL; ++u) {
                const int c = c0 + u * NT + tid;
                if (c >= D8) {
                    break;
                }
                const float4 nw0 = w4[2 * c];
                const float4 nw1 = w4[2 * c + 1];

                Q4_UNROLL
                for (int q = 0; q < RB; ++q) {
                    if constexpr (RB > 1) {
                        if (q >= R) {
                            continue;
                        }
                    }
                    const int      r  = RB == 1 ? 0 : q;
                    const float4 * s4 = reinterpret_cast<const float4 *>(a.res + ((size_t) r * 4u + (size_t) h) * (size_t) D);
                    float4         s0 = s4[2 * c];
                    float4         s1 = s4[2 * c + 1];
                    if constexpr (FOLD_APPLY) {
                        const float    ph = ph_r[q];
                        const float4 * y4 = reinterpret_cast<const float4 *>(a.y_prev + (size_t) r * (size_t) D);
                        const float4   y0 = y4[2 * c];
                        const float4   y1 = y4[2 * c + 1];
                        s0.x = q4_fma(ph, y0.x, s0.x);
                        s0.y = q4_fma(ph, y0.y, s0.y);
                        s0.z = q4_fma(ph, y0.z, s0.z);
                        s0.w = q4_fma(ph, y0.w, s0.w);
                        s1.x = q4_fma(ph, y1.x, s1.x);
                        s1.y = q4_fma(ph, y1.y, s1.y);
                        s1.z = q4_fma(ph, y1.z, s1.z);
                        s1.w = q4_fma(ph, y1.w, s1.w);
                    }
                    const float sw0 = s0.x * nw0.x, sw1 = s0.y * nw0.y, sw2 = s0.z * nw0.z, sw3 = s0.w * nw0.w;
                    const float sw4 = s1.x * nw1.x, sw5 = s1.y * nw1.y, sw6 = s1.z * nw1.z, sw7 = s1.w * nw1.w;
                    Q4_UNROLL
                    for (int jj = 0; jj < JT; ++jj) {
                        if (live_j[jj]) {
                            const float2 f0 = q4_f16x2_to_f32x2(pk[u][jj].x);
                            const float2 f1 = q4_f16x2_to_f32x2(pk[u][jj].y);
                            const float2 f2 = q4_f16x2_to_f32x2(pk[u][jj].z);
                            const float2 f3 = q4_f16x2_to_f32x2(pk[u][jj].w);
                            float        v  = acc[jj][q];
                            v               = q4_fma(sw0, f0.x, v);
                            v               = q4_fma(sw1, f0.y, v);
                            v               = q4_fma(sw2, f1.x, v);
                            v               = q4_fma(sw3, f1.y, v);
                            v               = q4_fma(sw4, f2.x, v);
                            v               = q4_fma(sw5, f2.y, v);
                            v               = q4_fma(sw6, f3.x, v);
                            v               = q4_fma(sw7, f3.y, v);
                            acc[jj][q]      = v;
                        }
                    }
                }
            }
        }

        Q4_UNROLL
        for (int jj = 0; jj < JT; ++jj) {
            Q4_UNROLL
            for (int q = 0; q < RB; ++q) {
                const float s = q4_sum16(it, acc[jj][q]);
                if (l16 == 0) {
                    red[(g16 * JT + jj) * RB + q] = s;
                }
            }
        }
        q4_sync(it);
        if (tid < R * JT) {
            const int jj = tid / R;
            const int r  = tid - jj * R;
            if (live_j[jj]) {
                const float sum = (red[(0 * JT + jj) * RB + r] + red[(1 * JT + jj) * RB + r]) +
                                  (red[(2 * JT + jj) * RB + r] + red[(3 * JT + jj) * RB + r]);
                a.dots[((size_t) r * (size_t) (M + 1) + (size_t) (j0 + jj)) * 4u + (size_t) h] = sum;
            }
        }
    } else {
        const int h = bid - n_jb * 4;
        for (int r = 0; r < R; ++r) {
            const float4 * s4 = reinterpret_cast<const float4 *>(a.res + ((size_t) r * 4u + (size_t) h) * (size_t) D);
            const float    ph = FOLD_APPLY ? 2.0f * q4_fast_sigmoid(a.inj_prev[(size_t) r * 4u + (size_t) h]) : 0.0f;
            float          ss = 0.0f;
            for (int c = tid; c < D4; c += NT) {
                float4 s = s4[c];
                if constexpr (FOLD_APPLY) {
                    const float4 yv = reinterpret_cast<const float4 *>(a.y_prev + (size_t) r * (size_t) D)[c];
                    s.x             = q4_fma(ph, yv.x, s.x);
                    s.y             = q4_fma(ph, yv.y, s.y);
                    s.z             = q4_fma(ph, yv.z, s.z);
                    s.w             = q4_fma(ph, yv.w, s.w);
                }
                ss = q4_fma(s.x, s.x, q4_fma(s.y, s.y, q4_fma(s.z, s.z, q4_fma(s.w, s.w, ss))));
            }
            const float s16 = q4_sum16(it, ss);
            if (l16 == 0) {
                red[g16] = s16;
            }
            q4_sync(it);
            if (tid == 0) {
                a.dots[((size_t) r * (size_t) (M + 1) + (size_t) M) * 4u + (size_t) h] =
                    (red[0] + red[1]) + (red[2] + red[3]);
            }
            if (r + 1 < R) {
                q4_sync(it);
            }
        }
    }
}

inline size_t q4k_hc_gr_fin_lds(int rb, int n_rank) {
    const auto al16 = [](size_t b) { return (b + 15u) & ~(size_t) 15u; };
    return al16((size_t) rb * (size_t) n_rank * sizeof(float)) + al16((size_t) rb * 4u * sizeof(float)) +
           al16((size_t) rb * 4u * sizeof(float4)) + al16(8u * sizeof(float4));
}

// K2: rmr/silu derivation (shared across CT = 2 column-quads per block), repacked up-gate streaming dots,
// sigmoid stream mean, and optional in-place residual update.
// Grid: (n_embd / (4 * CT)), NT = 128 (4 groups of 32 threads, one per stream h = 0..3).
template <int NT, int UNROLL, int RB, bool FOLD_APPLY>
Q4_DEV void q4k_hc_gr_finalize(const q4_item & it, unsigned char * lds, const q4a_hc_fused & a) {
    static_assert(NT == 128, "q4k_hc_gr_finalize: NT = 128");
    constexpr int CT  = q4k_hc_gr_ctile;
    const int     R   = RB == 1 ? 1 : a.T;
    const int     c0  = it.bx() * CT;
    const int     tid = it.tid();
    const int     h   = tid >> 5;
    const int     l32 = tid & 31;
    const int     D   = a.n_embd;
    const int     D4  = D >> 2;
    const int     lr  = a.n_rank;
    const int     lr2 = lr >> 1;
    const int     M   = lr + (a.has_inj ? 4 : 0);

    // Issue the first streaming loads of up_t for c0 (and c0+1 when CT >= 2) before computing rmr_s / t_s in LDS.
    const uint4 * u_base0 = reinterpret_cast<const uint4 *>(a.up_t + (((size_t) h * (size_t) D4 + (size_t) c0) * (size_t) lr) * 4u);
    uint4         pk0     = l32 < lr2 ? q4_ldcs_u4(u_base0 + l32) : make_uint4(0u, 0u, 0u, 0u);
    uint4         pk_next_ct = make_uint4(0u, 0u, 0u, 0u);

    float *  t_s   = q4_lds_take<float>(lds, (size_t) RB * (size_t) lr);
    float *  rmr_s = q4_lds_take<float>(lds, (size_t) RB * 4u);
    float4 * sh_o  = q4_lds_take<float4>(lds, (size_t) RB * 4u);
    float4 * sh_r  = q4_lds_take<float4>(lds, 8u);
    (void) sh_r;

    if (tid < R * 4) {
        const int r  = tid >> 2;
        const int hh = tid & 3;
        rmr_s[tid]   = q4_rsqrtf(a.dots[((size_t) r * (size_t) (M + 1) + (size_t) M) * 4u + (size_t) hh] / (float) D + a.eps);
    }
    q4_sync(it);

    const float4 * dots4 = reinterpret_cast<const float4 *>(a.dots);
    for (int idx = tid; idx < R * lr; idx += NT) {
        const int     r  = idx / lr;
        const int     i  = idx - r * lr;
        const float4  d4 = dots4[(size_t) r * (size_t) (M + 1) + (size_t) i];
        const float * rm = rmr_s + r * 4;
        const float   v  = q4_fma(rm[0], d4.x, q4_fma(rm[1], d4.y, q4_fma(rm[2], d4.z, rm[3] * d4.w))) * 0.25f;
        t_s[idx]         = q4_fast_silu(v);
    }
    if (a.has_inj && a.inject != nullptr && it.bx() == 0 && tid < R * 4) {
        const int     r  = tid >> 2;
        const int     hh = tid & 3;
        const float4  d4 = dots4[(size_t) r * (size_t) (M + 1) + (size_t) (lr + hh)];
        const float * rm = rmr_s + r * 4;
        a.inject[tid]    = q4_fma(rm[0], d4.x, q4_fma(rm[1], d4.y, q4_fma(rm[2], d4.z, rm[3] * d4.w))) * 0.25f;
    }
    q4_sync(it);

    Q4_UNROLL
    for (int ct = 0; ct < CT; ++ct) {
        const int     c      = c0 + ct;
        const uint4 * u_base = reinterpret_cast<const uint4 *>(a.up_t + (((size_t) h * (size_t) D4 + (size_t) c) * (size_t) lr) * 4u);
        if (ct > 0) {
            q4_sync(it);
        }

        float4 g[RB];
        Q4_UNROLL
        for (int q = 0; q < RB; ++q) {
            g[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        uint4 pk = (ct == 0) ? pk0 : pk_next_ct;
        for (int k0 = 0; k0 < lr2; k0 += 32) {
            const int   k      = k0 + l32;
            const int   k_next = k + 32;
            const uint4 pk_nxt = k_next < lr2 ? q4_ldcs_u4(u_base + k_next) : make_uint4(0u, 0u, 0u, 0u);
            if (k < lr2) {
                const float2 a0 = q4_f16x2_to_f32x2(pk.x);
                const float2 a1 = q4_f16x2_to_f32x2(pk.y);
                const float2 b0 = q4_f16x2_to_f32x2(pk.z);
                const float2 b1 = q4_f16x2_to_f32x2(pk.w);
                Q4_UNROLL
                for (int q = 0; q < RB; ++q) {
                    if constexpr (RB > 1) {
                        if (q >= R) {
                            continue;
                        }
                    }
                    const int    r   = RB == 1 ? 0 : q;
                    const float2 t01 = reinterpret_cast<const float2 *>(t_s + (size_t) r * (size_t) lr)[k];
                    g[q].x           = q4_fma(t01.x, a0.x, q4_fma(t01.y, b0.x, g[q].x));
                    g[q].y           = q4_fma(t01.x, a0.y, q4_fma(t01.y, b0.y, g[q].y));
                    g[q].z           = q4_fma(t01.x, a1.x, q4_fma(t01.y, b1.x, g[q].z));
                    g[q].w           = q4_fma(t01.x, a1.y, q4_fma(t01.y, b1.y, g[q].w));
                }
            }
            pk = pk_nxt;
        }
        if (ct + 1 < CT && l32 < lr2) {
            const uint4 * u_nxt =
                reinterpret_cast<const uint4 *>(a.up_t + (((size_t) h * (size_t) D4 + (size_t) (c + 1)) * (size_t) lr) * 4u);
            pk_next_ct = q4_ldcs_u4(u_nxt + l32);
        }

        const float4 nw4 = reinterpret_cast<const float4 *>(a.norm_w + (size_t) (h % a.w_groups) * (size_t) D)[c];

        Q4_UNROLL
        for (int q = 0; q < RB; ++q) {
            float gx = q4_sum16(it, g[q].x);
            float gy = q4_sum16(it, g[q].y);
            float gz = q4_sum16(it, g[q].z);
            float gw = q4_sum16(it, g[q].w);
            if constexpr (Q4_WARP >= 32) {
                gx += q4_shfl_xor(it, gx, 16);
                gy += q4_shfl_xor(it, gy, 16);
                gz += q4_shfl_xor(it, gz, 16);
                gw += q4_shfl_xor(it, gw, 16);
            } else {
                if ((l32 & 15) == 0) {
                    sh_r[h * 2 + (l32 >> 4)] = make_float4(gx, gy, gz, gw);
                }
                q4_sync(it);
                if (l32 == 0) {
                    const float4 hi = sh_r[h * 2 + 1];
                    gx += hi.x;
                    gy += hi.y;
                    gz += hi.z;
                    gw += hi.w;
                }
                q4_sync(it);
            }
            if (l32 == 0 && (RB == 1 || q < R)) {
                const int r  = RB == 1 ? 0 : q;
                float4 *  s4 = reinterpret_cast<float4 *>(a.res + ((size_t) r * 4u + (size_t) h) * (size_t) D);
                float4    sv = s4[c];
                if constexpr (FOLD_APPLY) {
                    const float  ph = 2.0f * q4_fast_sigmoid(a.inj_prev[(size_t) r * 4u + (size_t) h]);
                    const float4 yv = reinterpret_cast<const float4 *>(a.y_prev + (size_t) r * (size_t) D)[c];
                    sv.x            = q4_fma(ph, yv.x, sv.x);
                    sv.y            = q4_fma(ph, yv.y, sv.y);
                    sv.z            = q4_fma(ph, yv.z, sv.z);
                    sv.w            = q4_fma(ph, yv.w, sv.w);
                    s4[c]           = sv;
                }
                const float coef = rmr_s[r * 4 + h] * 0.25f;
                sh_o[q * 4 + h]  = make_float4(
                    q4_fast_sigmoid(gx) * coef * nw4.x * sv.x,
                    q4_fast_sigmoid(gy) * coef * nw4.y * sv.y,
                    q4_fast_sigmoid(gz) * coef * nw4.z * sv.z,
                    q4_fast_sigmoid(gw) * coef * nw4.w * sv.w);
            }
        }
        q4_sync(it);
        if (tid < R) {
            const int r = tid;
            float4    o = sh_o[r * 4];
            Q4_UNROLL
            for (int hh = 1; hh < 4; ++hh) {
                const float4 v = sh_o[r * 4 + hh];
                o.x += v.x;
                o.y += v.y;
                o.z += v.z;
                o.w += v.w;
            }
            reinterpret_cast<float4 *>(a.mixed + (size_t) r * (size_t) D)[c] = o;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Tensor-Core F16 prefill path for gated-residual HC (T >= 16, n_embd % 64 == 0, n_rank % 16 == 0, sm_70+).
// Reuses a.dots (T * 4 * n_embd floats) as xn_f16 [T, 4*n_embd] + lo_f16 [T, n_rank] with zero extra VRAM.
constexpr int q4k_hc_tc_nt     = 256;
constexpr int q4k_hc_tc_stride = 72;  // 64 + 8 for aligned conflict-free wmma loads
constexpr int q4k_hc_dn_stride = 72;  // 64 + 8 for BM=64 BN=32 BK=64 down projection

inline size_t q4k_hc_tc_down_lds() {
    // sh_x[64][72] (9216 B) + sh_w[32][72] (4608 B) = 13824 B; overlaid sh_c[64][32] = 8192 B.
    return (size_t) (64u * q4k_hc_dn_stride + 32u * q4k_hc_dn_stride) * sizeof(uint16_t) + 128u;
}
inline size_t q4k_hc_tc_up_lds() {
    return (size_t) (2u * 64u * q4k_hc_tc_stride) * sizeof(uint16_t) + (size_t) (64u * 64u) * sizeof(float) + 128u;
}

template <class T>
Q4_DEV T * q4k_hc_lds_take32(unsigned char *& p, size_t n) {
    uintptr_t a = (uintptr_t) p;
    a           = (a + 31u) & ~(uintptr_t) 31u;
    T * r       = reinterpret_cast<T *>(a);
    p           = reinterpret_cast<unsigned char *>(a) + ((n * sizeof(T) + 31u) & ~(size_t) 31u);
    return r;
}

template <int NT, bool FOLD_APPLY>
Q4_DEV void q4k_hc_prefill_norm(const q4_item & it, unsigned char * lds, const q4a_hc_fused & a) {
    static_assert(NT == 256, "q4k_hc_prefill_norm: NT = 256");
    const int      h   = it.bx();
    const int      t   = it.by();
    const int      tid = it.tid();
    const int      g16 = q4_group16(it);
    const int      l16 = q4_lane16(it);
    const int      D   = a.n_embd;
    const int      D4  = D >> 2;
    float *        red = q4_lds_take<float>(lds, 16u);
    float4 *       s4  = reinterpret_cast<float4 *>(a.res + ((size_t) t * 4u + (size_t) h) * (size_t) D);
    const float4 * nw4 = reinterpret_cast<const float4 *>(a.norm_w + (size_t) (h % a.w_groups) * (size_t) D);
    const float4 * y4  = FOLD_APPLY ? reinterpret_cast<const float4 *>(a.y_prev + (size_t) t * (size_t) D) : nullptr;
    const float    ph  = FOLD_APPLY ? (2.0f * q4_fast_sigmoid(a.inj_prev[(size_t) t * 4u + (size_t) h])) : 0.0f;

    float sq = 0.0f;
    for (int c = tid; c < D4; c += NT) {
        float4 sv = s4[c];
        if constexpr (FOLD_APPLY) {
            const float4 yv = y4[c];
            sv.x            = q4_fma(ph, yv.x, sv.x);
            sv.y            = q4_fma(ph, yv.y, sv.y);
            sv.z            = q4_fma(ph, yv.z, sv.z);
            sv.w            = q4_fma(ph, yv.w, sv.w);
            s4[c]           = sv;
        }
        sq = q4_fma(sv.x, sv.x, q4_fma(sv.y, sv.y, q4_fma(sv.z, sv.z, q4_fma(sv.w, sv.w, sq))));
    }
    const float s16 = q4_sum16(it, sq);
    if (l16 == 0) {
        red[g16] = s16;
    }
    q4_sync(it);
    const float tot = q4_sum16(it, red[l16]);
    if (tid == 0) {
        red[0] = q4_rsqrtf(tot / (float) D + a.eps);
    }
    q4_sync(it);
    const float rmr = red[0];
    uint2 *     xn2 = reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(a.dots) +
                                            ((size_t) t * 4u + (size_t) h) * (size_t) D);
    for (int c = tid; c < D4; c += NT) {
        const float4 sv = s4[c];
        const float4 nw = nw4[c];
        const float  x0 = sv.x * rmr * nw.x;
        const float  x1 = sv.y * rmr * nw.y;
        const float  x2 = sv.z * rmr * nw.z;
        const float  x3 = sv.w * rmr * nw.w;
        xn2[c]          = make_uint2(q4_f32x2_to_f16x2(x0, x1), q4_f32x2_to_f16x2(x2, x3));
    }
}

template <int NT>
Q4_DEV void q4k_hc_prefill_down_tc(const q4_item & it, unsigned char * lds, const q4a_hc_fused & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == 256, "q4k_hc_prefill_down_tc: NT = 256");
    namespace wm          = nvcuda::wmma;
    const int        tid  = it.tid();
    const int        wrp  = tid >> 5;
    const int        wm_i = wrp >> 1;  // 0..3 across 64 tokens
    const int        wn_i = wrp & 1;   // 0..1 across 32 output cols
    const int        K    = 4 * a.n_embd;
    const int        M    = a.n_rank + (a.has_inj ? 4 : 0);
    const int        n0   = it.bx() * 32;
    const int        t0   = it.by() * 64;
    uint16_t * const xn   = reinterpret_cast<uint16_t *>(a.dots);
    uint16_t * const lo   = xn + (size_t) a.T * (size_t) K;
    unsigned char *  p    = lds;
    uint16_t *       sh_x = q4k_hc_lds_take32<uint16_t>(p, (size_t) 64 * q4k_hc_dn_stride);
    uint16_t *       sh_w = q4k_hc_lds_take32<uint16_t>(p, (size_t) 32 * q4k_hc_dn_stride);

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.0f);

    const int        xm0  = tid >> 3;           // 0..31
    const int        xm1  = (tid + NT) >> 3;    // 32..63
    const int        xck  = (tid & 7) << 3;     // 0, 8, .., 56
    const int        xt0  = t0 + xm0;
    const int        xt1  = t0 + xm1;
    const int        wgr  = n0 + xm0;
    const uint16_t * x_p0 = (xt0 < a.T) ? (xn + (size_t) xt0 * (size_t) K + (size_t) xck) : nullptr;
    const uint16_t * x_p1 = (xt1 < a.T) ? (xn + (size_t) xt1 * (size_t) K + (size_t) xck) : nullptr;
    const uint16_t * w_p  = nullptr;
    if (wgr < M) {
        w_p = (wgr < a.n_rank || a.inj_w == nullptr)
                  ? (a.down + (size_t) wgr * (size_t) K + (size_t) xck)
                  : (a.inj_w + (size_t) (wgr - a.n_rank) * (size_t) K + (size_t) xck);
    }

    uint4 vx0 = x_p0 != nullptr ? *reinterpret_cast<const uint4 *>(x_p0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 vx1 = x_p1 != nullptr ? *reinterpret_cast<const uint4 *>(x_p1) : make_uint4(0u, 0u, 0u, 0u);
    uint4 vw  = w_p != nullptr ? *reinterpret_cast<const uint4 *>(w_p) : make_uint4(0u, 0u, 0u, 0u);

    for (int k0 = 0; k0 < K; k0 += 64) {
        *reinterpret_cast<uint4 *>(sh_x + (size_t) xm0 * q4k_hc_dn_stride + xck) = vx0;
        *reinterpret_cast<uint4 *>(sh_x + (size_t) xm1 * q4k_hc_dn_stride + xck) = vx1;
        *reinterpret_cast<uint4 *>(sh_w + (size_t) xm0 * q4k_hc_dn_stride + xck) = vw;
        q4_sync(it);

        uint4 nx0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nx1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nw  = make_uint4(0u, 0u, 0u, 0u);
        if (k0 + 64 < K) {
            if (x_p0 != nullptr) {
                nx0 = *reinterpret_cast<const uint4 *>(x_p0 + (size_t) (k0 + 64));
            }
            if (x_p1 != nullptr) {
                nx1 = *reinterpret_cast<const uint4 *>(x_p1 + (size_t) (k0 + 64));
            }
            if (w_p != nullptr) {
                nw = *reinterpret_cast<const uint4 *>(w_p + (size_t) (k0 + 64));
            }
        }

        const uint16_t * ax = sh_x + (size_t) (wm_i * 16) * q4k_hc_dn_stride;
        const uint16_t * bw = sh_w + (size_t) (wn_i * 16) * q4k_hc_dn_stride;
        Q4_UNROLL
        for (int kk = 0; kk < 64; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
            wm::load_matrix_sync(af, reinterpret_cast<const __half *>(ax + kk), q4k_hc_dn_stride);
            wm::load_matrix_sync(bf, reinterpret_cast<const __half *>(bw + kk), q4k_hc_dn_stride);
            wm::mma_sync(acc, af, bf, acc);
        }
        vx0 = nx0;
        vx1 = nx1;
        vw  = nw;
        q4_sync(it);
    }

    float * sh_c = reinterpret_cast<float *>(sh_x);
    wm::store_matrix_sync(sh_c + (size_t) (wm_i * 16) * 32u + (size_t) (wn_i * 16), acc, 32, wm::mem_row_major);
    q4_sync(it);

    for (int idx = tid; idx < 2048; idx += NT) {
        const int m  = idx >> 5;
        const int n  = idx & 31;
        const int t  = t0 + m;
        const int gr = n0 + n;
        if (t < a.T && gr < M) {
            const float v = sh_c[idx] * 0.25f;
            if (gr < a.n_rank) {
                lo[(size_t) t * (size_t) a.n_rank + (size_t) gr] = q4_f32_to_f16(q4_fast_silu(v));
            } else if (a.has_inj && a.inject != nullptr) {
                a.inject[(size_t) t * 4u + (size_t) (gr - a.n_rank)] = v;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

template <int NT>
Q4_DEV void q4k_hc_prefill_up_tc(const q4_item & it, unsigned char * lds, const q4a_hc_fused & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == 256, "q4k_hc_prefill_up_tc: NT = 256");
    namespace wm               = nvcuda::wmma;
    const int              tid = it.tid();
    const int              wrp = tid >> 5;
    const int              mt  = (wrp >> 1) * 16;
    const int              nt  = (wrp & 1) * 32;
    const int              D   = a.n_embd;
    const int              D4  = D >> 2;
    const int              lr  = a.n_rank;
    const int              c0  = it.bx() * 64;
    const int              q0  = c0 >> 2;
    const int              t0  = it.by() * 64;
    const uint16_t * const xn  = reinterpret_cast<const uint16_t *>(a.dots);
    const uint16_t * const lo  = xn + (size_t) a.T * 4u * (size_t) D;
    unsigned char *        p   = lds;
    uint16_t *             sh_x   = q4k_hc_lds_take32<uint16_t>(p, (size_t) 64 * q4k_hc_tc_stride);
    uint16_t *             sh_w   = q4k_hc_lds_take32<uint16_t>(p, (size_t) 64 * q4k_hc_tc_stride);
    float *                sh_acc = q4k_hc_lds_take32<float>(p, 4096u);

    for (int idx = tid; idx < 4096; idx += NT) {
        sh_acc[idx] = 0.0f;
    }
    q4_sync(it);

    for (int h = 0; h < 4; ++h) {
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2];
        wm::fill_fragment(acc[0], 0.0f);
        wm::fill_fragment(acc[1], 0.0f);

        for (int k0 = 0; k0 < lr; k0 += 64) {
            Q4_UNROLL
            for (int u = 0; u < 4; ++u) {
                const int idx = tid + u * NT;
                const int m   = idx >> 4;
                const int ck  = (idx & 15) << 2;
                const int t   = t0 + m;
                uint2     vx  = make_uint2(0u, 0u);
                if (t < a.T && k0 + ck < lr) {
                    vx = *reinterpret_cast<const uint2 *>(lo + (size_t) t * (size_t) lr + (size_t) (k0 + ck));
                }
                *reinterpret_cast<uint2 *>(sh_x + (size_t) m * q4k_hc_tc_stride + ck) = vx;

                const int qd = idx >> 6;
                const int dk = idx & 63;
                uint2     vw = make_uint2(0u, 0u);
                if (k0 + dk < lr) {
                    const uint16_t * up =
                        a.up_t + ((((size_t) h * (size_t) D4 + (size_t) (q0 + qd)) * (size_t) lr) + (size_t) (k0 + dk)) * 4u;
                    vw = *reinterpret_cast<const uint2 *>(up);
                }
                const int r0                                = qd << 2;
                sh_w[(size_t) (r0 + 0) * q4k_hc_tc_stride + dk] = (uint16_t) (vw.x & 0xffffu);
                sh_w[(size_t) (r0 + 1) * q4k_hc_tc_stride + dk] = (uint16_t) (vw.x >> 16);
                sh_w[(size_t) (r0 + 2) * q4k_hc_tc_stride + dk] = (uint16_t) (vw.y & 0xffffu);
                sh_w[(size_t) (r0 + 3) * q4k_hc_tc_stride + dk] = (uint16_t) (vw.y >> 16);
            }
            q4_sync(it);
            Q4_UNROLL
            for (int kk = 0; kk < 64; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
                wm::load_matrix_sync(af, reinterpret_cast<const __half *>(sh_x + (size_t) mt * q4k_hc_tc_stride + kk),
                                     q4k_hc_tc_stride);
                Q4_UNROLL
                for (int j = 0; j < 2; ++j) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                    wm::load_matrix_sync(
                        bf, reinterpret_cast<const __half *>(sh_w + (size_t) (nt + j * 16) * q4k_hc_tc_stride + kk),
                        q4k_hc_tc_stride);
                    wm::mma_sync(acc[j], af, bf, acc[j]);
                }
            }
            q4_sync(it);
        }

        float * sh_g = reinterpret_cast<float *>(sh_x);
        wm::store_matrix_sync(sh_g + mt * 64 + nt, acc[0], 64, wm::mem_row_major);
        wm::store_matrix_sync(sh_g + mt * 64 + nt + 16, acc[1], 64, wm::mem_row_major);
        q4_sync(it);

        for (int idx = tid; idx < 4096; idx += NT) {
            const int m = idx >> 6;
            const int n = idx & 63;
            const int t = t0 + m;
            if (t < a.T) {
                const float xv =
                    q4_f16_to_f32(xn[((size_t) t * 4u + (size_t) h) * (size_t) D + (size_t) (c0 + n)]);
                sh_acc[idx] = q4_fma(q4_fast_sigmoid(sh_g[idx]), xv, sh_acc[idx]);
            }
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int u = 0; u < 4; ++u) {
        const int idx = tid + u * NT;
        const int m   = idx >> 4;
        const int c4  = (idx & 15) << 2;
        const int t   = t0 + m;
        if (t < a.T) {
            const float * r = sh_acc + (size_t) m * 64u + c4;
            *reinterpret_cast<float4 *>(a.mixed + (size_t) t * (size_t) D + (size_t) (c0 + c4)) =
                make_float4(0.25f * r[0], 0.25f * r[1], 0.25f * r[2], 0.25f * r[3]);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

void q4g_hc_up_mix(q4g_stream_t s, const q4a_hc_mix & a);
void q4g_hc_combine(q4g_stream_t s, const q4a_hc_combine & a, bool prompt_fast = false);
void q4g_hc_repack_up(q4g_stream_t s, const q4a_hc_repack & a);
void q4g_hc_fused(q4g_stream_t s, const q4a_hc_fused & a);
void q4g_hc_check();  // at context creation (rule R4): every instance runs NT threads on the current device
void q4g_hc_fused_check();
#endif
