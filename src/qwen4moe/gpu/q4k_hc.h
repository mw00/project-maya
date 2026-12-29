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
    if constexpr (TYPE == q4::T_I8G128) {
        const float * sc    = k > 0 ? reinterpret_cast<const float *>(row + k) : nullptr;
        const int     lr    = q4_seg_len(k);
        float         lanes = 0.0f;
        for (int s = q4_lane16(it); s * lr < k; s += 16) {
            const int e0 = s * lr;
            const int n  = k - e0 < lr ? k - e0 : lr;
            for (int j = 0; j < n; ++j) {
                const int e = e0 + j;
                lanes       = q4_fma((float) (int8_t) row[e] * sc[e >> 7], x[e], lanes);
            }
        }
        return q4_sum16(it, lanes);
    } else {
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

// Precomputed-gate stream mixer (for FITQ or arbitrary gate weights): given gate[T][hc*n_embd] and xn[T][ldx],
// computes mixed[t][i] = (1/hc) * sum_{s=0..hc-1} xn[t, s*n_embd + i] * q4x_sigmoid(gate[t, s*n_embd + i])
// in the exact canonical stream order of q4k_hc_up_mix. Grid: (ceil(T * n_embd / NT), 1, 1).
struct q4a_hc_mix_gate {
    const float * gate   = nullptr;  // [T][hc * n_embd]
    const float * xn     = nullptr;  // [T][ldx]
    float *       mixed  = nullptr;  // [T][ldm]
    int32_t       ldg    = 0;        // stride of gate (>= hc * n_embd)
    int32_t       ldx    = 0;
    int32_t       ldm    = 0;
    int32_t       T      = 0;
    int32_t       hc     = 0;
    int32_t       n_embd = 0;
};

template <int NT>
Q4_DEV void q4k_hc_mix_gate(const q4_item & it, unsigned char * lds, const q4a_hc_mix_gate & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_hc_mix_gate: NT must be 64..Q4_NT_MAX");
    (void) lds;
    const int64_t idx = (int64_t) it.bx() * NT + it.tid();
    const int64_t tot = (int64_t) a.T * a.n_embd;
    if (idx >= tot) {
        return;
    }
    const int64_t t   = idx / a.n_embd;
    const int64_t i   = idx - t * a.n_embd;
    const float * gr  = a.gate + t * a.ldg;
    const float * xr  = a.xn + t * a.ldx;
    float         sum = 0.0f;
    for (int s = 0; s < a.hc; ++s) {
        const float p = xr[(int64_t) s * a.n_embd + i] * q4x_sigmoid(gr[(int64_t) s * a.n_embd + i]);
        sum           = sum + p;
    }
    a.mixed[t * a.ldm + i] = sum * (1.0f / (float) a.hc);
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

#if !defined(__METAL_VERSION__)  // the host side: the Metal compiler reads only the kernels above
// ----------------------------------------------------------------------------------------------------------------
// host side of the launchers (gpu/q4g_hc.cu, sycl/q4s_hc.cpp)

// the checks of a launch, before anything is queued: throws q4::error naming what is wrong
inline void q4a_check_hc_mix(const q4a_hc_mix & a) {
    int         qk = 0, bytes = 0;
    std::string why;
    const int64_t d = (int64_t) a.hc * a.n_embd;
    if (a.w_up.type == q4::T_I8G128) {
        if (a.w_up.n_in <= 0 || (a.w_up.n_in % 128) != 0) {
            why = "n_in must be a positive multiple of 128 for i8g128";
        } else if (a.w_up.row_bytes != q4_i8g128_row_bytes(a.w_up.n_in)) {
            why = "row_bytes does not match i8g128 and n_in";
        }
    } else if (!q4d_block_of(a.w_up.type, qk, bytes)) {
        why = "no decoder for the gate weight's type";
    } else if (a.w_up.n_in <= 0 || a.w_up.n_in % qk != 0) {
        why = "n_in must be a positive multiple of the block size";
    } else if (a.w_up.row_bytes != (uint64_t) (a.w_up.n_in / qk) * (uint64_t) bytes) {
        why = "row_bytes does not match the type and n_in";
    }
    if (!why.empty()) {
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
void q4s_hc_mix_gate(sycl::queue & q, const q4a_hc_mix_gate & a);
void q4s_hc_combine(sycl::queue & q, const q4a_hc_combine & a);
void q4s_hc_check(sycl::queue & q);  // at context creation (rule R4): every instance runs NT items here
#else
void q4g_hc_up_mix(q4g_stream_t s, const q4a_hc_mix & a);
void q4g_hc_mix_gate(q4g_stream_t s, const q4a_hc_mix_gate & a);
void q4g_hc_combine(q4g_stream_t s, const q4a_hc_combine & a, bool prompt_fast = false);
void q4g_hc_check();  // at context creation (rule R4): every instance runs NT threads on the current device
#endif
#endif  // !__METAL_VERSION__
