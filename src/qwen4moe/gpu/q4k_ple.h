// Project Maya - qwen4moe
//
// q4k_ple.h - the device bodies of the PLE kernels (docs/qwen4moe/GPU_DESIGN.md 4.10; package G10), the host checks
// of a launch, and the launchers' declarations (gpu/q4g_ple.cu; sycl/q4s_ple.cpp is the SYCL twin).
//
//   q4k_ple_gate<NT>   per (t, s) one 16-group: the gate of the stream, the gated value, and the grouped RMS norm of
//                      the gated value before the convolution.
//                      d = dot(keyn, query) in the canonical order (5.3; the reference sums it in double), the scale
//                      1/sqrt(E), gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6))), gated = value * gate, then the norm
//                      of 4.4 over the stream: ss = dot(y, y) canonical, mean = ss / E, scale = 1/sqrt(mean + eps),
//                      normalized = (y * scale) * w, each a separate rounding in that order.
//   q4k_ple_conv<NT>   one thread per channel of hc_dim: padded = [history | normalized], the tap sum
//                      sum = w[c][0]*padded[t] + ... (k ascending, a multiply and an add, two roundings), silu,
//                      res = res + (gated + conv), then history = the last hist values of padded. The taps and the
//                      silu are the reference's own sequence (q4_ref.cpp:1065-1093), kept element for element.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - src/models/qwen4exp.cpp build_ple (:1442-1514). The
// code here is written for this engine.

#pragma once

#include "q4_gpu.h"
#include "q4a_ple.h"

#include "../q4_gguf.h"  // q4::error

#include <string>

// ----------------------------------------------------------------------------------------------------------------
// bodies

// The gate, the gated value and the grouped norm of one PLE layer. Grid: one 16-group per (t, s) row of [T][hc], so
// (T_cap * hc) rows; work-group NT = 16 * (rows per group). A 16-group past the last row computes with k = 0 and
// stores nothing (rule R5: every lane of the sub-group calls the same shuffles); rows past the step's T are past the
// last row, so a graph may be sized for T_cap and replay a shorter step.
template <int NT>
Q4_DEV void q4k_ple_gate(const q4_item & it, unsigned char * lds, const q4a_ple & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ple_gate: NT is a multiple of 64, at most Q4_NT_MAX");
    (void) lds;
    const int32_t lanes = q4_lane16(it);
    const int32_t row   = it.bx() * (NT / 16) + q4_group16(it);
    const bool    ok    = row < a.hc * a.seq.step->T;
    const int32_t n     = ok ? a.n_embd : 0;
    const int32_t r     = ok ? row : 0;

    const float * kn = a.keyn + (int64_t) r * a.n_embd;
    const float * qy = a.query + (int64_t) r * a.n_embd;
    float *       gd = a.gated + (int64_t) r * a.n_embd;
    float *       nm = a.normalized + (int64_t) r * a.n_embd;
    const int32_t s  = r % a.hc;                              // the stream: the weight row, and value's row is t's
    const float * vl = a.value + (int64_t) (r / a.hc) * a.n_embd;

    // d = dot(keyn, query): the canonical 16-lane dot (the reference sums it in double)
    const float d    = q4_dot16(it, kn, qy, n);
    const float sc   = d * (1.0f / q4_sqrtf((float) a.n_embd));
    const float mag  = q4_sqrtf(q4_max(q4_fabsf(sc), 1e-6f));
    const float sgn  = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    const float gate = q4x_sigmoid(sgn * mag);

    // gated = value * gate, in the segments of the canonical dot, so that the norm below reads the same lanes
    const int lr = q4_seg_len(n);
    for (int seg = lanes; seg * lr < n; seg += 16) {
        const int e1 = seg * lr + lr < n ? seg * lr + lr : n;
        for (int e = seg * lr; e < e1; ++e) {
            gd[e] = vl[e] * gate;
        }
    }

    // the grouped RMS norm of 4.4 over the stream: the canonical dot of the gated row with itself, then x * scale * w
    const float ss    = q4_dot16(it, gd, gd, n);
    const float mean  = ss / (float) a.n_embd;
    const float scale = 1.0f / q4_sqrtf(mean + a.eps);
    const float * w   = a.norm_w + (int64_t) s * a.n_embd;
    for (int seg = lanes; seg * lr < n; seg += 16) {
        const int e1 = seg * lr + lr < n ? seg * lr + lr : n;
        for (int e = seg * lr; e < e1; ++e) {
            nm[e] = (gd[e] * scale) * w[e];
        }
    }
    if (ok && lanes == 0) {  // one store per row: every lane holds the same gate
        a.gate[row] = gate;
    }
}

// The dilated causal convolution, the residual add and the history update of one PLE layer. Grid: one thread per
// channel of hc_dim. A channel's window for token t is padded[t + k * ngram] with padded = [history | this step], so
// the last history entries and token t's own normalized row; the step's tokens are T (the record).
template <int NT>
Q4_DEV void q4k_ple_conv(const q4_item & it, unsigned char * lds, const q4a_ple & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ple_conv: NT is a multiple of 64, at most Q4_NT_MAX");
    (void) lds;
    const int32_t T     = a.seq.step->T;
    const int32_t d     = a.hc * a.n_embd;
    const int32_t c     = it.bx() * NT + it.tid();
    if (c >= d) {
        return;
    }
    float *       h = reinterpret_cast<float *>(q4a_state_at(a.st, a.seq.step->slot)) + (int64_t) c * a.hist;
    const float * w = a.conv_w + (int64_t) c * a.kern;
    for (int32_t t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int32_t k = 0; k < a.kern; ++k) {
            const int32_t p = t + k * a.ngram;
            const float   v = p < a.hist ? h[p] : a.normalized[(int64_t) (p - a.hist) * d + c];
            sum             = sum + w[k] * v;  // the reference's order: a multiply, then an add
        }
        const float   cv = q4x_silu(sum);
        const int64_t o  = (int64_t) t * d + c;
        a.conv[o]        = cv;
        a.res[o]         = a.res[o] + (a.gated[o] + cv);
        if (a.st.win != nullptr && t + 1 < T) {
            float * hw = reinterpret_cast<float *>(q4a_state_win_at(a.st, t)) + (int64_t) c * a.hist;
            for (int32_t j = 0; j < a.hist; ++j) {
                const int32_t p = t + 1 + j;
                hw[j]           = p < a.hist ? h[p] : a.normalized[(int64_t) (p - a.hist) * d + c];
            }
        }
    }
    // optional per-token history snapshots after tokens 0..T-2 (before h is updated in place)
    if (a.hist_snaps != nullptr && T > 1 && a.hist > 0) {
        for (int32_t s = 0; s + 1 < T; ++s) {
            float *       dst  = a.hist_snaps + ((int64_t) s * d + c) * a.hist;
            const int32_t keep = s + 1;
            for (int32_t j = 0; j < a.hist; ++j) {
                const int32_t p = keep + j;
                dst[j]          = p < a.hist ? h[p] : a.normalized[(int64_t) (p - a.hist) * d + c];
            }
        }
    }
    // history = the last hist values of padded; ascending j reads only entries it has not written yet (T >= 1)
    for (int32_t j = 0; j < a.hist; ++j) {
        const int32_t p = T + j;
        h[j]            = p < a.hist ? h[p] : a.normalized[(int64_t) (p - a.hist) * d + c];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// host side of the launchers (gpu/q4g_ple.cu, sycl/q4s_ple.cpp)

// The checks of a launch, before anything is queued: throws q4::error naming what is wrong. The record's own T and
// slot are read on the device (a graph replays them); here only the geometry the host sets is checked.
inline void q4a_check_ple(const q4a_ple & a) {
    std::string why;
    if (a.seq.step == nullptr || a.seq.T_cap <= 0) {
        why = "no step record, or T_cap is not positive";
    } else if (a.n_embd <= 0 || a.hc <= 0) {
        why = "n_embd and hc must be positive";
    } else if (a.eps < 0.0f) {
        why = "eps must not be negative";
    } else if (a.keyn == nullptr || a.query == nullptr || a.value == nullptr || a.norm_w == nullptr ||
               a.gate == nullptr || a.gated == nullptr || a.normalized == nullptr) {
        why = "a pointer is missing";
    }
    if (!why.empty()) {
        throw q4::error("ple_gate: " + why + " (n_embd " + std::to_string(a.n_embd) + ", hc " +
                        std::to_string(a.hc) + ")");
    }
}

inline void q4a_check_ple_conv(const q4a_ple & a) {
    std::string why;
    if (a.seq.step == nullptr || a.seq.T_cap <= 0) {
        why = "no step record, or T_cap is not positive";
    } else if (a.n_embd <= 0 || a.hc <= 0) {
        why = "n_embd and hc must be positive";
    } else if (a.kern <= 0 || a.ngram <= 0 || a.hist < 0) {
        why = "kern and ngram must be positive";
    } else if (a.hist != (a.kern - 1) * a.ngram) {
        why = "hist must be (kern - 1) * ngram";
    } else if (a.st.base == nullptr || a.st.slot_bytes == 0) {
        why = "no state block";
    } else if (a.st.off + (uint64_t) (a.hc * a.n_embd) * (uint64_t) a.hist * 4u > a.st.slot_bytes) {
        why = "the history does not fit this layer's part of the slot";
    } else if (a.normalized == nullptr || a.gated == nullptr || a.conv_w == nullptr || a.conv == nullptr ||
               a.res == nullptr) {
        why = "a pointer is missing";
    }
    if (!why.empty()) {
        throw q4::error("ple_conv: " + why + " (n_embd " + std::to_string(a.n_embd) + ", hc " +
                        std::to_string(a.hc) + ", kern " + std::to_string(a.kern) + ", ngram " +
                        std::to_string(a.ngram) + ")");
    }
}

// the launchers (gpu/q4g_ple.cu for CUDA, HIP and the emulation; sycl/q4s_ple.cpp for SYCL)
#if defined(Q4_GPU_SYCL)
void q4s_ple_gate(sycl::queue & q, const q4a_ple & a);
void q4s_ple_conv(sycl::queue & q, const q4a_ple & a);
void q4s_ple_check(sycl::queue & q);  // at context creation (rule R4): every instance runs NT items here
#else
void q4g_ple_gate(q4g_stream_t s, const q4a_ple & a);
void q4g_ple_conv(q4g_stream_t s, const q4a_ple & a);
void q4g_ple_check();  // at context creation (rule R4): every instance runs NT threads on the current device
#endif
